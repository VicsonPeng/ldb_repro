"""Layered Diffusion Brushes (Gholami & Xiao, ICCV 2025) -- re-implementation of the single-edit core.

Paper -> code mapping (arXiv 2405.00313v2, Sec. 3 / Algorithm 2):
  N          total DDIM steps of the source trajectory                     (default 25)
  n          editing steps;  r = N - n  is the regeneration step          (default n = 8 -> r = 17)
  b          blending step, default N - 2 ("maximum background preservation")
  Z_i        latent after i denoising steps (Z_0 = pure noise, Z_N = clean latent)
  Z'_r  = Z_r + alpha * (sqrt(Var(Z_r)) * eps') ⊙ m,     eps' ~ N(0, I) drawn from the layer seed S'
  denoise Z'_r -> Z'_N with the edit prompt P' (classifier-free guidance on the whole latent)
  at i == b:  Z'_b <- Z'_b ⊙ m + Z_b ⊙ (1 - m)

Choices the paper leaves open (documented in docs/IMPLEMENTATION_NOTES.md):
  * Var(Z_r) is taken over the whole latent tensor.
  * the pixel mask is area-downsampled to the 64x64 latent grid (soft edges); `hard_mask=True` binarises it (m != 0).
  * strength: `alpha` is used directly (strength_mode="raw"); strength_mode="eq3" maps a user value alpha* in [0, 100]
    through the paper's Eq. 3 (sigma = 0.25, W = latent width).
  * real images are inverted with DDIM inversion (no CFG); the cached Z_r / Z_b are the inversion latents, as in
    Direct Inversion (Ju et al., ICLR 2024), whose source branch is exactly the inversion trajectory.
"""
from __future__ import annotations
import time, math
from dataclasses import dataclass, field, replace
from typing import Optional, Dict, List
import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

DEFAULT_MODEL = "Lykon/dreamshaper-7"


@dataclass
class EditParams:
    """One brush stroke / layer edit.  All fields are plain values so a layer can be serialised (JSON) by the layer system."""
    mask: np.ndarray                 # (H, W) float/bool in [0, 1], image resolution (512x512)
    prompt: str                      # edit prompt P'
    seed: int = 0                    # S'
    strength: float = 1.0            # alpha (raw) or alpha* in [0, 100] if strength_mode == "eq3"
    n: int = 8                       # editing steps; r = N - n
    b: Optional[int] = None          # blending step (global index); None -> N - 2
    guidance: float = 7.5
    negative_prompt: str = ""
    strength_mode: str = "raw"       # "raw" | "eq3"
    hard_mask: bool = False
    eta: float = 0.0                 # DDIM eta for the n edit steps; > 0 = stochastic, noise drawn from seed S'


@dataclass
class EditState:
    """Image + cached trajectory.  `traj[i]` = Z_i (1,4,64,64) for every index that is available.
    A generated / inverted image has all N+1 latents; an edited image has the indices >= r of its own edit."""
    image: Image.Image
    traj: Dict[int, torch.Tensor]
    N: int
    prompt: str                      # prompt describing the image (used for inversion / as source prompt)
    origin: str = "generate"         # "generate" | "invert" | "edit"
    info: dict = field(default_factory=dict)

    @property
    def latent(self) -> torch.Tensor:
        return self.traj[self.N]


EQ3_W = 512   # Eq. 3 constant, taken literally from the paper (suppl. Sec. on brush strength)


class LDBEditor:
    def __init__(self, model_id: str = DEFAULT_MODEL, device: str = "cuda", dtype=torch.float16, N: int = 25):
        from diffusers import StableDiffusionPipeline, DDIMScheduler
        self.pipe = StableDiffusionPipeline.from_pretrained(model_id, torch_dtype=dtype, safety_checker=None,
                                                            requires_safety_checker=False).to(device)
        self.pipe.scheduler = DDIMScheduler.from_config(self.pipe.scheduler.config)
        self.pipe.set_progress_bar_config(disable=True)
        self.unet, self.vae, self.sched = self.pipe.unet, self.pipe.vae, self.pipe.scheduler
        self.device, self.dtype, self.N = device, dtype, N
        self._emb_cache: Dict[str, torch.Tensor] = {}
        self.set_steps(N)

    # ------------------------------------------------------------------ basics
    def set_steps(self, N: int):
        self.N = N
        self.sched.set_timesteps(N, device=self.device)
        self.timesteps = self.sched.timesteps            # length N, descending; step i uses timesteps[i]

    @torch.no_grad()
    def embed(self, prompt: str) -> torch.Tensor:
        if prompt not in self._emb_cache:
            tok = self.pipe.tokenizer(prompt, padding="max_length", max_length=self.pipe.tokenizer.model_max_length,
                                      truncation=True, return_tensors="pt")
            self._emb_cache[prompt] = self.pipe.text_encoder(tok.input_ids.to(self.device))[0]
        return self._emb_cache[prompt]

    @torch.no_grad()
    def eps(self, z, t, cond, uncond=None, guidance=7.5):
        if uncond is None or guidance == 1.0:
            return self.unet(z, t, encoder_hidden_states=cond).sample
        e = self.unet(torch.cat([z, z]), t, encoder_hidden_states=torch.cat([uncond, cond])).sample
        eu, ec = e.chunk(2)
        return eu + guidance * (ec - eu)

    @torch.no_grad()
    def step(self, z, i, cond, uncond, guidance, eta=0.0, generator=None):
        """One DDIM step: Z_i -> Z_{i+1} (deterministic when eta = 0)."""
        t = self.timesteps[i]
        e = self.eps(z, t, cond, uncond, guidance)
        if eta == 0:
            return self.sched.step(e, t, z).prev_sample
        return self.sched.step(e, t, z, eta=eta, generator=generator).prev_sample.to(z.dtype)

    @torch.no_grad()
    def decode(self, z) -> Image.Image:
        x = self.vae.decode(z / self.vae.config.scaling_factor).sample
        x = ((x[0].float().clamp(-1, 1) + 1) * 127.5).round().byte().permute(1, 2, 0).cpu().numpy()
        return Image.fromarray(x)

    @torch.no_grad()
    def encode(self, img: Image.Image) -> torch.Tensor:
        x = torch.from_numpy(np.asarray(img.convert("RGB").resize((512, 512)))).float() / 127.5 - 1
        x = x.permute(2, 0, 1)[None].to(self.device, self.dtype)
        return self.vae.encode(x).latent_dist.mean * self.vae.config.scaling_factor

    def _sync(self):
        if self.device.startswith("cuda"):
            torch.cuda.synchronize()

    # ------------------------------------------------------------------ source states
    @torch.no_grad()
    def generate(self, prompt: str, seed: int = 0, guidance: float = 7.5, negative_prompt: str = "") -> EditState:
        """Text-to-image; caches the full trajectory Z_0..Z_N."""
        t0 = time.time()
        g = torch.Generator(self.device).manual_seed(seed)
        z = torch.randn((1, 4, 64, 64), generator=g, device=self.device, dtype=self.dtype) * self.sched.init_noise_sigma
        cond, unc = self.embed(prompt), self.embed(negative_prompt)
        traj = {0: z}
        for i in range(self.N):
            z = self.step(z, i, cond, unc, guidance); traj[i + 1] = z
        img = self.decode(z); self._sync()
        return EditState(img, traj, self.N, prompt, "generate", dict(seed=seed, guidance=guidance, sec=time.time() - t0))

    @torch.no_grad()
    def invert(self, image: Image.Image, prompt: str = "") -> EditState:
        """DDIM inversion (no CFG) of a real image.  traj[N] is the encoded image; traj[i] the inverted latent at step i."""
        t0 = time.time()
        traj = self.invert_latent(self.encode(image), prompt)
        self._sync()
        img = image.convert("RGB").resize((512, 512))
        return EditState(img, traj, self.N, prompt, "invert", dict(sec=time.time() - t0))

    @torch.no_grad()
    def invert_latent(self, z: torch.Tensor, prompt: str = "") -> Dict[int, torch.Tensor]:
        """DDIM inversion of a clean latent Z_N; returns {i: Z_i} for i = 0..N."""
        cond = self.embed(prompt)
        traj = {self.N: z}
        ts = self.timesteps
        ac = self.sched.alphas_cumprod.to(self.device)
        for i in range(self.N - 1, -1, -1):              # Z_{i+1} (timestep ts[i+1], or clean) -> Z_i (timestep ts[i])
            a_cur = ac[ts[i + 1]] if i + 1 < self.N else self.sched.final_alpha_cumprod.to(self.device)
            a_nxt = ac[ts[i]]
            e = self.eps(z, ts[i], cond).float()             # standard DDIM-inversion approximation eps(z_{t-1}, t)
            zf = z.float()
            x0 = (zf - (1 - a_cur).sqrt() * e) / a_cur.sqrt()
            z = (a_nxt.sqrt() * x0 + (1 - a_nxt).sqrt() * e).to(self.dtype)
            traj[i] = z
        return traj

    def ensure_index(self, state: EditState, idx: int) -> EditState:
        """Return a state that has Z_idx and Z_b cached; if missing (edited image, earlier r), invert its image
        (paper Sec. 3.3.1: overlapping layers are re-inverted)."""
        if idx in state.traj and (self.N - 2) in state.traj:
            return state
        inv = self.invert(state.image, state.prompt)
        inv.origin, inv.info = state.origin, dict(reinverted=True, reinvert_sec=inv.info["sec"])
        return inv

    # ------------------------------------------------------------------ the brush
    def latent_mask(self, mask: np.ndarray, hard: bool = False) -> torch.Tensor:
        m = torch.from_numpy(np.asarray(mask, dtype=np.float32))
        if m.ndim == 3: m = m[..., 0]
        if m.max() > 1: m = m / 255.0
        m = F.interpolate(m[None, None], size=(64, 64), mode="area")
        if hard: m = (m > 0).float()
        return m.to(self.device, self.dtype)

    def alpha_from(self, p: EditParams, Zr: torch.Tensor, noise: torch.Tensor, m: torch.Tensor) -> float:
        if p.strength_mode == "raw":
            return float(p.strength)
        # Eq. 3: alpha = sqrt(|alpha*/100 * (sigma - 2 Cov(Z_r, Z'_0)/Var(Z_r))|) / sqrt(sum [m != 0] / W)
        zr, nz = Zr.float().flatten(), noise.float().flatten()
        cov = ((zr - zr.mean()) * (nz - nz.mean())).mean(); var = zr.var()
        area = float((m > 0).sum()) / EQ3_W     # paper suppl.: "W is the width of Z (W=512)"; mask counted at latent res
        return math.sqrt(abs(p.strength / 100.0 * (0.25 - 2 * float(cov / var)))) / math.sqrt(max(area, 1e-6))

    @torch.no_grad()
    def edit(self, state: EditState, p: EditParams, return_traj: bool = True) -> EditState:
        """Apply one LDB brush edit to `state`.  Returns the edited state (cached latents for indices >= r)."""
        N = self.N; r = N - p.n; b = N - 2 if p.b is None else p.b
        assert 0 <= r < N and r <= b <= N, (r, b)
        state = self.ensure_index(state, r)
        reinv = state.info.get("reinvert_sec", 0.0) if state.info.get("reinverted") else 0.0
        t0 = time.time()
        Zr, Zb = state.traj[r], state.traj[b]
        m = self.latent_mask(p.mask, p.hard_mask)
        g = torch.Generator(self.device).manual_seed(p.seed)
        noise = torch.randn(Zr.shape, generator=g, device=self.device, dtype=torch.float32)
        noise = (Zr.float().var().sqrt() * noise).to(self.dtype)                  # Z'_0 <- sqrt(Var(Z_r)) Z'_0
        alpha = self.alpha_from(p, Zr, noise, m)
        z = Zr + alpha * noise * m                                               # Z'_r
        cond, unc = self.embed(p.prompt), self.embed(p.negative_prompt)
        traj = {r: z}
        for i in range(r, N):
            if i == b:
                z = z * m + Zb * (1 - m); traj[i] = z                            # blend at step b
            z = self.step(z, i, cond, unc, p.guidance, p.eta, g); traj[i + 1] = z   # DM(Z'_i, P', i, S')
        if b == N:
            z = z * m + Zb * (1 - m); traj[N] = z
        img = self.decode(z); self._sync()
        sec = time.time() - t0
        return EditState(img, traj if return_traj else {N: z}, N, state.prompt, "edit",
                         dict(r=r, b=b, alpha=alpha, sec=sec, reinverted=bool(reinv), reinvert_sec=reinv, params={k: v for k, v in vars(p).items() if k != "mask"}))

    def apply_layers(self, base: EditState, layers: List[EditParams]) -> List[EditState]:
        """Apply visible layers in order; layer k edits the output of layer k-1 (paper Eq. 2).  Returns the state after
        every layer, so a caller can keep them as per-layer caches and rebuild only from the first changed layer."""
        states, cur = [], base
        for p in layers:
            cur = self.edit(cur, p); states.append(cur)
        return states
