"""Baselines on the same backbone (DreamShaper 7, DDIM, N = 25) for Table-1 reproduction.

BLD   Blended Latent Diffusion (Avrahami et al., SIGGRAPH 2023): start from noise, at every step replace the latent
      outside the (latent) mask by the source latent noised to the current timestep (forward process q(z_t | z_0)).
BrushNet is provided separately (ldb/brushnet_baseline.py) because it needs the BrushNet fork of diffusers.
All functions take an `LDBEditor` so model, scheduler and text encoder are shared and timings are comparable."""
import time
import numpy as np
import torch
from PIL import Image
from .editor import LDBEditor


@torch.no_grad()
def bld(ed: LDBEditor, image: Image.Image, mask: np.ndarray, prompt: str, seed: int = 0, guidance: float = 7.5,
        negative_prompt: str = "", N: int = 25):
    if ed.N != N: ed.set_steps(N)
    t0 = time.time()
    z0 = ed.encode(image); m = ed.latent_mask(mask)
    g = torch.Generator(ed.device).manual_seed(seed)
    z = torch.randn(z0.shape, generator=g, device=ed.device, dtype=ed.dtype)
    noise_bg = torch.randn(z0.shape, generator=g, device=ed.device, dtype=ed.dtype)
    cond, unc = ed.embed(prompt), ed.embed(negative_prompt)
    for i in range(N):
        z = ed.step(z, i, cond, unc, guidance)
        if i + 1 < N:
            bg = ed.sched.add_noise(z0, noise_bg, ed.timesteps[i + 1:i + 2])
        else:
            bg = z0
        z = z * m + bg * (1 - m)
    img = ed.decode(z); ed._sync()
    return img, dict(sec=time.time() - t0)


@torch.no_grad()
def full_regen(ed: LDBEditor, state, prompt: str, guidance: float = 7.5, negative_prompt: str = ""):
    """Reference for RQ3: regenerate the whole image from Z_0 with a new prompt (no caching)."""
    t0 = time.time(); z = state.traj[0]
    cond, unc = ed.embed(prompt), ed.embed(negative_prompt)
    for i in range(ed.N):
        z = ed.step(z, i, cond, unc, guidance)
    img = ed.decode(z); ed._sync()
    return img, dict(sec=time.time() - t0)
