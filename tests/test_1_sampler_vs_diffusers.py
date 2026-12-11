"""[1] Our sampler and inversion vs independent reference implementations in diffusers.

Claim: LDBEditor.generate is exactly diffusers' StableDiffusionPipeline (DDIM, 25 steps, CFG 7.5), and traj[i] is the
latent after i denoising steps (no off-by-one).  LDBEditor.invert matches diffusers' DDIMInverseScheduler."""
import numpy as np
import torch
from conftest import pix


def test_generate_matches_diffusers_pipeline_per_step(ed):
    prompt, seed = "a red car parked on a street", 5
    ours = ed.generate(prompt, seed=seed)
    ref_lat = {}

    def cb(pipe, i, t, kw):
        ref_lat[i + 1] = kw["latents"].clone(); return kw

    out = ed.pipe(prompt, num_inference_steps=25, guidance_scale=7.5, negative_prompt="",
                  generator=torch.Generator("cuda").manual_seed(seed), callback_on_step_end=cb, output_type="pil").images[0]
    ed.set_steps(25)                                   # the pipeline call resets the scheduler; restore ours
    assert sorted(ref_lat) == list(range(1, 26))
    for i in [1, 8, 17, 23, 25]:
        err = (ours.traj[i].float() - ref_lat[i].float()).abs().max().item()
        assert err < 1e-2, f"step {i}: max |diff| = {err}"
    mae = np.abs(pix(ours.image) - pix(out)).mean()
    print(f"\n  per-step latent max|diff| < 1e-2, final image MAE vs diffusers = {mae:.4f}/255")
    assert mae < 0.5


def test_invert_matches_diffusers_ddim_inverse_scheduler(ed, src):
    from diffusers import DDIMInverseScheduler
    inv = ed.invert(src.image, src.prompt)
    isch = DDIMInverseScheduler.from_config(ed.sched.config); isch.set_timesteps(25, device="cuda")
    cond = ed.embed(src.prompt); z = inv.traj[25].clone(); ref = {25: z}
    for k, t in enumerate(isch.timesteps):            # ascending timesteps; k-th inverse step produces Z_{24-k}
        with torch.no_grad():
            e = ed.unet(z, t, encoder_hidden_states=cond).sample
        z = isch.step(e, t, z).prev_sample; ref[24 - k] = z
    # timesteps must be the denoising timesteps in reverse order (index alignment)
    assert torch.equal(isch.timesteps.flip(0), ed.timesteps), (isch.timesteps[:3], ed.timesteps[-3:])
    worst = max((inv.traj[i].float() - ref[i].float()).abs().max().item() for i in [0, 2, 12, 17, 23])
    print(f"\n  ours vs DDIMInverseScheduler: max |diff| over Z_0,2,12,17,23 = {worst:.4f}")
    assert worst < 5e-2


def test_inversion_index_convention(ed):
    """The property LDB relies on: sampling steps r..N-1 started from the cached inverted Z_r reproduces the image.
    The correct index must give the smallest reconstruction error among {r-1, r, r+1} for every r (with and
    without CFG).  Also reports the inherent 25-step DDIM-inversion error."""
    for g in [1.0, 7.5]:
        s = ed.generate("a wooden cabin by a lake, mountains", seed=7, guidance=g)
        inv = ed.invert_latent(s.traj[25], s.prompt); c, u = ed.embed(s.prompt), ed.embed("")

        def recon(z, r):
            for i in range(r, 25): z = ed.step(z, i, c, u, 1.0)
            return ((z.float() - s.traj[25].float()).norm() / s.traj[25].float().norm()).item()
        for r in [7, 12, 17]:
            e = {d: recon(inv[r + d], r) for d in (-1, 0, 1)}
            print(f"\n  g={g} r={r}: rel. recon error from inv[r-1] {e[-1]:.3f}, inv[r] {e[0]:.3f}, inv[r+1] {e[1]:.3f}", end="")
            assert e[0] < e[-1] and e[0] < e[1] and e[0] < 0.12


def test_vae_roundtrip_is_the_main_inversion_error_for_images(ed):
    """For an *image* (decode -> encode), the inverted trajectory starts from a slightly different Z_25.
    Documented, not a bug: reported so that real-image reconstruction error (~4/255) is understood."""
    s = ed.generate("a wooden cabin by a lake, mountains", seed=7, guidance=1.0)
    z_rt = ed.encode(s.image)
    r = ((z_rt.float() - s.traj[25].float()).norm() / s.traj[25].float().norm()).item()
    print(f"\n  VAE round-trip relative latent error: {r:.3f}")
    assert r < 0.3
