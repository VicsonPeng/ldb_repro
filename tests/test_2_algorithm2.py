"""[2] Algorithm 2 of the paper, checked line by line on the latents that edit() returns.

  Z'_0 <- eps' ~ N(0, I) (seed S');  Z'_0 <- sqrt(Var(Z_r)) Z'_0;  Z'_r = Z_r + alpha (Z'_0 ⊙ m)
  n denoising steps r -> N with prompt P';  at step b: Z'_b <- Z'_b ⊙ m + Z_b ⊙ (1 - m)"""
import math
import numpy as np
import torch
from ldb import EditParams


def test_noise_injection_formula(ed, src, box_mask):
    p = EditParams(mask=box_mask, prompt="a cat sitting on the grass in a park", seed=9, strength=0.6, n=8)
    e = ed.edit(src, p); r = 17
    Zr = src.traj[r]; m = ed.latent_mask(box_mask)
    eps = torch.randn(Zr.shape, generator=torch.Generator("cuda").manual_seed(9), device="cuda", dtype=torch.float32)
    expect = Zr + 0.6 * (Zr.float().var().sqrt() * eps).half() * m
    assert e.info["r"] == r and e.info["b"] == 23
    assert torch.equal(e.traj[r], expect), "Z'_r != Z_r + alpha * sqrt(Var(Z_r)) * eps ⊙ m"
    # injected noise is exactly zero where the mask is zero, and has std sqrt(Var(Z_r)) * alpha inside
    d = (e.traj[r] - Zr).float()
    assert d[:, :, m[0, 0] == 0].abs().max().item() == 0.0
    inside = d[:, :, m[0, 0] == 1]
    ratio = inside.std().item() / (0.6 * Zr.float().std().item())
    print(f"\n  outside-mask injected noise = 0 exactly; inside std / (alpha*std(Z_r)) = {ratio:.3f}")
    assert abs(ratio - 1) < 0.05


def test_blend_at_step_b_and_step_count(ed, src, box_mask):
    """The cached Z'_b equals (one DDIM step from Z'_{b-1}) ⊙ m + Z_b ⊙ (1-m); exactly n UNet calls are made."""
    calls = []
    h = ed.unet.register_forward_hook(lambda *a: calls.append(1))
    p = EditParams(mask=box_mask, prompt="a cat sitting on the grass in a park", seed=1, strength=0.5, n=13, b=20)
    e = ed.edit(src, p); h.remove()
    assert len(calls) == 13, f"UNet calls = {len(calls)}, expected n = 13"
    m = ed.latent_mask(box_mask)
    pre = ed.step(e.traj[19], 19, ed.embed(p.prompt), ed.embed(""), 7.5)
    expect = pre * m + src.traj[20] * (1 - m)
    err = (e.traj[20].float() - expect.float()).abs().max().item()
    out = (e.traj[20] - src.traj[20])[:, :, m[0, 0] == 0].abs().max().item()
    print(f"\n  UNet calls = {len(calls)} (= n); blend formula max|err| = {err:.2e}; Z'_b - Z_b outside mask = {out}")
    assert err < 1e-3 and out == 0.0


def test_regeneration_starts_at_r_and_skips_first_steps(ed, src, box_mask):
    for n in [4, 8, 18, 23]:
        e = ed.edit(src, EditParams(mask=box_mask, prompt="a cat", seed=0, strength=0.5, n=n))
        assert min(e.traj) == 25 - n and max(e.traj) == 25


def test_eq3_strength_mapping(ed, src, box_mask):
    """strength_mode='eq3' computes alpha exactly as the paper's Eq. 3 (sigma = 0.25, W = latent width)."""
    p = EditParams(mask=box_mask, prompt="a cat", seed=4, strength=60, n=8, strength_mode="eq3")
    e = ed.edit(src, p)
    Zr = src.traj[17]; m = ed.latent_mask(box_mask)
    eps = torch.randn(Zr.shape, generator=torch.Generator("cuda").manual_seed(4), device="cuda", dtype=torch.float32)
    z0 = (Zr.float().var().sqrt() * eps).half().float().flatten(); zr = Zr.float().flatten()
    cov = ((zr - zr.mean()) * (z0 - z0.mean())).mean().item(); var = zr.var().item()
    expect = math.sqrt(abs(0.6 * (0.25 - 2 * cov / var))) / math.sqrt(float((m > 0).sum()) / 64)
    assert abs(e.info["alpha"] - expect) < 1e-6


def test_zero_strength_source_prompt_is_identity(ed, src, box_mask):
    e = ed.edit(src, EditParams(mask=box_mask, prompt=src.prompt, strength=0.0, n=8))
    err = (e.traj[25].float() - src.traj[25].float()).abs().max().item()   # only fp16 rounding of the soft blend
    assert err < 1e-2, err
