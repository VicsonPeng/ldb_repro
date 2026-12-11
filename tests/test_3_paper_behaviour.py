"""[3] Qualitative claims of the paper reproduced as monotone trends (averaged over seeds).

  Fig. 12 / Sec. 3: larger brush strength alpha -> stronger change inside the mask
  Fig. 6:  earlier regeneration (larger n, smaller r) -> stronger change
  Fig. 7:  later blending step b -> less unintended change outside the mask
  Sec. 4:  editing cost grows with n (only n of N steps are run); n = 8 is ~8/25 of a full regeneration
  Locality: pixels far from the mask barely change."""
import time
import numpy as np
from scipy import stats
from ldb import EditParams
from ldb.baselines import full_regen
from conftest import pix

SEEDS = [0, 1, 2]


def change(ed, src, m, region, **kw):
    out = []
    for s in SEEDS:
        e = ed.edit(src, EditParams(mask=m, prompt="a cat sitting on the grass in a park", seed=s, **kw))
        out.append(np.abs(pix(e.image) - pix(src.image))[region].mean())
    return float(np.mean(out))


def test_alpha_monotone(ed, src, box_mask):
    inside = box_mask > 0
    alphas = [0.0, 0.25, 0.5, 1.0, 1.5]
    c = [change(ed, src, box_mask, inside, strength=a, n=13) for a in alphas]
    rho = stats.spearmanr(alphas, c)[0]
    print("\n  inside-mask |change| vs alpha:", dict(zip(alphas, np.round(c, 1))), f"Spearman={rho:.2f}")
    assert rho >= 0.9            # (alpha = 0 still changes the region: P' differs from the source prompt)


def test_n_monotone(ed, src, box_mask):
    inside = box_mask > 0
    ns = [4, 8, 13, 18, 23]
    c = [change(ed, src, box_mask, inside, strength=0.5, n=n) for n in ns]
    rho = stats.spearmanr(ns, c)[0]
    print("\n  inside-mask |change| vs n:", dict(zip(ns, np.round(c, 1))), f"Spearman={rho:.2f}")
    assert rho >= 0.85 and all(c[i + 1] >= 0.97 * c[i] for i in range(len(c) - 1))   # non-decreasing (may saturate)


def test_later_blend_preserves_background_better(ed, src, box_mask):
    outside = box_mask == 0
    bs = [12, 16, 20, 23]
    c = [change(ed, src, box_mask, outside, strength=0.75, n=13, b=b) for b in bs]
    rho = stats.spearmanr(bs, c)[0]
    print("\n  outside-mask |change| vs b:", dict(zip(bs, np.round(c, 2))), f"Spearman={rho:.2f}")
    assert rho <= -0.9


def test_latent_locality_is_exact(ed, src, box_mask):
    """With blending at the last step (b = N) the latent outside the mask equals the source latent exactly."""
    from ldb import EditParams as EP
    e = ed.edit(src, EP(mask=box_mask, prompt="a cat sitting on the grass in a park", seed=0, strength=0.5, n=18, b=25))
    m = ed.latent_mask(box_mask)[0, 0] == 0
    assert (e.traj[25] - src.traj[25])[:, :, m].abs().max().item() == 0.0


def test_pixel_locality_in_valid_strength_range(ed, src, box_mask):
    """Far pixels change only through the VAE decoder (latent locality is exact, see above).  Same order as BLD,
    whose far-region change vs its own VAE reconstruction is ~1.4/255 (test_6)."""
    far = np.ones((512, 512), bool); far[110:490, 90:420] = False   # 40 px margin around the box
    c = {a: round(change(ed, src, box_mask, far, strength=a, n=18), 2) for a in [0.25, 0.5]}
    print(f"\n  mean |change| >= 40 px outside the mask (n=18): {c}")
    assert max(c.values()) < 4.0


def test_known_effect_large_alpha_shifts_global_colour(ed, src, box_mask):
    """Documented property, not a bug: too large alpha leaves under-denoised latents in the mask (std above the
    natural ~0.72); the VAE decoder's GroupNorm/attention then shifts colours everywhere."""
    far = np.ones((512, 512), bool); far[110:490, 90:420] = False
    c = [change(ed, src, box_mask, far, strength=a, n=8) for a in [0.5, 1.0, 1.5]]
    print(f"\n  far |change| for alpha 0.5/1.0/1.5 (n=8): {np.round(c, 2)}")
    assert c[0] < c[1] < c[2]


def test_cost_linear_in_n(ed, src, box_mask):
    ed.edit(src, EditParams(mask=box_mask, prompt="x", n=8))          # warm-up
    ns, ts = [4, 8, 13, 18, 23], []
    for n in ns:
        t = [ed.edit(src, EditParams(mask=box_mask, prompt="a cat", n=n)).info["sec"] for _ in range(3)]
        ts.append(np.median(t))
    fit = stats.linregress(ns, ts)
    full = np.median([full_regen(ed, src, "a cat")[1]["sec"] for _ in range(3)])
    print("\n  sec per edit:", dict(zip(ns, np.round(ts, 3))), f"R^2={fit.rvalue ** 2:.3f}; full 25-step regen {full:.3f}s; "
          f"n=8 / full = {ts[1] / full:.2f} (8/25 = 0.32)")
    assert fit.rvalue ** 2 > 0.98 and 0.2 < ts[1] / full < 0.5 and ts[1] < 0.35
