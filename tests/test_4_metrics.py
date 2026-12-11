"""[4] Evaluation metrics vs independent implementations and synthetic ground truth."""
import numpy as np
import torch
from PIL import Image
from conftest import pix


def _img(a):
    return Image.fromarray(np.clip(a, 0, 255).astype(np.uint8))


def test_clip_score_matches_torchmetrics(ed, src, evaluator):
    from torchmetrics.multimodal.clip_score import CLIPScore
    ref = CLIPScore(model_name_or_path="openai/clip-vit-large-patch14").cuda()
    full = np.ones((512, 512), np.float32)
    for prompt in ["a dog sitting on the grass in a park", "a red sports car"]:
        ours = evaluator(src.image, src.image, full, "x", prompt)["CS"]
        theirs = float(ref(torch.from_numpy(pix(src.image)).permute(2, 0, 1)[None].cuda().to(torch.uint8), [prompt]))
        print(f"\n  CS ours {ours:.3f} vs torchmetrics {theirs:.3f}  ({prompt})")
        assert abs(ours - theirs) < 0.05


def test_clip_scores_rank_correctly(src, evaluator):
    full = np.ones((512, 512), np.float32)
    good = evaluator(src.image, src.image, full, "x", "a dog sitting on the grass in a park")
    bad = evaluator(src.image, src.image, full, "x", "a plate of sushi on a table")
    assert good["CS"] > bad["CS"] + 5 and good["CS_L"] > bad["CS_L"] + 5


def test_directional_and_margin_identities(ed, src, evaluator, box_mask):
    from ldb import EditParams
    e = ed.edit(src, EditParams(mask=box_mask, prompt="a cat sitting on the grass in a park", seed=0, strength=0.5, n=18)).image
    sp, tp = "a dog sitting on the grass in a park", "a cat sitting on the grass in a park"
    fwd = evaluator(src.image, e, box_mask, sp, tp); bwd = evaluator(e, src.image, box_mask, tp, sp)
    same = evaluator(src.image, src.image, box_mask, sp, tp)
    print(f"\n  CS_D dog->cat {fwd['CS_D']:.2f}, reversed {bwd['CS_D']:.2f}; margin {fwd['margin']:.2f}; no-edit margin {same['margin']:.2f}")
    assert abs(fwd["CS_D"] - bwd["CS_D"]) < 1e-3          # cos(dI, dT) is invariant to swapping both ends
    assert fwd["CS_D"] > 0 and fwd["margin"] > 0
    assert same["CS_D"] == 0.0 and abs(same["margin"]) < 1e-6 and not same["success"]


def test_background_metrics_ignore_masked_region(evaluator):
    rng = np.random.default_rng(0)
    a = rng.uniform(0, 255, (512, 512, 3)); m = np.zeros((512, 512), np.float32); m[100:300, 100:300] = 1
    b_in = a.copy(); b_in[100:300, 100:300] = 255 - b_in[100:300, 100:300]        # change only inside the mask
    b_out = a.copy(); b_out[400:500, 400:500] = 0                                    # change outside
    r_in = evaluator(_img(a), _img(b_in), m, "x", "y"); r_out = evaluator(_img(a), _img(b_out), m, "x", "y")
    r_same = evaluator(_img(a), _img(a), m, "x", "y")
    print(f"\n  LPIPS_bg: same {r_same['LPIPS_bg']:.4f}, inside-only {r_in['LPIPS_bg']:.4f}, outside {r_out['LPIPS_bg']:.3f}")
    assert r_same["LPIPS_bg"] < 1e-4 and r_in["LPIPS_bg"] < 1e-4 and r_out["LPIPS_bg"] > 1
    assert r_in["PSNR_bg"] >= 99 and r_out["PSNR_bg"] < 40


def test_psnr_matches_torchmetrics(evaluator):
    from torchmetrics.image import PeakSignalNoiseRatio
    rng = np.random.default_rng(1)
    a = rng.uniform(0, 255, (512, 512, 3)).astype(np.uint8); b = np.clip(a + rng.normal(0, 8, a.shape), 0, 255).astype(np.uint8)
    m = np.zeros((512, 512), np.float32); m[:, :256] = 1
    ours = evaluator(_img(a), _img(b), m, "x", "y")["PSNR_bg"]
    keep = (1 - m)[..., None]
    t = lambda x: torch.from_numpy((x.astype(np.float32) / 255) * keep).permute(2, 0, 1)[None]
    theirs = float(PeakSignalNoiseRatio(data_range=1.0)(t(b), t(a)))
    print(f"\n  PSNR_bg ours {ours:.4f} vs torchmetrics {theirs:.4f}")
    assert abs(ours - theirs) < 1e-3
