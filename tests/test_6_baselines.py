"""[6] Baselines behave as their papers describe, on the same backbone.
BLD: outside the mask the final latent IS the source latent -> outside pixels = VAE reconstruction of the source.
BrushNet: all weights load, the BrushNet branch is actually used, background is preserved, the masked region changes."""
import numpy as np
import pytest
import torch
from conftest import pix
from ldb.baselines import bld


def test_bld_background_is_source(ed, src, box_mask):
    out, info = bld(ed, src.image, box_mask, "a cat sitting on the grass in a park", seed=0)
    recon = ed.decode(ed.encode(src.image))
    far = np.ones((512, 512), bool); far[110:490, 90:420] = False
    d_far = np.abs(pix(out) - pix(recon))[far].mean(); d_in = np.abs(pix(out) - pix(src.image))[box_mask > 0].mean()
    print(f"\n  BLD far-outside vs VAE recon {d_far:.2f}/255, inside change {d_in:.1f}/255, {info['sec']:.2f}s")
    assert d_far < 1.5 and d_in > 10


@pytest.fixture(scope="module")
def bn():
    from ldb.brushnet_baseline import BrushNetBaseline
    b = BrushNetBaseline(); yield b
    del b; torch.cuda.empty_cache()


def test_brushnet_weights_complete(bn):
    from safetensors.torch import load_file
    from huggingface_hub import hf_hub_download
    sd = load_file(hf_hub_download("Sanster/brushnet_segmentation_mask", "diffusion_pytorch_model.fp16.safetensors"))
    ours = bn.pipe.brushnet.state_dict()
    assert set(sd) == set(ours), (len(set(sd) - set(ours)), len(set(ours) - set(sd)))
    k = next(iter(sd)); assert torch.allclose(sd[k].float().cuda(), ours[k].float(), atol=1e-3)


def test_brushnet_branch_is_used_and_background_kept(bn, src, box_mask):
    p = "a cat sitting on the grass in a park"
    a, _ = bn(src.image, box_mask, p, seed=0); z, _ = bn(src.image, box_mask, p, seed=0, conditioning_scale=0.0)
    far = np.ones((512, 512), bool); far[110:490, 90:420] = False
    d_bn = np.abs(pix(a) - pix(z)).mean(); d_far = np.abs(pix(a) - pix(src.image))[far].mean()
    d_in = np.abs(pix(a) - pix(src.image))[box_mask > 0].mean()
    b, _ = bn(src.image, box_mask, p, seed=0, blend=True)
    d_blend = np.abs(pix(b) - pix(src.image))[box_mask == 0].max()
    print(f"\n  BrushNet scale 1 vs 0: {d_bn:.1f}/255; far-outside change {d_far:.2f}; inside change {d_in:.1f}; "
          f"with pixel blending max outside change {d_blend}")
    # unblended BrushNet regenerates the whole image, so the background drifts (paper Table 1: BN has the worst LPIPS)
    assert d_bn > 10 and d_in > 10 and d_far < 0.25 * d_in and d_blend <= 1
