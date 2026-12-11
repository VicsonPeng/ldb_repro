"""BrushNet baseline (Ju et al., ECCV 2024) on the same DreamShaper-7 backbone, DDIM, N = 25.

Pipeline code is vendored from IOPaint 1.6.0 (Apache-2.0; ldb/brushnet_src/), which itself adapts the official
BrushNet release to stock diffusers by monkey-patching the UNet forward.  Weights: Sanster/brushnet_segmentation_mask
(the official "segmentation_mask_brushnet_ckpt" converted to diffusers format; BrushNet's recommended checkpoint for
object-shaped masks such as PIE-Bench's)."""
import time
import numpy as np
import torch
from PIL import Image

BRUSHNET_ID = "Sanster/brushnet_segmentation_mask"


class BrushNetBaseline:
    def __init__(self, base_model="Lykon/dreamshaper-7", brushnet_id=BRUSHNET_ID, device="cuda", dtype=torch.float16, N=25):
        from diffusers import DDIMScheduler
        from .brushnet_src.brushnet import BrushNetModel
        from .brushnet_src.pipeline_brushnet import StableDiffusionBrushNetPipeline
        from .brushnet_src.brushnet_unet_forward import brushnet_unet_forward
        from .brushnet_src.unet_2d_blocks import (CrossAttnDownBlock2D_forward, DownBlock2D_forward,
                                                  CrossAttnUpBlock2D_forward, UpBlock2D_forward)
        bn = BrushNetModel.from_pretrained(brushnet_id, torch_dtype=dtype)
        p = StableDiffusionBrushNetPipeline.from_pretrained(base_model, brushnet=bn, torch_dtype=dtype, safety_checker=None,
                                                            feature_extractor=None, requires_safety_checker=False).to(device)
        p.scheduler = DDIMScheduler.from_config(p.scheduler.config); p.set_progress_bar_config(disable=True)
        p.unet.forward = brushnet_unet_forward.__get__(p.unet, p.unet.__class__)
        for blk in p.brushnet.down_blocks: blk.forward = DownBlock2D_forward.__get__(blk, blk.__class__)
        for blk in p.brushnet.up_blocks: blk.forward = UpBlock2D_forward.__get__(blk, blk.__class__)
        for blk in p.unet.down_blocks:
            f = CrossAttnDownBlock2D_forward if blk.__class__.__name__ == "CrossAttnDownBlock2D" else DownBlock2D_forward
            blk.forward = f.__get__(blk, blk.__class__)
        for blk in p.unet.up_blocks:
            f = CrossAttnUpBlock2D_forward if blk.__class__.__name__ == "CrossAttnUpBlock2D" else UpBlock2D_forward
            blk.forward = f.__get__(blk, blk.__class__)
        self.pipe, self.device, self.N = p, device, N

    @torch.no_grad()
    def __call__(self, image: Image.Image, mask: np.ndarray, prompt: str, seed: int = 0, guidance: float = 7.5,
                 negative_prompt: str = "", conditioning_scale: float = 1.0, blend: bool = False):
        """Official BrushNet convention: masked image = image * (1 - mask); mask image white = region to fill.
        `blend=True` adds BrushNet's optional pixel-space blending of the unmasked region (off by default, as in
        the paper's main comparison)."""
        m = (np.asarray(mask, dtype=np.float32) > 0.5).astype(np.float32)
        img = np.asarray(image.convert("RGB").resize((512, 512)), dtype=np.float32)
        masked = Image.fromarray((img * (1 - m[..., None])).astype(np.uint8))
        mimg = Image.fromarray((m * 255).astype(np.uint8)).convert("RGB")
        g = torch.Generator(self.device).manual_seed(seed)
        torch.cuda.synchronize(); t0 = time.time()
        out = self.pipe(prompt, masked, mimg, num_inference_steps=self.N, generator=g, guidance_scale=guidance,
                        negative_prompt=negative_prompt, brushnet_conditioning_scale=conditioning_scale).images[0]
        torch.cuda.synchronize(); sec = time.time() - t0
        if blend:
            o = np.asarray(out, dtype=np.float32)
            out = Image.fromarray((o * m[..., None] + img * (1 - m[..., None])).astype(np.uint8))
        return out, dict(sec=sec)
