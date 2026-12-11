"""Evaluation metrics, following the PIE-Bench evaluation protocol (Ju et al., ICLR 2024) where possible.

  CS        CLIP score of the whole edited image vs the target prompt: max(100 * cos, 0), CLIP ViT-L/14
  CS_L      "edited" CLIP score: the edited image multiplied by the edit mask, vs the target prompt
  CS_D      directional CLIP similarity x100: cos(E_I(edit) - E_I(src), E_T(tgt) - E_T(src))   (StyleGAN-NADA)
  LPIPS_bg  LPIPS (squeeze, as in PIE-Bench) between source and edit, both multiplied by (1 - mask); reported x100
  PSNR_bg   PSNR on the same (1 - mask)-multiplied images
  margin    edit margin on the masked region:
              [CS_L(edit, tgt) - CS_L(edit, src)] - [CS_L(orig, tgt) - CS_L(orig, src)]
  success   margin > SUCCESS_TAU   (the edit moved the masked region towards the target prompt; see docs)
"""
import numpy as np
import torch
from PIL import Image

SUCCESS_TAU = 1.0
CLIP_ID = "openai/clip-vit-large-patch14"


def _arr(img):
    return np.asarray(img.convert("RGB").resize((512, 512)), dtype=np.float32) / 255.0


class Evaluator:
    def __init__(self, device="cuda"):
        from transformers import CLIPModel, CLIPProcessor
        from torchmetrics.image.lpip import LearnedPerceptualImagePatchSimilarity
        self.device = device
        self.clip = CLIPModel.from_pretrained(CLIP_ID).to(device).eval()
        self.proc = CLIPProcessor.from_pretrained(CLIP_ID)
        self.lpips = LearnedPerceptualImagePatchSimilarity(net_type="squeeze").to(device)

    @torch.no_grad()
    def img_emb(self, arrs):
        ims = [Image.fromarray((a * 255).round().astype(np.uint8)) for a in arrs]
        x = self.proc(images=ims, return_tensors="pt").to(self.device)
        e = self.clip.get_image_features(**x); return e / e.norm(dim=-1, keepdim=True)

    @torch.no_grad()
    def txt_emb(self, texts):
        x = self.proc(text=texts, return_tensors="pt", padding=True, truncation=True).to(self.device)
        e = self.clip.get_text_features(**x); return e / e.norm(dim=-1, keepdim=True)

    @torch.no_grad()
    def __call__(self, src_img, edit_img, mask, src_prompt, tgt_prompt):
        s, e = _arr(src_img), _arr(edit_img)
        m = np.asarray(mask, dtype=np.float32)
        if m.ndim == 3: m = m[..., 0]
        if m.max() > 1: m = m / 255.0
        m = (np.asarray(Image.fromarray((m * 255).astype(np.uint8)).resize((512, 512))) > 127).astype(np.float32)[..., None]
        I = self.img_emb([e, s, e * m, s * m]); T = self.txt_emb([tgt_prompt, src_prompt])
        cos = (I @ T.T).float().cpu().numpy()                                 # rows: edit, src, edit*m, src*m; cols: tgt, src
        cs = max(100 * cos[0, 0], 0); cs_l = max(100 * cos[2, 0], 0)
        dI = I[0] - I[1]; dT = T[0] - T[1]
        cs_d = float(100 * torch.nn.functional.cosine_similarity(dI, dT, dim=0)) if dI.norm() > 0 else 0.0
        margin = 100 * ((cos[2, 0] - cos[2, 1]) - (cos[3, 0] - cos[3, 1]))
        bg_s, bg_e = s * (1 - m), e * (1 - m)
        t = lambda a: torch.from_numpy(a).permute(2, 0, 1)[None].to(self.device) * 2 - 1
        lp = float(self.lpips(t(bg_e).clamp(-1, 1), t(bg_s).clamp(-1, 1))) * 100
        mse = float(((bg_s - bg_e) ** 2).mean()); psnr = 10 * np.log10(1.0 / max(mse, 1e-10))
        return dict(CS=cs, CS_L=cs_l, CS_D=cs_d, LPIPS_bg=lp, PSNR_bg=psnr, margin=margin, success=bool(margin > SUCCESS_TAU))
