"""VLM edit-success judge (Qwen2.5-VL-Instruct).  Given the source image, the edited image and the source/target
prompts, returns P(Yes) for: "the edited image shows the intended change, cleanly and realistically".
Asked in two phrasings (Yes-means-success and Yes-means-failure) and averaged, to cancel the model's yes-bias.
success_vlm = P >= 0.5.  Calibrated in docs/IMPLEMENTATION_NOTES.md."""
import torch
from PIL import Image

VLM_ID = "Qwen/Qwen2.5-VL-3B-Instruct"


class EditJudge:
    def __init__(self, model_id=VLM_ID, device="cuda"):
        from transformers import Qwen2_5_VLForConditionalGeneration, AutoProcessor
        self.model = Qwen2_5_VLForConditionalGeneration.from_pretrained(model_id, torch_dtype=torch.bfloat16).to(device).eval()
        self.proc = AutoProcessor.from_pretrained(model_id, min_pixels=256 * 28 * 28, max_pixels=448 * 448)
        tok = self.proc.tokenizer
        self.yes, self.no = tok.encode("Yes", add_special_tokens=False)[0], tok.encode("No", add_special_tokens=False)[0]
        self.device = device

    @torch.no_grad()
    def _p_yes(self, src, edit, q):
        msgs = [{"role": "user", "content": [{"type": "text", "text": "Image 1 (original):"}, {"type": "image"},
                                             {"type": "text", "text": "Image 2 (edited):"}, {"type": "image"},
                                             {"type": "text", "text": q}]}]
        text = self.proc.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
        inp = self.proc(text=[text], images=[src, edit], return_tensors="pt").to(self.device)
        lg = self.model(**inp).logits[0, -1].float()
        return float(torch.softmax(lg[[self.yes, self.no]], 0)[0])

    def __call__(self, src: Image.Image, edit: Image.Image, src_prompt: str, tgt_prompt: str) -> float:
        src, edit = src.convert("RGB").resize((448, 448)), edit.convert("RGB").resize((448, 448))
        task = f'The edit should turn "{src_prompt}" into "{tgt_prompt}".'
        q1 = (f"{task} Does Image 2 clearly show the intended change, as a clean and realistic image "
              f"(no noise, glitch, broken or garbled patterns)? Answer Yes or No.")
        q2 = (f"{task} Did the edit fail, i.e. is the intended change missing or is the edited region noisy, "
              f"glitchy, garbled or unrealistic? Answer Yes or No.")
        return 0.5 * (self._p_yes(src, edit, q1) + 1 - self._p_yes(src, edit, q2))
