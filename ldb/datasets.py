"""Dataset access used by all experiment scripts.  Every item is a dict with
   id, image (PIL 512x512), src_prompt, tgt_prompt, mask (512x512 float, 1 = edit), mask_eval, type, group
`get_dataset("pie")` -> PIE-Bench (data/PIE-Bench);  `get_dataset("toy")` -> 6 generated images with box masks,
used only to smoke-test the scripts when PIE-Bench is not available."""
import os
import numpy as np


class ToyDataset:
    PAIRS = [("photo of a red car parked on a street", "photo of a blue car parked on a street", "attribute", (180, 300, 120, 400)),
             ("a wooden table in a kitchen", "a marble table in a kitchen", "attribute", (250, 450, 80, 440)),
             ("a dog sitting on the grass", "a cat sitting on the grass", "object", (150, 450, 130, 380)),
             ("an apple on a white plate", "an orange on a white plate", "object", (170, 360, 170, 360)),
             ("a man standing in a park", "a man sitting in a park", "structural", (80, 500, 160, 360)),
             ("a horse standing in a field", "a horse running in a field", "structural", (150, 450, 60, 460))]

    def __init__(self, editor, root="data/toy"):
        os.makedirs(root, exist_ok=True); self.items = []
        from PIL import Image
        for i, (s, t, g, (y0, y1, x0, x1)) in enumerate(self.PAIRS):
            f = f"{root}/{i}.png"
            if not os.path.exists(f):
                editor.generate(s, seed=i).image.save(f)
            m = np.zeros((512, 512), np.float32); m[y0:y1, x0:x1] = 1
            self.items.append(dict(id=f"toy{i}", image=Image.open(f).convert("RGB"), src_prompt=s, tgt_prompt=t, mask=m,
                                   mask_eval=m, type=g, group=g))

    def split(self, name):
        return self.items


def get_dataset(name, editor=None, root=None):
    if name == "pie":
        from .pie_bench import PIEBench
        return PIEBench(root or "data/PIE-Bench")
    if name == "toy":
        return ToyDataset(editor)
    raise ValueError(name)
