"""PIE-Bench loader (Ju et al., "Direct Inversion", ICLR 2024).  Expected layout (official release):
    data/PIE-Bench/mapping_file.json
    data/PIE-Bench/annotation_images/<category dir>/<id>.jpg
Each entry: image_path, original_prompt, editing_prompt (edited words in [brackets]), editing_instruction,
editing_type_id ('0'..'9'), blended_word, mask (run-length encoded, 512x512).

Fixed splits (deterministic, stratified by editing_type_id, sorted ids):
    tune  : 2 per category  -> 20   (hyper-parameter tuning only)
    pilot : 6 per category  -> 60
    final : all remaining   -> 620
"""
import json, os, re
import numpy as np
from PIL import Image

TYPES = {"0": "random", "1": "change_object", "2": "add_object", "3": "delete_object", "4": "change_attribute_content",
         "5": "change_attribute_pose", "6": "change_attribute_color", "7": "change_attribute_material",
         "8": "change_background", "9": "change_style"}
# RQ1 task groups (slide 13): attribute change / object replacement / structural change
TASK_GROUP = {"6": "attribute", "7": "attribute", "4": "attribute", "1": "object", "5": "structural"}


def mask_decode(enc, shape=(512, 512), pie_border=False):
    """PIE-Bench RLE: pairs (start, length) over the flattened image.  pie_border=True reproduces the official
    evaluation code, which also marks the 1-px image border as masked."""
    L = shape[0] * shape[1]; m = np.zeros(L, np.float32)
    for s, n in zip(enc[0::2], enc[1::2]):
        m[s:s + min(n, L - s)] = 1
    m = m.reshape(shape)
    if pie_border:
        m[0, :] = m[-1, :] = m[:, 0] = m[:, -1] = 1
    return m


def clean(p):
    return re.sub(r"\s+", " ", p.replace("[", "").replace("]", "")).strip()


class PIEBench:
    def __init__(self, root="data/PIE-Bench"):
        self.root = root
        self.meta = json.load(open(os.path.join(root, "mapping_file.json")))
        self.ids = sorted(self.meta)
        by = {}
        for k in self.ids:
            by.setdefault(self.meta[k]["editing_type_id"], []).append(k)
        self.splits = {"tune": [], "pilot": [], "final": []}
        for t, ks in sorted(by.items()):
            self.splits["tune"] += ks[:2]; self.splits["pilot"] += ks[2:8]; self.splits["final"] += ks[8:]

    def __len__(self):
        return len(self.ids)

    def item(self, k):
        e = self.meta[k]
        img = Image.open(os.path.join(self.root, "annotation_images", e["image_path"])).convert("RGB").resize((512, 512))
        return dict(id=k, image=img, src_prompt=clean(e["original_prompt"]), tgt_prompt=clean(e["editing_prompt"]),
                    instruction=e.get("editing_instruction", ""), type_id=e["editing_type_id"],
                    type=TYPES[e["editing_type_id"]], group=TASK_GROUP.get(e["editing_type_id"]),
                    blended_word=e.get("blended_word", ""), mask=mask_decode(e["mask"]),
                    mask_eval=mask_decode(e["mask"], pie_border=True))

    def split(self, name):
        return [self.item(k) for k in (self.ids if name == "all" else self.splits[name])]
