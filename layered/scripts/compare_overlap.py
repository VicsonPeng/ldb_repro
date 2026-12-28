"""Overlapping layers: what does layer 2 see?  Same two layers, same seeds, three settings per row.

  python -m layered.scripts.compare_overlap [--out out/layered/overlap]

Columns: base | layer 1 | layer 2 with reuse="cache" (core rule) | reuse="auto" with the base prompt for inversion |
reuse="auto" with the concatenated prompt (default).  Rows: cases x seeds of layer 2."""
import argparse, os
import numpy as np
from PIL import Image, ImageDraw
from ldb import LDBEditor, EditParams
from layered import LayerStack


def box(y0, y1, x0, x1):
    m = np.zeros((512, 512), np.float32); m[y0:y1, x0:x1] = 1
    return m


CASES = [  # base prompt, base seed, mask 1, prompt 1, mask 2 (inside mask 1), prompt 2
    ("a dog sitting on the grass in a park", 2, box(130, 470, 110, 400), "a cat sitting on the grass in a park",
     box(130, 330, 130, 380), "a cat wearing sunglasses"),
    ("photo of a beautiful beach with a palm tree, ocean, clear sky", 0, box(230, 350, 40, 280),
     "a white sailing boat on the sea", box(230, 350, 40, 280), "a red boat on the sea"),
]
SETTINGS = [("cache", "concat"), ("auto", "base"), ("auto", "concat")]
HEAD = ["base", "layer 1", "L2: cache (A)", "L2: invert, base prompt", "L2: invert, concat (default)"]

if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--out", default="out/layered/overlap"); a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True); ed = LDBEditor(); rows = []
    for c, (bp, bs, m1, p1, m2, p2) in enumerate(CASES):
        base = ed.generate(bp, bs)
        for seed in (1, 2, 3):
            ims = [base.image]
            for reuse, cap in SETTINGS:
                st = LayerStack(ed, base, reuse=reuse, caption=cap)
                st.add(EditParams(mask=m1, prompt=p1, seed=3, strength=0.5, n=18)); one = st.render()
                if len(ims) == 1: ims.append(one.image)
                st.add(EditParams(mask=m2, prompt=p2, seed=seed, strength=0.5, n=18)); out = st.render(); ims.append(out.image)
                r = st.report; far = m1 == 0
                drift = np.abs(np.asarray(out.image, float) - np.asarray(one.image, float))[far].mean()
                print(f"case {c} seed {seed} {reuse:6s} {cap:6s} edit {r['edit_sec']:.2f}s invert {r['invert_sec']:.2f}s "
                      f"change outside mask 1: {drift:.2f}/255")
            rows.append(ims)
    W = 256; sheet = Image.new("RGB", (W * 5, 20 + W * len(rows)), "white"); d = ImageDraw.Draw(sheet)
    for j, h in enumerate(HEAD): d.text((W * j + 6, 4), h, fill="black")
    for i, ims in enumerate(rows):
        for j, im in enumerate(ims): sheet.paste(im.resize((W, W)), (W * j, 20 + W * i))
    sheet.save(f"{a.out}/overlap.png"); print("saved", f"{a.out}/overlap.png")
