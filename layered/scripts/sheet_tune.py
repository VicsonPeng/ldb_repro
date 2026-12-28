"""Contact sheets of a tuning run: one sheet per n; rows = cases, columns = photo, then L1 | L1L2 for every alpha.

  python -m layered.scripts.sheet_tune <run folder> [--cell 200]"""
import argparse, json
import pandas as pd
from PIL import Image, ImageDraw

ap = argparse.ArgumentParser(); ap.add_argument("run"); ap.add_argument("--cell", type=int, default=200); a = ap.parse_args()
d = pd.read_csv(f"{a.run}/rows.csv", dtype={"id": str}); W = a.cell
for n, g in d.groupby("n"):
    als = sorted(g["alpha"].unique()); nos = sorted(g["no"].unique())
    sh = Image.new("RGB", (W * (1 + 2 * len(als)), 14 + (W + 14) * len(nos)), "white"); dr = ImageDraw.Draw(sh)
    for j, al in enumerate(als):
        for q, t in enumerate(("L1", "L1+L2")): dr.text((W * (1 + 2 * j + q) + 4, 1), f"n={n} alpha={al} {t}", fill="black")
    for i, no in enumerate(nos):
        c = g[g["no"] == no]; y = 14 + i * (W + 14); r = c[c["check"] == "L2_added"].iloc[0]; r1 = c[c["check"] == "L1_added"].iloc[0]
        dr.text((4, y + 1), f"#{no} {r['kind']}   L1: {r1['tgt_prompt']}   |   L2: {r['tgt_prompt']}", fill="black")
        put = lambda p, j: sh.paste(Image.open(p).resize((W, W)), (W * j, y + 14))
        put(r["src_img"], 0)
        for j, al in enumerate(als):
            for q, s in enumerate(("L1", "L1L2")): put(c[(c["alpha"] == al) & (c["state"] == s)]["img"].iloc[0], 1 + 2 * j + q)
    sh.save(f"{a.run}/sheet_n{n}.png"); print(f"{a.run}/sheet_n{n}.png")
