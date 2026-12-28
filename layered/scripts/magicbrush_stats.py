"""Mask overlap statistics of MagicBrush multi-turn sessions, plus a contact sheet to check the loader by eye.

  python -m layered.scripts.magicbrush_stats [--out out/layered/magicbrush]"""
import argparse, os
import numpy as np, pandas as pd
from PIL import Image, ImageDraw
from layered.magicbrush import OVERLAP_IOU, iou, load

if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--out", default="out/layered/magicbrush"); a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True); rows, show = [], {True: [], False: []}
    for split in ("dev", "test"):
        for s in load(split, min_turns=2):
            first = None
            for j in range(1, len(s.turns)):
                for i in range(j):
                    x, y = s.turns[i].mask, s.turns[j].mask; v = iou(x, y)
                    rows.append(dict(split=split, id=s.id, turns=len(s.turns), i=i + 1, j=j + 1, iou=v, area_i=x.mean(),
                                     area_j=y.mean(), touch=bool((x * y).any()), caption=s.turns[j].caption, local=s.turns[j].local))
                    if first is None: first = v
            k = first >= OVERLAP_IOU
            if split == "test" and len(show[k]) < 5: show[k].append(s)
    d = pd.DataFrame(rows); d.to_csv(f"{a.out}/pairs.csv", index=False)
    for split, g in d.groupby("split"):
        n = g["id"].nunique(); ov = g[g["iou"] >= OVERLAP_IOU]; p = g[(g["i"] == 1) & (g["j"] == 2)]
        print(f"{split}: {n} multi-turn sessions, {len(g)} turn pairs | IoU>={OVERLAP_IOU}: {len(ov)} pairs in {ov['id'].nunique()} sessions"
              f" | touching at all: {int(g['touch'].sum())} pairs | turn1-turn2 overlap: {(p['iou'] >= OVERLAP_IOU).sum()}/{len(p)}"
              f" | median mask area {np.median(np.r_[g['area_i'], g['area_j']]):.2f} | empty masks {int((g[['area_i', 'area_j']] == 0).any(axis=1).sum())}")
    W = 200; sel = show[True] + show[False]; sheet = Image.new("RGB", (W * 5, (W + 44) * len(sel)), "white"); dr = ImageDraw.Draw(sheet)
    for r, s in enumerate(sel):
        y = r * (W + 44)
        def ov(im, m):
            x = np.asarray(im, np.float32).copy(); x[m > 0.5] = x[m > 0.5] * 0.5 + np.array([255, 40, 40]) * 0.5
            return Image.fromarray(x.astype(np.uint8))
        t1, t2 = s.turns[:2]
        for c, im in enumerate([s.image, ov(s.image, t1.mask), t1.target, ov(t1.target, t2.mask), t2.target]): sheet.paste(im.resize((W, W)), (W * c, y + 42))
        dr.text((4, y + 2), f"{s.id}  IoU={iou(t1.mask, t2.mask):.2f}  src: {s.caption}"[:165], fill="black")
        dr.text((4, y + 15), f"1: {t1.instruction} | local: {t1.local}"[:165], fill="black")
        dr.text((4, y + 28), f"2: {t2.instruction} | local: {t2.local}"[:165], fill="black")
    sheet.save(f"{a.out}/check.png"); print("saved", a.out)
