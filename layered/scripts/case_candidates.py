"""Candidate sessions for the RQ2 cases: MagicBrush turns 1 and 2, in a seeded random order (test; --split dev for tuning).

  python -m layered.scripts.case_candidates [--out out/layered/cases] [--seed 0] [--separate 30]

overlap  = IoU(mask 1, mask 2) >= 0.10 (all of them);  separate = the two masks do not touch at all (first --separate).
Writes candidates.csv and contact sheets (source | mask 1 | mask 2 | MagicBrush result of turn 2) for manual screening."""
import argparse, os
import numpy as np, pandas as pd
from PIL import Image, ImageDraw
from layered.magicbrush import OVERLAP_IOU, iou, load


def tint(im, m):
    x = np.asarray(im, np.float32).copy(); x[m > 0.5] = x[m > 0.5] * 0.5 + np.array([255, 40, 40]) * 0.5
    return Image.fromarray(x.astype(np.uint8))


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--out", default="out/layered/cases")
    ap.add_argument("--seed", type=int, default=0); ap.add_argument("--separate", type=int, default=30); ap.add_argument("--split", default="test"); a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True); rows = []
    for s in load(a.split, min_turns=2):
        x, y = s.turns[0].mask, s.turns[1].mask; v = iou(x, y)
        kind = "overlap" if v >= OVERLAP_IOU else "separate" if not (x * y).any() else None
        if kind: rows.append(dict(kind=kind, id=s.id, iou=round(v, 3), area1=round(float(x.mean()), 3), area2=round(float(y.mean()), 3),
                                  source=s.caption, turn1=s.turns[0].instruction, local1=s.turns[0].local,
                                  turn2=s.turns[1].instruction, local2=s.turns[1].local))
    d = pd.DataFrame(rows).sort_values("id").sample(frac=1, random_state=a.seed)
    print(d["kind"].value_counts().to_dict())
    d = pd.concat([d[d["kind"] == "overlap"], d[d["kind"] == "separate"].head(a.separate)]).reset_index(drop=True)
    d.insert(0, "no", range(1, len(d) + 1)); d.to_csv(f"{a.out}/candidates.csv", index=False)
    keep = {r["id"]: r for r in d.to_dict("records")}; W = 240; H = W + 16
    cells = {}
    for s in load(a.split, ids=keep):
        if s.id in keep:
            im = Image.new("RGB", (W * 4, H), "white"); ImageDraw.Draw(im).text((4, 2), f"#{keep[s.id]['no']}  {s.id}  IoU {keep[s.id]['iou']}", fill="black")
            for c, x in enumerate([s.image, tint(s.image, s.turns[0].mask), tint(s.image, s.turns[1].mask), s.turns[1].target]):
                im.paste(x.resize((W, W)), (W * c, 16))
            cells[keep[s.id]["no"]] = im
    for k in range(0, len(d), 10):
        ims = [cells[n] for n in range(k + 1, min(k + 10, len(d)) + 1)]
        sh = Image.new("RGB", (W * 8, H * ((len(ims) + 1) // 2)), "white")
        for i, im in enumerate(ims): sh.paste(im, (W * 4 * (i % 2), H * (i // 2)))
        sh.save(f"{a.out}/sheet_{k // 10 + 1}.png")
