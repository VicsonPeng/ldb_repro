"""Contact sheets of an RQ2 run for checking by eye: 4 cases per sheet, one row per seed.
First column: photo, photo with both masks (red = layer 1, blue = layer 2).  `auto` and `cache` are shown side by side.

  python -m layered.scripts.sheet_rq2 <run folder> --cases layered/cases/rq2_cases.json [--cell 190] [--per 4]"""
import argparse, json, os
import numpy as np, pandas as pd
from PIL import Image, ImageDraw
from layered.magicbrush import load

COLS = [("L1", "auto"), ("L1L2", "auto"), ("L1L2", "cache"), ("hide", "auto"), ("revise", "auto"), ("revise", "cache")]


def outline(img, m, color):
    """Draw the border of a binary mask."""
    m = np.pad(m > 0.5, 4); inner = m.copy()
    for ax in (0, 1):
        for k in (-4, 4): inner &= np.roll(m, k, ax)
    e = (m & ~inner)[4:-4, 4:-4]; a = np.array(img); a[e] = color
    return Image.fromarray(a)


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("run"); ap.add_argument("--cases", required=True)
    ap.add_argument("--cell", type=int, default=190); ap.add_argument("--per", type=int, default=4); a = ap.parse_args()
    meta = json.load(open(a.cases, encoding="utf-8")); cases = {c["id"]: c for c in meta["cases"]}
    d = pd.read_csv(f"{a.run}/rows.csv", dtype={"id": str}); seeds = sorted(d["seed"].unique()); W = a.cell
    img = d.drop_duplicates(["id", "seed", "reuse", "state"]).set_index(["id", "seed", "reuse", "state"])["img"]
    ses = {s.id: s for s in load("dev" if "dev" in meta["dataset"] else "test", ids=cases)}
    order = [c for k in ("overlap", "separate") for c in sorted(cases.values(), key=lambda c: c["no"]) if c["kind"] == k]
    os.makedirs(f"{a.run}/sheets", exist_ok=True); H = 30 + W * len(seeds)
    for kind in ("overlap", "separate"):
        cs = [c for c in order if c["kind"] == kind]
        for q in range(0, len(cs), a.per):
            part = cs[q:q + a.per]; sh = Image.new("RGB", (W * (1 + len(COLS)), H * len(part)), "white"); dr = ImageDraw.Draw(sh)
            for i, c in enumerate(part):
                y = i * H; s = ses[c["id"]]
                dr.text((4, y + 1), f"#{c['no']} {kind}   L1: {c['layer1']}  ->  revised: {c['layer1_revised']}   |   L2: {c['layer2']}", fill="black")
                for j, (st, r) in enumerate(COLS): dr.text((W * (j + 1) + 4, y + 15), f"{st} ({r})" if st in ("L1L2", "revise") else st, fill="black")
                both = outline(outline(s.image, s.turns[0].mask, (255, 0, 0)), s.turns[1].mask, (0, 90, 255))
                for k, im in enumerate((s.image, both)): sh.paste(im.resize((W, W)), (0, y + 30 + k * W))
                for k, seed in enumerate(seeds):
                    for j, (st, r) in enumerate(COLS):
                        sh.paste(Image.open(img[c["id"], seed, r, st]).resize((W, W)), (W * (j + 1), y + 30 + k * W))
            p = f"{a.run}/sheets/{kind}_{q // a.per + 1}.png"; sh.save(p); print(p)


if __name__ == "__main__":
    main()
