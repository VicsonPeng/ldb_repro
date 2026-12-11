"""Table-1 reproduction on PIE-Bench: LDB (n = 8) vs BLD and BrushNet (N = 25), same DreamShaper-7 backbone and DDIM.

  python scripts/run_table1.py --split pilot --methods ldb,bld,brushnet --out results/table1_pilot
  python scripts/run_table1.py --split final  ...                     (after the pilot looks sane)

LDB strength alpha comes from results/tune/alpha.json (scripts/tune_alpha.py) unless --alpha is given.
Writes <out>/rows.csv (one row per item x method, resumable), <out>/summary.csv and edited images <out>/<method>/<id>.png.
Timing: LDB 'sec' = edit only (paper protocol); 'sec_invert' = one-off inversion; baselines 'sec' = full sampling."""
import argparse, os, sys, json, time
import numpy as np, pandas as pd, torch
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from ldb.editor import LDBEditor, EditParams
from ldb.baselines import bld
from ldb.datasets import get_dataset
from ldb.metrics import Evaluator


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", default="pie"); ap.add_argument("--split", default="pilot")
    ap.add_argument("--methods", default="ldb,bld,brushnet"); ap.add_argument("--out", default="results/table1_pilot")
    ap.add_argument("--n", type=int, default=8); ap.add_argument("--alpha", type=float, default=None)
    ap.add_argument("--seed", type=int, default=0); ap.add_argument("--guidance", type=float, default=7.5)
    ap.add_argument("--limit", type=int, default=0)
    a = ap.parse_args(); os.makedirs(a.out, exist_ok=True)
    alpha = a.alpha if a.alpha is not None else json.load(open("results/tune/alpha.json"))["alpha"]
    ed = LDBEditor(); ev = Evaluator()
    items = get_dataset(a.dataset, ed).split(a.split)
    if a.limit: items = items[:a.limit]
    methods = a.methods.split(",")
    bn = None
    if "brushnet" in methods:
        from ldb.brushnet_baseline import BrushNetBaseline
        bn = BrushNetBaseline()
    rows_f = f"{a.out}/rows.csv"
    done = set() if not os.path.exists(rows_f) else set(map(tuple, pd.read_csv(rows_f, dtype=str)[["id", "method"]].values))
    for k, it in enumerate(items):
        for meth in methods:
            if (str(it["id"]), meth) in done: continue
            extra = {}
            if meth == "ldb":
                st = ed.invert(it["image"], it["src_prompt"])
                e = ed.edit(st, EditParams(mask=it["mask"], prompt=it["tgt_prompt"], seed=a.seed, strength=alpha, n=a.n, guidance=a.guidance))
                img, sec, extra = e.image, e.info["sec"], dict(sec_invert=st.info["sec"], alpha=alpha, n=a.n)
            elif meth == "bld":
                img, info = bld(ed, it["image"], it["mask"], it["tgt_prompt"], seed=a.seed, guidance=a.guidance); sec = info["sec"]
            elif meth == "brushnet":
                img, info = bn(it["image"], it["mask"], it["tgt_prompt"], seed=a.seed, guidance=a.guidance); sec = info["sec"]
            else:
                raise ValueError(meth)
            f = f"{a.out}/{meth}/{it['id']}.png"; os.makedirs(os.path.dirname(f), exist_ok=True); img.save(f)
            os.makedirs(f"{a.out}/source", exist_ok=True); it["image"].save(f"{a.out}/source/{it['id']}.png")
            m = ev(it["image"], img, it["mask_eval"], it["src_prompt"], it["tgt_prompt"])
            row = dict(id=it["id"], method=meth, type=it["type"], group=it["group"], sec=sec, img=f, src_img=f"{a.out}/source/{it['id']}.png",
                       src_prompt=it["src_prompt"], tgt_prompt=it["tgt_prompt"], **m, **extra)
            pd.DataFrame([row]).to_csv(rows_f, mode="a", header=not os.path.exists(rows_f), index=False)
        print(f"[{k + 1}/{len(items)}] {it['id']}", flush=True)
    df = pd.read_csv(rows_f)
    cols = ["CS", "CS_L", "CS_D", "LPIPS_bg", "PSNR_bg", "success", "sec"]
    s = df.groupby("method")[cols].mean().round(3); s["N_items"] = df.groupby("method").size()
    s.to_csv(f"{a.out}/summary.csv"); print(s.to_string())


if __name__ == "__main__":
    main()
