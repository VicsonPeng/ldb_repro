"""Choose LDB's brush strength alpha on the 20-item tune split only (never on pilot/final).

  python scripts/tune_alpha.py --n 8 --alphas 0.25,0.5,0.75,1,1.25,1.5,2

Selection rule (fixed before looking at results): highest edit-success rate; ties (within 1 item) broken by the
lower background LPIPS.  Success = VLM judge (success_vlm) when results/tune/grid.csv has been judged, else CLIP margin.
Workflow:  tune_alpha.py (grid + images)  ->  judge_vlm.py results/tune/grid.csv  ->  tune_alpha.py --select"""
import argparse, os, sys, json
import numpy as np, pandas as pd
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from ldb.editor import LDBEditor, EditParams
from ldb.datasets import get_dataset
from ldb.metrics import Evaluator


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", default="pie"); ap.add_argument("--split", default="tune")
    ap.add_argument("--n", type=int, default=8); ap.add_argument("--alphas", default="0.25,0.5,0.75,1,1.25,1.5,2")
    ap.add_argument("--seed", type=int, default=0); ap.add_argument("--out", default="results/tune")
    ap.add_argument("--select", action="store_true", help="only (re)select alpha from an existing, judged grid.csv")
    a = ap.parse_args(); os.makedirs(a.out, exist_ok=True)
    if a.select:
        return select(a)
    ed = LDBEditor(); ev = Evaluator(); items = get_dataset(a.dataset, ed).split(a.split); rows = []
    for it in items:
        st = ed.invert(it["image"], it["src_prompt"])
        for al in map(float, a.alphas.split(",")):
            e = ed.edit(st, EditParams(mask=it["mask"], prompt=it["tgt_prompt"], seed=a.seed, strength=al, n=a.n))
            f = f"{a.out}/img/{it['id']}/a{al}.jpg"; os.makedirs(os.path.dirname(f), exist_ok=True); e.image.save(f, quality=95)
            rows.append(dict(id=it["id"], type=it["type"], alpha=al, img=f, src_prompt=it["src_prompt"], tgt_prompt=it["tgt_prompt"],
                             **ev(it["image"], e.image, it["mask_eval"], it["src_prompt"], it["tgt_prompt"])))
        it["image"].save(f"{a.out}/img/{it['id']}/source.png")
    pd.DataFrame(rows).to_csv(f"{a.out}/grid.csv", index=False); select(a)


def select(a):
    df = pd.read_csv(f"{a.out}/grid.csv"); items = df["id"].unique()
    key = "success_vlm" if "success_vlm" in df else "success"
    df["success"] = df[key].astype(str).str.lower().eq("true")
    g = df.groupby("alpha").agg(success=("success", "mean"), LPIPS_bg=("LPIPS_bg", "mean"), CS_L=("CS_L", "mean"), margin=("margin", "mean"))
    best = g["success"].max(); cand = g[g["success"] >= best - 1.0 / len(items)]
    alpha = float(cand["LPIPS_bg"].idxmin())
    json.dump(dict(alpha=alpha, n=a.n, rule="max success; ties (1 item) -> min LPIPS_bg", success_key=key, split=a.split, n_items=len(items)),
              open(f"{a.out}/alpha.json", "w"), indent=1)
    print(g.round(3).to_string()); print("chosen alpha", alpha)


if __name__ == "__main__":
    main()
