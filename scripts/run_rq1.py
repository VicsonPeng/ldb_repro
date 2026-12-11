"""Experiment I (RQ1): editing steps n x brush strength alpha, per task group.

  python scripts/run_rq1.py --split pilot --ns 4,8,13,18,23 --alphas 0.5,0.75,1,1.25,1.5
Fixed: N = 25, b = 23, same source image / mask / prompts / seed / model / scheduler for every cell.
Only items whose PIE-Bench type maps to a task group are used:
    attribute  = change color (6), material (7), content (4);  object = change object (1);  structural = change pose (5)
Pre-edit task descriptors are stored with every row (computed before any edit):
    D1 = 1 - cos(CLIP_text(source prompt), CLIP_text(target prompt));  D2 = mask area / image area;  D3 = group
Writes <out>/rows.csv (resumable) and every edited image (<out>/img/<id>/n<n>_a<alpha>.jpg) for the VLM judge."""
import argparse, os, sys
import numpy as np, pandas as pd, torch
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from ldb.editor import LDBEditor, EditParams
from ldb.datasets import get_dataset
from ldb.metrics import Evaluator


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", default="pie"); ap.add_argument("--split", default="pilot")
    ap.add_argument("--ns", default="4,8,13,18,23"); ap.add_argument("--alphas", default="0.5,0.75,1,1.25,1.5")
    ap.add_argument("--seed", type=int, default=0); ap.add_argument("--out", default="results/rq1_pilot")
    a = ap.parse_args(); os.makedirs(a.out, exist_ok=True)
    ed = LDBEditor(); ev = Evaluator()
    items = [it for it in get_dataset(a.dataset, ed).split(a.split) if it["group"]]
    rows_f = f"{a.out}/rows.csv"
    done = set() if not os.path.exists(rows_f) else set(pd.read_csv(rows_f, dtype=str)["id"])
    ns, alphas = [int(x) for x in a.ns.split(",")], [float(x) for x in a.alphas.split(",")]
    for k, it in enumerate(items):
        if str(it["id"]) in done: continue
        T = ev.txt_emb([it["src_prompt"], it["tgt_prompt"]]); d1 = float(1 - (T[0] @ T[1]))
        d2 = float((it["mask"] > 0.5).mean())
        st = ed.invert(it["image"], it["src_prompt"]); rows = []
        for n in ns:
            for al in alphas:
                e = ed.edit(st, EditParams(mask=it["mask"], prompt=it["tgt_prompt"], seed=a.seed, strength=al, n=n))
                m = ev(it["image"], e.image, it["mask_eval"], it["src_prompt"], it["tgt_prompt"])
                f = f"{a.out}/img/{it['id']}/n{n}_a{al}.jpg"; os.makedirs(os.path.dirname(f), exist_ok=True); e.image.save(f, quality=95)
                rows.append(dict(id=it["id"], type=it["type"], group=it["group"], D1=d1, D2=d2, n=n, r=25 - n, alpha=al,
                                 sec=e.info["sec"], sec_invert=st.info["sec"], img=f, src_prompt=it["src_prompt"],
                                 tgt_prompt=it["tgt_prompt"], **m))
        it["image"].save(f"{a.out}/img/{it['id']}/source.png")
        pd.DataFrame(rows).to_csv(rows_f, mode="a", header=not os.path.exists(rows_f), index=False)
        print(f"[{k + 1}/{len(items)}] {it['id']} {it['group']}", flush=True)


if __name__ == "__main__":
    main()
