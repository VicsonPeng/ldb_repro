"""Post-hoc VLM edit-success judging for any results CSV that has img / src_prompt / tgt_prompt columns.
Source image = column src_img if present, else <dir of img>/source.png.  Adds p_vlm and success_vlm (= p_vlm >= 0.5)
in place; resumable (rows that already have p_vlm are skipped).

  CUDA_VISIBLE_DEVICES=1 python scripts/judge_vlm.py results/rq1_pilot/rows.csv [--model Qwen/Qwen2.5-VL-7B-Instruct]"""
import argparse, os, sys
import numpy as np, pandas as pd
from PIL import Image
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from ldb.vlm_judge import EditJudge

ap = argparse.ArgumentParser(); ap.add_argument("csv"); ap.add_argument("--model", default="Qwen/Qwen2.5-VL-7B-Instruct")
ap.add_argument("--save-every", type=int, default=50)
a = ap.parse_args()
df = pd.read_csv(a.csv)
if "p_vlm" not in df: df["p_vlm"] = np.nan
todo = df.index[df["p_vlm"].isna()]
print(f"{len(todo)} rows to judge", flush=True)
if len(todo):
    J = EditJudge(a.model); cache = {}
    for c, i in enumerate(todo):
        r = df.loc[i]
        sp = r["src_img"] if "src_img" in df and isinstance(r.get("src_img"), str) else os.path.join(os.path.dirname(r["img"]), "source.png")
        if sp not in cache: cache = {sp: Image.open(sp).convert("RGB")}
        df.loc[i, "p_vlm"] = J(cache[sp], Image.open(r["img"]).convert("RGB"), r["src_prompt"], r["tgt_prompt"])
        if (c + 1) % a.save_every == 0:
            df["success_vlm"] = df["p_vlm"] >= 0.5; df.to_csv(a.csv, index=False); print(f"{c + 1}/{len(todo)}", flush=True)
df["success_vlm"] = df["p_vlm"] >= 0.5; df.to_csv(a.csv, index=False)
print(df.groupby([c for c in ["method", "alpha", "n"] if c in df])["success_vlm"].mean().round(3).to_string())
