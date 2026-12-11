"""Summary table for run_table1.py results (after optional judge_vlm.py).
  python scripts/summarize_table1.py results/table1_pilot            -> <dir>/summary.md, summary.csv"""
import sys
import pandas as pd
d = sys.argv[1]; df = pd.read_csv(f"{d}/rows.csv")
for c in ["success", "success_vlm"]:
    if c in df: df[c] = df[c].astype(str).str.lower().eq("true").astype(float)
cols = [c for c in ["CS", "CS_L", "CS_D", "LPIPS_bg", "PSNR_bg", "success", "success_vlm", "p_vlm", "sec", "sec_invert"] if c in df]
s = df.groupby("method")[cols].mean(); s.insert(0, "N", df.groupby("method").size())
per_group = df.dropna(subset=["group"]).groupby(["group", "method"])[[c for c in ["success_vlm", "CS_L", "LPIPS_bg"] if c in df]].mean()
s.round(3).to_csv(f"{d}/summary.csv")
md = ["# Table 1 reproduction", "", "LPIPS_bg x100, CLIP scores x100, sec = seconds per edit on this GPU", "",
      s.round(3).to_markdown(), "", "## Per task group", "", per_group.round(3).to_markdown()]
open(f"{d}/summary.md", "w").write("\n".join(md)); print("\n".join(md))
