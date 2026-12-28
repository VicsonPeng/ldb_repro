"""Collect the final single-edit numbers, figures and example images into reports/ (tracked in git; results/ is not).

  python scripts/make_report.py            # needs results/ from run_all.sh + run_final.sh

Writes
  reports/data/       every per-image CSV (rows.csv / grid.csv), human labels, chosen alpha / per-group n
  reports/tables/     Table 1 vs paper, per-type success, RQ1 analysis, judge agreement
  reports/fig/        charts and example grids (PNG / JPG)
Image paths inside the CSVs (columns img, src_img) point into results/; they are relative to the repo root."""
import json, os, shutil, glob
import numpy as np, pandas as pd
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
from PIL import Image, ImageDraw, ImageFont

R = "reports"
for s in ["data", "tables", "fig"]: os.makedirs(f"{R}/{s}", exist_ok=True)
PAL = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17"]   # validated categorical order (dataviz skill)
INK, INK2, GRID = "#191919", "#666666", "#e6e6e6"
plt.rcParams.update({"font.size": 9, "axes.edgecolor": INK2, "axes.labelcolor": INK, "xtick.color": INK2, "ytick.color": INK2,
                     "axes.spines.top": False, "axes.spines.right": False, "font.family": ["DejaVu Sans", "Noto Sans CJK JP"]})
T = lambda s: s.astype(str).str.lower().eq("true")

# ---------------------------------------------------------------- data
for f in sorted(glob.glob("results/*/rows.csv") + glob.glob("results/*/grid.csv")):
    shutil.copy(f, f"{R}/data/{os.path.basename(os.path.dirname(f))}__{os.path.basename(f)}")
for f in ["results/human_labels.csv", "results/adaptive_n.json"] + glob.glob("results/*/alpha.json"):
    shutil.copy(f, f"{R}/data/" + f.replace("results/", "").replace("/", "__"))
for f, g in [("results/table1_report.md", "table1_report.md"), ("results/table1_report.csv", "table1_report.csv"),
             ("results/judge_agreement.md", "judge_agreement.md"), ("results/rq1_final/report.md", "rq1_final_report.md"),
             ("results/rq1_pilot/report.md", "rq1_pilot_report.md")]:
    shutil.copy(f, f"{R}/tables/{g}")
for d in ["rq1_final", "rq1_pilot"]:
    shutil.copy(f"results/{d}/heatmap_success.png", f"{R}/fig/{d}_heatmap_success.png")

# ---------------------------------------------------------------- Table 1: all variants in one frame
t1 = pd.read_csv("results/table1_final/rows.csv", dtype={"id": str})
V = [("BLD", t1[t1.method == "bld"]), ("BrushNet", t1[t1.method == "brushnet"]),
     ("LDB n=8 α=0.5 (paper)", t1[t1.method == "ldb"])]
for lab, d in [("LDB n=18 α=0.5", "table1_final_n18"), ("LDB n=18 α=0.25", "table1_final_n18sel"),
               ("LDB per-group n", "table1_final_adapt")]:
    V.append((lab, pd.read_csv(f"results/{d}/rows.csv", dtype={"id": str})))
for _, d in V: d["s"] = T(d["success_strict"]).astype(int)
labels = [v[0] for v in V]

# per-type success table
pt = pd.DataFrame({lab: d.groupby("type")["s"].mean() for lab, d in V}).round(3)
pt.insert(0, "items", V[0][1].groupby("type")["id"].nunique())
pt.loc["ALL"] = [len(V[0][1])] + [round(d["s"].mean(), 3) for _, d in V]
open(f"{R}/tables/table1_success_by_type.md", "w").write(
    "# Table 1 final (620 items): success_strict by PIE-Bench editing type\n\n" + pt.to_markdown() + "\n")

# figure: four metrics, one panel each (single measure per panel -> one hue; values labelled on the bars)
M = [("success_strict", "s", 1, "success rate (strict VLM judge) ↑"), ("IR", "IR", 100, "ImageReward ×100 ↑"),
     ("CS_D_B", "CS_D_B", 1, "CLIP directional ViT-B/16 ×100 ↑"), ("LPIPS_bg", "LPIPS_bg", 1, "background LPIPS ×100 ↓")]
fig, ax = plt.subplots(1, 4, figsize=(13, 3.0), sharey=True)
y = np.arange(len(V))[::-1]
for a, (_, col, k, title) in zip(ax, M):
    vals = [d[col].mean() * k for _, d in V]
    a.barh(y, vals, height=0.62, color=PAL[0])
    for yy, v in zip(y, vals): a.text(v, yy, f" {v:.2f}" if v < 10 else f" {v:.1f}", va="center", fontsize=8, color=INK)
    a.set_title(title, fontsize=9, color=INK, loc="left"); a.set_xlim(0, max(vals) * 1.22)
    a.xaxis.grid(True, color=GRID); a.set_axisbelow(True); a.tick_params(length=0)
ax[0].set_yticks(y, labels)
fig.suptitle("Table 1 on PIE-Bench final split (620 items, same DreamShaper-7 backbone)", x=0.01, ha="left", fontsize=10, color=INK)
fig.savefig(f"{R}/fig/table1_metrics.png", dpi=150, bbox_inches="tight"); plt.close(fig)

# ---------------------------------------------------------------- RQ1: success vs n per group (best alpha and alpha=0.5)
rq = pd.read_csv("results/rq1_final/rows.csv", dtype={"id": str}); rq["s"] = T(rq["success_strict"]).astype(int)
fig, ax = plt.subplots(1, 2, figsize=(9, 3.2), sharey=True)
for a, (title, f) in zip(ax, [("α = 0.5", lambda g: g[g.alpha == 0.5].groupby("n")["s"].mean()),
                              ("best α per n", lambda g: g.groupby(["n", "alpha"])["s"].mean().groupby("n").max())]):
    ends = []
    for i, (grp, g) in enumerate(rq.groupby("group")):
        c = f(g); a.plot(c.index, c.values, color=PAL[i], lw=2, marker="o", ms=5, mec="white", mew=1.5)
        ends.append([c.values[-1], grp, c.index[-1]])
    ends.sort(reverse=True)
    for k in range(1, len(ends)): ends[k][0] = min(ends[k][0], ends[k - 1][0] - 0.035)   # keep end labels apart
    for yv, grp, xv in ends: a.text(xv + 0.6, yv, grp, color=INK, va="center", fontsize=8)
    a.set_title(title, loc="left", fontsize=9, color=INK); a.set_xticks(sorted(rq.n.unique())); a.set_xlabel("n (editing steps of N = 25)")
    a.yaxis.grid(True, color=GRID); a.set_axisbelow(True); a.set_xlim(3, 27); a.tick_params(length=0)
ax[0].set_ylabel("success rate (strict)")
fig.suptitle(f"RQ1 final: {rq.id.nunique()} items × 5 n × 5 α", x=0.01, ha="left", fontsize=10, color=INK)
fig.savefig(f"{R}/fig/rq1_success_vs_n.png", dpi=150, bbox_inches="tight"); plt.close(fig)

# ---------------------------------------------------------------- example image grids
try: FONT = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf", 13)
except OSError: FONT = ImageFont.load_default()
mp = json.load(open("data/PIE-Bench/mapping_file.json"))
instr = lambda i: mp[str(i).zfill(12)].get("editing_instruction", "")
W = 192

def grid(rows, cols, path, header):
    """rows: list of (caption, [image paths]); cols: column titles."""
    H = 22; sheet = Image.new("RGB", (W * len(cols), H + (W + H) * len(rows)), "white"); dr = ImageDraw.Draw(sheet)
    for j, c in enumerate(cols): dr.text((j * W + 4, 4), c, fill=INK, font=FONT)
    for i, (cap, ims) in enumerate(rows):
        y0 = H + i * (W + H); dr.text((4, y0 + 3), cap[:150], fill=INK, font=FONT)
        for j, p in enumerate(ims):
            if p and os.path.exists(p): sheet.paste(Image.open(p).convert("RGB").resize((W, W)), (j * W, y0 + H))
    sheet.save(path, quality=88); header.append(path)

made = []
by = {lab: d.set_index("id") for lab, d in V}
ids = [g.sort_values("id")["id"].iloc[1] for _, g in V[0][1].groupby("type")]          # 2nd item of every editing type
rows = []
for i in ids:
    s = by["BLD"].loc[i]
    rows.append((f"{i}  [{s['type']}]  {instr(i)}",
                 [s["src_img"]] + [by[l].loc[i, "img"] for l in labels]))
grid(rows, ["source"] + ["BLD", "BrushNet", "LDB n=8 (paper)", "LDB n=18 a=.5", "LDB n=18 a=.25", "LDB per-group n"],
     f"{R}/fig/table1_examples.jpg", made)

# RQ1: one item per group, full n x alpha grid
for grp, g in rq.groupby("group"):
    i = sorted(g.id.unique())[0]; x = g[g.id == i]
    src = f"results/rq1_final/img/{i}/source.png"
    rows = [(f"n = {n}" + ("   " + instr(i) if n == 4 else ""), [src if n == 4 else None] +
             [x[(x.n == n) & (x.alpha == a)]["img"].iloc[0] for a in sorted(rq.alpha.unique())]) for n in sorted(rq.n.unique())]
    grid(rows, ["source"] + [f"α = {a}" for a in sorted(rq.alpha.unique())], f"{R}/fig/rq1_example_{grp}_{i}.jpg", made)

# judge vs human disagreements (Table 1 final): judge says success, human says failure
L = pd.read_csv("results/human_labels.csv", dtype=str).drop_duplicates(["reviewer", "exp", "key"], keep="last")
x = L[(L.exp == "table1_final") & (L.label != "U")].merge(t1.drop(columns="id"), left_on="key", right_on="img")
x = x[T(x.success_strict) & (x.label == "F")]
rows = [(f"{r.method}  id {os.path.basename(r.img)[:-4]}  p_vlm={r.p_vlm:.2f}  {instr(os.path.basename(r.img)[:-4])}", [r.src_img, r.img])
        for r in x.itertuples()]
W2 = W; grid(rows, ["source", "edit (judge: success, human: fail)"], f"{R}/fig/judge_disagreements_table1.jpg", made)
print("wrote", len(glob.glob(f"{R}/data/*")), "data files;", "\n".join(sorted(glob.glob(f"{R}/tables/*") + glob.glob(f"{R}/fig/*"))))
