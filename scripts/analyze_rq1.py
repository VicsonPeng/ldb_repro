"""Analysis for Experiment I (RQ1).  Reads <dir>/rows.csv from run_rq1.py and writes <dir>/report.md + figures.

  python scripts/analyze_rq1.py results/rq1_pilot

1. Per group x n (and x alpha): success rate, CS_L, background LPIPS, latency  -> tables + heatmaps
2. Per item: minimal sufficient n  = smallest n with success at some alpha (inf if never);
             grid success fraction = share of (n, alpha) cells that succeed  (sensitivity)
3. Do pre-edit descriptors explain them?  Spearman(min-n, D1 / D2), Kruskal-Wallis over groups,
   logistic regression  success ~ C(group) + D1 + D2 + n + alpha  with cluster-robust SEs by item."""
import sys, os
import numpy as np, pandas as pd
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
from scipy import stats

d = sys.argv[1]; df = pd.read_csv(f"{d}/rows.csv")
KEY = "success_vlm" if "success_vlm" in df else "success"          # VLM judge is the primary success criterion
df["success_clip"] = df["success"]; df["success"] = df[KEY].astype(str).str.lower().eq("true").astype(int)
out = [f"# RQ1 analysis ({d})", "", f"success criterion: {KEY}", "", f"items: {df['id'].nunique()}  rows: {len(df)}  groups: " +
       ", ".join(f"{g}={n}" for g, n in df.groupby('group')['id'].nunique().items()), ""]

t = df.groupby(["group", "n"]).agg(success=("success", "mean"), CS_L=("CS_L", "mean"), LPIPS_bg=("LPIPS_bg", "mean"),
                                   sec=("sec", "mean")).round(3)
out += ["## Success / quality / latency per group and n (mean over alpha)", "", t.to_markdown(), ""]
best = df.groupby(["group", "n", "alpha"])["success"].mean().groupby(["group", "n"]).agg(["max", "idxmax"])
best["best_alpha"] = best["idxmax"].map(lambda x: x[2]); best = best.drop(columns="idxmax").rename(columns={"max": "success@best_alpha"})
out += ["## Best alpha per group and n", "", best.round(3).to_markdown(), ""]

groups = sorted(df["group"].unique()); ns = sorted(df["n"].unique()); als = sorted(df["alpha"].unique())
fig, ax = plt.subplots(1, len(groups), figsize=(4.2 * len(groups), 3.6), squeeze=False)
for i, g in enumerate(groups):
    M = df[df.group == g].pivot_table(index="n", columns="alpha", values="success", aggfunc="mean").reindex(index=ns, columns=als)
    im = ax[0, i].imshow(M.values, vmin=0, vmax=1, cmap="viridis", origin="lower", aspect="auto")
    ax[0, i].set_xticks(range(len(als)), als); ax[0, i].set_yticks(range(len(ns)), ns)
    ax[0, i].set_xlabel("alpha"); ax[0, i].set_ylabel("n (editing steps)"); ax[0, i].set_title(g)
    for (y, x), v in np.ndenumerate(M.values): ax[0, i].text(x, y, f"{v:.2f}", ha="center", va="center", fontsize=7, color="w")
fig.colorbar(im, ax=ax.ravel().tolist(), label="success rate"); fig.savefig(f"{d}/heatmap_success.png", dpi=130, bbox_inches="tight")
out += ["![success heatmap](heatmap_success.png)", ""]

per = df.groupby("id").apply(lambda x: pd.Series(dict(
    group=x["group"].iloc[0], D1=x["D1"].iloc[0], D2=x["D2"].iloc[0],
    min_n=x.loc[x.success == 1, "n"].min() if x.success.any() else np.inf,
    grid_success=x["success"].mean())), include_groups=False)
fin = per[np.isfinite(per.min_n.astype(float))]
out += ["## Per-item sensitivity", "",
        f"never successful in the grid: {int((~np.isfinite(per.min_n.astype(float))).sum())} / {len(per)}", "",
        per.groupby("group").agg(min_n_median=("min_n", "median"), grid_success=("grid_success", "mean"),
                                 D1=("D1", "mean"), D2=("D2", "mean")).round(3).to_markdown(), ""]
lines = []
for y in ["min_n", "grid_success"]:
    src = fin if y == "min_n" else per
    for x in ["D1", "D2"]:
        if len(src) > 3:
            r, p = stats.spearmanr(src[x].astype(float), src[y].astype(float)); lines.append(f"- Spearman({y}, {x}) = {r:.3f} (p = {p:.3g}, n = {len(src)})")
    gs = [v[y].astype(float).values for _, v in src.groupby("group") if len(v) > 1]
    if len(gs) > 1:
        h, p = stats.kruskal(*gs); lines.append(f"- Kruskal-Wallis {y} ~ group: H = {h:.2f}, p = {p:.3g}")
out += ["## Do pre-edit descriptors explain sensitivity?", ""] + lines + [""]
try:
    import statsmodels.formula.api as smf
    m = smf.logit("success ~ C(group) + D1 + D2 + n + alpha", data=df).fit(disp=0, cov_type="cluster",
                                                                           cov_kwds={"groups": pd.factorize(df["id"])[0]})
    out += ["## Logistic regression (cluster-robust by item)", "", "```", str(m.summary2().tables[1].round(4)), "```", ""]
except Exception as e:
    out += [f"(logistic regression failed: {e})", ""]
open(f"{d}/report.md", "w").write("\n".join(out)); print("\n".join(out))
