"""Statistics of an RQ2 run, following cases/rq2_protocol.md (no GPU needed).

  python -m layered.scripts.analyze_rq2 <run folder> [--success success_vlm] [--cases layered/cases/rq2_cases.json]

Reads rows.csv, writes summary.md and summary.csv next to it.  Every rate is computed per case first (3 seeds of a case are
not independent); 95% CI = 1000 bootstrap resamples of the cases.  Overlapping and separate masks are never pooled.

--success picks the column that decides whether an edit worked.  Default: success_vlm if judge_vlm.py has been run,
otherwise the core evaluator's CLIP margin (`success`), which also accepts coloured fragments and is only an auxiliary measure.
--cases adds table 6: how much layer 2 itself changes (mean absolute pixel difference inside its mask, 0-255) when layer 1
is hidden or revised.  With `cache`, a revision that keeps layer 1's mask, seed, n and alpha leaves the cached Z_r unchanged,
so layer 2 starts from the same latent by construction.

Success in "L1_absent" means layer 1 is still visible, so that check is reported as 1 - success."""
import argparse
import json
import numpy as np, pandas as pd
from PIL import Image
from layered.magicbrush import load

N_BOOT = 1000


def ratio_ci(num, den, seed=0):
    """Ratio sum(num)/sum(den) over cases, with a case-level bootstrap CI.  num, den: one value per case."""
    num, den = np.asarray(num, float), np.asarray(den, float)
    if den.sum() == 0: return np.nan, np.nan, np.nan
    i = np.random.default_rng(seed).integers(0, len(num), (N_BOOT, len(num)))
    d = den[i].sum(1); b = num[i].sum(1)[d > 0] / d[d > 0]
    return (num.sum() / den.sum(), *np.percentile(b, [2.5, 97.5]))


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("run"); ap.add_argument("--success")
    ap.add_argument("--cases"); a = ap.parse_args()
    d = pd.read_csv(f"{a.run}/rows.csv", dtype={"id": str})
    key = ["id", "seed", "reuse", "state", "check"]
    if d.duplicated(key).any() or len(d.groupby(["n", "alpha"])) != 1: raise SystemExit("rows.csv mixes settings or has duplicates")
    col = a.success or ("success_vlm" if "success_vlm" in d else "success")
    if d[col].isna().any() or ("p_vlm" in d and col == "success_vlm" and d["p_vlm"].isna().any()): raise SystemExit(f"{col} is incomplete")
    d["ok"] = d[col].astype(bool).astype(int); d["name"] = d["state"] + "/" + d["check"]
    w = d.pivot(index=["kind", "reuse", "id", "seed"], columns="name", values="ok")
    out = []

    def add(table, kind, reuse, what, num, den, scale=1.0):
        """num, den: Series indexed by (id, seed)"""
        g = lambda s: s.groupby("id").sum()
        v = ratio_ci(g(num), g(den))
        out.append(dict(table=table, kind=kind, reuse=reuse, what=what, value=v[0] * scale, lo=v[1] * scale, hi=v[2] * scale,
                        runs=int(den.sum()), cases=int((g(den) > 0).sum())))

    for (kind, reuse), x in w.groupby(level=["kind", "reuse"]):
        x = x.droplevel(["kind", "reuse"]); one = pd.Series(1, index=x.index)
        for s in ("L1/L1_added", "L1L2/L2_added", "hide/L2_rebuilt", "revise/L1_revised", "revise/L2_rebuilt"):
            add("1 success", kind, reuse, s, x[s], one, 100)
        add("1 success", kind, reuse, "hide/L1 gone", 1 - x["hide/L1_absent"], one, 100)
        l1 = x["L1/L1_added"]; l2 = x["L1L2/L2_added"]
        add("2 conditional", kind, reuse, "L1 kept after adding L2 (L1 had worked)", x["L1L2/L1_kept"] * l1, l1, 100)
        add("2 conditional", kind, reuse, "L1 gone after hiding (L1 had worked)", (1 - x["hide/L1_absent"]) * l1, l1, 100)
        for op in ("hide", "revise"):
            r = x[f"{op}/L2_rebuilt"]
            add("2 conditional", kind, reuse, f"L2 still works after {op} (L2 had worked)", r * l2, l2, 100)
            for what, v in (("worked before and after", l2 * r), ("lost by the change", l2 * (1 - r)),
                            ("gained by the change", (1 - l2) * r), ("failed before and after", (1 - l2) * (1 - r))):
                add(f"3 L2 and {op}", kind, reuse, what, v, one, 100)
        both = x["revise/L1_revised"] * x["revise/L2_rebuilt"]
        add("1 success", kind, reuse, "revise/both layers", both, one, 100)

    m = d.set_index(["kind", "reuse", "id", "seed"])
    LP = [("L1L2/L2_added", "LPIPS_bg"), ("hide/L2_rebuilt", "LPIPS_bg"), ("revise/L2_rebuilt", "LPIPS_bg"),
          ("L1L2/L1_kept", "LPIPS_r1_vs_L1"), ("hide/L1_absent", "LPIPS_r1_vs_base")]
    for name, c in LP:
        for (kind, reuse), x in m[m["name"] == name].groupby(level=["kind", "reuse"]):
            x = x.droplevel(["kind", "reuse"])[c]; add("4 LPIPS x100", kind, reuse, f"{name} {c}", x, x * 0 + 1)

    if set(d["reuse"]) >= {"auto", "cache"}:                              # paired: same case and seed, cache minus auto
        for (kind, name), x in d.groupby(["kind", "name"]):
            p = x.pivot(index=["id", "seed"], columns="reuse", values="ok"); diff = p["cache"] - p["auto"]
            if name == "hide/L1_absent": continue
            add("5 cache - auto (points)", kind, "", name, diff, diff * 0 + 1, 100)
        for name, c in LP:
            for kind, x in d[d["name"] == name].groupby("kind"):
                p = x.pivot(index=["id", "seed"], columns="reuse", values=c); diff = p["cache"] - p["auto"]
                add("5 cache - auto (LPIPS x100)", kind, "", f"{name} {c}", diff, diff * 0 + 1)

    if a.cases:
        meta = json.load(open(a.cases, encoding="utf-8"))
        mask = {s.id: s.turns[1].mask > 0.5 for s in load("dev" if "dev" in meta["dataset"] else "test", ids=set(d["id"]))}
        img = d.drop_duplicates(["kind", "reuse", "id", "seed", "state"]).pivot(index=["kind", "reuse", "id", "seed"], columns="state", values="img")
        px = lambda p: np.asarray(Image.open(p).convert("RGB"), dtype=np.float32)
        for (kind, reuse), x in img.groupby(level=["kind", "reuse"]):
            x = x.droplevel(["kind", "reuse"])
            for op in ("hide", "revise"):
                v = pd.Series([np.abs(px(r["L1L2"]) - px(r[op]))[mask[i]].mean() for (i, _), r in x.iterrows()], index=x.index)
                add("6 change inside layer 2 (0-255)", kind, reuse, f"L1L2 -> {op}", v, v * 0 + 1)

    s = pd.DataFrame(out); s.to_csv(f"{a.run}/summary.csv", index=False)
    with open(f"{a.run}/summary.md", "w", encoding="utf-8") as f:
        print(f"# RQ2 summary\n\nSuccess = `{col}`" + ("  (CLIP margin: auxiliary only)" if col == "success" else "") +
              f". {d['id'].nunique()} cases, {d['seed'].nunique()} seeds, 95% CI from {N_BOOT} case-level resamples.", file=f)
        for t, x in s.groupby("table"):
            x = x.assign(cell=[f"{r.value:.1f} [{r.lo:.1f}, {r.hi:.1f}]" + (f" (n={r.runs})" if t.startswith("2") else "") for r in x.itertuples()],
                         c=x["kind"] + " " + x["reuse"])
            p = x.pivot(index="what", columns="c", values="cell").reindex(x["what"].unique())
            print(f"\n## {t}\n\n| | " + " | ".join(p.columns) + " |\n" + "|---" * (len(p.columns) + 1) + "|", file=f)
            for k, r in p.iterrows(): print(f"| {k} | " + " | ".join(r) + " |", file=f)
    print(open(f"{a.run}/summary.md", encoding="utf-8").read())


if __name__ == "__main__":
    main()
