"""Tables for an RQ3 run (see run_rq3.py).  No GPU needed.

  python -m layered.scripts.analyze_rq3 DIR [--allow-busy] [--max-load 48]        writes summary.md, or summary_load48.md

Times are averaged over the repeats of a case; 95% CI = 1000 bootstrap resamples of the cases.
Break-even = first number of attempts from which the CI of the time saved stays above 0, and the mean saving above 2% of the other method's total, up to the last attempt.  (At 1 attempt some methods do
exactly the same work; the 2% keeps timing noise from counting as a saving.)

--max-load N leaves out sessions that ended with a 1-minute CPU load above N (use the number of cores: above it, other
people's jobs slow the timed process down although the GPU is free).  Every case must keep at least one repeat."""
import argparse, json, os
import numpy as np, pandas as pd
from layered.scripts.analyze_rq2 import N_BOOT, ratio_ci

PAIRS = {"retry": (["reuse"], ["reinvert", "bld", "full_regen"]),
         "overlap": (["cache", "auto"], ["reinvert", "rebuild", "bld"]), "separate": (["cache", "auto"], ["reinvert", "rebuild", "bld"])}


def mean_ci(v):
    """Mean over cases (axis 0) with a bootstrap CI; v: cases x attempts."""
    v = np.asarray(v, float); i = np.random.default_rng(0).integers(0, len(v), (N_BOOT, len(v)))
    return v.mean(0), *np.percentile(v[i].mean(1), [2.5, 97.5], axis=0)


def table(f, title, head, rows):
    print(f"\n## {title}\n\n| " + " | ".join(head) + " |\n" + "|---" * len(head) + "|", file=f)
    for r in rows: print("| " + " | ".join(map(str, r)) + " |", file=f)


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("run"); ap.add_argument("--allow-busy", action="store_true")
    ap.add_argument("--max-load", type=float); a = ap.parse_args()
    d = pd.read_csv(f"{a.run}/rows.csv", dtype={"id": str}); r = pd.read_csv(f"{a.run}/rebuild.csv", dtype={"id": str}); s = json.load(open(f"{a.run}/setting.json"))
    key = ["scenario", "method", "id", "repeat", "attempt"]
    if d.duplicated(key).any(): raise SystemExit("rows.csv has duplicates")
    if r.duplicated(["scenario", "method", "id", "repeat", "depth", "position"]).any(): raise SystemExit("rebuild.csv has duplicates")
    bad = d["other_procs"] != 0
    if bad.any() and not a.allow_busy: raise SystemExit(f"{bad.sum()} of {len(d)} rows were timed on a shared GPU and are not valid; use --allow-busy only to test this script")
    note, name = "", "summary.md"
    if a.max_load:
        ses = key[:-1]; hot = d[d["load"] > a.max_load]; before = d.groupby(key[:3]).ngroups
        note = f" {hot.groupby(ses).ngroups} of {d.groupby(ses).ngroups} sessions left out because the CPU load was above {a.max_load:g}."
        gone = pd.MultiIndex.from_frame(hot[ses].drop_duplicates()); name = f"summary_load{a.max_load:g}.md"
        d, r = (x[~pd.MultiIndex.from_frame(x[ses]).isin(gone)].copy() for x in (d, r)); bad = d["other_procs"] != 0
        if d.groupby(key[:3]).ngroups != before: raise SystemExit("a case would lose all its repeats; time it again")
    d = d.sort_values(key); d["total"] = d["init_sec"] + d["sec"]; d["total"] = d.groupby(key[:-1])["total"].cumsum()
    c = d.groupby(["scenario", "method", "id", "attempt"])[["total", "init_sec", "sec", "edit_sec", "invert_sec"]].mean()
    T = {k: x["total"].unstack("attempt").droplevel(["scenario", "method"]) for k, x in c.groupby(level=["scenario", "method"])}   # cases x attempts
    Ks = [k for k in (1, 5, 10, 20) if k <= s["edits"]]; cell = lambda v, j: f"{v[0][j]:.2f} [{v[1][j]:.2f}, {v[2][j]:.2f}]"
    with open(f"{a.run}/{name}", "w", encoding="utf-8") as f:
        print(f"# RQ3 summary\n\n{s['gpu']}, N = 25, n = {s['n']}, alpha = {s['alpha']}, {d['repeat'].nunique()} repeats. Seconds, 95% CI over cases.{note}", file=f)
        if bad.any(): print("\n**NOT VALID: timed on a shared GPU.**", file=f)
        for scen, (ours, others) in PAIRS.items():
            if (scen, ours[0]) not in T: continue
            rows = []
            for m in ours + others:
                v = mean_ci(T[scen, m]); x = c.loc[scen, m]
                first = x.xs(1, level="attempt")["init_sec"].mean()
                rows.append([m, f"{first:.2f}"] + [cell(v, k - 1) for k in Ks])
            table(f, f"{scen}: total time ({len(T[scen, ours[0]])} cases)", ["method", "one-time init"] + [f"{k} edits" for k in Ks], rows)
            rows = []
            for m in ours:
                for o in others:
                    v = mean_ci(T[scen, o] - T[scen, m]); ok = (v[1] > 0) & (v[0] > 0.02 * T[scen, o].mean(axis=0).to_numpy())
                    be = next((k + 1 for k in range(len(ok)) if ok[k:].all()), None)
                    rows.append([f"{m} vs {o}", be if be else f"not within {s['edits']}"] + [cell(v, k - 1) for k in Ks])
            table(f, f"{scen}: break-even and time saved", ["pair", "break-even (attempts)"] + [f"saved at {k}" for k in Ks], rows)
        rows = []
        for (scen, m, D, pos), x in r.groupby(["scenario", "method", "depth", "position"], sort=False):
            v = mean_ci(x.groupby("id")[["sec", "edit_sec", "invert_sec"]].mean())
            full = c.loc[scen, "rebuild"].xs(D, level="attempt")["sec"].mean()
            rows.append([scen, m, D, pos, x["rebuilt"].iloc[0], cell(v, 0), f"{v[0][1]:.2f}", f"{v[0][2]:.2f}", f"{full:.2f}"])
        rows.sort(key=lambda q: (q[0], q[1], q[2], -q[4]))
        table(f, "Revising one layer of a finished stack", ["scenario", "method", "layers", "revised layer", "layers rebuilt", "seconds", "of which edit", "of which invert", "from scratch"], rows)
        im = pd.read_csv(f"{a.run}/images.csv", dtype={"id": str}) if os.path.exists(f"{a.run}/images.csv") else pd.DataFrame()
        col = next((x for x in ("success_vlm", "success") if x in im), None)
        if col:
            rows = []
            for m, x in im.groupby("method", sort=False):
                ok = x.pivot(index="id", columns="attempt", values=col).astype(float); n = np.full(len(ok), ok.shape[1])
                pct = lambda v: f"{100 * v[0]:.0f} [{100 * v[1]:.0f}, {100 * v[2]:.0f}]"
                rows.append([m, pct(ratio_ci(ok.sum(axis=1), n))] + [pct(ratio_ci(ok.iloc[:, :k].max(axis=1), np.ones(len(ok)))) for k in Ks])
            table(f, f"retry: edit success, % ({col}" + ("; CLIP, auxiliary only)" if col == "success" else ")"), ["method", "per attempt"] + [f"at least one in {k}" for k in Ks], rows)
            print("\n`reinvert` gives the same images as `reuse`. `full_regen` does not keep the background, and all its attempts give the same image.", file=f)
        else: print("\nEdit success: not scored yet (run_rq3 --score, then scripts/judge_vlm.py images.csv).", file=f)
    print(open(f"{a.run}/{name}", encoding="utf-8").read())


if __name__ == "__main__":
    main()
