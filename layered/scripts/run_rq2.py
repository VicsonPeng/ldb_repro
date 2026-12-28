"""RQ2 (proposal slide 14): can an earlier layer be revised while the later one is retained or rebuilt?

  tuning (dev) : python -m layered.scripts.run_rq2 --cases layered/cases/dev_cases.json --ops add --n 8,13,18,23 --alpha 0.25,0.5,0.75,1 --out ...
  final (test) : python -m layered.scripts.run_rq2 --cases layered/cases/rq2_cases.json --n N --alpha A --seeds 0,1,2 --reuse auto,cache --out ...

States: L1 | L1L2 | hide (L1 hidden, L2 rebuilt) | revise (L1 replaced, L2 rebuilt).  Seeds: layer 1 = 2s+1, layer 2 = 2s+2.
Regions: m1, m2 = the two masks; r1 = m1 without m2 (what must survive of layer 1); bg = outside both.

rows.csv: one row per check, all scored by the core Evaluator against the ORIGINAL photo, plus
  LPIPS_r1_vs_L1    L1L2 only: change of r1 caused by adding layer 2     (low = layer 1 kept)
  LPIPS_r1_vs_base  hide only: what is left of layer 1 in r1             (low = layer 1 gone)
  LPIPS_bg          outside both masks, vs the photo
It has the columns scripts/judge_vlm.py needs (img, src_img, src_prompt, tgt_prompt).  Resumable.
--lowmem keeps the diffusion model and the metric networks on the GPU in turns, one swap per case; results are the same."""
import argparse, json, os
import numpy as np, pandas as pd, torch
from ldb import EditParams, LDBEditor
from ldb.metrics import Evaluator
from layered import LayerStack
from layered.magicbrush import load

KEY = ["id", "n", "alpha", "seed", "reuse"]


def region_lpips(ev, a, b, region):
    return ev(a, b, 1 - region, "", "")["LPIPS_bg"]                     # LPIPS_bg looks at (1 - mask) only


def place(ed, ev, where):
    """Put only the diffusion model ("edit") or only the metric networks ("score") on the GPU."""
    on, off = ([ed.unet, ed.vae, ed.pipe.text_encoder], [ev.clip, ev.lpips])[::1 if where == "edit" else -1]
    for m in off: m.to("cpu")
    torch.cuda.empty_cache()
    for m in on: m.to("cuda")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cases", required=True); ap.add_argument("--out", required=True)
    ap.add_argument("--ops", default="add,hide,revise"); ap.add_argument("--n", default="18"); ap.add_argument("--alpha", default="0.5")
    ap.add_argument("--seeds", default="0"); ap.add_argument("--reuse", default="auto")
    ap.add_argument("--lowmem", action="store_true"); ap.add_argument("--limit", type=int, default=0, help="only the first cases (smoke test)")
    a = ap.parse_args(); os.makedirs(a.out, exist_ok=True)
    meta = json.load(open(a.cases, encoding="utf-8")); cases = {c["id"]: c for c in meta["cases"]}
    split = "dev" if "dev" in meta["dataset"] else "test"; ops = a.ops.split(",")
    grid = [(n, al, s, r) for n in map(int, a.n.split(",")) for al in map(float, a.alpha.split(","))
            for s in map(int, a.seeds.split(",")) for r in a.reuse.split(",")]
    f = f"{a.out}/rows.csv"; done = set()
    if os.path.exists(f): done = set(pd.read_csv(f, dtype={"id": str})[KEY].itertuples(index=False, name=None))
    if a.lowmem:
        ev = Evaluator(device="cpu"); ev.device = "cuda"; ed = LDBEditor()
    else:
        ed, ev = LDBEditor(), Evaluator()
    for k, s in enumerate(load(split, ids=cases)):
        if a.limit and k >= a.limit: break
        c = cases[s.id]; m1, m2 = s.turns[0].mask, s.turns[1].mask; r1 = m1 * (1 - m2); both = np.maximum(m1, m2)
        todo = [g for g in grid if (s.id, *g) not in done]
        if not todo: continue
        if a.lowmem: place(ed, ev, "edit")
        base = ed.invert(s.image, c["source"]); d = f"{a.out}/img/{s.id}"; os.makedirs(d, exist_ok=True); s.image.save(f"{d}/source.png")
        made = []
        for n, al, seed, reuse in todo:
            st = LayerStack(ed, base, reuse=reuse); P = lambda m, p, q: EditParams(mask=m, prompt=p, seed=2 * seed + q, n=n, strength=al)
            one = st.add(P(m1, c["layer1"], 1)); S = {"L1": (st.render(), dict(st.report))}
            st.add(P(m2, c["layer2"], 2)); S["L1L2"] = (st.render(), dict(st.report))
            if "hide" in ops: st.set_visible(one, False); S["hide"] = (st.render(), dict(st.report)); st.set_visible(one, True)
            if "revise" in ops: st.update(one, prompt=c["layer1_revised"]); S["revise"] = (st.render(), dict(st.report))
            made.append(((n, al, seed, reuse), {name: (state.image, rep) for name, (state, rep) in S.items()}))
        del base, st, S
        if a.lowmem: place(ed, ev, "score")
        for (n, al, seed, reuse), S in made:
            L2 = (m2, c["orig2"], c["layer2"])
            checks = [("L1", "L1_added", m1, c["orig1"], c["layer1"]), ("L1L2", "L1_kept", r1, c["orig1"], c["layer1"]),
                      ("L1L2", "L2_added", *L2), ("hide", "L1_absent", r1, c["orig1"], c["layer1"]), ("hide", "L2_rebuilt", *L2),
                      ("revise", "L1_revised", r1, c["orig1"], c["layer1_revised"]), ("revise", "L2_rebuilt", *L2)]
            rows = []
            for state, check, m, sp, tp in checks:
                if state not in S: continue
                img, rep = S[state]; p = f"{d}/n{n}_a{al}_s{seed}_{reuse}_{state}.png"; img.save(p)
                row = dict(id=s.id, no=c["no"], kind=c["kind"], n=n, alpha=al, seed=seed, reuse=reuse, state=state, check=check, img=p,
                           src_img=f"{d}/source.png", src_prompt=sp, tgt_prompt=tp, inverted=rep["layers"][-1]["source"] == "invert",
                           edit_sec=rep["edit_sec"], invert_sec=rep["invert_sec"], region_area=float(m.mean()), **ev(s.image, img, m, sp, tp))
                row["LPIPS_bg"] = region_lpips(ev, s.image, img, 1 - both)
                row["LPIPS_r1_vs_L1"] = region_lpips(ev, S["L1"][0], img, r1) if check == "L1_kept" else np.nan
                row["LPIPS_r1_vs_base"] = region_lpips(ev, s.image, img, r1) if check == "L1_absent" else np.nan
                rows.append(row)
            pd.DataFrame(rows).to_csv(f, mode="a", header=not os.path.exists(f), index=False)
        print(f"[{k + 1}/{len(cases)}] #{c['no']} {s.id}  peak {torch.cuda.max_memory_reserved() / 2**30:.2f} GB", flush=True)


if __name__ == "__main__":
    main()
