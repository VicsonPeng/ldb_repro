"""RQ3 (proposal): does caching still save time once initialization and layer recomputation are included?

  python -m layered.scripts.run_rq3 --out DIR                      full run; start it on an idle GPU
  python -m layered.scripts.run_rq3 --out DIR --allow-busy --retry-cases 1 --stack-cases 1 --edits 3 --depths 2,3     smoke test
  python -m layered.scripts.run_rq3 --out DIR --score              add the core metrics to images.csv (after timing)

One session = one photo and K edit attempts.  Every attempt is timed from the request to the decoded image, so the totals for
1, 5, 10 and 20 edits are prefixes of the same 20-attempt session.  All methods share model, GPU, N, n, alpha, seeds and prompts.

scenario "retry": the user tries K seeds on ONE layer
  reuse       invert the photo once, then only the n edit steps per attempt
  reinvert    nothing cached: invert the photo again for every attempt; gives the same images as `reuse`
  bld         Blended Latent Diffusion: no inversion, all 25 steps every time                        (reference)
  full_regen  invert once, then all 25 steps from Z_0 with no mask, so the background changes        (reference)
scenario "overlap" / "separate": K layers stacked on each other (the two masks of the case in turn / a 5 x 4 grid of boxes)
  cache       LayerStack, reuse Z_r of the previous layer
  auto        LayerStack, invert the previous output first if the masks overlap
  reinvert    keep only the last image: invert it, then edit
  rebuild     keep nothing: invert the photo and redo all k layers for attempt k
  bld         keep only the last image: one BLD edit on it                                          (reference)
  The grid boxes do not fit the photo's content: "separate" measures time only, not edit quality.

rows.csv     one row per attempt: init_sec (inverting the photo once; only on attempt 1 of a method that does so),
             sec (the attempt itself), edit_sec and invert_sec (parts of sec)
rebuild.csv  cost of revising layer 1, the middle or the last layer of a finished stack, with all later layers rebuilt
images.csv   images of "retry", with the columns scripts/judge_vlm.py needs (`reinvert` = `reuse`, so it is not repeated)
Resumable per session.  The GPU is checked before and after every session: the run waits while other processes use it, and a
session during which one appeared is thrown away and timed again.  --allow-busy turns this off (smoke tests only; such rows
have other_procs != 0 and analyze_rq3.py rejects them)."""
import argparse, dataclasses, json, os, subprocess, time
from collections import OrderedDict
import numpy as np, pandas as pd, torch
from ldb import EditParams, LDBEditor
from ldb.baselines import bld, full_regen
from layered import LayerStack
from layered.magicbrush import load

RETRY = ("reuse", "reinvert", "bld", "full_regen")
STACK = ("cache", "auto", "reinvert", "rebuild", "bld")


def smi(gpu, query):
    """Lines of one nvidia-smi query, or None if it fails."""
    try: r = subprocess.run(["nvidia-smi", "-i", str(gpu), query, "--format=csv,noheader"], capture_output=True, text=True, timeout=30)
    except (OSError, subprocess.TimeoutExpired): return None
    return None if r.returncode else [x.strip() for x in r.stdout.splitlines() if x.strip()]


def other_procs():
    """Number of other compute processes on our GPU, or -1 if nvidia-smi cannot tell."""
    uuid = str(torch.cuda.get_device_properties(0).uuid); uuid = uuid if uuid.startswith("GPU-") else f"GPU-{uuid}"
    apps = smi(uuid, "--query-compute-apps=pid")
    if apps is None:                                                      # selecting by UUID fails if any GPU of the machine is broken
        i = next((i for i in range(16) if smi(i, "--query-gpu=uuid") == [uuid]), None)
        apps = None if i is None else smi(i, "--query-compute-apps=pid")
    return -1 if apps is None else len({int(x) for x in apps if x.isdigit()} - {os.getpid()})


def clock(f):
    """Run f; return its result and the wall time with the GPU finished."""
    torch.cuda.synchronize(); t = time.perf_counter(); out = f(); torch.cuda.synchronize()
    return out, time.perf_counter() - t


def grid_boxes():
    """20 boxes aligned to the 8-pixel latent grid, so they never share a latent cell."""
    for y in range(0, 512, 128):
        for x in range(0, 416 + 1, 104):
            m = np.zeros((512, 512), np.float32); m[y:y + 112, x:x + 88] = 1; yield m


def fresh(ed): ed._emb_cache.clear()                                    # prompts are encoded again: part of "no cache"


def retry(ed, s, c, P, K, method):
    """Yield (init_sec, sec, edit_sec, invert_sec, image) per attempt."""
    fresh(ed); m, prompt = s.turns[0].mask, c["layer1"]; init = 0.0
    if method in ("reuse", "full_regen"): base, init = clock(lambda: ed.invert(s.image, c["source"]))
    if method == "reuse": st = LayerStack(ed, base, reuse="cache", cache_size=0)
    for k in range(K):
        p = P(m, prompt, k)
        if method == "reuse":
            def f():
                if k: st.update(st.layers[0].id, seed=p.seed)
                else: st.add(p)
                return st.render()
            out, sec = clock(f); img, e, i = out.image, st.report["edit_sec"], st.report["invert_sec"]
        elif method == "reinvert":
            fresh(ed); b, i = clock(lambda: ed.invert(s.image, c["source"])); out, e = clock(lambda: ed.edit(b, p)); img, sec = out.image, i + e
        elif method == "bld":
            fresh(ed); (img, _), sec = clock(lambda: bld(ed, s.image, m, prompt, seed=p.seed)); e, i = sec, 0.0
        else:                                                             # Z_0 is fixed, so every attempt gives the same image
            fresh(ed); (img, _), sec = clock(lambda: full_regen(ed, base, prompt)); e, i = sec, 0.0
        yield init if k == 0 else 0.0, sec, e, i, img


def stacked(ed, s, c, layers, method, keep):
    """Yield (init_sec, sec, edit_sec, invert_sec) per attempt; `keep` receives the finished stack (cache and auto)."""
    fresh(ed); init = 0.0
    if method in ("cache", "auto"):
        base, init = clock(lambda: ed.invert(s.image, c["source"])); st = LayerStack(ed, base, reuse=method); keep.append(st)
    img = s.image
    for k, p in enumerate(layers):
        if method in ("cache", "auto"):
            _, sec = clock(lambda: (st.add(p), st.render())); e, i = st.report["edit_sec"], st.report["invert_sec"]
        elif method == "reinvert":
            fresh(ed); cap = c["source"] if k == 0 else f"{c['source']}, {layers[k - 1].prompt}"
            b, i = clock(lambda: ed.invert(img, cap)); out, e = clock(lambda: ed.edit(b, p)); img, sec = out.image, i + e
        elif method == "bld":
            fresh(ed); (img, _), sec = clock(lambda: bld(ed, img, p.mask, p.prompt, seed=p.seed)); e, i = sec, 0.0
        else:                                                             # same images as `cache`
            fresh(ed); b, i = clock(lambda: ed.invert(s.image, c["source"])); _, e = clock(lambda: ed.apply_layers(b, layers[:k + 1])); sec = i + e
        yield init if k == 0 else 0.0, sec, e, i


def revise(ed, st, depths):
    """Yield (depth, position, layers computed, sec, edit_sec, invert_sec) for revising one layer of the first `depth` layers."""
    for D in depths:
        for pos, i in (("first", 0), ("middle", D // 2), ("last", D - 1)):
            t = LayerStack(ed, st.base.state, reuse=st.reuse, cache_size=0)
            t.base, t.layers, t._nodes = st.base, st.layers[:D], OrderedDict(st._nodes); t.render()
            if t.report["computed"]: raise RuntimeError("the stack was not fully cached before the revision")
            old = t.layers[i]; _, sec = clock(lambda: (t.update(old.id, seed=old.params.seed + 1000), t.render()))
            if t.report["computed"] != D - i: raise RuntimeError(f"expected {D - i} rebuilt layers, got {t.report['computed']}")
            yield D, pos, D - i, sec, t.report["edit_sec"], t.report["invert_sec"]


def append(f, rows):
    if rows: pd.DataFrame(rows).to_csv(f, mode="a", header=not os.path.exists(f), index=False)


def wait_idle():
    told = False
    while (busy := other_procs()) != 0:
        if busy < 0: raise SystemExit("cannot tell whether the GPU is idle (nvidia-smi failed)")
        if not told: print(f"{time.strftime('%m-%d %H:%M')}  waiting: {busy} other processes on the GPU", flush=True); told = True
        time.sleep(60)


def session(ed, s, c, P, words, scen, method, a, depths, save):
    """Time one method on one photo; return the rows for rows.csv, rebuild.csv and images.csv."""
    names = ("attempt", "init_sec", "sec", "edit_sec", "invert_sec"); rows, reb, imgs = [], [], []
    ed.invert(s.image, c["source"])                                       # not timed: an idle GPU lowers its clock
    if scen == "retry":
        d = f"{a.out}/img/{s.id}"; os.makedirs(d, exist_ok=True); s.image.save(f"{d}/source.png")
        for k, (*t, img) in enumerate(retry(ed, s, c, P, a.edits, method), 1):
            rows.append(dict(zip(names, (k, *t))))
            if save and method != "reinvert":
                p = f"{d}/{method}_{k}.png"; img.save(p)
                imgs.append(dict(id=s.id, no=c["no"], method=method, attempt=k, img=p, src_img=f"{d}/source.png", src_prompt=c["orig1"], tgt_prompt=c["layer1"]))
        return rows, reb, imgs
    if scen == "overlap":
        pair = [(s.turns[0].mask, c["layer1"]), (s.turns[1].mask, c["layer2"])]; layers = [P(*pair[k % 2], k) for k in range(a.edits)]
    else: layers = [P(m, w, k) for k, (m, w) in enumerate(zip(grid_boxes(), words))][:a.edits]
    keep = []; rows = [dict(zip(names, (k, *t))) for k, t in enumerate(stacked(ed, s, c, layers, method, keep), 1)]
    if keep: reb = [dict(zip(("depth", "position", "rebuilt", "sec", "edit_sec", "invert_sec"), r)) for r in revise(ed, keep[0], depths)]
    return rows, reb, imgs


def score(out):
    from PIL import Image
    from ldb.metrics import Evaluator
    ev = Evaluator(); d = pd.read_csv(f"{out}/images.csv", dtype={"id": str}); mask = {s.id: s.turns[0].mask for s in load("test", ids=set(d["id"]))}
    r = [ev(Image.open(x.src_img), Image.open(x.img), mask[x.id], x.src_prompt, x.tgt_prompt) for x in d.itertuples()]
    r = pd.DataFrame(r, index=d.index); d.drop(columns=[c for c in r if c in d]).join(r).to_csv(f"{out}/images.csv", index=False)


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--out", required=True); ap.add_argument("--cases", default="layered/cases/rq2_cases.json")
    ap.add_argument("--n", type=int, default=18); ap.add_argument("--alpha", type=float, default=0.5)
    ap.add_argument("--edits", type=int, default=20); ap.add_argument("--depths", default="5,10,20"); ap.add_argument("--repeats", type=int, default=3)
    ap.add_argument("--retry-cases", type=int, default=10); ap.add_argument("--stack-cases", type=int, default=5)
    ap.add_argument("--allow-busy", action="store_true"); ap.add_argument("--score", action="store_true"); a = ap.parse_args()
    if a.score: return score(a.out)
    depths = [int(x) for x in a.depths.split(",")]
    if a.edits > 20 or max(depths) > a.edits: raise SystemExit("need depths <= edits <= 20")
    os.makedirs(f"{a.out}/img", exist_ok=True); setting = dict(n=a.n, alpha=a.alpha, edits=a.edits, depths=depths, gpu=torch.cuda.get_device_name(0))
    f = f"{a.out}/setting.json"
    if os.path.exists(f) and json.load(open(f)) != setting: raise SystemExit(f"{f} has different settings or another GPU; use a new --out")
    json.dump(setting, open(f, "w"))
    every = sorted(json.load(open(a.cases, encoding="utf-8"))["cases"], key=lambda c: (c["kind"], c["no"]))
    half = [[c for c in every if c["kind"] == k] for k in ("overlap", "separate")]
    pick = [c for p in zip(*half) for c in p]                             # alternate between the two kinds, in fixed order
    rc = {c["id"] for c in pick[:a.retry_cases]}; sc = {c["id"] for c in half[0][:a.stack_cases]}   # stacks need overlapping masks
    cases = {c["id"]: c for c in every if c["id"] in rc | sc}; ses = {s.id: s for s in load("test", ids=cases)}
    fr, fb, fi = (f"{a.out}/{x}.csv" for x in ("rows", "rebuild", "images"))
    KEY = ["id", "repeat", "scenario", "method"]
    done = set(pd.read_csv(fr, dtype={"id": str})[KEY].itertuples(index=False, name=None)) if os.path.exists(fr) else set()
    ed = LDBEditor(); P = lambda m, q, k: EditParams(mask=m, prompt=q, seed=k, n=a.n, strength=a.alpha); words = [c["layer1"] for c in every][:20]
    s0, c0 = ses[next(iter(ses))], cases[next(iter(ses))]                 # warm-up, thrown away
    for _ in range(2):
        for m in RETRY: list(retry(ed, s0, c0, P, 1, m))
    for rep in range(a.repeats):
        for q, (sid, s) in enumerate(ses.items()):
            c = cases[sid]; jobs = [("retry", m) for m in RETRY if sid in rc] + [(l, m) for l in ("overlap", "separate") for m in STACK if sid in sc]
            for j in np.random.default_rng([rep, q]).permutation(len(jobs)):   # random order, so drift does not favour a method
                scen, method = jobs[j]
                if (sid, rep, scen, method) in done: continue
                while True:
                    if not a.allow_busy: wait_idle()
                    rows, reb, imgs = session(ed, s, c, P, words, scen, method, a, depths, save=rep == 0)
                    busy = other_procs()
                    if a.allow_busy or busy == 0: break
                    print(f"another process appeared: {scen}/{method} of #{c['no']} is thrown away and timed again", flush=True)
                for r in rows + reb: r.update(id=sid, no=c["no"], repeat=rep, scenario=scen, method=method, other_procs=busy, load=os.getloadavg()[0])
                append(fi, imgs); append(fb, reb); append(fr, rows)       # rows.csv last: it marks the session as done
            print(f"{time.strftime('%m-%d %H:%M')}  repeat {rep + 1}/{a.repeats}  case {q + 1}/{len(ses)}  #{c['no']} {sid}", flush=True)


if __name__ == "__main__":
    main()
