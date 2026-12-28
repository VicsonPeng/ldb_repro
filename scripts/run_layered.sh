#!/usr/bin/env bash
# Run the layered-edit experiments: edit, judge with the VLM, then compute the statistics.
# Needs a GPU and data/MagicBrush.  Stops at the first error; run it again to resume.
#   bash scripts/run_layered.sh          RQ2, then RQ3
#   bash scripts/run_layered.sh rq2      only RQ2 -> results/rq2_final
#   bash scripts/run_layered.sh rq3      only RQ3 -> results/rq3_final (timing: use an idle GPU)
set -euo pipefail
cd "$(dirname "$0")/.."
PY=${PYTHON:-python}
CASES=layered/cases/rq2_cases.json

rq2() {
  local out=results/rq2_final
  "$PY" -m layered.scripts.run_rq2 --cases "$CASES" --n 18 --alpha 0.5 --seeds 0,1,2 --reuse auto,cache --out "$out"
  "$PY" scripts/judge_vlm.py "$out/rows.csv"
  "$PY" -m layered.scripts.analyze_rq2 "$out" --success success_vlm
}

rq3() {
  local out=results/rq3_final
  "$PY" -m layered.scripts.run_rq3 --cases "$CASES" --n 18 --alpha 0.5 --repeats 2 --out "$out"
  "$PY" -m layered.scripts.run_rq3 --cases "$CASES" --n 18 --alpha 0.5 --repeats 2 --out "$out" --score
  "$PY" scripts/judge_vlm.py "$out/images.csv"
  "$PY" -m layered.scripts.analyze_rq3 "$out"
}

case "${1:-all}" in
  all) rq2; rq3 ;;
  rq2) rq2 ;;
  rq3) rq3 ;;
  *) echo "usage: bash scripts/run_layered.sh [rq2|rq3]" >&2; exit 2 ;;
esac
