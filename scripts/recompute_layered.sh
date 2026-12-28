#!/usr/bin/env bash
# Rebuild the RQ2 and RQ3 tables and figures in reports_layered/ from the saved scores.
# Needs no GPU, model or dataset.
#   bash scripts/recompute_layered.sh
set -euo pipefail
cd "$(dirname "$0")/.."
PY=${PYTHON:-python}

"$PY" -m layered.scripts.analyze_rq2 reports_layered/data/rq2 --success success_vlm
"$PY" -m layered.scripts.analyze_rq3 reports_layered/data/rq3
"$PY" reports_layered/build.py
"$PY" layered/scripts/score_human.py reports_layered/data/human_labels_1.csv
echo "Done. Tables and figures are in reports_layered/."
