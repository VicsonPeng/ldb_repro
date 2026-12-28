#!/usr/bin/env bash
# Final single-edit steps (after scripts/run_all.sh): adaptive-n Table 1 row, ViT-B CLIP, IR/HPS/AS, final report.
#   nohup setsid bash scripts/run_final.sh > logs/final.log 2>&1 &
cd "$(dirname "$0")/.." || exit 1
PY=.conda/bin/python
mkdir -p logs

free_gpu() {   # $1 = MiB needed; print index of the GPU with the most free memory if it has enough, else nothing
  nvidia-smi --query-gpu=index,memory.total,memory.used --format=csv,noheader,nounits |
    awk -F', ' -v need="$1" '{f=$2-$3; if (f>=need && f>bf) {bf=f; b=$1}} END {if (b!="") print b}'
}

run() {        # $1 = job name, $2 = MiB needed, rest = command
  name=$1; need=$2; shift 2
  [ -f "logs/done_$name" ] && { echo "$(date '+%F %T') skip $name (done)"; return 0; }
  echo "$(date '+%F %T') wait $name (needs ${need} MiB)"
  # The lock is held only while checking nvidia-smi and launching (+90 s so the job has allocated its memory),
  # never while waiting, so the two lanes cannot pick the same card and cannot block each other.
  while true; do
    exec 9>logs/.gpu.lock; flock 9
    g=$(free_gpu "$need")
    if [ -n "$g" ]; then
      echo "$(date '+%F %T') start $name on GPU $g"
      CUDA_VISIBLE_DEVICES=$g "$@" > "logs/$name.log" 2>&1 &
      pid=$!
      [ "$need" -gt 0 ] && sleep 90
      flock -u 9; exec 9>&-
      break
    fi
    flock -u 9; exec 9>&-
    sleep 60
  done
  if wait $pid; then
    touch "logs/done_$name"; echo "$(date '+%F %T') done $name"
  else
    echo "$(date '+%F %T') FAILED $name (see logs/$name.log)"; return 1
  fi
}

after() { while [ ! -f "logs/done_$1" ]; do sleep 60; done; }
# IR / HPS / AS model files (~2.7 GB) and HPS's HF cache. Default ~/.cache; set METRIC_CACHE to another disk if /home is full:
#   METRIC_CACHE=/some/disk/models nohup setsid bash scripts/run_final.sh > logs/final.log 2>&1 &
if [ -n "$METRIC_CACHE" ]; then MPY="env HF_HOME=$METRIC_CACHE/hf IR_CACHE=$METRIC_CACHE/ImageReward .venv_metrics/bin/python"
else MPY=.venv_metrics/bin/python; fi
J=10500; OFF="--max-gpu-gb 9"

# 0. wait for the first queue (judging with the strict criterion, selected-alpha Table 1 rows)
while ! grep -q "ALL DONE" logs/queue.log; do sleep 60; done

# 1. LDB with per-task-group n, chosen on the RQ1 pilot split, run on the final split
run select_adapt 0 $PY scripts/select_adaptive_n.py results/rq1_pilot results/adaptive_n.json
run t1_final_adapt 6000 $PY scripts/run_table1.py --split final --methods ldb --n-map results/adaptive_n.json --out results/table1_final_adapt
run judge_t1_final_adapt $J $PY scripts/judge_vlm.py results/table1_final_adapt/rows.csv $OFF

# 2. paper-scale CLIP (ViT-B/16) and image-quality metrics (IR, HPS, AS) for every final Table 1 dir
for d in table1_final table1_final_n18 table1_final_n18sel table1_final_adapt; do
  run "clipb_$d" 4000 $PY scripts/clip_b_metrics.py "results/$d"
  run "quality_$d" 8000 $MPY scripts/quality_metrics.py "results/$d"
  run "summary2_$d" 0 $PY scripts/summarize_table1.py "results/$d"
done

# 3. combined report next to the paper's numbers
run report_table1 0 $PY scripts/report_table1.py
run judge_agreement 0 $PY scripts/judge_agreement.py
run report 0 $PY scripts/make_report.py
echo "$(date '+%F %T') FINAL DONE"
