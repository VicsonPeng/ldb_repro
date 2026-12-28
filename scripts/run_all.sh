#!/usr/bin/env bash
# Single-edit experiment queue (Table 1 and RQ1).  Two lanes run in parallel and each waits for a GPU with enough free memory
# (the GPUs are shared with other users):
#   edit lane : Table 1 pilot -> RQ1 pilot -> Table 1 final -> RQ1 final         (~8 GB)
#   judge lane: VLM judge + summaries, each job starts after its edit job is done  (~18 GB)
# All python scripts are resumable, so re-running this file after an interruption continues where it stopped.
#   nohup bash scripts/run_all.sh > logs/queue.log 2>&1 &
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

edit_lane() {
  run t1_pilot      8000 $PY scripts/run_table1.py --split pilot --n 8 --alpha 0.5 --out results/table1_pilot
  run t1_pilot_n18  6000 $PY scripts/run_table1.py --split pilot --methods ldb --n 18 --alpha 0.5 --out results/table1_pilot_n18
  run rq1_pilot     6000 $PY scripts/run_rq1.py --split pilot --out results/rq1_pilot
  run t1_final      8000 $PY scripts/run_table1.py --split final --n 8 --alpha 0.5 --out results/table1_final
  run t1_final_n18  6000 $PY scripts/run_table1.py --split final --methods ldb --n 18 --alpha 0.5 --out results/table1_final_n18
  run rq1_final     6000 $PY scripts/run_rq1.py --split final --out results/rq1_final
  # Table 1 LDB n=18 at the alpha the tune split selects (strict VLM success), once selection is done
  after select_tune18
  A=$($PY -c "import json; print(json.load(open('results/tune_n18/alpha.json'))['alpha'])")
  run t1_pilot_n18sel 6000 $PY scripts/run_table1.py --split pilot --methods ldb --n 18 --alpha "$A" --out results/table1_pilot_n18sel
  run t1_final_n18sel 6000 $PY scripts/run_table1.py --split final --methods ldb --n 18 --alpha "$A" --out results/table1_final_n18sel
}

judge_lane() {
  # 7B judge with 9 GiB of weights on the GPU, rest offloaded to CPU RAM (identical scores, ~1.5 s/row; see vlm_judge.py)
  J=10500; OFF="--max-gpu-gb 9"
  run judge_tune18 $J $PY scripts/judge_vlm.py results/tune_n18/grid.csv $OFF
  run judge_tune8  $J $PY scripts/judge_vlm.py results/tune/grid.csv $OFF
  run select_tune18 0 $PY scripts/tune_alpha.py --select --n 18 --out results/tune_n18
  for d in t1_pilot:table1_pilot t1_pilot_n18:table1_pilot_n18 rq1_pilot:rq1_pilot \
           t1_final:table1_final t1_final_n18:table1_final_n18 rq1_final:rq1_final \
           t1_pilot_n18sel:table1_pilot_n18sel t1_final_n18sel:table1_final_n18sel; do
    job=${d%%:*}; out=results/${d##*:}
    after "$job"
    run "judge_$job" $J $PY scripts/judge_vlm.py "$out/rows.csv" $OFF
    case $job in
      rq1_*) run "analyze_$job" 0 $PY scripts/analyze_rq1.py "$out" ;;
      *)     run "summary_$job" 0 $PY scripts/summarize_table1.py "$out" ;;
    esac
  done
}

edit_lane & judge_lane & wait
echo "$(date '+%F %T') ALL DONE"
