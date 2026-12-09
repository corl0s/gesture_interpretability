#!/bin/bash
# Ring study (experiments/r13_ring.py) on BU SCC. Run from the repo root.
#   MODE=render bash jobs/submit_ring.sh   # CPU check: renders base scenes 0-39, saves images of 0-1, no model
#   MODE=pilot  bash jobs/submit_ring.sh   # base scenes 0-19, one GPU job
#   MODE=full   bash jobs/submit_ring.sh   # base scenes 0-299 in chunks of CHUNK (default 50)
#   MODE=rerun START=250 END=300 ONLY=centre,online,none,gap bash jobs/submit_ring.sh   # resume one chunk
#   MODE=beside bash jobs/submit_ring.sh   # gen 3 re-run of the 6 beside conditions, 3 jobs of 100 base scenes
# Env: OUT (results_ring), OBJ (Kang renders), MODEL (qwen3vl-8b), CHUNK, H_RT (03:00:00), QSUB_EXTRA (appended).
# Resources are passed explicitly (the SCC copy of scc_experiment.qsub has no #$ header).
set -e
MODE=${MODE:-pilot}
OUT=${OUT:-results_ring}
OBJ=${OBJ:-/projectnb/bu-mlb/vishnuav/deixis/data/kang/objects}
MODEL=${MODEL:-qwen3vl-8b}
CHUNK=${CHUNK:-50}
H_RT=${H_RT:-03:00:00}
RES="-P mlresearch -pe omp 4 -l gpu_compute_capability=8.0,gpu_type=L40S,gpu_memory=44G,gpus=1,h_rt=$H_RT -j y"
Q=jobs/scc_experiment.qsub
[ -f "$OBJ/backpack.png" ] || { echo "Kang objects missing in $OBJ"; exit 1; }
mkdir -p logs/env
sub() {  # name, args...
  local name=$1; shift
  local envf="$PWD/logs/env/$name.env"
  printf 'STEP=%q\nMODEL=%q\nOUT=%q\nARGS=%q\n' r13_ring "$MODEL" "$OUT" "$*" > "$envf"
  qsub -terse -p 0 -N "$name" $RES -o "logs/$name.\$JOB_ID.log" ${QSUB_EXTRA:-} -v ENVFILE="$envf",STEP=r13_ring,MODEL="$MODEL",OUT="$OUT" $Q
}
case $MODE in
  render) python experiments/r13_ring.py --obj_dir "$OBJ" --render_only --out_dir "$OUT/render_check" \
            --base_start 0 --base_end 40 --save_images 2 ;;
  pilot)  sub r13_ring_pilot --obj_dir "$OBJ" --base_start 0 --base_end 20 --save_images 2 ;;
  full)   for s in $(seq 0 "$CHUNK" 299); do
            e=$((s + CHUNK)); [ $e -gt 300 ] && e=300
            sub "r13_ring_${s}" --obj_dir "$OBJ" --base_start "$s" --base_end "$e" --save_images 0
          done ;;
  beside) for s in 0 100 200; do   # gen 3: re-run only the 6 beside conditions
            sub "r13_beside3_${s}" --obj_dir "$OBJ" --base_start "$s" --base_end $((s + 100)) --save_images 2                 --only beside_nb,beside_far --tag _gen3beside
          done ;;
  rerun) # one chunk, resuming its rows file: START, END, optional ONLY (position filter)
          sub "r13_ring_${START}_rerun" --obj_dir "$OBJ" --base_start "$START" --base_end "$END" --save_images 0               ${ONLY:+--only $ONLY} ;;
  *) echo "MODE must be render, pilot, full, beside or rerun"; exit 1 ;;
esac
