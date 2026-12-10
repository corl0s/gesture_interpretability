#!/bin/bash
# Ring activation analyses (experiments/r14_ring_mech.py) on BU SCC. Run from the repo root.
#   STAGES="render" bash jobs/submit_ring_mech.sh          # CPU only, run directly on the login node (no qsub)
#   bash jobs/submit_ring_mech.sh                           # pairs, probe, patch, knockout, attn: one GPU job each
#   STAGES="pairs probe" bash jobs/submit_ring_mech.sh      # a subset
# Env: OUT (results_ring), OBJ (Kang renders), MODEL (qwen3vl-8b), H_RT (04:00:00), QSUB_EXTRA (appended).
set -e
STAGES=${STAGES:-"pairs probe patch knockout attn"}
OUT=${OUT:-results_ring}
OBJ=${OBJ:-/projectnb/bu-mlb/vishnuav/deixis/data/kang/objects}
MODEL=${MODEL:-qwen3vl-8b}
H_RT=${H_RT:-04:00:00}
RES="-P mlresearch -pe omp 4 -l gpu_compute_capability=8.0,gpu_type=L40S,gpu_memory=44G,gpus=1,h_rt=$H_RT -j y"
Q=jobs/scc_experiment.qsub
[ -f "$OBJ/backpack.png" ] || { echo "Kang objects missing in $OBJ"; exit 1; }
mkdir -p logs/env
declare -A EXTRA=(
  [pairs]="--n_bases 300"
  [probe]="--n_probe 800"
  [patch]="--n_bases 100"
  [knockout]="--n_bases 150"
  [attn]="--n_bases 150"
)
for st in $STAGES; do
  if [ "$st" = render ]; then
    python experiments/r14_ring_mech.py --stage render --obj_dir "$OBJ" --out "$OUT" --n_bases 300
    continue
  fi
  name="r14_${st}"
  envf="$PWD/logs/env/$name.env"
  args="--stage $st --obj_dir $OBJ ${EXTRA[$st]}"
  printf 'STEP=%q\nMODEL=%q\nOUT=%q\nARGS=%q\n' r14_ring_mech "$MODEL" "$OUT" "$args" > "$envf"
  qsub -terse -p 0 -N "$name" $RES -o "logs/$name.\$JOB_ID.log" ${QSUB_EXTRA:-} \
       -v ENVFILE="$envf",STEP=r14_ring_mech,MODEL="$MODEL",OUT="$OUT" $Q
done
