#!/bin/bash
# Part B1: gesture-ID extraction on Kang-style scenes with real hand cut-outs.
# Usage:
#   MODE=pilot bash jobs/submit_gesture.sh [model ...]   behaviour only, scenes 0-40, one job per model
#   MODE=full  bash jobs/submit_gesture.sh [model ...]   activations, NSCENES scenes in chunks of CHUNK
#   MODE=b2    bash jobs/submit_gesture.sh [model ...]   B2 positions (foil, object/cue/tip image tokens),
#                                                        every 2nd layer; NSCENES (100) in chunks of CHUNK (25)
#   MODE=swap  bash jobs/submit_gesture.sh [model ...]   mirror swap, one job per cue in CUES
#                                                        (photo,cartoon,arrow), NPAIRS (150) pairs each
#   MODE=text  bash jobs/submit_gesture.sh [model ...]   swap of text pieces (names, prefix, last) + steering
#                                                        with the name-tag direction, scenes 100-300 (the
#                                                        directions come from scenes 0-99); needs
#                                                        $OUT/<model>/gesture_b2/name_tag_dirs.pt from b2_analyse
#                                                        (hold with QSUB_EXTRA="-hold_jid <b2_analyse job>")
#   MODE=oracle bash jobs/submit_gesture.sh [model ...]  inject the correct name tag (oracle), the reverse
#                                                        and equal-norm noise at L20/22/24, scenes 100-200
#   MODE=tokens bash jobs/submit_gesture.sh [model ...]  per-token swap map of the text at L16-26, NPAIRS_TOK
#                                                        (100) pairs per cue, scenes 100-300
#   MODE=attn  bash jobs/submit_gesture.sh [model ...]   attention mass per layer/head from the " at" tokens,
#                                                        names and last token to names/objects/cue, scenes
#                                                        100-${ATTN_END:-160}; analysis b3_attn_analyse.py
#   MODE=reach  bash jobs/submit_gesture.sh [model ...]  far / near / touch fingertip + foil-side proximity
#                                                        control, one job per cue, scenes 100-${REACH_END:-200}
#   MODE=amplify bash jobs/submit_gesture.sh [model ...] amplify the model's own name tag (label-free) at
#                                                        AMP_LAYERS (20,22), alphas 3,10,30; one job per cue,
#                                                        plus photo with the arrow's direction
#   MODE=prompts bash jobs/submit_gesture.sh [model ...] instruction / drawn ray / ray only, both name orders
#   MODE=ft     bash jobs/submit_gesture.sh [model ...]  LoRA fine-tune on far pointing (photo+cartoon, half the
#                                                        hands, scenes 300+), eval far/foil_side/near before and
#                                                        after on scenes 100-160; FT_SAMPLES (4000), FT_TAG
#                                                        (lora_r8); needs QSUB_EXTRA="-l gpu_memory=80G" for 8B
#   MODE=reft   bash jobs/submit_gesture.sh [model ...]  LoReFT residual intervention training/eval; RF_SAMPLES
#                                                        (4000), RF_TAG (reft_r4), RF_NAME job suffix, RF_ARGS pass through
#   MODE=regionpatch bash jobs/submit_gesture.sh [model ...] far -> foil_side activation patching by image region
#                                                        (FOIL/TARGET/TIP/HAND/RANDOM) and text (prefix, names) per layer;
#                                                        RP_ARGS, RP_NAME, RP_END (140)
#   MODE=multichoice bash jobs/submit_gesture.sh [model ...] all-objects (n-way) and free-form answers per placement;
#                                                        MC_ARGS (e.g. --lora ... --out_tag _dir8k), MC_NAME
#   MODE=tagprobe bash jobs/submit_gesture.sh [model ...] read the name tag on far/near/touch/foil-side images
#                                                        (both name orders), TP_LAYERS (20,22,24), scenes 100-160
#   MODE=conflict bash jobs/submit_gesture.sh [model ...] hand-versus-dashed-line cue conflict, CF_ARGS pass through
#   MODE=foilsweep bash jobs/submit_gesture.sh [model ...] fingertip-gap and ray-angle foil sweeps, FS_ARGS pass through
#   MODE=raysweep bash jobs/submit_gesture.sh [model ...] dashed ray from the fingertip stopped at 25/50/75/100%
#                                                        of the way, full, or toward the foil; scenes 100-160
#   MODE=loralayers bash jobs/submit_gesture.sh [model ...] fine-tune adapters enabled per layer window / cumulative
#                                                        (far and foil_side, CUES default photo, scenes 100-120);
#                                                        LL_ARGS (e.g. --pos_sets all,win_12-17), LL_NAME job suffix
#                                                        (ft: FT_NAME job suffix, so two ft jobs do not share an env file)
#   MODE=transplant bash jobs/submit_gesture.sh [model ...] calibrate base-to-LoRA residual deltas and add them
#                                                        at image/text routes; TR_ARGS passes through, TR_NAME suffix
#   MODE=boost  bash jobs/submit_gesture.sh [model ...]  as ablate with --factor ${BOOST:-3} (CUES default arrow,photo)
#   MODE=ablate bash jobs/submit_gesture.sh [model ...]  zero the target-reading heads picked from
#                                                        gesture_attn/${ABL_FROM:-arrow}.pt (+ random same-layer
#                                                        heads), scenes 200-260, NHEADS (10) per set
# Env: OUT (results_gesture), OBJ (Kang renders), HANDS (cut-out dir with hands.json),
#      EXCLUDE_HANDS (comma list), NSCENES (300), CHUNK (30), QSUB_EXTRA.
# The CPU analysis (b1_analyse.py --ids_dir $OUT/<model>/gesture_ids [--spatial_ids ...]) is printed,
# not submitted, like submit_kang.sh.
set -e
MODE=${MODE:-pilot}
OUT=${OUT:-results_gesture}
OBJ=${OBJ:-/projectnb/bu-mlb/vishnuav/deixis/data/kang/objects}
HANDS=${HANDS:-/projectnb/bu-mlb/vishnuav/deixis/data/hands_yrf_preview}
NSCENES=${NSCENES:-300}
CHUNK=${CHUNK:-30}
Q=jobs/scc_experiment.qsub
mkdir -p logs/env
[ -f "$HANDS/hands.json" ] || { echo "no hands.json in $HANDS"; exit 1; }
[ -f "$OBJ/backpack.png" ] || { echo "Kang objects missing in $OBJ"; exit 1; }
COMMON="--kang_obj_dir $OBJ --hand_dir $HANDS"
[ -n "$EXCLUDE_HANDS" ] && COMMON="$COMMON --exclude_hands $EXCLUDE_HANDS"
sub() {  # name, model, step, args...
  local name=$1 model=$2 step=$3; shift 3
  local envf="$PWD/logs/env/$name.env"
  printf 'STEP=%q\nMODEL=%q\nOUT=%q\nARGS=%q\n' "$step" "$model" "$OUT" "$*" > "$envf"
  qsub -terse -N "$name" ${QSUB_EXTRA:-} -v ENVFILE="$envf",STEP="$step",MODEL="$model",OUT="$OUT" $Q
}
for m in ${@:-qwen3vl-8b}; do
  t=g${m#qwen}; t=${t//./}; t=${t//-/}
  if [ "$MODE" = pilot ]; then
    sub ${t}_pilot $m b1_gesture_ids $COMMON --scene_start 0 --scene_end 40 --behaviour_only
  elif [ "$MODE" = b2 ]; then
    N=${NSCENES_B2:-100}; C=${CHUNK_B2:-25}; names=()
    for ((s=0; s<N; s+=C)); do
      e=$((s+C)); [ $e -gt $N ] && e=$N
      sub ${t}_b2_$s $m b1_gesture_ids $COMMON --scene_start $s --scene_end $e --b2 --layer_stride 2
      names+=(${t}_b2_$s)
    done
    echo "analysis: python experiments/b2_analyse.py --ids_dir $OUT/$m/gesture_b2  (hold on: $(IFS=,; echo "${names[*]}"))"
  elif [ "$MODE" = text ]; then
    for c in $(echo ${CUES:-photo,cartoon,arrow} | tr , ' '); do
      sub ${t}_tx_$c $m b2_swap $COMMON --cue $c --n_pairs ${NPAIRS:-150} --layer_stride 2 --scene_start 100         --subsets names,name_A,name_B,prefix,last,text_all --steer_dirs $OUT/$m/gesture_b2/name_tag_dirs.pt --tag _text
    done
  elif [ "$MODE" = oracle ]; then
    for c in $(echo ${CUES:-photo,cartoon,arrow} | tr , ' '); do
      sub ${t}_or_$c $m b3_oracle $COMMON --cue $c --scene_start 100 --scene_end ${ORACLE_END:-200} --steer_dirs $OUT/$m/gesture_b2/name_tag_dirs.pt --layers ${ORACLE_LAYERS:-20,22,24}
    done
  elif [ "$MODE" = tokens ]; then
    for c in $(echo ${CUES:-photo,cartoon,arrow} | tr , ' '); do
      sub ${t}_tk_$c $m b2_swap $COMMON --cue $c --n_pairs ${NPAIRS_TOK:-100} --layer_stride 2 --scene_start 100 --subsets last --token_layers 16,18,20,22,24,26 --tag _tok
    done
  elif [ "$MODE" = attn ]; then
    for c in $(echo ${CUES:-photo,cartoon,arrow} | tr , ' '); do
      sub ${t}_at_$c $m b3_attention $COMMON --cue $c --scene_start 100 --scene_end ${ATTN_END:-160}
    done
    echo "analysis: python experiments/b3_attn_analyse.py --attn_dir $OUT/$m/gesture_attn"
  elif [ "$MODE" = reach ]; then
    for c in $(echo ${CUES:-photo,cartoon,arrow} | tr , ' '); do
      sub ${t}_re_$c $m b3_reach $COMMON --cues $c --scene_start 100 --scene_end ${REACH_END:-200}
    done
  elif [ "$MODE" = amplify ]; then
    D=$OUT/$m/gesture_b2/name_tag_dirs.pt
    for c in $(echo ${CUES:-photo,cartoon,arrow} | tr , ' '); do
      sub ${t}_am_$c $m b3_amplify $COMMON --cue $c --steer_dirs $D --layers ${AMP_LAYERS:-20,22}
    done
    sub ${t}_am_photoA $m b3_amplify $COMMON --cue photo --dirs_cue arrow --steer_dirs $D --layers ${AMP_LAYERS:-20,22}
  elif [ "$MODE" = prompts ]; then
    for c in $(echo ${CUES:-photo,cartoon,arrow} | tr , ' '); do
      sub ${t}_pr_$c $m b3_prompts $COMMON --cue $c
    done
  elif [ "$MODE" = ft ]; then
    sub ${t}_ft${FT_NAME:+_$FT_NAME} $m b4_finetune $COMMON --n_samples ${FT_SAMPLES:-4000} --tag ${FT_TAG:-lora_r8} ${FT_ARGS:-}
  elif [ "$MODE" = reft ]; then
    sub ${t}_reft${RF_NAME:+_$RF_NAME} $m b4_reft $COMMON --n_samples ${RF_SAMPLES:-4000} --tag ${RF_TAG:-reft_r4} ${RF_ARGS:-}
  elif [ "$MODE" = regionpatch ]; then
    for c in $(echo ${CUES:-photo} | tr , ' '); do
      sub ${t}_rp${RP_NAME:-}_$c $m b3_region_patch $COMMON --cue $c --scene_start 100 --scene_end ${RP_END:-140} ${RP_ARGS:-}
    done
  elif [ "$MODE" = multichoice ]; then
    for c in $(echo ${CUES:-photo,arrow} | tr , ' '); do
      sub ${t}_mc${MC_NAME:-}_$c $m b3_multichoice $COMMON --cue $c ${MC_ARGS:-}
    done
  elif [ "$MODE" = tagprobe ]; then
    for c in $(echo ${CUES:-photo,cartoon,arrow} | tr , ' '); do
      sub ${t}_tp${TP_ARGS:+${TP_NAME:-R}}_$c $m b3_tag_probe $COMMON --cue $c --steer_dirs $OUT/$m/gesture_b2/name_tag_dirs.pt --layers ${TP_LAYERS:-20,22,24} ${TP_ARGS:-}
    done
  elif [ "$MODE" = conflict ]; then
    for c in $(echo ${CUES:-photo,cartoon,arrow} | tr , ' '); do
      sub ${t}_cf${CF_NAME:-}_$c $m b3_cue_conflict $COMMON --cue $c --steer_dirs $OUT/$m/gesture_b2/name_tag_dirs.pt ${CF_ARGS:-}
    done
  elif [ "$MODE" = foilsweep ]; then
    for c in $(echo ${CUES:-photo,cartoon,arrow} | tr , ' '); do
      sub ${t}_fs${FS_NAME:-}_$c $m b3_foil_sweep $COMMON --cue $c --steer_dirs $OUT/$m/gesture_b2/name_tag_dirs.pt ${FS_ARGS:-}
    done
  elif [ "$MODE" = raysweep ]; then
    for c in $(echo ${CUES:-photo,cartoon,arrow} | tr , ' '); do
      sub ${t}_rs_$c $m b3_ray_sweep $COMMON --cue $c
    done
  elif [ "$MODE" = loralayers ]; then
    for c in $(echo ${CUES:-photo} | tr , ' '); do
      sub ${t}_ll${LL_NAME:-}_$c $m b4_lora_layers $COMMON --cue $c --lora $OUT/$m/gesture_ft/${FT_TAG:-lora_r8}/lora.pt --tag ${FT_TAG:-lora_r8} ${LL_ARGS:-}
    done
  elif [ "$MODE" = transplant ]; then
    for c in $(echo ${CUES:-photo} | tr , ' '); do
      sub ${t}_tr${TR_NAME:-}_$c $m b4_act_transplant $COMMON --cues $c --lora $OUT/$m/gesture_ft/${FT_TAG:-lora_dir}/lora.pt --steer_dirs $OUT/$m/gesture_b2/name_tag_dirs.pt ${TR_ARGS:-}
    done
  elif [ "$MODE" = boost ]; then
    for c in $(echo ${CUES:-arrow,photo} | tr , ' '); do
      sub ${t}_bo_$c $m b3_head_ablate $COMMON --cue $c --scene_start 200 --scene_end ${ABL_END:-260} --attn_file $OUT/$m/gesture_attn/${ABL_FROM:-arrow}.pt --n_heads ${NHEADS:-10} --factor ${BOOST:-3}
    done
  elif [ "$MODE" = ablate ]; then
    for c in $(echo ${CUES:-photo,cartoon,arrow} | tr , ' '); do
      sub ${t}_ab_$c $m b3_head_ablate $COMMON --cue $c --scene_start 200 --scene_end ${ABL_END:-260} --attn_file $OUT/$m/gesture_attn/${ABL_FROM:-arrow}.pt --n_heads ${NHEADS:-10}
    done
  elif [ "$MODE" = swap ]; then
    for c in $(echo ${CUES:-photo,cartoon,arrow} | tr , ' '); do
      sub ${t}_sw_$c $m b2_swap $COMMON --cue $c --n_pairs ${NPAIRS:-150} --layer_stride 2
    done
  else
    names=()
    for ((s=0; s<NSCENES; s+=CHUNK)); do
      e=$((s+CHUNK)); [ $e -gt $NSCENES ] && e=$NSCENES
      sub ${t}_b1_$s $m b1_gesture_ids $COMMON --scene_start $s --scene_end $e
      names+=(${t}_b1_$s)
    done
    echo "analysis: python experiments/b1_analyse.py --ids_dir $OUT/$m/gesture_ids [--spatial_ids results_kang/$m/kang_ids/universal.pt]  (hold on: $(IFS=,; echo "${names[*]}"))"
  fi
done
