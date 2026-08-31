#!/usr/bin/env bash
# scripts/run_bench_v1.sh — VPGGT Benchmark v1 (mechanism-frozen protocol).
# Every number destined for the paper regenerates here with full provenance.
# max_scenes=100 for iteration; the camera-ready pass reruns with 500.
# Evals are independent single-GPU processes: parallelize by prefixing
#   CUDA_VISIBLE_DEVICES=<k>  per line, or run sections on different GPUs.
set -e
E=eval/eval_prior_pose.py
R=outputs/bench_v1; mkdir -p $R
V2=datasets/processed/tartanair_v2
V1=datasets/processed/tartanair
DEPTH="--eval_depth --z_far 500"           # depth columns always on for V2/V1

A0=checkpoints/OmniVGGT.safetensors
VG=checkpoints/VGGT-1B.pt
PRC=outputs/probe-anchor-v2/checkpoint-epoch-2/model.safetensors   # -> XL ckpt when ready
A3=outputs/probe-a3pp/checkpoint-epoch-1/model.safetensors
AN=outputs/probe-a0-noisy/checkpoint-epoch-2/model.safetensors

run() { # run <out.txt> <tag> <extra flags...>
  local OUT=$1 TAG=$2; shift 2
  python $E --output_txt $R/$OUT --tag "$TAG" "$@"
}

# ── A. V2 global: the four-model core grid ─────────────────────────────
# A.1 none rows (three-way no-prior contract: VGGT vs A0 vs ours)
run vggt__v2.txt  "VGGT-1B, pure vision"        --data_root $V2 --prior none --ckpt $VG --base_ckpt $VG $DEPTH
run a0__v2.txt    "OmniVGGT frozen (A0)"        --data_root $V2 --prior none --ckpt $A0 $DEPTH
run prc__v2.txt   "PRC trained head"            --data_root $V2 --prior none --ckpt $PRC $DEPTH
run a0n__v2.txt   "CONTROL cond-only noisy-trained" --data_root $V2 --prior none --ckpt $AN $DEPTH
# A.2 gt ratio sweep (0.3..1.0 in one call; ratio grid is the paper figure)
for M in "a0 $A0 " "a1zero $A0 --use_prior_init" "prc $PRC --use_prior_init" \
         "a0n $AN " "a3pp $A3 --use_prior_init --use_innov_gate"; do
  set -- $M; NAME=$1; CK=$2; shift 2; FLAGS="$@"
  run ${NAME}__v2.txt "$NAME" --data_root $V2 --prior gt --ratios 0.3,0.5,0.7,1.0 \
      --ckpt $CK $FLAGS --dump_iters $DEPTH
  # A.3 noise ladder + measurement-level imu (ratio 1.0)
  for L in 0.5 1.0 2.0; do
    run ${NAME}__v2.txt "$NAME" --data_root $V2 --prior noisy --profile inertial_consumer \
        --level $L --ratios 1.0 --ckpt $CK $FLAGS --dump_iters $DEPTH
  done
  run ${NAME}__v2.txt "$NAME" --data_root $V2 --prior imu --spec mems_consumer \
      --ratios 1.0 --ckpt $CK $FLAGS --dump_iters $DEPTH
done
# A.4 noisy ratio sweep for the two headline models (your "noisy x ratio" table)
for M in "a0 $A0 " "prc $PRC --use_prior_init"; do
  set -- $M; NAME=$1; CK=$2; shift 2; FLAGS="$@"
  run ${NAME}__v2.txt "$NAME" --data_root $V2 --prior noisy --profile inertial_consumer \
      --level 1.0 --ratios 0.3,0.5,0.7,1.0 --ckpt $CK $FLAGS --dump_iters
done

# ── B. V2 per-environment (Easy/Hard), headline models ────────────────
for ENVDIR in $V2/*/ ; do for DIFF in Easy Hard; do
  D=$ENVDIR$DIFF; [ -d "$D" ] || continue
  ENVN=$(basename $ENVDIR)
  for M in "a0 $A0 " "prc $PRC --use_prior_init"; do
    set -- $M; NAME=$1; CK=$2; shift 2; FLAGS="$@"
    run ${NAME}__v2-${ENVN}-${DIFF}.txt "$NAME perenv" --data_root $D --prior none --ckpt $CK
    run ${NAME}__v2-${ENVN}-${DIFF}.txt "$NAME perenv" --data_root $D --prior gt  --ratios 1.0 --ckpt $CK $FLAGS
    run ${NAME}__v2-${ENVN}-${DIFF}.txt "$NAME perenv" --data_root $D --prior imu --spec mems_consumer --ratios 1.0 --ckpt $CK $FLAGS
  done
done; done

# ── C. in-domain v1 (completes the missing baselines) ─────────────────
for M in "a0 $A0 " "prc $PRC --use_prior_init"; do
  set -- $M; NAME=$1; CK=$2; shift 2; FLAGS="$@"
  run ${NAME}__v1.txt "$NAME" --data_root $V1 --prior none --ckpt $CK --fps 10
  run ${NAME}__v1.txt "$NAME" --data_root $V1 --prior gt --ratios 1.0 --ckpt $CK $FLAGS --fps 10 --dump_iters
  run ${NAME}__v1.txt "$NAME" --data_root $V1 --prior noisy --profile inertial_consumer \
      --level 1.0 --ratios 1.0 --ckpt $CK $FLAGS --fps 10 --dump_iters
done

# ── D. held-out platform domains (CONFIRM PATHS, then uncomment) ──────
# TUM 2 held-out scenes / VKITTI Scene20+unseen weather / C3VD seen-tex & unseen-tex.
# Platform-matched noisy profiles; fps per platform; imu mode is V2-only.
# for M in "a0 $A0 " "prc $PRC --use_prior_init"; do set -- $M; NAME=$1; CK=$2; shift 2; FLAGS="$@"
#   run ${NAME}__tum-test.txt "$NAME" --data_root datasets/processed/tum_test --prior none --ckpt $CK --fps 30
#   run ${NAME}__tum-test.txt "$NAME" --data_root datasets/processed/tum_test --prior noisy \
#       --profile inertial_handheld --level 1.0 --ratios 1.0 --ckpt $CK $FLAGS --fps 30 --dump_iters
#   ... (vkitti-test: odometric_wheel fps10 ; c3vd-seen/unseen: em_tracker fps30)
# done
echo "BENCH v1 DONE -> $R  (git add outputs/bench_v1)"