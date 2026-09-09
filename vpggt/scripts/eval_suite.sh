#!/usr/bin/env bash
# usage: [QUICK=1] [NONE_ONLY=1] [TAG=..] [BASE=..] bash vpggt/scripts/eval_suite.sh <ARCH> <CKPT> "<FLAGS>" [OUT_DIR]
#   NONE_ONLY=1: pure-vision bases (VGGT-1B): prior rows would inject untrained modules (depth_patch_embed is not zero-init)
set -euo pipefail; cd "$(dirname "$0")/../.."
ARCH=$1; CKPT=$2; FLAGS=${3:-}; OUT=${4:-outputs/bench/abl}
BASE=${BASE:-checkpoints/OmniVGGT.safetensors}; V2=datasets/processed/tartanair_v2

# [LOG / VIS] Options shared by every evaluator invocation.
EXTRA_FLAGS=()
read -r -a EXTRA_FLAGS <<< "$FLAGS"

MEDIA_FLAGS=()
if [ "${WANDB_EVAL:-0}" = "1" ]; then
    MEDIA_FLAGS+=(--wandb)
fi
if [ "${SAVE_GLB:-0}" = "1" ]; then
    MEDIA_FLAGS+=(--save_glb --visual_scenes "${VIS_SCENES:-1}")
fi

run() {
    python -u eval/eval_prior_pose.py \
        --arch "$ARCH" \
        --ckpt "$CKPT" \
        --base_ckpt "$BASE" \
        --out_dir "$OUT" \
        --tag "${TAG:-}" \
        --frames 10 \
        --stride 3 \
        --fps 10 \
        --seed 4242 \
        --max_scenes "${MAX_SCENES:-100}" \
        --z_far 500 \
        --depth_ratio 0 \
        "${EXTRA_FLAGS[@]}" \
        "${MEDIA_FLAGS[@]}" \
        "$@"
}


stress() {
    local -a common_args=("$@")
    local fs frames stride
    local -a amp_args

    for fs in "2 3" "10 1" "10 5" "24 3" "24 5"; do
        read -r frames stride <<< "$fs"

        amp_args=()
        if (( frames >= 24 )); then
            amp_args=(--amp)
        fi

        run \
            --frames "$frames" \
            --stride "$stride" \
            "${amp_args[@]}" \
            "${common_args[@]}"
    done
}

perenv() { for E in $V2/*/; do for D in Easy Hard; do R=$E$D; [ -d "$R" ] || continue; run --data_root $R --data_name "v2-$(basename $E)-$D" "$@"; done; done; }


if [ "${NONE_ONLY:-0}" = "1" ]; then
  run --data_root "$V2" --data_name v2 --prior none --eval_depth --z_far 500 --dump_iters

  if [ "${QUICK:-0}" = "1" ]; then
    echo "QUICK vision-only evaluation done"
    exit 0
  fi

  stress --data_root "$V2" --data_name v2 --prior none
  perenv --prior none
  exit 0
fi

echo "── A. V2 core window (10,3)"
run --data_root $V2 --data_name v2 --prior none --eval_depth --z_far 500 --dump_iters
run --data_root $V2 --data_name v2 --prior gt  --ratios 0.3,0.5,0.7,1.0 --eval_depth --z_far 500 --dump_iters
run --data_root $V2 --data_name v2 --prior imu --spec mems_consumer --ratios 0.3,0.5,0.7,1.0 --eval_depth --z_far 500 --dump_iters
run --data_root $V2 --data_name v2 --prior imu --spec clean --ratios 1.0 --dump_iters
for L in 0.5 1.0 2.0 4.0; do run --data_root $V2 --data_name v2 --prior noisy --profile inertial_consumer --level $L --ratios 1.0 --dump_iters; done
run --data_root $V2 --data_name v2 --prior noisy --profile inertial_consumer --level 1.0 --ratios 0.3,0.5,0.7
[ "${QUICK:-0}" = "1" ] && { echo "QUICK done"; exit 0; }

# [K] Disabled by default: normal evaluation keeps the training K.
if [ "${K_SWEEP:-0}" = "1" ]; then
    echo "── B. Diagnostic K sweep"

    for K in 1 2 3; do
        run --data_root "$V2" --data_name v2 \
            --num_iterations "$K" --allow_flag_mismatch \
            --prior gt --ratios 1.0

        run --data_root "$V2" --data_name v2 \
            --num_iterations "$K" --allow_flag_mismatch \
            --prior imu --spec mems_consumer --ratios 1.0

        run --data_root "$V2" --data_name v2 \
            --num_iterations "$K" --allow_flag_mismatch \
            --prior none
    done
fi

echo "── C. stress windows"
for P in "--prior none" "--prior gt --ratios 1.0" "--prior imu --spec mems_consumer --ratios 1.0" "--prior noisy --profile inertial_consumer --level 1.0 --ratios 1.0"; do stress --data_root $V2 --data_name v2 $P; done

echo "── D. depth prior: cross-effect on pose"
for DR in 0.3 0.5 1.0; do run --data_root $V2 --data_name v2 --prior none --depth_ratio $DR --eval_depth --z_far 500; done
run --data_root $V2 --data_name v2 --prior imu --spec mems_consumer --ratios 1.0 --depth_ratio 0.5 --eval_depth --z_far 500

echo "── E. V2 per environment"
perenv --prior none; perenv --prior gt --ratios 1.0; perenv --prior imu --spec mems_consumer --ratios 1.0

# [FIX] Final test sets are not part of routine development evaluation.
if [ "${RUN_TEST:-0}" != "1" ]; then
    echo "Development evaluation finished. Final test sets were not evaluated."
    exit 0
fi
echo "── F. held-out platform TEST splits (final check; skipped if absent)"
while read -r DIR NAME PROF FPS ZF; do [ -d "$DIR" ] || { echo "skip $NAME"; continue; }
  run --data_root $DIR --data_name $NAME --prior none --fps $FPS --eval_depth --z_far $ZF
  run --data_root $DIR --data_name $NAME --prior gt --ratios 1.0 --fps $FPS --eval_depth --z_far $ZF --dump_iters
  for L in 1.0 2.0; do run --data_root $DIR --data_name $NAME --prior noisy --profile $PROF --level $L --ratios 1.0 --fps $FPS --dump_iters; done
done <<'EOF'

datasets/splits/tartanair_v1_test v1-test     inertial_consumer 10 1000
datasets/splits/vkitti2_test      vkitti-test odometric_wheel   10 655
datasets/splits/tum_test          tum-test    inertial_handheld 30 10
datasets/splits/c3vd_test         c3vd-test   em_tracker        30 0.15
EOF
echo "suite done -> $OUT ; python eval/make_tables.py --bench outputs/bench"