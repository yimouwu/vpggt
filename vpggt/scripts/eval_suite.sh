#!/usr/bin/env bash
# Usage:
#   EVAL_PART=core bash vpggt/scripts/eval_suite.sh ARCH CKPT "FLAGS" [OUT]
#
# EVAL_PART:
#   main   : Table-1-style matrix, including noisy level 1
#   robust : extra noise levels + IMU diagnostics
#            (level 1 reference is reused from main)
#   core   : main + robust
#   stress : window-length/stride diagnostics
#   all    : core + stress
#
# RUN_TEST=0: evaluate manifest rows with role=dev
# RUN_TEST=1: evaluate manifest rows with role=final only
#
# NONE_ONLY=1: vision-only model; no auxiliary-input rows.
# AMP=0/1 applies the same precision policy to every window condition.

set -euo pipefail
cd "$(dirname "$0")/../.."

if (( $# < 2 )); then
    echo "Usage: $0 ARCH CKPT [FLAGS] [OUT]" >&2
    exit 2
fi

ARCH=$1
CKPT=$2
FLAGS=${3:-}
OUT=${4:-outputs/bench/abl}

BASE=${BASE:-checkpoints/OmniVGGT.safetensors}
MANIFEST=${EVAL_MANIFEST:-configs/eval_stage1_domains.txt}
PART=${EVAL_PART:-core}
NONE_ONLY=${NONE_ONLY:-0}
AMP=${AMP:-0}

# Compatibility with an explicitly supplied old QUICK=1.
if [[ "${QUICK:-0}" == "1" && -z "${EVAL_PART+x}" ]]; then
    PART=main
    echo "QUICK=1 is treated as EVAL_PART=main."
fi

case "$PART" in
    main|robust|core|stress|all) ;;
    *)
        echo "Invalid EVAL_PART=$PART" >&2
        exit 2
        ;;
esac

case "${RUN_TEST:-0}" in
    0) SCOPE=dev ;;
    1) SCOPE=final ;;
    *)
        echo "RUN_TEST must be 0 or 1." >&2
        exit 2
        ;;
esac

case "$NONE_ONLY" in
    0|1) ;;
    *) echo "NONE_ONLY must be 0 or 1." >&2; exit 2 ;;
esac

[[ -f "$CKPT" ]] || {
    echo "Missing checkpoint: $CKPT" >&2
    exit 1
}
[[ -f "$BASE" ]] || {
    echo "Missing base checkpoint: $BASE" >&2
    exit 1
}
[[ -f "$MANIFEST" ]] || {
    echo "Missing evaluation manifest: $MANIFEST" >&2
    exit 1
}

EXTRA_FLAGS=()
if [[ -n "$FLAGS" ]]; then
    read -r -a EXTRA_FLAGS <<< "$FLAGS"
fi

MEDIA_FLAGS=()
if [[ "${WANDB_EVAL:-0}" == "1" ]]; then
    MEDIA_FLAGS+=(--wandb)
fi
if [[ "${SAVE_GLB:-0}" == "1" ]]; then
    MEDIA_FLAGS+=(--save_glb --visual_scenes "${VIS_SCENES:-1}")
fi

PRECISION_FLAGS=()
case "$AMP" in
    0) ;;
    1) PRECISION_FLAGS+=(--amp) ;;
    *) echo "AMP must be 0 or 1." >&2; exit 2 ;;
esac

mkdir -p "$OUT"
COMMAND_LOG="$OUT/commands-${ARCH}-${SCOPE}-${PART}.log"

run() {
    local -a cmd=(
        python -u eval/eval_prior_pose.py
        --arch "$ARCH"
        --ckpt "$CKPT"
        --base_ckpt "$BASE"
        --out_dir "$OUT"
        --tag "${TAG:-}"
        --data_root "$DROOT"
        --data_name "$NAME"
        --frames 10
        --stride 3
        --fps "$FPS"
        --seed 4242
        --max_scenes "$LIMIT"
        --z_far "$ZF"
        --depth_ratio 0
        --eval_depth
        --dump_iters
        --windows_per_scene "${WINDOWS_PER_SCENE:-10}"
        --split_role "$SCOPE"
        "${DEPTH_FORMAT_FLAGS[@]}"
        "${EXTRA_FLAGS[@]}"
        "${PRECISION_FLAGS[@]}"
        "${MEDIA_FLAGS[@]}"
        "$@"
    )

    {
        printf 'CMD '
        printf '%q ' "${cmd[@]}"
        printf '\n'
    } | tee -a "$COMMAND_LOG"

    "${cmd[@]}"
}

main_table() {
    echo "── $NAME: main table"

    # --prior none must produce an empty camera-prior index.
    # A single ratio argument avoids duplicate none invocations.
    run --prior none --ratios 1.0

    if [[ "$NONE_ONLY" == "1" ]]; then
        return
    fi

    # Supplied depth only.
    for DR in 0.3 0.5 0.7 1.0; do
        run --prior none --ratios 1.0 --depth_ratio "$DR"
    done

    # Camera intrinsics and poses use the same availability indices.
    run --prior gt \
        --ratios 0.3,0.5,0.7,1.0

    # Only camera poses are corrupted.
    run --prior noisy \
        --profile "$PROFILE" \
        --level 1.0 \
        --ratios 0.3,0.5,0.7,1.0

    # Full depth + full camera information.
    run --prior gt \
        --ratios 1.0 \
        --depth_ratio 1.0

    run --prior noisy \
        --profile "$PROFILE" \
        --level 1.0 \
        --ratios 1.0 \
        --depth_ratio 1.0
}

robustness_table() {
    if [[ "$NONE_ONLY" == "1" ]]; then
        echo "── $NAME: reuse VGGT none reference from main."
        return
    fi

    echo "── $NAME: noise severity"

    # Level 1.0 is already present in main_table; do not duplicate it.
    for LEVEL in 0.5 2.0 4.0; do
        run --prior noisy \
            --profile "$PROFILE" \
            --level "$LEVEL" \
            --ratios 1.0
    done

    if [[ "$HAS_IMU" == "1" ]]; then
        echo "── $NAME: IMU-derived priors"

        run --prior imu \
            --spec clean \
            --ratios 1.0

        run --prior imu \
            --spec mems_consumer \
            --ratios 0.3,0.5,0.7,1.0
    fi
}

stress_table() {
    local fs frames stride

    echo "── $NAME: stress windows"

    for fs in "2 3" "10 1" "10 5" "24 3" "24 5"; do
        read -r frames stride <<< "$fs"

        run --frames "$frames" --stride "$stride" \
            --prior none --ratios 1.0

        if [[ "$NONE_ONLY" == "1" ]]; then
            continue
        fi

        run --frames "$frames" --stride "$stride" \
            --prior gt --ratios 1.0

        run --frames "$frames" --stride "$stride" \
            --prior noisy \
            --profile "$PROFILE" \
            --level 1.0 \
            --ratios 1.0

        if [[ "$HAS_IMU" == "1" ]]; then
            run --frames "$frames" --stride "$stride" \
                --prior imu \
                --spec mems_consumer \
                --ratios 1.0
        fi
    done
}

USED=0

while read -r ROLE NAME DROOT PROFILE FPS ZF HAS_IMU EXTRA; do
    [[ -z "${ROLE:-}" || "$ROLE" == \#* ]] && continue

    case "$ROLE" in
        dev|final) ;;
        *)
            echo "Invalid role in manifest: $ROLE" >&2
            exit 2
            ;;
    esac

    [[ "$ROLE" == "$SCOPE" ]] || continue

    if [[ -n "${EXTRA:-}" || -z "${HAS_IMU:-}" || -z "${PNG_DIV:-}" ]]; then
        echo "Malformed manifest row for ${NAME:-unknown}" >&2
        exit 2
    fi

    case "$HAS_IMU" in
        0|1) ;;
        *) echo "Invalid has_imu for $NAME" >&2; exit 2 ;;
    esac

    [[ -d "$DROOT" ]] || {
        echo "Missing evaluation root: $DROOT" >&2
        exit 1
    }

    # Count available leaf sequences, following split symlinks.
    AVAILABLE=$(
        python - "$DROOT" <<'PY'
import os
import sys

root = sys.argv[1]
count = 0
for _, _, files in os.walk(root, followlinks=True):
    if any(name.endswith("_cam.npz") for name in files):
        count += 1
print(count)
PY
    )

    if (( AVAILABLE == 0 )); then
        echo "No camera sequences under $DROOT" >&2
        exit 1
    fi

    LIMIT=${MAX_SCENES:-$AVAILABLE}
    if [[ ! "$LIMIT" =~ ^[1-9][0-9]*$ ]]; then
        echo "MAX_SCENES must be a positive integer." >&2
        exit 2
    fi

    DEPTH_FORMAT_FLAGS=()
    if [[ "$PNG_DIV" != "-" ]]; then
        DEPTH_FORMAT_FLAGS=(--png_depth_divisor "$PNG_DIV")
    fi

    USED=$((USED + 1))
    echo "== role=$ROLE dataset=$NAME available=$AVAILABLE max_scenes=$LIMIT AMP=$AMP"

    case "$PART" in
        main|core|all) main_table ;;
    esac

    case "$PART" in
        robust|core|all) robustness_table ;;
    esac

    case "$PART" in
        stress|all) stress_table ;;
    esac
done < "$MANIFEST"

if (( USED == 0 )); then
    echo "No $SCOPE datasets in $MANIFEST; nothing evaluated." >&2
    exit 1
fi

echo "Evaluation finished: arch=$ARCH role=$SCOPE part=$PART out=$OUT"