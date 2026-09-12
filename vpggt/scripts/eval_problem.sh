#!/usr/bin/env bash
# Current problem-discovery scope:
#   OmniVGGT released weights through the local adapter, PRC off
#   A1: the same weights, PRC on
#
# No training. External-model benchmarking is deferred.
# RUN_A1=0 can be used for an initial execution check.

set -euo pipefail
cd "$(dirname "$0")/../.."

export PYTHONUNBUFFERED=1

BENCH_ROOT=${BENCH_ROOT:-outputs/bench_stage1_v35_r2}
OUT="$BENCH_ROOT/problem"
BASE=${BASE:-checkpoints/OmniVGGT.safetensors}
RUN_A1=${RUN_A1:-1}
DRY_RUN=${DRY_RUN:-0}

case "$RUN_A1" in
    0|1) ;;
    *) echo "RUN_A1 must be 0 or 1." >&2; exit 2 ;;
esac

case "$DRY_RUN" in
    0|1) ;;
    *) echo "DRY_RUN must be 0 or 1." >&2; exit 2 ;;
esac

[[ -f "$BASE" ]] || {
    echo "Missing OmniVGGT checkpoint: $BASE" >&2
    exit 1
}

export BASE DRY_RUN
export RUN_TEST=0
export EVAL_PART=${EVAL_PART:-main}

VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-0}
export CUDA_VISIBLE_DEVICES="${VISIBLE_DEVICES%%,*}"

mkdir -p "$OUT"

echo "[scope] OmniVGGT released weights; A1=$RUN_A1; external baselines deferred."

NONE_ONLY=0 \
TAG="OmniVGGT released weights; local adapter; PRC off; no additional training" \
    bash vpggt/scripts/eval_suite.sh \
    omnivggt "$BASE" "" "$OUT"

if [[ "$RUN_A1" == "1" ]]; then
    NONE_ONLY=0 \
    TAG="A1; OmniVGGT released weights; PRC on; no additional training" \
        bash vpggt/scripts/eval_suite.sh \
        A1 "$BASE" "--use_prior_init" "$OUT"
fi

if [[ "$DRY_RUN" == "1" ]]; then
    echo "[DRY-RUN complete] no numerical benchmark results were generated."
    exit 0
fi

python -u eval/make_tables.py \
    --bench "$BENCH_ROOT" \
    --out "$BENCH_ROOT/tables"

echo "[problem evaluation complete] $BENCH_ROOT"