#!/usr/bin/env bash
# Released-weight problem evaluation: zero additional training.
# Includes VGGT vision-only, OmniVGGT and A1.
# Uses dev-role domains from the common evaluation manifest.

set -euo pipefail
cd "$(dirname "$0")/../.."

BENCH_ROOT=${BENCH_ROOT:-outputs/bench_stage1_r1}
OUT="$BENCH_ROOT/problem"

BASE=${BASE:-checkpoints/OmniVGGT.safetensors}
VG=${VG:-checkpoints/VGGT-1B/model.pt}

export BASE
export RUN_TEST=0
export EVAL_PART=${EVAL_PART:-core}

VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-0}
export CUDA_VISIBLE_DEVICES="${VISIBLE_DEVICES%%,*}"

[[ -f "$BASE" ]] || {
    echo "Missing OmniVGGT checkpoint: $BASE" >&2
    exit 1
}
[[ -f "$VG" ]] || {
    echo "Missing VGGT checkpoint: $VG" >&2
    exit 1
}

mkdir -p "$OUT"

NONE_ONLY=0 \
TAG="OmniVGGT released; zero additional training" \
    bash vpggt/scripts/eval_suite.sh \
    omnivggt "$BASE" "" "$OUT"

NONE_ONLY=0 \
TAG="A1: PRC on released OmniVGGT; zero additional training" \
    bash vpggt/scripts/eval_suite.sh \
    A1 "$BASE" "--use_prior_init" "$OUT"

NONE_ONLY=1 \
BASE="$VG" \
TAG="VGGT released; native vision-only model; zero additional training" \
    bash vpggt/scripts/eval_suite.sh \
    vggt "$VG" "" "$OUT"

python eval/make_tables.py \
    --bench "$BENCH_ROOT" \
    --out "$BENCH_ROOT/tables"