#!/usr/bin/env bash
# Problem-stage evaluation: released weights only, zero training.
# Runs on ONE GPU; do not overlap with 2-GPU training.

set -euo pipefail
cd "$(dirname "$0")/../.."

# [LOG] Keep one experimental round separate from older benchmark outputs.
BENCH_ROOT=${BENCH_ROOT:-outputs/bench}
OUT="$BENCH_ROOT/problem"
VG=checkpoints/VGGT-1B/model.pt

# [FIX] Problem-stage evaluation never consumes final held-out tests.
export RUN_TEST=0

if [ ! -f "$VG" ]; then
    python -c "from huggingface_hub import hf_hub_download as d; d('facebook/VGGT-1B','model.pt',local_dir='checkpoints/VGGT-1B')"
fi

TAG="OmniVGGT released, zero training" \
    bash vpggt/scripts/eval_suite.sh \
    omnivggt checkpoints/OmniVGGT.safetensors "" "$OUT"

TAG="PRC on released weights, zero training" \
    bash vpggt/scripts/eval_suite.sh \
    A1 checkpoints/OmniVGGT.safetensors "--use_prior_init" "$OUT"

NONE_ONLY=1 BASE="$VG" TAG="VGGT-1B, vision only (none rows)" \
    bash vpggt/scripts/eval_suite.sh \
    vggt "$VG" "--allow_flag_mismatch --allow_missing" "$OUT"

python eval/make_tables.py \
    --bench "$BENCH_ROOT" \
    --out "$BENCH_ROOT/tables"