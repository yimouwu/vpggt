#!/usr/bin/env bash
# Problem-stage evaluation: released weights only, zero training. Runs on ONE GPU; do not overlap with 2-GPU training.
set -euo pipefail; cd "$(dirname "$0")/../.."
OUT=outputs/bench/problem; VG=checkpoints/VGGT-1B/model.pt
[ -f $VG ] || python -c "from huggingface_hub import hf_hub_download as d; d('facebook/VGGT-1B','model.pt',local_dir='checkpoints/VGGT-1B')"
TAG="OmniVGGT released, zero training" bash vpggt/scripts/eval_suite.sh omnivggt checkpoints/OmniVGGT.safetensors "" $OUT
TAG="PRC on released weights, zero training" bash vpggt/scripts/eval_suite.sh A1 checkpoints/OmniVGGT.safetensors "--use_prior_init" $OUT
NONE_ONLY=1 BASE=$VG TAG="VGGT-1B, vision only (none rows)" bash vpggt/scripts/eval_suite.sh vggt $VG "--allow_flag_mismatch --allow_missing" $OUT
python eval/make_tables.py --bench outputs/bench --out outputs/bench/tables