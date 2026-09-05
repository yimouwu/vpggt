#!/usr/bin/env bash
# Problem-stage evaluation: official weights only, zero training. Output: outputs/bench/problem
set -euo pipefail; cd "$(dirname "$0")/../.."
OUT=outputs/bench/problem
TAG="OmniVGGT official release, zero training" bash vpggt/scripts/eval_suite.sh omnivggt checkpoints/OmniVGGT.safetensors "" $OUT
TAG="PRC anchor on official weights, zero training" bash vpggt/scripts/eval_suite.sh A1 checkpoints/OmniVGGT.safetensors "--use_prior_init" $OUT
BASE=checkpoints/VGGT-1B.pt TAG="VGGT-1B pure vision (omni adapters absent -> injection identically zero)" \
  bash vpggt/scripts/eval_suite.sh vggt checkpoints/VGGT-1B.pt "--allow_flag_mismatch" $OUT
python eval/make_tables.py --bench outputs/bench --out outputs/bench/tables