#!/usr/bin/env bash
# [v3.4] MOVE (never delete) round-0..3 artifacts into eval/_legacy/<stamp>/ (gitignored). DRY=1 for a dry run.
# Run BEFORE adding the v3.4 files (it moves configs/smoke_*.py of the old rounds).
set -uo pipefail; cd "$(dirname "$0")/../.."
STAMP=$(date +%Y%m%d_%H%M%S); L=eval/_legacy/$STAMP
mv_() { [ -e "$1" ] || return 0; d=$L/$(dirname "$1"); if [ "${DRY:-0}" = 1 ]; then echo "would move $1 -> $d/"; else mkdir -p "$d" && mv "$1" "$d/" && echo "moved $1 -> $d/"; fi; }
for f in configs/probe_*.py configs/smoke_*.py configs/abl_C2f*.py configs/abl_C3*.py configs/abl_C4*.py configs/abl_S_*.py \
         vpggt/scripts/nccl_env.sh vpggt/scripts/cleanup_outputs.sh vpggt/scripts/cleanup_repo.sh vpggt/scripts/wandb_log_tables.py \
         vpggt/vpggt/heads/scale_head.py; do mv_ "$f"; done
for d in outputs/eval outputs/figures/kappa_split outputs/logs outputs/smoke-* outputs/probe-*; do mv_ "$d"; done
mkdir -p outputs/logs
grep -qx "eval/_legacy/" .gitignore 2>/dev/null || echo "eval/_legacy/" >> .gitignore
[ "${DRY:-0}" = 1 ] || git rm -r -q --cached eval/_legacy 2>/dev/null || true
echo "legacy -> $L (on disk, ignored by git, never uploaded to W&B)"