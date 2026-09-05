#!/usr/bin/env bash
# Archive rounds 0-3 (process records) and free space. Nothing under _legacy is ever cited in the paper.
set -euo pipefail; cd "$(dirname "$0")/../.."
L=outputs/_legacy_round0-3; mkdir -p $L
mv outputs/eval $L/eval 2>/dev/null || true
mv outputs/figures/kappa_split $L/kappa_split 2>/dev/null || true
mv outputs/logs $L/logs 2>/dev/null || true; mkdir -p outputs/logs
rm -rf outputs/smoke-* outputs/probe-prior-residual-connection          # void semantics (ADR-51)
for p in probe-anchor-v2 probe-dense-adaptive-injection probe-gate probe-gate-innov; do
  find outputs/$p -maxdepth 1 -type d -name 'checkpoint-[0-9]*-*' -exec rm -rf {} +   # intermediate states
done
# KEEP: probe-*/checkpoint-epoch-*, outputs/imu_* , prior_stats_*, figures/imu_*, visualizer/, glb/
du -sh outputs/* | sort -h | tail -12