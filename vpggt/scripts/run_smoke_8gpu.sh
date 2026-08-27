#!/usr/bin/env bash   # vpggt/scripts/run_smoke_8gpu.sh
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/../.." && pwd)"; cd "$ROOT"
source vpggt/scripts/nccl_env.sh
mkdir -p outputs/logs
echo "── pre-flight: reentrant checkpointing + DDP(find_unused) is a known conflict"
grep -rn "utils.checkpoint\|checkpoint(" vpggt/models vpggt/layers 2>/dev/null | grep -v use_reentrant | head
NG=${NG:-8}; PORT=$((20000+RANDOM%10000))
for C in smoke_ddp smoke_full_ddp; do
  echo "═══ $C on $NG GPUs ═══"
  accelerate launch --multi_gpu --num_processes $NG --main_process_port $PORT --mixed_precision bf16 \
    train_vpggt.py --config configs/$C.py 2>&1 | tee outputs/logs/$C.log
  echo "── verdict for $C ──"
  grep -E "TOTAL optimizer steps|warmup_steps .* -> |Group [0-9]+ \(|img/s|gauge_s|Checkpoint saved|Epoch 1 completed" \
    outputs/logs/$C.log | tail -25
  ls -d outputs/${C/_/-}/checkpoint* 2>/dev/null || ls -d outputs/*/checkpoint* | tail -3
  PORT=$((PORT+1))
done