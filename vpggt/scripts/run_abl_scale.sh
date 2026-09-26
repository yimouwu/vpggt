#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "${BASH_SOURCE[0]}")/../.."

case "${SMOKE:-0}" in
    0)
        CFG=configs/abl_scale.py
        MODE=train
        ;;
    1)
        CFG=configs/smoke_SCALE.py
        MODE=smoke
        ;;
    *)
        echo "SMOKE must be 0 or 1" >&2
        exit 2
        ;;
esac
NG=${NG:-4}

export VPGGT_SCALE_TAG="${VPGGT_SCALE_TAG:-$(date +%Y%m%d-%H%M%S)}"
export PYTHONUNBUFFERED=1

SAVE_DIR="$(python - "$CFG" <<'PY'
import os
import runpy
import sys

cfg = runpy.run_path(sys.argv[1])
print(os.path.join(cfg["output_dir"], cfg["exp_name"]))
PY
)"

if [[ -e "$SAVE_DIR" ]]; then
    echo "Refusing to overwrite existing output: $SAVE_DIR" >&2
    echo "Use a new VPGGT_SCALE_TAG." >&2
    exit 1
fi

mkdir -p outputs/logs
LOG="outputs/logs/scale-${MODE}-${VPGGT_SCALE_TAG}.log"

echo "[SCALE] config=$CFG GPUs=$NG save_dir=$SAVE_DIR"
echo "[SCALE] log=$LOG"

if [[ "$NG" == "1" ]]; then
    python -u train_vpggt.py --config "$CFG" \
        2>&1 | tee "$LOG"
else
    accelerate launch \
        --multi_gpu \
        --num_processes "$NG" \
        --num_machines 1 \
        --mixed_precision bf16 \
        --num_cpu_threads_per_process "${CPU_THREADS_PER_RANK:-1}" \
        --main_process_port "${MAIN_PROCESS_PORT:-29500}" \
        train_vpggt.py --config "$CFG" \
        2>&1 | tee "$LOG"
fi

test -f "$SAVE_DIR/final_checkpoint/model.safetensors"

echo "[SCALE $MODE complete] $SAVE_DIR"