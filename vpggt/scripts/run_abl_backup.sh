#!/usr/bin/env bash
# ======================================================
# VPGGT Stage-1 Training Launcher
# Stage-1 candidates: C1 and C2.
# ======================================================
#
# Usage:
#   NG=1 SMOKE=1 bash vpggt/scripts/run_abl.sh C2
#   NG=2 bash vpggt/scripts/run_abl.sh C1
#
# EVAL_EPOCHS=last: evaluate the final configured epoch.
# EVAL_EPOCHS=all : after training, evaluate every saved epoch.
# This is not online validation inside the training loop.

set -euo pipefail
cd "$(dirname "$0")/../.."

if (( $# != 1 )); then
    echo "Usage: $0 C1|C2" >&2
    exit 2
fi

C=$1
NG=${NG:-2}
EPOCH=${EPOCH:-2}
SMOKE=${SMOKE:-0}
EVAL_EPOCHS=${EVAL_EPOCHS:-last}
BENCH_ROOT=${BENCH_ROOT:-outputs/bench_stage1_r1}

case "$C" in
    C1)
        CFG=configs/abl_C1_omnivggt_noisy.py
        EXP=abl-C1-omnivggt-noisy
        FLAGS=""
        ;;
    C2)
        CFG=configs/abl_C2_prc_full.py
        EXP=abl-C2-prc-full
        FLAGS="--use_prior_init"
        ;;
    *)
        echo "Only C1 and C2 are enabled in this round." >&2
        echo "C0 and C2k2 are not scheduled." >&2
        exit 2
        ;;
esac

case "$NG" in
    1|2) ;;
    *) echo "NG must be 1 or 2." >&2; exit 2 ;;
esac

case "$SMOKE" in
    0|1) ;;
    *) echo "SMOKE must be 0 or 1." >&2; exit 2 ;;
esac

case "$EVAL_EPOCHS" in
    last|all) ;;
    *) echo "EVAL_EPOCHS must be last or all." >&2; exit 2 ;;
esac

[[ "$EPOCH" =~ ^[1-9][0-9]*$ ]] || {
    echo "EPOCH must be a positive integer." >&2
    exit 2
}

CFGX=$CFG
SUFFIX=""

if [[ "$SMOKE" == "1" ]]; then
    CFGX="configs/smoke_${C}.py"
    SUFFIX="-smoke"
fi

[[ -f "$CFGX" ]] || {
    echo "Missing config: $CFGX" >&2
    exit 1
}

mkdir -p outputs/logs

LOG="outputs/logs/${EXP}${SUFFIX}_$(date +%Y%m%d_%H%M%S).log"

echo "Training $C with $NG GPU(s)"
echo "Config: $CFGX"
echo "Log: $LOG"

if [[ "$NG" == "1" ]]; then
    python -u train_vpggt.py --config "$CFGX" \
        2>&1 | tee "$LOG"
else
    accelerate launch \
        --multi_gpu \
        --num_processes 2 \
        --num_machines 1 \
        --mixed_precision bf16 \
        --num_cpu_threads_per_process 1 \
        train_vpggt.py --config "$CFGX" \
        2>&1 | tee "$LOG"
fi

if [[ "$SMOKE" == "1" ]]; then
    echo "Smoke finished. Inspect the complete log and configured artifacts."
    exit 0
fi

# EPOCH selects checkpoint names for evaluation.
# It must match num_train_epochs in the training config.
START_EPOCH=$EPOCH
if [[ "$EVAL_EPOCHS" == "all" ]]; then
    START_EPOCH=1
fi

VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-0}
ROUND=$(basename "$BENCH_ROOT")

for (( EP=START_EPOCH; EP<=EPOCH; EP++ )); do
    CK="outputs/${EXP}/checkpoint-epoch-${EP}/model.safetensors"

    [[ -f "$CK" ]] || {
        echo "Missing checkpoint: $CK" >&2
        exit 1
    }

    OUT="$BENCH_ROOT/abl"
    if [[ "$EP" -ne "$EPOCH" ]]; then
        OUT="outputs/epoch_evaluations/${ROUND}/${EXP}/epoch-${EP}"
    fi

    EVAL_LOG="outputs/logs/${EXP}-epoch${EP}-eval_$(date +%Y%m%d_%H%M%S).log"

    echo "Evaluating $C epoch $EP"
    echo "Checkpoint: $CK"
    echo "Output: $OUT"
    echo "Log: $EVAL_LOG"

    CUDA_VISIBLE_DEVICES="${VISIBLE_DEVICES%%,*}" \
    RUN_TEST=0 \
    NONE_ONLY=0 \
    EVAL_PART="${EVAL_PART:-core}" \
    TAG="$C epoch${EP}" \
        bash vpggt/scripts/eval_suite.sh \
        "$C" "$CK" "$FLAGS" "$OUT" \
        2>&1 | tee "$EVAL_LOG"
done

python eval/make_tables.py \
    --bench "$BENCH_ROOT" \
    --out "$BENCH_ROOT/tables"

echo "Training and development evaluation finished."