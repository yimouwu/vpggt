#!/usr/bin/env bash
# ======================================================
# VPGGT Stage-1 Training Launcher
# ======================================================
#
# Usage:
#   NG=1 SMOKE=1 bash vpggt/scripts/run_abl.sh C2
#   NG=2 bash vpggt/scripts/run_abl.sh C2
#
# EVAL_EPOCHS=all evaluates every saved epoch after training.
# Earlier epochs are stored outside the final benchmark directory.

set -euo pipefail
cd "$(dirname "$0")/../.."

# == Launch Configuration ==
C=$1
NG=${NG:-2}
EPOCH=${EPOCH:-2}
SMOKE=${SMOKE:-0}
EVAL_EPOCHS=${EVAL_EPOCHS:-last}
BENCH_ROOT=${BENCH_ROOT:-outputs/bench}  # [LOG]

declare -A CFG=(
    [C0]=configs/abl_C0_clean_control.py
    [C1]=configs/abl_C1_omnivggt_noisy.py
    [C2]=configs/abl_C2_prc_full.py
    [C2k2]=configs/abl_C2k2_prc_K2.py
)

declare -A EXP=(
    [C0]=abl-C0-clean-control
    [C1]=abl-C1-omnivggt-noisy
    [C2]=abl-C2-prc-full
    [C2k2]=abl-C2k2-prc-K2
)

declare -A FLG=(
    [C0]=""
    [C1]=""
    [C2]="--use_prior_init"
    [C2k2]="--use_prior_init --num_iterations 2"
)

CFGX=${CFG[$C]}
if [ "$SMOKE" = "1" ]; then
    CFGX=configs/smoke_${C}.py
fi

mkdir -p outputs/logs

SUFFIX=""
if [ "$SMOKE" = "1" ]; then
    SUFFIX="-smoke"
fi
LOG="outputs/logs/${EXP[$C]}${SUFFIX}_$(date +%Y%m%d_%H%M%S).log"

echo "Training $C with $NG GPU(s)"
echo "Config: $CFGX"
echo "Log: $LOG"

# == Training ==
if [ "$NG" = "1" ]; then
    python -u train_vpggt.py --config "$CFGX" 2>&1 | tee "$LOG"
elif [ "$NG" = "2" ]; then
    accelerate launch \
        --multi_gpu \
        --num_processes 2 \
        --num_machines 1 \
        --mixed_precision bf16 \
        train_vpggt.py --config "$CFGX" 2>&1 | tee "$LOG"
else
    echo "This launcher supports NG=1 or NG=2."
    exit 1
fi

if [ "$SMOKE" = "1" ]; then
    echo "Smoke test finished. Inspect the full log and local GLB."
    exit 0
fi

# == Checkpoint Evaluation ==
START_EPOCH=$EPOCH
if [ "$EVAL_EPOCHS" = "all" ]; then
    START_EPOCH=1
fi

VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-0}

for (( EP=START_EPOCH; EP<=EPOCH; EP++ )); do
    CK="outputs/${EXP[$C]}/checkpoint-epoch-${EP}/model.safetensors"
    if [ ! -f "$CK" ]; then
        echo "Missing checkpoint: $CK"
        exit 1
    fi

    OUT="$BENCH_ROOT/abl"
    if [ "$EP" -ne "$EPOCH" ]; then
        OUT="$BENCH_ROOT/../epoch_evaluations/${EXP[$C]}/epoch-${EP}"
    fi

    EVAL_LOG="outputs/logs/${EXP[$C]}-epoch${EP}-eval_$(date +%Y%m%d_%H%M%S).log"

    echo "Evaluating $C epoch $EP"
    echo "Checkpoint: $CK"
    echo "Output: $OUT"
    echo "Log: $EVAL_LOG"

    CUDA_VISIBLE_DEVICES="${VISIBLE_DEVICES%%,*}" \
    TAG="$C epoch${EP}" \
        bash vpggt/scripts/eval_suite.sh \
        "$C" "$CK" "${FLG[$C]}" "$OUT" \
        2>&1 | tee "$EVAL_LOG"
done

echo "Training and evaluation finished."
echo "Build joint tables after selecting the intended checkpoints."