#!/usr/bin/env bash
# ======================================================
# VPGGT Stage-1 Training Launcher
# Stage-1 candidates: C1 and C2.
# ======================================================
#
# Stage-1 C1/C2 launcher.
#
# Training + full evaluation:
#   CUDA_VISIBLE_DEVICES=0,1 NG=2 bash vpggt/scripts/run_abl.sh C1
#
# Smoke:
#   CUDA_VISIBLE_DEVICES=0,1 NG=2 SMOKE=1 \
#       bash vpggt/scripts/run_abl.sh C1
#
# Training only:
#   DO_EVAL=0 bash vpggt/scripts/run_abl.sh C1
#
# Evaluate existing epoch checkpoints without training:
#   CUDA_VISIBLE_DEVICES=0 EVAL_ONLY=1 \
#       bash vpggt/scripts/run_abl.sh C1
#
# EVAL_EPOCHS=last|all
# EVAL_PART=main|robust|core|stress|all
#
# Epoch count and output directory are read from the Python config.

set -euo pipefail
cd "$(dirname "$0")/../.."

export PYTHONUNBUFFERED=1

if (( $# != 1 )); then
    echo "Usage: $0 C1|C2" >&2
    exit 2
fi

C=$1
NG=${NG:-2}
SMOKE=${SMOKE:-0}
DO_EVAL=${DO_EVAL:-1}
EVAL_ONLY=${EVAL_ONLY:-0}
EVAL_EPOCHS=${EVAL_EPOCHS:-last}
PART=${EVAL_PART:-main}
BENCH_ROOT=${BENCH_ROOT:-outputs/bench_stage1_upstream_r4}

[[ "$NG" =~ ^[1-9][0-9]*$ ]] || {
    echo "NG must be a positive integer." >&2
    exit 2
}

for VALUE in "$SMOKE" "$DO_EVAL" "$EVAL_ONLY"; do
    case "$VALUE" in
        0|1) ;;
        *) echo "SMOKE/DO_EVAL/EVAL_ONLY must be 0 or 1." >&2; exit 2 ;;
    esac
done

case "$EVAL_EPOCHS" in
    last|all) ;;
    *) echo "EVAL_EPOCHS must be last or all." >&2; exit 2 ;;
esac

case "$PART" in
    main|robust|core|stress|all) ;;
    *) echo "Invalid EVAL_PART=$PART" >&2; exit 2 ;;
esac

if [[ "$SMOKE" == "1" && "$EVAL_ONLY" == "1" ]]; then
    echo "EVAL_ONLY is for saved formal epoch checkpoints, not smoke." >&2
    exit 2
fi

if [[ "$EVAL_ONLY" == "1" ]]; then
    DO_EVAL=1
fi

case "$C" in
    C1)
        CFG=configs/abl_C1_omnivggt_noisy.py
        ARCH=omnivggt
        FLAGS=""
        ;;
    C2)
        CFG=configs/abl_C2_prc_full.py
        ARCH=A1
        FLAGS="--use_prior_init"
        ;;
    *)
        echo "Only C1 and C2 are enabled." >&2
        exit 2
        ;;
esac

if [[ "$SMOKE" == "1" ]]; then
    CFG="configs/smoke_${C}.py"
fi

[[ -f "$CFG" ]] || {
    echo "Missing config: $CFG" >&2
    exit 1
}

CFG_INFO=$(
python - "$CFG" "$C" "$SMOKE" "$EVAL_ONLY" "$DO_EVAL" <<'PY'
import runpy
import sys
from pathlib import Path

path, candidate, smoke, eval_only, do_eval = sys.argv[1:]
cfg = runpy.run_path(path)

epochs = cfg.get("num_train_epochs")
if not isinstance(epochs, int) or epochs < 1:
    raise SystemExit("num_train_epochs must be a positive integer")

expected_prc = candidate == "C2"
if bool(cfg.get("use_prior_init", False)) != expected_prc:
    raise SystemExit(f"{candidate}: unexpected use_prior_init")

exp_name = cfg["exp_name"]
save_dir = Path(cfg["output_dir"]) / exp_name

if (
    eval_only == "0"
    and (save_dir / "vpggt_meta.json").exists()
    and not cfg.get("resume_model_path")
):
    raise SystemExit(
        f"Existing run metadata: {save_dir}\n"
        "Choose a new exp_name or configure a compatible resume. "
        "Refusing to silently overwrite this run."
    )

if smoke == "1":
    limit = cfg.get("max_steps")
    if not isinstance(limit, int) or limit < 1:
        raise SystemExit("Smoke requires a positive integer max_steps")
    if not cfg.get("save_final_checkpoint", True):
        raise SystemExit("Smoke requires save_final_checkpoint=True")
elif do_eval == "1":
    if cfg.get("max_steps") is not None:
        raise SystemExit(
            "Automatic epoch evaluation requires max_steps=None. "
            "For step-limited runs, evaluate final_checkpoint explicitly."
        )
    if not cfg.get("save_each_epoch", True):
        raise SystemExit("Epoch evaluation requires save_each_epoch=True")

print(exp_name)
print(save_dir)
print(epochs)
PY
)

mapfile -t CFG_VALUES <<< "$CFG_INFO"
EXP=${CFG_VALUES[0]}
SAVE_DIR=${CFG_VALUES[1]}
NUM_EPOCHS=${CFG_VALUES[2]}

if [[ -n "${EPOCH:-}" && "$EPOCH" != "$NUM_EPOCHS" ]]; then
    echo "EPOCH=$EPOCH differs from config num_train_epochs=$NUM_EPOCHS." >&2
    echo "Change the Python config to change training duration." >&2
    exit 2
fi

mkdir -p outputs/logs
STAMP=$(date +%Y%m%d_%H%M%S)

echo "[run] candidate=$C arch=$ARCH"
echo "[run] config=$CFG"
echo "[run] epochs=$NUM_EPOCHS save_dir=$SAVE_DIR"
echo "[run] GPUs=$NG smoke=$SMOKE eval_only=$EVAL_ONLY do_eval=$DO_EVAL"

if [[ "$EVAL_ONLY" == "0" ]]; then
    LOG="outputs/logs/${EXP}_${STAMP}.log"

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
fi

VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-0}
EVAL_GPU=${VISIBLE_DEVICES%%,*}

if [[ "$SMOKE" == "1" ]]; then
    CK_DIR="$SAVE_DIR/final_checkpoint"

    for FILE in model.safetensors train_state.json vpggt_meta.json; do
        [[ -f "$CK_DIR/$FILE" ]] || {
            echo "Missing smoke artifact: $CK_DIR/$FILE" >&2
            exit 1
        }
    done

    echo "[smoke] Training and checkpoint saving finished: $CK_DIR"

    if [[ "$DO_EVAL" == "1" ]]; then
        OUT="$BENCH_ROOT/smoke/$EXP"

        [[ ! -e "$OUT" ]] || {
            echo "Evaluation output already exists: $OUT" >&2
            echo "Choose a new BENCH_ROOT for a fresh evaluation." >&2
            exit 1
        }

        echo "[smoke] Checkpoint reload check; not a benchmark."

        CUDA_VISIBLE_DEVICES="$EVAL_GPU" \
        DRY_RUN=0 RUN_TEST=0 \
        EVAL_PART=main NONE_ONLY=1 \
        WINDOWS_PER_SCENE=1 MAX_SCENES=1 \
        AMP=0 WANDB_EVAL=0 SAVE_GLB=0 \
        TAG="$C smoke checkpoint reload; not benchmark" \
            bash vpggt/scripts/eval_suite.sh \
            "$ARCH" "$CK_DIR/model.safetensors" "$FLAGS" "$OUT" \
            2>&1 | tee "outputs/logs/${EXP}-reload_${STAMP}.log"
    fi

    echo "[smoke complete]"
    exit 0
fi

if [[ "$DO_EVAL" == "0" ]]; then
    echo "[training complete] Checkpoints retained in $SAVE_DIR"
    echo "[training complete] Run again with EVAL_ONLY=1 for evaluation."
    exit 0
fi

# Full evaluation must not inherit an old scene-limit setting.
unset MAX_SCENES

START_EPOCH=$NUM_EPOCHS
if [[ "$EVAL_EPOCHS" == "all" ]]; then
    START_EPOCH=1
fi

for (( EP=START_EPOCH; EP<=NUM_EPOCHS; EP++ )); do
    CK="$SAVE_DIR/checkpoint-epoch-${EP}/model.safetensors"
    OUT="$BENCH_ROOT/$PART/$C/epoch-${EP}"

    [[ -f "$CK" ]] || {
        echo "Missing epoch checkpoint: $CK" >&2
        exit 1
    }

    [[ ! -e "$OUT" ]] || {
        echo "Evaluation output already exists: $OUT" >&2
        echo "Choose a new BENCH_ROOT for a fresh evaluation." >&2
        exit 1
    }

    EVAL_LOG="outputs/logs/${EXP}-epoch${EP}-${PART}_${STAMP}.log"

    echo "[eval] checkpoint=$CK"
    echo "[eval] part=$PART all sequences; 10 windows per sequence"
    echo "[eval] output=$OUT"

    CUDA_VISIBLE_DEVICES="$EVAL_GPU" \
    DRY_RUN=0 RUN_TEST=0 NONE_ONLY=0 \
    EVAL_PART="$PART" WINDOWS_PER_SCENE=10 \
    AMP=0 \
    WANDB_EVAL="${WANDB_EVAL:-0}" \
    SAVE_GLB="${SAVE_GLB:-0}" \
    TAG="$C trained; epoch=$EP; $PART" \
        bash vpggt/scripts/eval_suite.sh \
        "$ARCH" "$CK" "$FLAGS" "$OUT" \
        2>&1 | tee "$EVAL_LOG"
done

echo "[complete] Evaluation finished."
echo "[results] $BENCH_ROOT/$PART/$C"