#!/usr/bin/env bash
# Usage:
#   bash vpggt/scripts/eval_suite.sh ARCH CKPT [FLAGS] [OUT]
#
# EVAL_PART=main|robust|core|stress|all
# DRY_RUN=1 prints commands without running the evaluator.
# RUN_TEST=0 selects dev; RUN_TEST=1 selects final.
# NONE_ONLY=1 runs vision-only conditions.

set -euo pipefail
cd "$(dirname "$0")/../.."

export PYTHONUNBUFFERED=1

if (( $# < 2 || $# > 4 )); then
    echo "Usage: $0 ARCH CKPT [FLAGS] [OUT]" >&2
    exit 2
fi

ARCH=$1
CKPT=$2
FLAGS=${3:-}
OUT=${4:-outputs/bench_stage1_v35_r2/adhoc}

BASE=${BASE:-checkpoints/OmniVGGT.safetensors}
MANIFEST=${EVAL_MANIFEST:-configs/eval_stage1_domains.txt}
PART=${EVAL_PART:-main}
DRY_RUN=${DRY_RUN:-0}
NONE_ONLY=${NONE_ONLY:-0}
AMP=${AMP:-0}
WPS=${WINDOWS_PER_SCENE:-10}

case "$PART" in
    main|robust|core|stress|all) ;;
    *) echo "Invalid EVAL_PART=$PART" >&2; exit 2 ;;
esac

for value in "$DRY_RUN" "$NONE_ONLY" "$AMP"; do
    case "$value" in
        0|1) ;;
        *) echo "DRY_RUN/NONE_ONLY/AMP must be 0 or 1." >&2; exit 2 ;;
    esac
done

case "${RUN_TEST:-0}" in
    0) SCOPE=dev ;;
    1) SCOPE=final ;;
    *) echo "RUN_TEST must be 0 or 1." >&2; exit 2 ;;
esac

[[ "$WPS" =~ ^[1-9][0-9]*$ ]] || {
    echo "WINDOWS_PER_SCENE must be a positive integer." >&2
    exit 2
}

for file in "$CKPT" "$BASE" "$MANIFEST"; do
    [[ -f "$file" ]] || {
        echo "Missing file: $file" >&2
        exit 1
    }
done

echo "[suite] arch=$ARCH scope=$SCOPE part=$PART dry_run=$DRY_RUN"
echo "[suite] manifest=$(realpath "$MANIFEST")"

# Capture validated rows. A Python failure propagates through this assignment.
ROWS=$(
python -u - "$MANIFEST" "$SCOPE" "${MAX_SCENES:-}" <<'PY'
import math
import os
import re
import sys
from pathlib import Path

manifest, scope, max_arg = sys.argv[1:]
profiles = {
    "inertial_consumer", "inertial_handheld",
    "odometric_wheel", "em_tracker",
}

if max_arg and not re.fullmatch(r"[1-9][0-9]*", max_arg):
    raise SystemExit("MAX_SCENES must be a positive integer.")

parsed = []
seen_names = set()

for line_number, raw in enumerate(
    Path(manifest).read_text(encoding="utf-8-sig").splitlines(), 1
):
    text = raw.partition("#")[0].strip()
    if not text:
        continue

    fields = text.split()
    if len(fields) != 8:
        raise SystemExit(
            f"{manifest}:{line_number}: expected 8 fields, "
            f"got {len(fields)}\n"
            f"  content={raw!r}\n"
            "  format: role name root profile fps z_far has_imu png_divisor"
        )

    role, name, root, profile, fps, zfar, imu, divisor = fields
    prefix = f"{manifest}:{line_number}"

    if role not in {"dev", "final"}:
        raise SystemExit(f"{prefix}: invalid role={role}")
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]*", name):
        raise SystemExit(f"{prefix}: invalid dataset name={name}")
    if (role, name) in seen_names:
        raise SystemExit(f"{prefix}: duplicate role/name={role}/{name}")
    seen_names.add((role, name))

    if profile not in profiles:
        raise SystemExit(f"{prefix}: unreviewed noise profile={profile}")
    if imu not in {"0", "1"}:
        raise SystemExit(f"{prefix}: has_imu must be 0 or 1")

    try:
        fps_value = float(fps)
        zfar_value = float(zfar)
        if not math.isfinite(fps_value) or fps_value <= 0:
            raise ValueError("fps must be finite and positive")
        if not math.isfinite(zfar_value) or zfar_value < 0:
            raise ValueError("z_far must be finite and nonnegative")
        if divisor != "-":
            divisor_value = float(divisor)
            if not math.isfinite(divisor_value) or divisor_value <= 0:
                raise ValueError("PNG divisor must be finite and positive")
    except ValueError as exc:
        raise SystemExit(f"{prefix}: {exc}") from exc

    parsed.append(fields)

selected = [row for row in parsed if row[0] == scope]
if not selected:
    raise SystemExit(f"No {scope} rows in {manifest}")

output = []
for row in selected:
    role, name, root, *_ = row
    if not Path(root).is_dir():
        raise SystemExit(f"{name}: missing data root: {root}")

    print(f"[inventory] scanning {name}: {root}", file=sys.stderr, flush=True)

    count = 0
    physical_dirs = set()
    for directory, dirs, files in os.walk(root, followlinks=True):
        physical = os.path.realpath(directory)
        if physical in physical_dirs:
            raise SystemExit(f"Repeated directory or symlink cycle: {directory}")
        physical_dirs.add(physical)

        if any(filename.endswith("_cam.npz") for filename in files):
            count += 1
            dirs[:] = []

    if count == 0:
        raise SystemExit(f"{name}: no camera sequences under {root}")

    limit = min(int(max_arg), count) if max_arg else count
    output.append("\t".join(row + [str(count), str(limit)]))
    print(
        f"[manifest OK] {name}: available={count}, selected_max={limit}",
        file=sys.stderr,
        flush=True,
    )

print("\n".join(output))
PY
)

MODEL_FLAGS=()
if [[ -n "$FLAGS" ]]; then
    read -r -a MODEL_FLAGS <<< "$FLAGS"
fi

PRECISION_FLAGS=()
if [[ "$AMP" == "1" ]]; then
    PRECISION_FLAGS+=(--amp)
fi

MEDIA_FLAGS=()
if [[ "${WANDB_EVAL:-0}" == "1" ]]; then
    MEDIA_FLAGS+=(--wandb)
fi
if [[ "${SAVE_GLB:-0}" == "1" ]]; then
    MEDIA_FLAGS+=(--save_glb --visual_scenes "${VIS_SCENES:-1}")
fi

mkdir -p "$OUT"
COMMAND_LOG="$OUT/commands-${ARCH}-${SCOPE}-${PART}.log"
cp "$MANIFEST" "$OUT/manifest-${ARCH}-${SCOPE}-${PART}.txt"

NCALL=0

run() {
    local -a cmd=(
        python -u eval/eval_prior_pose.py
        --arch "$ARCH"
        --ckpt "$CKPT"
        --base_ckpt "$BASE"
        --tag "${TAG:-}"
        --out_dir "$OUT"
        --data_root "$DROOT"
        --data_name "$NAME"
        --split_role "$SCOPE"
        --frames 10
        --stride 3
        --windows_per_scene "$WPS"
        --max_scenes "$LIMIT"
        --fps "$FPS"
        --z_far "$ZF"
        --seed "${EVAL_SEED:-4242}"
        --depth_ratio 0
        --eval_depth
        --dump_iters
        "${DEPTH_FORMAT_FLAGS[@]}"
        "${MODEL_FLAGS[@]}"
        "${PRECISION_FLAGS[@]}"
        "${MEDIA_FLAGS[@]}"
        "$@"
    )

    NCALL=$((NCALL + 1))
    {
        printf 'CMD '
        printf '%q ' "${cmd[@]}"
        printf '\n'
    } | tee -a "$COMMAND_LOG"

    if [[ "$DRY_RUN" == "0" ]]; then
        "${cmd[@]}"
    fi
}

main_table() {
    run --prior none --ratios 1.0

    if [[ "$NONE_ONLY" == "1" ]]; then
        return 0
    fi

    local ratio
    for ratio in 0.3 0.5 0.7 1.0; do
        run --prior none --ratios 1.0 --depth_ratio "$ratio"
    done

    run --prior gt --ratios 0.3,0.5,0.7,1.0

    run --prior noisy --profile "$PROFILE" --level 1.0 \
        --ratios 0.3,0.5,0.7,1.0

    run --prior gt --ratios 1.0 --depth_ratio 1.0

    run --prior noisy --profile "$PROFILE" --level 1.0 \
        --ratios 1.0 --depth_ratio 1.0
}

robustness_table() {
    if [[ "$NONE_ONLY" == "1" ]]; then
        echo "[reference] reuse vision-only row from main."
        return 0
    fi

    local level
    for level in 0.5 2.0 4.0; do
        run --prior noisy --profile "$PROFILE" --level "$level" \
            --ratios 1.0
    done

    if [[ "$HAS_IMU" == "1" ]]; then
        run --prior imu --spec clean --ratios 1.0
        run --prior imu --spec mems_consumer --ratios 0.3,0.5,0.7,1.0
    fi
}

stress_table() {
    local spec frames stride

    for spec in "2 3" "10 1" "10 5" "24 3" "24 5"; do
        read -r frames stride <<< "$spec"

        run --frames "$frames" --stride "$stride" \
            --prior none --ratios 1.0

        if [[ "$NONE_ONLY" == "1" ]]; then
            continue
        fi

        run --frames "$frames" --stride "$stride" \
            --prior gt --ratios 1.0

        run --frames "$frames" --stride "$stride" \
            --prior noisy --profile "$PROFILE" --level 1.0 --ratios 1.0

        if [[ "$HAS_IMU" == "1" ]]; then
            run --frames "$frames" --stride "$stride" \
                --prior imu --spec mems_consumer --ratios 1.0
        fi
    done
}

while IFS=$'\t' read -r ROLE NAME DROOT PROFILE FPS ZF HAS_IMU PNG_DIV AVAILABLE LIMIT; do
    DEPTH_FORMAT_FLAGS=()
    if [[ "$PNG_DIV" != "-" ]]; then
        DEPTH_FORMAT_FLAGS=(--png_depth_divisor "$PNG_DIV")
    fi

    echo "== $NAME: available=$AVAILABLE max_scenes=$LIMIT windows_per_scene=$WPS"

    case "$PART" in
        main|core|all) main_table ;;
    esac
    case "$PART" in
        robust|core|all) robustness_table ;;
    esac
    case "$PART" in
        stress|all) stress_table ;;
    esac
done <<< "$ROWS"

if [[ "$DRY_RUN" == "1" ]]; then
    echo "[DRY-RUN complete] scheduled $NCALL Python calls; no inference performed."
else
    echo "[evaluation complete] arch=$ARCH part=$PART calls=$NCALL out=$OUT"
fi