#!/usr/bin/env bash
# Fixed development monitor for an explicitly supplied checkpoint.
#
# Usage:
#   bash vpggt/scripts/eval_monitor.sh ARCH CKPT FLAGS OUT
#
# FLAGS may be an empty string.
# All available sequence directories, one window per directory.
# Five conditions: none, GT 50/100%, noisy level=1 50/100%.

set -euo pipefail
cd "$(dirname "$0")/../.."

if (( $# != 4 )); then
    echo "Usage: $0 ARCH CKPT FLAGS OUT" >&2
    exit 2
fi

# This monitor deliberately covers every available sequence.
# A leftover MAX_SCENES from an execution check must not truncate it.
unset MAX_SCENES

export PYTHONUNBUFFERED=1
export RUN_TEST=0
export EVAL_PART=monitor
export WINDOWS_PER_SCENE=1
export NONE_ONLY=0

export AMP="${AMP:-0}"
export WANDB_EVAL=0
export SAVE_GLB=0

echo "[monitor] arch=$1 checkpoint=$2"
echo "[monitor] all sequences; one window each; five conditions"
echo "[monitor] output=$4"

exec bash vpggt/scripts/eval_suite.sh "$1" "$2" "$3" "$4"