launch_job() {
  local gpu="$1" name="$2" py="$3"
  shift 3

  rm -f "$BENCH/logs/$name.exit"

  (
    set -euo pipefail
    trap 'rc=$?; printf "%s\n" "$rc" > "$BENCH/logs/$name.exit"; exit "$rc"' EXIT
    export CUDA_VISIBLE_DEVICES="$gpu"

    echo "[START] $(date -Is) GPU=$gpu JOB=$name"
    echo "[OUTPUT] $BENCH/$name"

    "$py" -u "$SCRIPT" \
      --manifest "$MANIFEST" \
      --frames 10 --stride 3 --windows_per_scene 5 \
      --save_predictions --smoke \
      --out "$BENCH/smoke_$name" "$@"

    "$py" -u "$SCRIPT" \
      --manifest "$MANIFEST" \
      --frames 10 --stride 3 --windows_per_scene 5 \
      --save_predictions \
      --out "$BENCH/$name" "$@"

    "$EVAL_PY" - "$BENCH/$name" <<'PY'
import json, sys
from pathlib import Path
p = Path(sys.argv[1])
coverage = json.loads((p / "coverage.json").read_text())
rows = json.loads((p / "summary.json").read_text())
assert coverage["status"] == "complete"
assert rows and all(r["status"] == "complete" and not r["smoke"] for r in rows)
assert {r["condition"] for r in rows} == set(coverage["conditions"])
print("[VERIFIED COMPLETE]", p, "conditions=", len(rows))
PY
  ) > "$BENCH/logs/$name.log" 2>&1 &

  printf 'PID=%s GPU=%s JOB=%s\n' "$!" "$gpu" "$name" \
    | tee -a "$BENCH/logs/pids.txt"
}
