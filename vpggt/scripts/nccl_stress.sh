#!/usr/bin/env bash
set -u
D="$(cd "$(dirname "$0")" && pwd)"
[ -f "$D/nccl_env.sh" ] || { echo "FATAL: $D/nccl_env.sh missing"; exit 1; }
source "$D/nccl_env.sh"
export NCCL_DEBUG=WARN
python - <<'PY' || exit 1
import os, sys
need = ["NCCL_P2P_DISABLE","NCCL_IB_DISABLE","NCCL_CUMEM_ENABLE","NCCL_CUMEM_HOST_ENABLE","NCCL_PROTO","NCCL_SHM_DISABLE"]
miss = [k for k in need if os.environ.get(k) is None]
print("FATAL: env not propagated:", miss) if miss else print("[ok] env present")
sys.exit(1 if miss else 0)
PY
echo "── shm/topo ──"; df -h /dev/shm; nvidia-smi topo -m | head -12; nvidia-smi | head -4
echo "── flakiness of the ladder rung (3x, exact original command) ──"
for i in 1 2 3; do
  timeout 180 torchrun --nproc_per_node=8 /tmp/nccl_test.py >/tmp/f$i.log 2>&1
  echo "  run$i OK-count=$(grep -c ' OK' /tmp/f$i.log)"
done
echo "── stress at world size 2 / 4 / 8 ──"
for N in 2 4 8; do
  echo "=== world=$N ==="
  timeout 900 torchrun --nproc_per_node=$N "$D/nccl_stress.py" 2>&1 | grep -E '^\[|FAILED|error' | tail -20
done