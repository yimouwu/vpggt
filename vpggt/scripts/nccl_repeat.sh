#!/usr/bin/env bash
set -u
D="$(cd "$(dirname "$0")" && pwd)"; source "$D/nccl_env.sh"
N=${1:-8}; P=0
for i in $(seq 1 8); do
  timeout 300 torchrun --nproc_per_node=$N --master_port=$((20000+RANDOM%10000)) \
    "$D/nccl_stress.py" >/tmp/rep$i.log 2>&1
  if grep -q '\[done\]' /tmp/rep$i.log; then P=$((P+1)); echo "  run$i PASS"
  else echo "  run$i FAIL"; grep -E 'Error|error|Abort|WRONG' /tmp/rep$i.log | head -3; fi
done
echo "RELIABILITY: $P/8 at world=$N"