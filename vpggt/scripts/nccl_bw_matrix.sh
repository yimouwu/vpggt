#!/usr/bin/env bash
set -u
D="$(cd "$(dirname "$0")" && pwd)"; source "$D/nccl_env.sh"
run() { L="$1"; shift; printf '── %-24s' "$L"
  env "$@" timeout 600 torchrun --nproc_per_node=8 --master_port=$((20000+RANDOM%10000)) \
    "$D/nccl_stress.py" 2>&1 | grep -E '^\[C-ramp' | awk '$2==25||$2==256{printf "%s MiB %s GB/s  ", $2, $7}'; echo; }
run "baseline(nth1,nsk1)"  NCCL_DUMMY=0
run "nth4 nsk4"            NCCL_SOCKET_NTHREADS=4 NCCL_NSOCKS_PERTHREAD=4
run "nth8 nsk4"            NCCL_SOCKET_NTHREADS=8 NCCL_NSOCKS_PERTHREAD=4
run "nth4 nsk8"            NCCL_SOCKET_NTHREADS=4 NCCL_NSOCKS_PERTHREAD=8
run "nth4 nsk4 +buf8M"     NCCL_SOCKET_NTHREADS=4 NCCL_NSOCKS_PERTHREAD=4 NCCL_BUFFSIZE=8388608
run "nth4 nsk4 +maxch8"    NCCL_SOCKET_NTHREADS=4 NCCL_NSOCKS_PERTHREAD=4 NCCL_MAX_NCHANNELS=8