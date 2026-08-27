#!/usr/bin/env bash
# Auto-ladder: find the first combo that makes 8-rank all_reduce pass.
set -u
cat > /tmp/nccl_test.py <<'PY'
import torch, torch.distributed as dist
dist.init_process_group("nccl")
r = dist.get_rank(); torch.cuda.set_device(r)
x = torch.ones(1024,1024, device="cuda")*(r+1)
dist.all_reduce(x); torch.cuda.synchronize()
print(f"rank {r}: {x[0,0].item()} OK", flush=True)
dist.destroy_process_group()
PY
run() { L="$1"; shift
  echo "── $L"
  env OMP_NUM_THREADS=8 NCCL_P2P_DISABLE=1 NCCL_IB_DISABLE=1 "$@" \
    timeout 180 torchrun --nproc_per_node=8 /tmp/nccl_test.py >/tmp/l.log 2>&1
  if [ "$(grep -c ' OK' /tmp/l.log)" = "8" ]; then
    echo ""; echo ">>> PASS [$L] — put these in stage scripts:"
    echo ">>> export NCCL_P2P_DISABLE=1 NCCL_IB_DISABLE=1 $*"; exit 0
  else echo "    fail; tail:"; tail -2 /tmp/l.log; fi
}
run "L1 cuMem off"        NCCL_CUMEM_ENABLE=0 NCCL_CUMEM_HOST_ENABLE=0
run "L2 +Simple/Ring"     NCCL_CUMEM_ENABLE=0 NCCL_CUMEM_HOST_ENABLE=0 NCCL_PROTO=Simple NCCL_ALGO=Ring
run "L3 +SHM off(socket)" NCCL_CUMEM_ENABLE=0 NCCL_CUMEM_HOST_ENABLE=0 NCCL_PROTO=Simple NCCL_SHM_DISABLE=1

echo "── L4: upgrade NCCL runtime itself (independent pip pkg, reversible)"
python - <<'PY'
import torch; print("before:", torch.__version__, torch.version.cuda, torch.cuda.nccl.version())
PY
pip install -U nvidia-nccl-cu12
python - <<'PY'
import torch; print("after :", torch.__version__, torch.version.cuda, torch.cuda.nccl.version())
PY
run "L4 new NCCL, plain"  
run "L5 new NCCL + cuMem off" NCCL_CUMEM_ENABLE=0 NCCL_CUMEM_HOST_ENABLE=0
run "L6 new NCCL + Simple/SHMoff" NCCL_CUMEM_ENABLE=0 NCCL_CUMEM_HOST_ENABLE=0 NCCL_PROTO=Simple NCCL_SHM_DISABLE=1

echo "ALL NCCL RUNGS FAILED — collect diagnostics bundle:"
nvidia-smi | head -4; df -h /dev/shm; nvidia-smi topo -m | head -12
cat > /tmp/gloo_test.py <<'PY'
import torch, torch.distributed as dist
dist.init_process_group("gloo")
r = dist.get_rank(); x = torch.ones(8)*(r+1); dist.all_reduce(x)
print(f"rank {r}: {x[0].item()} OK-gloo", flush=True)
PY
torchrun --nproc_per_node=8 /tmp/gloo_test.py
env OMP_NUM_THREADS=8 NCCL_P2P_DISABLE=1 NCCL_IB_DISABLE=1 NCCL_DEBUG=INFO NCCL_DEBUG_SUBSYS=INIT,ENV \
  timeout 180 torchrun --nproc_per_node=2 /tmp/nccl_test.py 2>&1 | tail -50