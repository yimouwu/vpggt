# scripts/nccl_env.sh — validated 2026-08-25 via nccl_ladder.sh (L3 PASS)
export NCCL_P2P_DISABLE=1
export NCCL_IB_DISABLE=1
export NCCL_CUMEM_ENABLE=0
export NCCL_CUMEM_HOST_ENABLE=0
export NCCL_PROTO=Simple
export NCCL_SHM_DISABLE=1
export OMP_NUM_THREADS=8
export NUMEXPR_MAX_THREADS=64