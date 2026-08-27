#!/usr/bin/env bash
# VPGGT probe training + post-probe evals.
# PRECONDITIONS: run_evals.sh results read; TUM noisy regen sealed (>=60).
set -e
export OMP_NUM_THREADS=8; export NUMEXPR_MAX_THREADS=64
E=eval/eval_prior_pose.py
mkdir -p outputs/logs outputs/eval

# ── 0. smoke (single GPU, ~10 min): plumbing only. Check the log for
#      "camera_head parameters are frozen." + "anchor gate unfrozen" and that
#      the optimizer prints exactly one group named anchor_gate. ──
python train_vpggt.py --config configs/smoke_gate.py 2>&1 | tee outputs/logs/smoke_gate.log

# ── 1. probe-gamma (A3, 27 params, 8 GPUs, ~hours) ──
accelerate launch --multi_gpu --num_processes 8 --mixed_precision bf16 \
  train_vpggt.py --config configs/probe_gate.py \
  2>&1 | tee outputs/logs/probe_gate_$(date +%m%d_%H%M).log

# ── 2. probe-(b) dense injection RERUN (post train_utils fix; old numbers void) ──
accelerate launch --multi_gpu --num_processes 8 --mixed_precision bf16 \
  train_vpggt.py --config configs/probe_dense_adaptive_injection.py \
  2>&1 | tee outputs/logs/probe_b_$(date +%m%d_%H%M).log

# ── 3. probe-A3+ (input-dependent gate, ~900 params) ──
accelerate launch --multi_gpu --num_processes 8 --mixed_precision bf16 \
  train_vpggt.py --config configs/probe_gate_innov.py \
  2>&1 | tee outputs/logs/probe_gate_innov_$(date +%m%d_%H%M).log
# NCCL hangs: export NCCL_P2P_DISABLE=1 ; then NCCL_IB_DISABLE=1

# ── 4. read the trained gate (27 numbers -> paste back) ──
python - <<'PY'
from safetensors.torch import load_file
sd = load_file("outputs/probe-gate/checkpoint-epoch-1/model.safetensors")
g = sd["camera_head.anchor_gate_vec"].view(3, 9)
print("gate[it1..it3][tx ty tz | qw qx qy qz | fx fy]:")
print(g)
PY

# ── 5. post-probe evals on held-out V2 ──
PG=outputs/probe-gate/checkpoint-epoch-1/model.safetensors
PI=outputs/probe-gate-innov/checkpoint-epoch-1/model.safetensors
PB=outputs/probe-dense-adaptive-injection/checkpoint-epoch-2/model.safetensors
for P in "--prior gt" "--prior imu --spec mems_consumer"; do
  python $E --data_root datasets/processed/tartanair_v2 $P --ratios 1.0 \
    --ckpt $PG --use_prior_init --dump_iters --output_txt outputs/eval/P1_probe_gate.txt
  python $E --data_root datasets/processed/tartanair_v2 $P --ratios 1.0 \
    --ckpt $PI --use_prior_init --use_innov_gate --dump_iters --output_txt outputs/eval/P2_probe_innov.txt
  python $E --data_root datasets/processed/tartanair_v2 $P --ratios 1.0 \
    --ckpt $PB --use_global_inject --dump_iters --output_txt outputs/eval/P3_probe_b.txt
done
# probe-(b) in-domain row (its question is in-domain conditioning saturation):
python $E --data_root datasets/processed/tartanair --prior gt --ratios 1.0 --fps 10 \
  --ckpt $PB --use_global_inject --output_txt outputs/eval/P3_probe_b.txt