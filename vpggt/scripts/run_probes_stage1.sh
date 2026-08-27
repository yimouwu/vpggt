#!/usr/bin/env bash
# STAGE 1: smoke + the two gate probes (frozen everything, tiny params).
# 8 GPUs; with 6 GPUs change --num_processes 8 -> 6 (nothing else).
set -e
export OMP_NUM_THREADS=8; export NUMEXPR_MAX_THREADS=64
# ── RTX Pro 6000 Blackwell (no NVLink): PCIe P2P is broken for NCCL on this
# platform; force SHM transport. Known issue, cf. NVIDIA/nccl #1999.
export NCCL_P2P_DISABLE=1
export NCCL_IB_DISABLE=1
# escalation if IMA persists: export NCCL_CUMEM_ENABLE=0 ; then NCCL_SHM_DISABLE=0
E=eval/eval_prior_pose.py
mkdir -p outputs/logs outputs/eval

# 0. smoke (single GPU, ~10 min). Log MUST show BOTH
# "camera_head parameters are frozen." AND "anchor gate unfrozen (probe-gamma)."
# and exactly ONE optimizer group named anchor_gate.
python train_vpggt.py --config configs/smoke_gate.py 2>&1 | tee outputs/logs/smoke_gate.log

# 1. probe-gamma (A3, 27 params): in-domain optimal static trust, per iter/channel.
# accelerate launch --multi_gpu --num_processes 8 --mixed_precision bf16 \
accelerate launch --num_processes 1 --mixed_precision bf16 \
train_vpggt.py --config configs/probe_gate.py \
2>&1 | tee outputs/logs/probe_gate_$(date +%m%d_%H%M).log

# 2. probe-A3+ (input-dependent gate, ~900 params): THE critical probe now —
# E3 proved no static gamma beats the anchor on V2-imu; only a per-sample
# gate can cross the prior line without full training.
# accelerate launch --multi_gpu --num_processes 8 --mixed_precision bf16 \
accelerate launch --num_processes 1 --mixed_precision bf16 \
train_vpggt.py --config configs/probe_gate_innov.py \
2>&1 | tee outputs/logs/probe_gate_innov_$(date +%m%d_%H%M).log
# NCCL hangs: export NCCL_P2P_DISABLE=1 ; then NCCL_IB_DISABLE=1

# 3. read the 27 trained gate values (paste back verbatim).
python - <<'PY'
from safetensors.torch import load_file
sd = load_file("outputs/probe-gate/checkpoint-epoch-1/model.safetensors")
g = sd["camera_head.anchor_gate_vec"].view(3, 9)
print("gate[it1..it3][tx ty tz | qw qx qy qz | fx fy]:")
print(g)
PY

# 4. V2 evals for both probes: gt + imu + mid noise.
PG=outputs/probe-gate/checkpoint-epoch-1/model.safetensors
PI=outputs/probe-gate-innov/checkpoint-epoch-1/model.safetensors
for P in "--prior gt" "--prior imu --spec mems_consumer" \
"--prior noisy --profile inertial_consumer --level 1.0"; do
python $E --data_root datasets/processed/tartanair_v2 $P --ratios 1.0 \
--ckpt $PG --use_prior_init --dump_iters --output_txt outputs/eval/P1_probe_gate.txt
python $E --data_root datasets/processed/tartanair_v2 $P --ratios 1.0 \
--ckpt $PI --use_prior_init --use_innov_gate --dump_iters \
--output_txt outputs/eval/P2_probe_innov.txt
done
echo "STAGE 1 DONE — paste P1/P2 + gate values + log tails back for joint analysis."