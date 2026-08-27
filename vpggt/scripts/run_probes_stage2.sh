#!/usr/bin/env bash
# STAGE 2 (v2): anchored head-retrain FIRST, then dense injection.
# Run right after stage1 finishes; paste P3/P4 + log tails together with P1/P2.
set -e
ROOT="$(cd "$(dirname "$0")/../.." && pwd)"; cd "$ROOT"
export OMP_NUM_THREADS=8; export NUMEXPR_MAX_THREADS=64
# ── RTX Pro 6000 Blackwell (no NVLink): PCIe P2P is broken for NCCL on this
#    platform; force SHM transport. Known issue, cf. NVIDIA/nccl #1999.
source vpggt/scripts/nccl_env.sh
# escalation if IMA persists: export NCCL_CUMEM_ENABLE=0 ; then NCCL_SHM_DISABLE=0
E=eval/eval_prior_pose.py
mkdir -p outputs/logs outputs/eval

# 1. probe-anchor-v2: can TRAINING re-aim the delta operator to anchor-relative
#    corrections (the corrosion fix)? Frozen backbone, head-only, 2 epochs.
# accelerate launch --multi_gpu --num_processes 8 --mixed_precision bf16 \
accelerate launch --num_processes 1 --mixed_precision bf16 \
  train_vpggt.py --config configs/probe_anchor_v2.py \
  2>&1 | tee outputs/logs/probe_anchor_v2_$(date +%m%d_%H%M).log

# 2. probe-(b) dense injection RERUN (train_utils fix + grad guard in place).
# accelerate launch --multi_gpu --num_processes 8 --mixed_precision bf16 \
accelerate launch --num_processes 1 --mixed_precision bf16 \
  train_vpggt.py --config configs/probe_dense_adaptive_injection.py \
  2>&1 | tee outputs/logs/probe_b_$(date +%m%d_%H%M).log

# 3. evals.
PA=outputs/probe-anchor-v2/checkpoint-epoch-2/model.safetensors
PB=outputs/probe-dense-adaptive-injection/checkpoint-epoch-2/model.safetensors

# 3a. PA: the money rows — OOD V2 under gt / imu / mid+heavy noise.
for P in "--prior gt" "--prior imu --spec mems_consumer" \
         "--prior noisy --profile inertial_consumer --level 1.0" \
         "--prior noisy --profile inertial_consumer --level 2.0"; do
  python $E --data_root datasets/processed/tartanair_v2 $P --ratios 1.0 \
    --ckpt $PA --use_prior_init --dump_iters --output_txt outputs/eval/P4_probe_anchor.txt
done
# 3b. PA in-domain (did delta learn fusion where it was trained?): v1 + level-1.0.
python $E --data_root datasets/processed/tartanair --prior noisy \
  --profile inertial_consumer --level 1.0 --ratios 1.0 --fps 10 \
  --ckpt $PA --use_prior_init --dump_iters --output_txt outputs/eval/P4_probe_anchor.txt || true
python $E --data_root datasets/processed/tartanair --prior none \
  --ckpt $PA --output_txt outputs/eval/P4_probe_anchor.txt || true
# 3c. transfer-cost rows: the V2 none column must not drift (54.4 +/- 1).
python $E --data_root datasets/processed/tartanair_v2 --prior none \
  --ckpt $PA --use_prior_init --output_txt outputs/eval/P4_probe_anchor.txt

# 3d. PB rows.
for P in "--prior gt" "--prior imu --spec mems_consumer"; do
  python $E --data_root datasets/processed/tartanair_v2 $P --ratios 1.0 \
    --ckpt $PB --use_global_inject --dump_iters --output_txt outputs/eval/P3_probe_b.txt
done
python $E --data_root datasets/processed/tartanair --prior gt --ratios 1.0 --fps 10 \
  --ckpt $PB --use_global_inject --output_txt outputs/eval/P3_probe_b.txt || true
python $E --data_root datasets/processed/tartanair_v2 --prior none \
  --ckpt $PB --use_global_inject --output_txt outputs/eval/P3_probe_b.txt
echo "STAGE 2 DONE — paste P3/P4 + log tails."