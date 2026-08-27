#!/usr/bin/env bash
# VPGGT mechanism evals — all zero-training, pure OmniVGGT weights.
set -e
export OMP_NUM_THREADS=8
E=eval/eval_prior_pose.py; BL=checkpoints/OmniVGGT.safetensors
mkdir -p outputs/eval

# ── Sanity: bitwise regression vs previous baseline numbers (must match) ──
python $E --data_root datasets/processed/tartanair_v2 --prior none \
  --ckpt $BL --output_txt outputs/eval/sanity_none.txt

# ── E0: baseline anatomy (IT0..IT3 per condition; gauge-s meter) ──
python $E --data_root datasets/processed/tartanair_v2 --prior none \
  --ckpt $BL --dump_iters --output_txt outputs/eval/E0_anatomy.txt
for R in 0.3 0.5 0.7 1.0; do
  python $E --data_root datasets/processed/tartanair_v2 --prior gt --ratios $R \
    --ckpt $BL --dump_iters --output_txt outputs/eval/E0_anatomy.txt
done
for L in 0.5 1.0 2.0; do
  python $E --data_root datasets/processed/tartanair_v2 --prior noisy \
    --profile inertial_consumer --level $L --ratios 1.0 \
    --ckpt $BL --dump_iters --output_txt outputs/eval/E0_anatomy.txt
done

# ── E3: zero-training residual anchor (gamma=1 == A1) + gamma sweep ──
#    gamma=0 must reproduce the prior row bitwise (self-check).
for P in "--prior gt" "--prior imu --spec mems_consumer"; do
  for G in 0.0 0.25 0.5 1.0; do
    python $E --data_root datasets/processed/tartanair_v2 $P --ratios 1.0 \
      --ckpt $BL --use_prior_init \
      --anchor_gate_t $G --anchor_gate_r $G --dump_iters \
      --output_txt outputs/eval/E3_gate_sweep.txt
  done
done

# ── Depth sweep rerun (mask fix in place) ──
for DR in 0.3 0.5 0.7 1.0; do
  python $E --data_root datasets/processed/tartanair_v2 --prior none \
    --depth_ratio $DR --eval_depth --z_far 500 \
    --ckpt $BL --output_txt outputs/eval/depth_sweep_fixed.txt
done

python eval/plot_iter_trace.py --txt outputs/eval/E3_gate_sweep.txt
python eval/plot_iter_trace.py --txt outputs/eval/E0_anatomy.txt --metric RTA5