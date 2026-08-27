#!/usr/bin/env bash
# Fill the four holes round-1 exposed. All zero-training, pure OmniVGGT weights.
set -e
export OMP_NUM_THREADS=8
E=eval/eval_prior_pose.py; BL=checkpoints/OmniVGGT.safetensors
mkdir -p outputs/eval

# (1) MISSING A0-imu row: conditioning-only on the measurement-level prior.
#     Completes the 2x2 {conditioning, anchor} x {gt, imu}.
python $E --data_root datasets/processed/tartanair_v2 --prior imu --spec mems_consumer \
  --ratios 1.0 --ckpt $BL --dump_iters --output_txt outputs/eval/E0_anatomy.txt

# (2) Anchored regime map: A1 (gate=1) under synthetic noise levels.
#     Prereg: at level 2.0 A1 should be >= prior (anchored crossover shifts left);
#     at 0.5/1.0 A1 sits between prior and A0.
for L in 0.5 1.0 2.0; do
  python $E --data_root datasets/processed/tartanair_v2 --prior noisy \
    --profile inertial_consumer --level $L --ratios 1.0 \
    --ckpt $BL --use_prior_init --dump_iters \
    --output_txt outputs/eval/E3_gate_sweep.txt
done

# (3) Small static trust at mid noise (one point, completes the gamma x noise grid).
python $E --data_root datasets/processed/tartanair_v2 --prior noisy \
  --profile inertial_consumer --level 1.0 --ratios 1.0 \
  --ckpt $BL --use_prior_init --anchor_gate_t 0.25 --anchor_gate_r 0.25 \
  --dump_iters --output_txt outputs/eval/E3_gate_sweep.txt

# (4) OPTIONAL in-domain sanity (v5-equivalent noise on a TRAINING domain);
#     skip silently if tartanair-v1 is not CUT3R-processed for eval.
python $E --data_root datasets/processed/tartanair --prior noisy \
  --profile inertial_consumer --level 1.0 --ratios 1.0 --fps 10 \
  --ckpt $BL --dump_iters --output_txt outputs/eval/E4_indomain.txt || true
python $E --data_root datasets/processed/tartanair --prior noisy \
  --profile inertial_consumer --level 1.0 --ratios 1.0 --fps 10 \
  --ckpt $BL --use_prior_init --dump_iters --output_txt outputs/eval/E4_indomain.txt || true

python eval/summarize_evals.py