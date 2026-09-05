#!/usr/bin/env bash
# usage: [QUICK=1] [TAG="..."] bash vpggt/scripts/eval_suite.sh <ARCH> <CKPT> "<FLAGS>" [OUT_DIR]
#   ARCH  label written into every record (omnivggt | vggt | A1 | C1 | C2 | S | C4 | C3 | C2k2)
#   FLAGS eval flags matching the checkpoint, e.g. "--use_prior_init" or "--use_prior_init --use_scale_head"
set -euo pipefail
cd "$(dirname "$0")/../.."
ARCH=$1; CKPT=$2; FLAGS=${3:-}; OUT=${4:-outputs/bench/abl}
BASE=${BASE:-checkpoints/OmniVGGT.safetensors}
V2=datasets/processed/tartanair_v2
run() { python eval/eval_prior_pose.py --arch "$ARCH" --ckpt "$CKPT" --base_ckpt "$BASE" --out_dir "$OUT" --tag "${TAG:-}" $FLAGS "$@"; }

echo "── A. V2 core window (10,3)"
run --data_root $V2 --data_name v2 --prior none --eval_depth --z_far 500 --dump_iters --metric
run --data_root $V2 --data_name v2 --prior gt   --ratios 0.3,0.5,0.7,1.0 --eval_depth --z_far 500 --dump_iters --metric
run --data_root $V2 --data_name v2 --prior imu  --spec mems_consumer --ratios 0.3,0.5,0.7,1.0 --eval_depth --z_far 500 --dump_iters --metric
run --data_root $V2 --data_name v2 --prior imu  --spec clean --ratios 1.0 --dump_iters --metric
for L in 0.5 1.0 2.0 4.0; do
  run --data_root $V2 --data_name v2 --prior noisy --profile inertial_consumer --level $L --ratios 1.0 --dump_iters --metric
done
run --data_root $V2 --data_name v2 --prior noisy --profile inertial_consumer --level 1.0 --ratios 0.3,0.5,0.7 --metric
[ "${QUICK:-0}" = "1" ] && { echo "QUICK done"; exit 0; }

echo "── B. iteration-count sweep (K fixed on validation for deployment; reported for all K)"
for K in 1 2 3; do
  run --data_root $V2 --data_name v2 --num_iterations $K --prior gt  --ratios 1.0 --metric
  run --data_root $V2 --data_name v2 --num_iterations $K --prior imu --spec mems_consumer --ratios 1.0 --metric
  run --data_root $V2 --data_name v2 --num_iterations $K --prior none
done

echo "── C. stress windows (frames x stride): regime knob, both vision difficulty and prior drift grow with the span"   # [v3.1~]
for FS in "2 3" "10 1" "10 5" "24 3" "24 5"; do set -- $FS; AMP=""; [ "$1" -ge 24 ] && AMP="--amp"
  run --data_root $V2 --data_name v2 --frames $1 --stride $2 $AMP --prior none
  run --data_root $V2 --data_name v2 --frames $1 --stride $2 $AMP --prior gt  --ratios 1.0 --metric
  run --data_root $V2 --data_name v2 --frames $1 --stride $2 $AMP --prior imu --spec mems_consumer --ratios 1.0 --metric
  run --data_root $V2 --data_name v2 --frames $1 --stride $2 $AMP --prior noisy --profile inertial_consumer --level 1.0 --ratios 1.0 --metric
done

echo "── D. depth-prior cross-effect (pose prior none) + depth-based metric readout"                       # [v3.1~]
for DR in 0.3 0.5 1.0; do run --data_root $V2 --data_name v2 --prior none --depth_ratio $DR --eval_depth --z_far 500 --metric; done

echo "── E. V2 per environment / difficulty (all of them; strata are formed in make_tables.py)"
for ENVDIR in $V2/*/; do for D in Easy Hard; do R=$ENVDIR$D; [ -d "$R" ] || continue; N="v2-$(basename $ENVDIR)-$D"
  run --data_root $R --data_name $N --prior none
  run --data_root $R --data_name $N --prior gt  --ratios 1.0
  run --data_root $R --data_name $N --prior imu --spec mems_consumer --ratios 1.0
done; done

echo "── F. held-out platform splits (platform-matched profiles); skipped if a split dir is absent"
while read -r DIR NAME PROF FPS ZF; do [ -d "$DIR" ] || { echo "skip $NAME"; continue; }
  run --data_root $DIR --data_name $NAME --prior none --fps $FPS --eval_depth --z_far $ZF
  run --data_root $DIR --data_name $NAME --prior gt   --ratios 1.0 --fps $FPS --eval_depth --z_far $ZF --dump_iters --metric
  for L in 1.0 2.0; do run --data_root $DIR --data_name $NAME --prior noisy --profile $PROF --level $L --ratios 1.0 --fps $FPS --dump_iters --metric; done
done <<'EOF'
datasets/splits/tartanair_v1_test v1-test     inertial_consumer 10 1000
datasets/splits/vkitti2_test      vkitti-test odometric_wheel   10 655
datasets/splits/tum_test          tum-test    inertial_handheld 30 10
datasets/splits/c3vd_test         c3vd-test   em_tracker        30 0.15
EOF
echo "suite done -> $OUT ; run: python eval/make_tables.py --bench outputs/bench"