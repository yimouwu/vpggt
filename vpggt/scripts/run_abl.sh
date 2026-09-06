#!/usr/bin/env bash
# usage: [NG=2] [EPOCH=2] [SMOKE=1] bash vpggt/scripts/run_abl.sh <C0|C1|C2|C2k2>
set -euo pipefail; cd "$(dirname "$0")/../.."
C=$1; NG=${NG:-2}; EPOCH=${EPOCH:-2}
declare -A CFG=([C0]=configs/abl_C0_clean_control.py [C1]=configs/abl_C1_omnivggt_noisy.py [C2]=configs/abl_C2_prc_full.py [C2k2]=configs/abl_C2k2_prc_K2.py)
declare -A EXP=([C0]=abl-C0-clean-control [C1]=abl-C1-omnivggt-noisy [C2]=abl-C2-prc-full [C2k2]=abl-C2k2-prc-K2)
declare -A FLG=([C0]="" [C1]="" [C2]="--use_prior_init" [C2k2]="--use_prior_init --num_iterations 2")
CFGX=${CFG[$C]}; [ "${SMOKE:-0}" = "1" ] && CFGX=configs/smoke_${C}.py
mkdir -p outputs/logs; LOG=outputs/logs/${EXP[$C]}$([ "${SMOKE:-0}" = 1 ] && echo -smoke)_$(date +%m%d_%H%M).log
echo "═══ train $C ($CFGX) on $NG GPUs → $LOG"
accelerate launch --multi_gpu --num_processes $NG --mixed_precision bf16 train_vpggt.py --config $CFGX 2>&1 | tee $LOG
grep -E "\[data\]|Loaded|TRAINABLE|Group [0-9]+ \(|WandB|img_per_s|peak_mem" $LOG | tail -20
[ "${SMOKE:-0}" = "1" ] && exit 0
CK=outputs/${EXP[$C]}/checkpoint-epoch-${EPOCH}/model.safetensors; [ -f "$CK" ] || { echo "missing $CK"; exit 1; }
TAG="$C ${EXP[$C]} epoch${EPOCH}" bash vpggt/scripts/eval_suite.sh $C $CK "${FLG[$C]}" outputs/bench/abl
python eval/make_tables.py --bench outputs/bench --out outputs/bench/tables
echo "═══ $C done. paste outputs/bench/tables/{main_table,regime,coverage,strata,iter,ksweep,duplicates,pins}.*"