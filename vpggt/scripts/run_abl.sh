#!/usr/bin/env bash
# usage: [NG=2] [EPOCH=2] bash vpggt/scripts/run_abl.sh <C1|C2|S|C4|C3|C2k2>     # main: C1, C2 ; optional: S (after the winner), C4, C3, C2k2
set -euo pipefail; cd "$(dirname "$0")/../.."
C=$1; NG=${NG:-2}; EPOCH=${EPOCH:-2}
declare -A CFG=([C1]=configs/abl_C1_omnivggt_noisy.py [C2]=configs/abl_C2_prc_full.py [S]=configs/abl_S_scale_readout.py
                [C4]=configs/abl_C4_prc_only.py [C3]=configs/abl_C3_prc_dense.py [C2k2]=configs/abl_C2k2_prc_K2.py)
declare -A EXP=([C1]=abl-C1-omnivggt-noisy [C2]=abl-C2-prc-full [S]=abl-S-scale-readout
                [C4]=abl-C4-prc-only [C3]=abl-C3-prc-dense [C2k2]=abl-C2k2-prc-K2)
declare -A FLG=([C1]="" [C2]="--use_prior_init" [S]="--use_prior_init --use_scale_head"
                [C4]="--use_prior_init --no_inject" [C3]="--use_prior_init --use_global_inject" [C2k2]="--use_prior_init --num_iterations 2")
[ "$C" = "S" ] && EPOCH=${EPOCH_S:-1}
mkdir -p outputs/logs
LOG=outputs/logs/${EXP[$C]}_$(date +%m%d_%H%M).log
echo "═══ train $C (${CFG[$C]}) on $NG GPUs → $LOG"
accelerate launch --multi_gpu --num_processes $NG --mixed_precision bf16 \
  train_vpggt.py --config ${CFG[$C]} 2>&1 | tee $LOG
grep -E "TRAINABLE|Group [0-9]+ \(" $LOG | tail -8
CK=outputs/${EXP[$C]}/checkpoint-epoch-${EPOCH}/model.safetensors
[ -f "$CK" ] || { echo "missing $CK"; exit 1; }
TAG="$C ${EXP[$C]} epoch${EPOCH}" bash vpggt/scripts/eval_suite.sh $C $CK "${FLG[$C]}" outputs/bench/abl
python eval/make_tables.py --bench outputs/bench --out outputs/bench/tables
echo "═══ $C done. paste outputs/bench/tables/{main_table,regime,coverage,strata,iter,ksweep}.csv"