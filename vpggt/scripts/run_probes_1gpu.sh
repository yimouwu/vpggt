#!/usr/bin/env bash
# Probes need NO collectives (27..900 trainable params). One GPU each, all four in parallel.
# GPU0-3 = training, GPU4-7 = evals as each finishes. NCCL is irrelevant here.
set -uo pipefail
ROOT="$(cd "$(dirname "$0")/../.." && pwd)"; cd "$ROOT"
export OMP_NUM_THREADS=8 NUMEXPR_MAX_THREADS=64
mkdir -p outputs/logs outputs/eval
T=$(date +%m%d_%H%M)

run() {  # run <gpu> <config>
  CUDA_VISIBLE_DEVICES=$1 python train_vpggt.py --config configs/$2.py \
    > outputs/logs/$2_$T.log 2>&1 &
  echo "  launched $2 on GPU$1 (pid $!)"; }

echo "── pre-flight on GPU0 (dry-run: dtypes / gate reach / zero-element buffers) ──"
CUDA_VISIBLE_DEVICES=0 python train_vpggt.py --config configs/probe_gate.py \
  --set ddp_dry_run=True 2>&1 | grep -E "trainable dtypes|GATE REACH|upcast|unexpected key|dry-run|TOTAL optimizer"
read -p "pre-flight OK? [enter to launch 4 probes, ctrl-C to abort] " _

run 0 probe_gate
run 1 probe_gate_innov
run 2 probe_anchor_v2
run 3 probe_dense_adaptive_injection
sleep 180
echo "── 3-min health check (img/s, loss, gauge_s, LR) ──"
for c in probe_gate probe_gate_innov probe_anchor_v2 probe_dense_adaptive_injection; do
  echo "── $c"; grep -E "TOTAL optimizer steps|warmup_steps .* ->|GATE REACH|img/s" \
    outputs/logs/${c}_$T.log | tail -4; done
wait
echo "── all four probes finished. gate values: ──"
python - <<'PY'
from safetensors.torch import load_file
import glob
for p, ep in [("probe-gate", 1), ("probe-gate-innov", 1)]:
    f = glob.glob(f"outputs/{p}/checkpoint-epoch-{ep}/model.safetensors")
    if not f: print(f"MISSING {p}"); continue
    sd = load_file(f[0]); k = "camera_head.anchor_gate_vec"
    if k in sd:
        g = sd[k].float().reshape(-1, 9)
        print(f"{p} gate [it x (tx ty tz | qw qx qy qz | fx fy)]:\n{g}")
        print("  mean trust  t:", g[:, :3].mean(1).tolist(), " r:", g[:, 3:7].mean(1).tolist())
        print("  |g-1| max:", (g - 1).abs().max().item(),
              "<- if 0.0 exactly, the bf16/reach bug is STILL live")
    else: print(f"{p}: {k} NOT in ckpt (gate_trainable off?)")
PY