#!/usr/bin/env python3
"""[v3.2+] Validate (re)generated noisy priors against GT on a TRAIN cache.
Per noisy version: prior RRA/RTA@{2,5} and AUC@30 on N time-ordered windows (frames x stride);
plus the fraction of sequences on which the gravity axis could be estimated (heading-axis fix;
the rest fall back to the legacy optical-axis parameterization and must be stated in the paper).
  python vpggt/scripts/validate_noisy_priors.py --ann datasets/annotations/tartanair_v1_train --frames 10 --stride 3 --n 200"""
import argparse, glob, os, sys
import joblib, numpy as np
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
from eval.eval_prior_pose import pairwise_errors, summarize
from vpggt.datasets.utils.sensor_noise import estimate_up_axis


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ann", required=True); ap.add_argument("--frames", type=int, default=10)
    ap.add_argument("--stride", type=int, default=3); ap.add_argument("--n", type=int, default=200); ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    c2w = np.asarray(joblib.load(os.path.join(a.ann, "extrinsics.joblib")), dtype=np.float64)   # cache stores camera_pose = c2w
    seqs = joblib.load(os.path.join(a.ann, "seq_ranges.joblib"))
    span = (a.frames - 1) * a.stride + 1
    seqs = [tuple(s) for s in seqs if s[1] - s[0] >= span + 1]
    rng = np.random.default_rng(a.seed)
    picks = []
    for i in rng.integers(0, len(seqs), a.n):
        s, e = seqs[i]; picks.append(int(rng.integers(s, e - span)))
    up_ok = float(np.mean([estimate_up_axis(c2w[s:e]) is not None for s, e in seqs]))
    print(f"{a.ann}: {len(seqs)} sequences | camera-up heuristic accepted on {100 * up_ok:.1f}% of sequences (applies to drift profiles only; iid profiles do not use it)")
    for f in sorted(glob.glob(os.path.join(a.ann, "noisy_extrinsics_v*.joblib"))):
        noisy = np.asarray(joblib.load(f), dtype=np.float64); rot, tra = [], []
        for st in picks:
            idx = st + np.arange(a.frames) * a.stride
            r_, t_, _ = pairwise_errors(c2w[idx], noisy[idx]); rot.append(r_); tra.append(t_)
        m = summarize(np.concatenate(rot), np.concatenate(tra))
        print(f"  {os.path.basename(f):26s} RRA@2 {m['RRA2']:6.2f} RRA@5 {m['RRA5']:6.2f} | RTA@2 {m['RTA2']:6.2f} RTA@5 {m['RTA5']:6.2f} | AUC@30 {m['AUC30']:6.2f} | pairs_R {m['n_pairs_R']} | pairs_T {m['n_pairs_T']}")


if __name__ == "__main__":
    main()