#!/usr/bin/env python3
# python vpggt/scripts/run_report.py <run_dir>   (CPU, read-only, works with --no_export runs)
import sys, json
from pathlib import Path
import numpy as np

run = Path(sys.argv[1])
meta = json.load(open(run / "run.json"))
inp = np.load(run / "inputs.npz"); raw = np.load(run / "predictions_raw.npz")
tgt = np.load(run / "targets.npz") if (run / "targets.npz").exists() else None

def c2w(E):
    T = np.tile(np.eye(4), (len(E), 1, 1)); T[:, :3] = E
    return np.linalg.inv(T)

def pair_ratio(c_ref, c_est):
    i, j = np.triu_indices(len(c_ref), 1)
    br = np.linalg.norm(c_ref[i] - c_ref[j], axis=1); be = np.linalg.norm(c_est[i] - c_est[j], axis=1)
    ok = (br > 1e-6) & (be > 1e-9)
    return be[ok] / br[ok]

print(f"run: {run.name} | z_far={meta.get('z_far')} | C idx={inp['camera_prior_index'].tolist()} | D idx={inp['depth_prior_index'].tolist()}")
for s in meta.get("supplied_depth_stats", [])[:2]:
    print("  fed depth:", {k: (round(v, 4) if isinstance(v, float) else v) for k, v in s.items()})
sti = meta.get("scale_token_inputs")
if sti:
    print(f"scale token saw   log a_C={sti['log_a_C']:.3f} log a_D={sti['log_a_D']:.3f} valid={sti['valid_C_D']} coverage={np.round(sti['coverage_C_D'], 3).tolist()}")
s_hat = meta.get("metric_scaling_factor")
if tgt is None:
    print("no targets.npz, GT comparisons skipped"); sys.exit()

Dg = tgt["prior_depth"][..., 0]; Mg = tgt["prior_depth_mask"].astype(bool); Dr = raw["depth"][..., 0]
s_depth = float(np.exp(np.median(np.log(Dg[Mg]) - np.log(Dr[Mg]))))
Cg = c2w(tgt["prior_extrinsic_w2c"])[:, :3, 3]; Cr = c2w(raw["extrinsic"])[:, :3, 3]
s_pose = float(np.exp(np.median(-np.log(pair_ratio(Cg, Cr)))))
target = float(np.sqrt(s_depth * s_pose))
print(f"GT-implied scale  s_depth={s_depth:.3f} s_pose={s_pose:.3f} |log gap|={abs(np.log(s_depth/s_pose)):.3f} ({100*abs(s_depth/s_pose-1):.1f}%) target(geo-mean)={target:.3f}")
if s_hat:
    print(f"scale head        s_hat={s_hat:.3f}  vs target {100*(s_hat/target-1):+.1f}%  vs s_depth {100*(s_hat/s_depth-1):+.1f}%  vs s_pose {100*(s_hat/s_pose-1):+.1f}%")
scale = s_hat or 1.0
med = [float(np.median(Dg[k][Mg[k]]) / np.median(Dr[k][Mg[k]] * scale)) for k in range(len(Dg)) if Mg[k].any()]
print("GT/pred depth median ratio per frame:", np.round(med, 3).tolist())

G = c2w(tgt["prior_extrinsic_w2c"]); P = c2w(raw["extrinsic"]); P[:, :3, 3] *= scale
g = (np.linalg.inv(G[0])[None] @ G)[:, :3, 3]; p = (np.linalg.inv(P[0])[None] @ P)[:, :3, 3]
r = pair_ratio(g, p)
print(f"baseline ratio pred/GT ({'metric' if s_hat else 'raw'}): min={r.min():.3f} p10={np.percentile(r,10):.3f} med={np.median(r):.3f} p90={np.percentile(r,90):.3f} max={r.max():.3f}")
print("per-frame centre error:      ", np.round(np.linalg.norm(p - g, axis=1), 2).tolist())
print("per-frame GT dist from cam0: ", np.round(np.linalg.norm(g, axis=1), 2).tolist())
Rg, Rp = G[:, :3, :3], P[:, :3, :3]
rot = [float(np.degrees(np.arccos(np.clip((np.trace((Rg[0].T @ Rg[k]) @ (Rp[0].T @ Rp[k]).T) - 1) / 2, -1, 1)))) for k in range(len(g))]
print("per-frame rel-rotation error vs cam0 (deg):", np.round(rot, 2).tolist())