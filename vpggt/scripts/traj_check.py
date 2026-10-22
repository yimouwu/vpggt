# traj_check.py   python traj_check.py outputs/paper_vis/af2e_C100_D100_zfar500
import sys, numpy as np
run = sys.argv[1]
t = np.load(f'{run}/assets/predictions_metric/trajectories.npz')
G, P = t['gt_c2w_m'], t['pred_c2w_native']                       # P is metric here (pred_space=metric)
g = (np.linalg.inv(G[0])[None] @ G)[:, :3, 3]
p = (np.linalg.inv(P[0])[None] @ P)[:, :3, 3]
i, j = np.triu_indices(len(g), 1)
ratio = np.linalg.norm(p[i]-p[j], axis=1) / np.linalg.norm(g[i]-g[j], axis=1)
print('metric-pred/GT baseline ratio: min=%.3f p10=%.3f med=%.3f p90=%.3f max=%.3f'
      % (ratio.min(), *np.percentile(ratio, [10, 50, 90]), ratio.max()))
print('per-frame centre error (m):', np.round(np.linalg.norm(p-g, axis=1), 2))
print('per-frame GT dist from cam0:', np.round(np.linalg.norm(g, axis=1), 2))
sv = np.linalg.svd(g-g.mean(0), compute_uv=False); print('GT traj singular values:', np.round(sv, 2))
Rg, Rp = G[:, :3, :3], P[:, :3, :3]
rot = [np.degrees(np.arccos(np.clip((np.trace((Rg[0].T@Rg[k]) @ (Rp[0].T@Rp[k]).T)-1)/2, -1, 1))) for k in range(len(g))]
print('per-frame relative-rotation error vs cam0 (deg):', np.round(rot, 2))