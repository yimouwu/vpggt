import sys, json, numpy as np
run = sys.argv[1]
inp = np.load(f'{run}/inputs.npz'); raw = np.load(f'{run}/predictions_raw.npz')
r = json.load(open(f'{run}/run.json'))
def c2w(E): T = np.tile(np.eye(4), (len(E), 1, 1)); T[:, :3] = E; return np.linalg.inv(T)

print('z_far:', r['z_far'], '| per-view depth stats:', json.dumps(r['supplied_depth_stats'][:2], indent=None), '...')
ci = inp['camera_prior_index']
if 'prior_depth' in inp:
    D = inp['prior_depth'][..., 0]; M = inp['prior_depth_mask'].astype(bool)
    print('fed depth p50/p99/max:', np.percentile(D[M], [50, 99]), float(D[M].max()),
          '| frac>=z_far:', float((D[M] >= r['z_far']).mean()))
    a_D = float(D[M].mean())                                    # == normalize_depth divisor (eps negligible)
    print(f'a_D post-hoc = {a_D:.4f}  log = {np.log(a_D):.3f}   (trained range roughly [-3.5, 4.5])')
if len(ci) > 1:
    E = np.tile(np.eye(4), (len(ci), 1, 1)); E[:, :3] = inp['prior_extrinsic_w2c'][ci]
    rel = E @ np.linalg.inv(E[0])                                # == normalize_extrinsics before scaling
    a_C = float(np.linalg.norm(rel[1:, :3, 3], axis=1).mean())
    print(f'a_C post-hoc = {a_C:.4f}  log = {np.log(a_C):.3f}')
print('model-side scale_token_inputs:', r.get('scale_token_inputs'))   # should agree to ~1e-4 in log
print('s_hat =', r.get('metric_scaling_factor'), '| scale_prior_valid =', r.get('scale_prior_valid'))

# closed-form scales from the supplied priors (paper Eq. 13 and its depth analogue)
Cp = c2w(inp['prior_extrinsic_w2c'][ci])[:, :3, 3]; Cr = c2w(raw['extrinsic'][ci])[:, :3, 3]
i, j = np.triu_indices(len(ci), 1)
bp = np.linalg.norm(Cp[i] - Cp[j], axis=1); br = np.linalg.norm(Cr[i] - Cr[j], axis=1)
ok = (bp > 1e-6) & (br > 1e-9)
s_pose = float(np.exp(np.median(np.log(bp[ok]) - np.log(br[ok]))))
s_depth = None
if 'prior_depth' in inp:
    di = inp['depth_prior_index']; Dr = raw['depth'][di, ..., 0]
    s_depth = float(np.exp(np.median(np.log(D[di][M[di]]) - np.log(Dr[M[di]]))))
print(f's_pose = {s_pose:.4f} | s_depth = {s_depth} | s_hat = {r.get("metric_scaling_factor")}')
g = json.load(open(f'{run}/assets/predictions_metric/diagnostic.json'))
print('GT/pred median ratio per frame:', np.round(g['median_alignment_factors_per_frame'], 3))