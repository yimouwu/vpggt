#!/usr/bin/env python3
"""Verify the IMU body -> camera axis map for TartanAir-V2.

The map is deterministic in principle (NED body -> OpenCV camera = cyclic
permutation, same family as w2c[[1,2,0,3]] in the pose preprocessing); this
script is a one-time empirical check across two documentation layers.
Decision rule: the correct map wins by ORDERS OF MAGNITUDE (sensor-noise
level ~1e-3..1e-2 deg/frame vs motion level ~degrees for every wrong map).
No clean separation would mean a non-axis-aligned mount; then solve Wahba
between GT rotation vectors and body-integrated ones instead (not expected).

    python vpggt/scripts/diagnose_imu_axes.py \
        --seq datasets/processed/tartanair_v2/AbandonedFactory2/Easy/P000 \
        --out outputs/imu_axis_map.json
"""
import argparse, itertools, json, os, sys
import numpy as np
from scipy.spatial.transform import Rotation
_project_root = os.path.dirname(          # vpggt/
    os.path.dirname(                       # vpggt/vpggt/
        os.path.dirname(                   # vpggt/vpggt/scripts/
            os.path.abspath(__file__))))
sys.path.insert(0, _project_root)
from vpggt.datasets.utils.imu_dr import integrate_gyro, window_dead_reckoning


def load(seq):
    cams = sorted(f for f in os.listdir(seq) if f.endswith("_cam.npz"))
    imus = sorted(f for f in os.listdir(seq) if f.endswith("_imu.npz"))
    n = min(len(cams), len(imus))
    gt, gy, ts, t0s = [], [], [], []                                     
    for i in range(n):
        gt.append(np.load(os.path.join(seq, cams[i]))["camera_pose"].astype(np.float64))
        z = np.load(os.path.join(seq, imus[i]))
        gy.append(z["gyro"].astype(np.float64))
        ts.append(z["t_imu"].astype(np.float64))
        t0s.append(float(z["t_start"]) if "t_start" in z.files else None)  
    return gt, gy, ts, t0s                                                


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seq", required=True)
    ap.add_argument("--n_check", type=int, default=300)
    ap.add_argument("--out", default="outputs/imu_axis_map.json")
    a = ap.parse_args()
    gt, gy, ts, t0s = load(a.seq)

    results = []
    for perm in itertools.permutations(range(3)):
        for signs in itertools.product([1, -1], repeat=3):
            M = np.zeros((3, 3))
            for r, (p, s) in enumerate(zip(perm, signs)):
                M[r, p] = s
            errs = []
            for k in range(1, min(a.n_check, len(gt))):
                if len(ts[k]) < 2:
                    continue
                w_prev = (M @ gy[k - 1][-1]) if len(gy[k - 1]) > 0 else None   
                Rp = integrate_gyro((M @ gy[k].T).T, ts[k], t_start=t0s[k], w_prev=w_prev)   
                Rg = gt[k - 1][:3, :3].T @ gt[k][:3, :3]
                errs.append(np.degrees(np.linalg.norm(
                    Rotation.from_matrix(Rg @ Rp.T).as_rotvec())))
            results.append((float(np.median(errs)), perm, signs))
    results.sort()
    for m, perm, signs in results[:5]:
        print(f"median_err={m:9.5f} deg   perm={perm} signs={signs}")
    best, second = results[0], results[1]
    print(f"\nBEST {best[1]} {best[2]}  median={best[0]:.5f} deg   "
          f"(2nd {second[0]:.5f}; separation x{second[0] / max(best[0], 1e-9):.0f})")

    M = np.zeros((3, 3))
    for r, (p, s) in enumerate(zip(best[1], best[2])):
        M[r, p] = s
    c2w = np.stack(gt)
    errs_t, W = [], 24
    for s0 in range(0, len(gt) - W, W):
        dr = window_dead_reckoning(a.seq, c2w, s0, s0 + W - 1, M=M)
        errs_t.append(float(np.linalg.norm(dr[-1][:3, 3] - c2w[s0 + W - 1][:3, 3])))
    print(f"24-frame window DR translation error: median={np.median(errs_t):.3f} m  "
          f"p90={np.percentile(errs_t, 90):.3f} m")

    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    json.dump({"perm": list(best[1]), "signs": list(best[2]),
               "median_rot_err_deg": best[0],
               "win24_trans_err_med_m": float(np.median(errs_t))}, open(a.out, "w"))
    print(f"saved -> {a.out}")


if __name__ == "__main__":
    main()