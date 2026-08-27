#!/usr/bin/env python3
"""Tiered validation of the TartanAir-V2 IMU chain + uav_imu calibration.

Tier A  gyro channel   : per-frame rotation error under the frozen axis map.
Tier B  acc channel    : per-frame displacement error with GT orientation and
                         GT initial velocity (isolates the accelerometer);
                         optional 48-map brute force on the acc channel.
Vel     frame check    : vel_world vs central-differenced GT positions.
Tier C  window DR      : endpoint errors for W in {6,12,24,48} frames under
                         clean / mems_consumer / mems_tactical measurements;
                         two-component fit -> suggested uav_imu constants.

    python vpggt/scripts/validate_imu_channels.py \
        --root datasets/processed/tartanair_v2 --limit_seqs 6 --search_acc_map
"""
import argparse, glob, itertools, os, sys
import numpy as np
from scipy.spatial.transform import Rotation

_root = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, _root)
from vpggt.datasets.utils.imu_dr import (DEFAULT_AXIS_MAP, IMU_SPECS, _dts,
                                         draw_imu_biases, integrate_gyro,
                                         load_axis_map, window_dead_reckoning)
from vpggt.datasets.utils.imu_dr import _load_frame 

CHI3_MED = 1.5382  # median of ||N(0, I3)||


def find_sequences(root):
    out = []
    for dirpath, dirnames, filenames in os.walk(root):
        if any(f.endswith("_imu.npz") for f in filenames):
            out.append(dirpath)
            dirnames[:] = []
    return sorted(out)


def load_gt(seq):
    cams = sorted(glob.glob(os.path.join(seq, "*_cam.npz")))
    return np.stack([np.load(c)["camera_pose"].astype(np.float64) for c in cams])


def tier_ab(seq, gt, M, n=300):
    """W=1 DR through the PRODUCTION integrator: the residual quadrature
    error of the full chain (gyro+acc+anchoring), per frame."""
    er, et = [], []
    for k in range(1, min(n, len(gt))):
        dr = window_dead_reckoning(seq, gt, k - 1, k, M=M)
        dR = gt[k][:3, :3].T @ dr[-1][:3, :3]
        er.append(np.degrees(np.linalg.norm(Rotation.from_matrix(dR).as_rotvec())))
        et.append(np.linalg.norm(dr[-1][:3, 3] - gt[k][:3, 3]))
    return np.asarray(er), np.asarray(et)


def vel_frame_check(seq, gt, n=300, frame_dt=0.1):
    V, G = [], []
    for k in range(1, min(n, len(gt) - 1)):
        z = np.load(os.path.join(seq, f"{k:06d}_imu.npz"))
        if "vel_world" not in z.files or len(z["vel_world"]) == 0:
            continue
        V.append(z["vel_world"][0].astype(np.float64))
        G.append((gt[k][:3, 3] - gt[k - 2][:3, 3]) / (2 * frame_dt) if k >= 2
                 else (gt[k][:3, 3] - gt[k - 1][:3, 3]) / frame_dt)
    if not V:
        return None
    V, G = np.asarray(V), np.asarray(G)
    ident = float(np.median(np.linalg.norm(V - G, axis=1)))
    best = (1e9, None)
    for perm in itertools.permutations(range(3)):
        for signs in itertools.product([1, -1], repeat=3):
            Mv = np.zeros((3, 3))
            for r, (pp, ss) in enumerate(zip(perm, signs)):
                Mv[r, pp] = ss
            m = float(np.median(np.linalg.norm((Mv @ V.T).T - G, axis=1)))
            if m < best[0]:
                best = (m, (perm, signs))
    return ident, best


def tier_c(seqs, M, spec_key, Ws=(6, 12, 24, 48), seed=0):
    spec = IMU_SPECS[spec_key]
    med_t, med_r = {}, {}
    for W in Ws:
        et, er = [], []
        for si, seq in enumerate(seqs):
            gt = load_gt(seq)
            rng = np.random.default_rng(seed + si)
            bias = draw_imu_biases(spec, rng)
            for s0 in range(5, len(gt) - 1 - W, W):        # skip spline-boundary frames
                dr = window_dead_reckoning(seq, gt, s0, s0 + W, M=M,
                                           spec=spec, bias=bias, rng=rng)
                et.append(np.linalg.norm(dr[-1][:3, 3] - gt[s0 + W][:3, 3]))
                dRe = gt[s0 + W][:3, :3].T @ dr[-1][:3, :3]
                er.append(np.degrees(np.linalg.norm(Rotation.from_matrix(dRe).as_rotvec())))
        med_t[W] = (float(np.median(et)), float(np.percentile(et, 90)))
        med_r[W] = (float(np.median(er)), float(np.percentile(er, 90)))
        print(f"  [{spec_key:13s}] W={W:2d} ({W/10:.1f}s): trans med {med_t[W][0]:.3f} m "
              f"p90 {med_t[W][1]:.3f} m | rot med {med_r[W][0]:.3f} deg p90 {med_r[W][1]:.3f}")
    return med_t, med_r


def search_acc_map(seq, gt, Mg, n=150):
    """Brute-force the ACC map with the verified gyro map frozen (trapezoid)."""
    fr = [_load_frame(seq, k) for k in range(n)]
    results = []
    for perm in itertools.permutations(range(3)):
        for signs in itertools.product([1, -1], repeat=3):
            Ma = np.zeros((3, 3))
            for r, (pp, ss) in enumerate(zip(perm, signs)):
                Ma[r, pp] = ss
            errs = []
            for k in range(1, n):
                t, gy, ac, t0, _, _ = fr[k]                                  # ══ 6-tuple ══
                tp, gp, ap, _, vp, _ = fr[k - 1]                             # ══ 6-tuple ══
                if len(t) == 0 or vp is None or len(vp) == 0:
                    continue
                Rw = gt[k - 1][:3, :3].copy()
                v = vp[-1].copy()
                p = gt[k - 1][:3, 3].copy()
                w_prev = (Mg @ gp[-1]) if len(gp) else None
                a_prev = (Ma @ ap[-1]) if len(ap) else None
                times = np.concatenate([[t0 if t0 is not None else t[0] - 0.01], t])
                for j in range(len(t)):
                    dt = float(np.clip(times[j + 1] - times[j], 1e-4, 0.1))
                    wj = 0.5 * (w_prev + Mg @ gy[j]) if w_prev is not None else Mg @ gy[j]
                    R_end = Rw @ Rotation.from_rotvec(wj * dt).as_matrix()
                    aj = Ma @ ac[j]
                    a_w = 0.5 * ((Rw @ (a_prev if a_prev is not None else aj)) + R_end @ aj)
                    p = p + v * dt + 0.5 * a_w * dt * dt
                    v = v + a_w * dt
                    Rw = R_end
                    w_prev, a_prev = Mg @ gy[j], aj
                errs.append(np.linalg.norm(p - gt[k][:3, 3]))
            results.append((float(np.median(errs)) if errs else 1e9, perm, signs))
    results.sort()
    return results


def fit_profile(med_t, med_r, frame_dt=0.1):
    """Anchor the pose-level surrogate at the 24-frame batch scale:
    bias terms from W=24 medians, white terms from the W=6 residual."""
    T24, T6, N6 = 24 * frame_dt, 6 * frame_dt, 6
    vb = med_t[24][0] / CHI3_MED / T24
    yb = np.radians(med_r[24][0]) / CHI3_MED / T24
    rt = max((med_t[6][0] / CHI3_MED) ** 2 - (vb * T6) ** 2, 0.0)
    rr = max((np.radians(med_r[6][0]) / CHI3_MED) ** 2 - (yb * T6) ** 2, 0.0)
    return vb, np.sqrt(rt / N6), yb, np.sqrt(rr / N6)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default="datasets/processed/tartanair_v2")
    ap.add_argument("--axis_map", default="outputs/imu_axis_map.json")
    ap.add_argument("--limit_seqs", type=int, default=6)
    ap.add_argument("--search_acc_map", action="store_true")
    a = ap.parse_args()

    M = load_axis_map(a.axis_map)
    seqs = find_sequences(a.root)[:a.limit_seqs]
    print(f"{len(seqs)} sequences under {a.root}\n")

    seq0 = seqs[0]
    gt0 = load_gt(seq0)

    ea, eb = tier_ab(seq0, gt0, M)                                             
    print(f"Tier A (gyro): per-frame rot err med {np.median(ea):.4f} deg "
          f"p95 {np.percentile(ea, 95):.4f}  [PASS<=0.01, relax 0.02]")
    print(f"Tier B (acc):  per-frame displacement err med {np.median(eb)*1000:.2f} mm "
          f"p95 {np.percentile(eb, 95)*1000:.2f} mm  [PASS<=1.5 mm]")
    if a.search_acc_map:
        res = search_acc_map(seq0, gt0, M)                                     
        print("acc-map brute force top3:",
              [(f"{m*1000:.2f}mm", p, s) for m, p, s in res[:3]],
              " [PASS: winner == gyro map, separation >= x10]")

    vc = vel_frame_check(seq0, gt0)
    if vc:
        ident, best = vc
        print(f"vel_world frame: identity residual med {ident:.3f} m/s; "
              f"best 48-map {best[0]:.3f} m/s at {best[1]}  [PASS: identity wins]")

    spike = []
    for k in range(1, 20):
        z = np.load(os.path.join(seq0, f"{k:06d}_imu.npz"))
        spike.append(float(np.max(np.linalg.norm(z["acc_nograv_body"], axis=1))))
    print(f"spline-boundary scan (first 2 s): max||acc|| per frame = "
          f"{np.round(spike[:8], 1)} ...\n")

    for spec in ("clean", "mems_consumer", "mems_tactical"):
        mt, mr = tier_c(seqs, M, spec)
        if spec == "mems_consumer":
            sv, sw, sb, srw = fit_profile(mt, mr)
            print(f"\nsuggested SENSOR_PROFILES['uav_imu'] (fit to mems_consumer strapdown):")
            print(f"  vel_bias_std  = {sv:.4f}   # m/s")
            print(f"  pos_white_std = {sw:.4f}   # m per frame")
            print(f"  yaw_bias_std  = {sb:.6f}   # rad/s")
            print(f"  yaw_white_std = {srw:.6f}  # rad per frame")
        print()


if __name__ == "__main__":
    main()