#!/usr/bin/env python3
"""Measure, on REAL training items, the two quantities that gate the paper.

(A) Prior quality M*: the score you would get by RETURNING THE PRIOR.
    The paper's operational definition of a good prior is M* > M_0, so this
    must be measured on the frames the sampler actually draws, not on
    hand-picked consecutive windows.
(B) Gauge ratio r = d_pts / b_cam: the factor by which the output-space anchor
    of variant (c) is mis-scaled on the translation channel, because the prior
    is normalized by the mean camera baseline of the prior frames while
    supervision is normalized by the mean point distance (VGGT convention).

    python vpggt/scripts/diagnose_prior_stats.py --n_items 300 --views 24
"""
import argparse, os, re, sys
import numpy as np
from scipy.spatial.transform import Rotation

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))


def to_homog(e34):
    T = np.tile(np.eye(4, dtype=np.float64), (len(e34), 1, 1))
    T[:, :3] = np.asarray(e34, dtype=np.float64)
    return T


def rel_errors(c2w_a, c2w_b):
    """Gauge-invariant pairwise errors: rotation deg, translation direction deg,
    and the ratio of relative translation magnitudes."""
    rot, tra, mag = [], [], []
    S = len(c2w_a)
    for i in range(S):
        for j in range(i + 1, S):
            Ra = c2w_a[i][:3, :3].T @ c2w_a[j][:3, :3]
            Rb = c2w_b[i][:3, :3].T @ c2w_b[j][:3, :3]
            rot.append(np.degrees(np.linalg.norm(Rotation.from_matrix(Ra.T @ Rb).as_rotvec())))
            ta = c2w_a[i][:3, :3].T @ (c2w_a[j][:3, 3] - c2w_a[i][:3, 3])
            tb = c2w_b[i][:3, :3].T @ (c2w_b[j][:3, 3] - c2w_b[i][:3, 3])
            na, nb = np.linalg.norm(ta), np.linalg.norm(tb)
            if na < 1e-9 or nb < 1e-9:
                tra.append(0.0 if max(na, nb) < 1e-9 else 90.0)
            else:
                tra.append(np.degrees(np.arccos(np.clip(np.dot(ta / na, tb / nb), -1, 1))))
                mag.append(nb / na)
    return np.asarray(rot), np.asarray(tra), np.asarray(mag)


def gauge_ratio(ext_w2c, world_points, valid_mask, k):
    """r = d_pts / b_cam for a prior set of the first k frames."""
    T = to_homog(ext_w2c)
    R0, t0 = T[0, :3, :3], T[0, :3, 3]
    X = np.asarray(world_points, dtype=np.float64).reshape(-1, 3)
    M = np.asarray(valid_mask).reshape(-1).astype(bool)
    if M.sum() < 100 or k < 2:
        return None
    d_pts = float(np.linalg.norm(X[M] @ R0.T + t0, axis=-1).mean())
    new = T @ np.linalg.inv(T[0])[None]                 # exactly normalize_extrinsics
    b_cam = float(np.linalg.norm(new[1:k, :3, 3], axis=-1).mean())
    if b_cam < 1e-9:
        return None
    return d_pts / b_cam, b_cam, d_pts


def frame_id(instance):
    m = re.match(r"(\d+)", str(instance))
    return int(m.group(1)) if m else None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n_items", type=int, default=300)
    ap.add_argument("--views", type=int, default=24)
    ap.add_argument("--seed", type=int, default=985)
    a = ap.parse_args()

    from vpggt.datasets.embodied import TarTanAirV1, Vkitti2, TumRGBD, C3VD
    specs = [
        ("tartanair", TarTanAirV1, "datasets/processed/tartanair",
         "datasets/annotations/tartanair_v1", 1000),
        ("vkitti2",   Vkitti2,     "datasets/processed/processed_vkitti",
         "datasets/annotations/vkitti2_train", 655),
        ("tum",       TumRGBD,     "datasets/processed/tum",
         "datasets/annotations/tum_train", 10),
        ("c3vd",      C3VD,        "datasets/processed/c3vd",
         "datasets/annotations/c3vd_train", 0.15),
    ]

    hdr = (f"{'domain':>10} {'RRA@5*':>7} {'RTA@5*':>7} {'rot50':>6} {'rot90':>6} "
           f"{'dir50':>6} {'dir90':>6} {'mag50':>6} {'|dF|50':>7} {'r_50':>6} "
           f"{'r_10':>6} {'r_90':>6} {'n':>4}")
    print(hdr)
    for name, cls, loc, ann, z_far in specs:
        if not os.path.exists(os.path.join(ann, "extrinsics.joblib")):
            print(f"{name:>10}  [no cache]"); continue
        ds = cls(dataset_location=loc, annotation_dir=ann, use_cache=True, z_far=z_far,
                 top_k=64, resolution=(518, 378), aug_crop=16, seed=a.seed)
        rng = np.random.default_rng(a.seed)
        R, D, G, RS, DF = [], [], [], [], []
        n = 0
        for _ in range(a.n_items):
            i = int(rng.integers(0, len(ds)))
            try:
                it = ds[(i, 0, a.views)]
            except Exception:
                continue
            c2w_gt = np.linalg.inv(to_homog(it["extrinsic"]))
            c2w_pr = np.linalg.inv(to_homog(it["extrinsic_prior"]))
            rot, dirr, mag = rel_errors(c2w_gt, c2w_pr)
            R.append(rot); D.append(dirr); G.append(mag)
            out = gauge_ratio(it["extrinsic"], it["world_points"],
                              it["valid_mask"], a.views)
            if out:
                RS.append(out[0])
            fids = [frame_id(s) for s in it["instance"]]
            if all(f is not None for f in fids):
                f = np.asarray(fids)
                DF.append(np.median(np.abs(f[:, None] - f[None, :])[np.triu_indices(len(f), 1)]))
            n += 1
        if n == 0:
            print(f"{name:>10}  [no items]"); continue
        rot = np.concatenate(R); dirr = np.concatenate(D); mag = np.concatenate(G)
        rs = np.asarray(RS); df = np.asarray(DF)
        print(f"{name:>10} {100*np.mean(rot<5):>7.2f} {100*np.mean(dirr<5):>7.2f} "
              f"{np.median(rot):>6.2f} {np.percentile(rot,90):>6.2f} "
              f"{np.median(dirr):>6.2f} {np.percentile(dirr,90):>6.2f} "
              f"{np.median(mag):>6.3f} {np.median(df) if df.size else float('nan'):>7.1f} "
              f"{np.median(rs) if rs.size else float('nan'):>6.2f} "
              f"{np.percentile(rs,10) if rs.size else float('nan'):>6.2f} "
              f"{np.percentile(rs,90) if rs.size else float('nan'):>6.2f} {n:>4}")


if __name__ == "__main__":
    main()