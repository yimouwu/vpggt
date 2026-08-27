#!/usr/bin/env python3
"""Plot GT (black) against the pre-generated noisy prior versions (colour) for
every sequence of every domain. One PNG per sequence plus one multi-page PDF.

    python vpggt/scripts/plot_noisy_priors.py --versions 1 2 3 4 5 --max_seqs 8
"""
import argparse, os, sys
import joblib
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
from mpl_toolkits.mplot3d import Axes3D  # noqa
from scipy.spatial.transform import Rotation

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

DOMAINS = [
    ("tartanair_v1",  "datasets/annotations/tartanair_v1",  "inertial_consumer"),
    ("vkitti2_train", "datasets/annotations/vkitti2_train", "odometric_wheel"),
    ("tum_train",     "datasets/annotations/tum_train",     "inertial_handheld"),
    ("c3vd_train",    "datasets/annotations/c3vd_train",    "em_tracker"),
]
COLORS = ["#E53935", "#1E88E5", "#43A047", "#FB8C00", "#8E24AA"]
OUT = "outputs/figures/noisy_priors"


def rel_stats(gt, nz, W=24, n=200, seed=0):
    """Relative-pose error at separation W: rotation deg, translation direction
    deg, absolute translation error m. All gauge invariant except the last."""
    rng = np.random.default_rng(seed)
    rot, dirr, abs_t = [], [], []
    N = len(gt)
    if N < W + 2:
        return None
    for _ in range(n):
        i = int(rng.integers(0, N - W)); j = i + W
        Tg = np.linalg.inv(gt[i]) @ gt[j]
        Tn = np.linalg.inv(nz[i]) @ nz[j]
        dR = Tg[:3, :3].T @ Tn[:3, :3]
        rot.append(np.degrees(np.linalg.norm(Rotation.from_matrix(dR).as_rotvec())))
        a, b = Tg[:3, 3], Tn[:3, 3]
        na, nb = np.linalg.norm(a), np.linalg.norm(b)
        if na > 1e-9 and nb > 1e-9:
            dirr.append(np.degrees(np.arccos(np.clip(np.dot(a / na, b / nb), -1, 1))))
        abs_t.append(np.linalg.norm(b - a))
    return np.median(rot), (np.median(dirr) if dirr else np.nan), np.median(abs_t)


def plot_seq(name, gt, versions, stats, fig=None):
    if fig is None:
        fig = plt.figure(figsize=(13, 5.5), dpi=140)
    p_gt = gt[:, :3, 3]
    ax = fig.add_subplot(121, projection="3d")
    ax.plot(*p_gt.T, color="black", lw=2.0, label="GT", zorder=10)
    ax.scatter(*p_gt[0], c="black", s=45, marker="o", zorder=11)
    ax.scatter(*p_gt[-1], c="black", s=70, marker="X", zorder=11)
    for i, nz in enumerate(versions):
        ax.plot(*nz[:, :3, 3].T, color=COLORS[i % len(COLORS)], lw=0.9,
                alpha=0.65, label=f"v{i + 1}")
    ax.set_xlabel("X (m)"); ax.set_ylabel("Y (m)"); ax.set_zlabel("Z (m)")
    ax.set_title(f"{name}\n(a) full trajectory, {len(gt)} frames", fontsize=10)
    ax.legend(fontsize=7, ncol=3, loc="upper left")
    span = max(np.ptp(p_gt, axis=0).max(), 1e-6); ctr = p_gt.mean(0); h = span * 0.55
    ax.set_xlim(ctr[0] - h, ctr[0] + h); ax.set_ylim(ctr[1] - h, ctr[1] + h)
    ax.set_zlim(ctr[2] - h, ctr[2] + h)

    nz0 = min(max(80, int(len(gt) * 0.1)), len(gt))
    ax2 = fig.add_subplot(122, projection="3d")
    g = p_gt[:nz0]
    ax2.plot(*g.T, color="black", lw=2.0, zorder=10)
    for i, nz in enumerate(versions):
        ax2.plot(*nz[:nz0, :3, 3].T, color=COLORS[i % len(COLORS)], lw=1.2, alpha=0.75)
    step = float(np.median(np.linalg.norm(np.diff(p_gt, axis=0), axis=1)))
    txt = "" if stats is None else (f"\n24f rel: rot {stats[0]:.2f} deg, "
                                    f"dir {stats[1]:.2f} deg, abs {stats[2]*1000:.1f} mm")
    ax2.set_title(f"(b) first {nz0} frames, step {step*1000:.2f} mm{txt}", fontsize=9)
    span = max(np.ptp(g, axis=0).max(), 1e-6); ctr = g.mean(0); h = span * 0.6
    ax2.set_xlim(ctr[0] - h, ctr[0] + h); ax2.set_ylim(ctr[1] - h, ctr[1] + h)
    ax2.set_zlim(ctr[2] - h, ctr[2] + h)
    fig.tight_layout()
    return fig


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--versions", type=int, nargs="+", default=[1, 2, 3, 4, 5])
    ap.add_argument("--max_seqs", type=int, default=8)
    a = ap.parse_args()
    os.makedirs(OUT, exist_ok=True)

    with PdfPages(os.path.join(OUT, "all_noisy_priors.pdf")) as pdf:
        for dom, ann, prof in DOMAINS:
            f_gt = os.path.join(ann, "extrinsics.joblib")
            if not os.path.exists(f_gt):
                print(f"[skip] {dom}"); continue
            extr = joblib.load(f_gt)
            ranges = joblib.load(os.path.join(ann, "seq_ranges.joblib"))
            noisy = {}
            for v in a.versions:
                f = os.path.join(ann, f"noisy_extrinsics_v{v}.joblib")
                if os.path.exists(f):
                    noisy[v] = joblib.load(f)
            for si, (s, e) in enumerate(ranges[: a.max_seqs]):
                gt = np.stack([np.asarray(extr[i], np.float64) for i in range(s, e)])
                vs = [np.stack([np.asarray(noisy[v][i], np.float64) for i in range(s, e)])
                      for v in sorted(noisy)]
                st = rel_stats(gt, vs[0]) if vs else None
                fig = plot_seq(f"{dom} [{prof}] seq{si}", gt, vs, st)
                fig.savefig(os.path.join(OUT, f"{dom}_seq{si}.png"),
                            dpi=140, bbox_inches="tight")
                pdf.savefig(fig, bbox_inches="tight")
                plt.close(fig)
                print(f"[ok] {dom} seq{si}")
    print(f"-> {OUT}")


if __name__ == "__main__":
    main()