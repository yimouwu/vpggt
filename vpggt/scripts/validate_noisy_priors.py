#!/usr/bin/env python3
"""Validate synthetic prior files and report paired diagnostic windows."""

import argparse
import faulthandler
import hashlib
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ann", required=True)
    ap.add_argument("--frames", type=int, default=10)
    ap.add_argument("--stride", type=int, default=3)
    ap.add_argument("--n", type=int, default=200)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    if args.frames < 2 or args.stride < 1 or args.n < 1:
        ap.error("Require frames>=2, stride>=1, n>=1")

    print(f"[boot] validator pid={os.getpid()} ann={args.ann}", flush=True)
    faulthandler.enable()
    faulthandler.dump_traceback_later(120, repeat=True)

    import joblib
    import numpy as np

    print("[import] shared evaluation metrics", flush=True)
    import eval.eval_prior_pose as metrics_module
    from vpggt.datasets.utils.sensor_noise import estimate_up_axis

    pairwise_errors = metrics_module.pairwise_errors
    summarize = metrics_module.summarize
    eps_t = metrics_module.EPS_T

    metric_sha = hashlib.sha256(
        Path(metrics_module.__file__).read_bytes()
    ).hexdigest()[:8]

    print(
        f"[metrics] protocol={metrics_module.PROTOCOL}, "
        f"source_sha8={metric_sha}; primary translation=sign-free",
        flush=True,
    )

    ann = Path(args.ann)

    def read_poses(path, expected_n=None):
        print(f"[load] {path}", flush=True)
        poses = np.asarray(joblib.load(path), dtype=np.float64)

        if poses.ndim != 3 or poses.shape[1:] != (4, 4):
            raise ValueError(f"Wrong pose shape: {path}: {poses.shape}")
        if len(poses) == 0:
            raise ValueError(f"Empty pose file: {path}")
        if expected_n is not None and len(poses) != expected_n:
            raise ValueError(f"GT/noisy length mismatch: {path}")
        if not np.isfinite(poses).all():
            raise ValueError(f"Non-finite poses: {path}")
        if not np.allclose(poses[:, 3], [0, 0, 0, 1], atol=1e-6):
            raise ValueError(f"Invalid homogeneous rows: {path}")

        rotations = poses[:, :3, :3]
        products = rotations.transpose(0, 2, 1) @ rotations
        if not np.allclose(products, np.eye(3), atol=2e-3):
            raise ValueError(f"Non-orthogonal rotations: {path}")
        if not np.allclose(np.linalg.det(rotations), 1.0, atol=2e-3):
            raise ValueError(f"Invalid rotation determinants: {path}")
        return poses

    gt = read_poses(ann / "extrinsics.joblib")
    ranges = [
        (int(s), int(e))
        for s, e in joblib.load(ann / "seq_ranges.joblib")
    ]

    previous_end = 0
    for s, e in ranges:
        if s != previous_end or not s < e <= len(gt):
            raise ValueError(f"Invalid sequence range: {(s, e)}")
        previous_end = e
    if previous_end != len(gt):
        raise ValueError("Sequence ranges do not cover all GT poses")

    span = (args.frames - 1) * args.stride + 1
    eligible = [(s, e) for s, e in ranges if e - s >= span]
    if not eligible:
        raise ValueError("No sequences can supply the requested window")

    rng = np.random.default_rng(args.seed)
    scene_choices = rng.integers(0, len(eligible), size=args.n)
    picks = []
    for choice in scene_choices:
        s, e = eligible[int(choice)]
        # Inclusive last legal start: e - span.
        picks.append(int(rng.integers(s, e - span + 1)))

    print(
        f"[windows] sequences={len(eligible)}/{len(ranges)}, "
        f"sampled={len(picks)}, unique_starts={len(set(picks))}, "
        f"sampled_sequences={len(set(scene_choices.tolist()))}",
        flush=True,
    )

    up_ok = np.mean([
        estimate_up_axis(gt[s:e]) is not None for s, e in eligible
    ])
    print(
        f"[axis] camera-up heuristic accepted={100 * up_ok:.1f}%; "
        "this is not verified gravity; iid corruption does not use it.",
        flush=True,
    )

    ii, jj = np.triu_indices(args.frames, k=1)
    baselines = []
    for start in picks:
        idx = start + np.arange(args.frames) * args.stride
        centers = gt[idx, :3, 3]
        baselines.append(np.linalg.norm(centers[jj] - centers[ii], axis=1))
    baselines = np.concatenate(baselines)

    print(
        "[GT baseline; declared meters] "
        f"p10/p50/p90={np.percentile(baselines, [10, 50, 90])}; "
        f"below_EPS_T={int((baselines < eps_t).sum())}/{len(baselines)}",
        flush=True,
    )

    def quantiles(values):
        values = values[np.isfinite(values)]
        if not values.size:
            return "N/A"
        median, p90 = np.percentile(values, [50, 90])
        return f"{median:.4f}/{p90:.4f}"

    for version in range(1, 6):
        path = ann / f"noisy_extrinsics_v{version}.joblib"
        noisy = read_poses(path, expected_n=len(gt))
        rotations, translations = [], []

        for index, start in enumerate(picks, 1):
            idx = start + np.arange(args.frames) * args.stride
            r, t, _ = pairwise_errors(gt[idx], noisy[idx])
            rotations.append(r)
            translations.append(t)

            if index % 50 == 0:
                print(
                    f"[measure] v{version}: {index}/{len(picks)} windows",
                    flush=True,
                )

        r = np.concatenate(rotations)
        t = np.concatenate(translations)
        result = summarize(r, t)
        valid = np.isfinite(t)
        folded = np.minimum(t[valid], 180.0 - t[valid])

        if "RTA5_dir" not in result:
            raise RuntimeError("Expected the updated v3.5 metric implementation")

        role = "train" if version <= 4 else "archived realization"
        print(
            f"[v{version}; {role}] "
            f"RRA@2={result['RRA2']:.2f} "
            f"RRA@5={result['RRA5']:.2f} | "
            f"RTA@2={result['RTA2']:.2f} "
            f"RTA@5={result['RTA5']:.2f} "
            f"AUC@30={result['AUC30']:.2f} | "
            f"RTA-dir@5={result['RTA5_dir']:.2f} "
            f"AUC-dir@30={result['AUC30_dir']:.2f} | "
            f"nR={result['n_pairs_R']} nT={result['n_pairs_T']}",
            flush=True,
        )
        print(
            f"  error_deg median/p90: R={quantiles(r)} "
            f"T-sign-free={quantiles(folded)} "
            f"T-directed={quantiles(t)}",
            flush=True,
        )
        del noisy

    faulthandler.cancel_dump_traceback_later()
    print("[PASS] file integrity and sampled prior diagnostics completed.")


if __name__ == "__main__":
    main()