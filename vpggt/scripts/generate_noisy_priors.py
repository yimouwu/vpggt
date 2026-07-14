"""Offline noisy-prior generation for VPGGT (library in vpggt/datasets/utils/sensor_noise.py, CLI here).

For every sequence: load the TIME-ORDERED GT c2w list from the dataset
annotation cache, generate n_versions corrupted trajectories per assigned
sensor profile (versions 1..n-1 for training, version n held out for eval),
save next to the annotations as noisy_extrinsics_v{k}.joblib with layout
identical to extrinsics.joblib (list of 4x4 c2w, same indexing).

Dataset list is intentionally minimal until the data recipe is frozen.
"""
import argparse
import joblib
import numpy as np
from pathlib import Path

from vpggt.datasets.utils.sensor_noise import SENSOR_PROFILES, corrupt_trajectory

# (annotation_dir, profile, fps) — extend as datasets are preprocessed.
# Binding rationale: platform realism (TartanAir=drone, VKITTI2/Waymo=car,
# Co3D/ScanNet-like=iid "solved-per-frame" pose sources).
DATASETS = [
    # ("/mnt/disk3.8-4/annotations/tartanair_annotations", "uav_imu",  10.0),
    # ("/mnt/disk3.8-4/annotations/vkitti2_annotations",   "av_wheel", 10.0),
    # ("/mnt/disk3.8-4/annotations/co3d_annotations",      "em_iid",   30.0),
]


def process(annotation_dir: str, profile_key: str, fps: float,
            n_versions: int, seed_base: int, overwrite: bool):
    annotation_dir = Path(annotation_dir)
    extr = joblib.load(annotation_dir / "extrinsics.joblib")     # list of 4x4 c2w, dataset-global index
    # NOTE: per-sequence boundaries must come from the dataset's sequence
    # bookkeeping (full_idxs segments). Corruption MUST restart at every
    # sequence start (frame 0 anchored). Sketch: seq_ranges.joblib TBD.
    seq_ranges = joblib.load(annotation_dir / "seq_ranges.joblib")  # [(start,end), ...]
    profile = SENSOR_PROFILES[profile_key]
    for v in range(1, n_versions + 1):
        out_file = annotation_dir / f"noisy_extrinsics_v{v}.joblib"
        if out_file.exists() and not overwrite:
            print(f"[skip] {out_file}")
            continue
        rng = np.random.default_rng(seed_base + v)
        noisy = [None] * len(extr)
        for (s, e) in seq_ranges:
            traj = np.stack([np.asarray(extr[i], dtype=np.float64) for i in range(s, e)])
            traj_noisy = corrupt_trajectory(traj, profile, timestamps=None,
                                            default_dt=1.0 / fps, rng=rng)
            for i in range(s, e):
                noisy[i] = traj_noisy[i - s].astype(np.float32)
        joblib.dump(noisy, out_file)
        print(f"[gen] {out_file} (profile={profile_key})")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--n_versions", type=int, default=5)   # v1-4 train, v5 held-out eval
    p.add_argument("--seed_base", type=int, default=42)
    p.add_argument("--overwrite", action="store_true")
    args = p.parse_args()
    for d, prof, fps in DATASETS:
        process(d, prof, fps, args.n_versions, args.seed_base, args.overwrite)