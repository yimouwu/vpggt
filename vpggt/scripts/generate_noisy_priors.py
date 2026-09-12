"""Offline noisy-prior generation for VPGGT (library in vpggt/datasets/utils/sensor_noise.py, CLI here).

For every sequence: load the TIME-ORDERED GT c2w list from the dataset
annotation cache, generate n_versions corrupted trajectories per assigned
sensor profile (versions 1..n-1 for training, version n held out/archived),
save next to the annotations as noisy_extrinsics_v{k}.joblib with layout
identical to extrinsics.joblib (list of 4x4 c2w, same indexing).
"""
import argparse
import os
import sys

sys.path.insert(0, os.path.dirname(
                   os.path.dirname(
                   os.path.dirname(os.path.abspath(__file__)))))

import joblib
import numpy as np
from pathlib import Path

from vpggt.datasets.utils.sensor_noise import SENSOR_PROFILES, corrupt_trajectory, scale_noise_profile

# (annotation_dir, profile, fps) — platform-matched bindings:
# TartanAir v1 = drone pure-inertial (uav_imu, calibrated to TartanAir-V2
# measurement-level strap-down); VKITTI2 = wheel odometry + gyro; TUM = handheld
# consumer inertial; C3VD = EM tracker (i.i.d.). TartanAir-V2 gets NO offline
# files: it is eval-only and its prior comes from --prior imu (measurement-level).
DATASETS = [
    ("datasets/annotations/tartanair_v1_train", "inertial_consumer", 10.0),
    ("datasets/annotations/vkitti2_train",      "odometric_wheel",   10.0),
    ("datasets/annotations/tum_train",          "inertial_handheld", 30.0),
    ("datasets/annotations/c3vd_train",         "em_tracker",        30.0),
]

def process(annotation_dir: str, profile_key: str, fps: float,
            n_versions: int, seed_base: int, overwrite: bool):
    annotation_dir = Path(annotation_dir)
    if not (annotation_dir / "extrinsics.joblib").exists():
        raise FileNotFoundError(
            f"Missing training cache under {annotation_dir}; build it first."
        )
    extr = joblib.load(annotation_dir / "extrinsics.joblib")
    seq_ranges = joblib.load(annotation_dir / "seq_ranges.joblib")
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
        if any(pose is None for pose in noisy):
            raise RuntimeError(
                f"Sequence ranges do not cover the full cache: {annotation_dir}"
            )
        joblib.dump(noisy, out_file)
        print(f"[gen] {out_file} (profile={profile_key}, {len(seq_ranges)} seqs)")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--n_versions", type=int, default=5)   # v1-4 train, v5 archived
    p.add_argument("--seed_base", type=int, default=42)
    p.add_argument("--overwrite", action="store_true")
    args = p.parse_args()
    for d, prof, fps in DATASETS:
        process(d, prof, fps, args.n_versions, args.seed_base, args.overwrite)