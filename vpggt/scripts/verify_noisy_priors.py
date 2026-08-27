#!/usr/bin/env python3
"""Sanity-check generated noisy priors sit in the light regime (24-frame
relative-pose error vs GT). Numbers feed the paper's noise appendix."""
import joblib
import sys, os
sys.path.insert(0, os.path.dirname(
                   os.path.dirname(
                   os.path.dirname(os.path.abspath(__file__)))))
import numpy as np
from pathlib import Path
from scipy.spatial.transform import Rotation

DATASETS = ["datasets/annotations/tartanair_v1", 
            "datasets/annotations/vkitti2_train", 
            "datasets/annotations/tum_train", 
            "datasets/annotations/c3vd_train"]
W = 24

for d in DATASETS:
    d = Path(d)
    if not (d / "noisy_extrinsics_v1.joblib").exists():
        print(f"[missing] {d}")
        continue
    gt = joblib.load(d / "extrinsics.joblib")
    nz = joblib.load(d / "noisy_extrinsics_v1.joblib")
    ranges = joblib.load(d / "seq_ranges.joblib")
    rng = np.random.default_rng(0)
    rot, tr, tr_abs = [], [], []
    for (s, e) in ranges:
        if e - s < W + 1:
            continue
        for _ in range(20):
            i = int(rng.integers(s, e - W)); j = i + W
            Tg = np.linalg.inv(np.asarray(gt[i], float)) @ np.asarray(gt[j], float)
            Tn = np.linalg.inv(np.asarray(nz[i], float)) @ np.asarray(nz[j], float)
            dR = Tg[:3, :3].T @ Tn[:3, :3]
            rot.append(np.degrees(np.linalg.norm(Rotation.from_matrix(dR).as_rotvec())))
            tr.append(np.linalg.norm(Tn[:3, 3] - Tg[:3, 3])
                      / max(np.linalg.norm(Tg[:3, 3]), 1e-6) * 100)
            tr_abs.append(np.linalg.norm(Tn[:3, 3] - Tg[:3, 3]))
    print(
        f"{d.name:22s}  24f relpose err: "
        f"rot med {np.median(rot):.2f} deg | "
        f"trans med {np.median(tr):.1f}%  "
        f"(abs {np.median(tr_abs)*1000:.1f} mm)  "
        f"p90 {np.percentile(tr, 90):.1f}%"
    )