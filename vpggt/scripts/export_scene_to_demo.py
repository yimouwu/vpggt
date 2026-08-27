#!/usr/bin/env python3
"""Export one processed scene to the inference-demo layout.
    python vpggt/scripts/export_scene_to_demo.py \
        --scene datasets/processed/tartanair_v2/Ocean/Hard/P000 \
        --out example/ocean_hard --every 40 --max 8
"""
import argparse, glob, os, shutil
import numpy as np

ap = argparse.ArgumentParser()
ap.add_argument("--scene", required=True)
ap.add_argument("--out", required=True)
ap.add_argument("--every", type=int, default=30)
ap.add_argument("--max", type=int, default=8)
a = ap.parse_args()

cams = sorted(glob.glob(os.path.join(a.scene, "*_cam.npz")))[::a.every][:a.max]
for sub in ("images", "cameras", "depths"):
    os.makedirs(os.path.join(a.out, sub), exist_ok=True)
for c in cams:
    stem = os.path.basename(c)[:-len("_cam.npz")]
    shutil.copy2(c[:-len("_cam.npz")] + "_rgb.png",
                 os.path.join(a.out, "images", stem + ".png"))
    dep = c[:-len("_cam.npz")] + "_depth.npy"
    if os.path.exists(dep):
        shutil.copy2(dep, os.path.join(a.out, "depths", stem + ".npy"))
    z = np.load(c)
    with open(os.path.join(a.out, "cameras", stem + ".txt"), "w") as f:
        for row in z["camera_pose"][:3]:                       # 3x4 c2w
            f.write(" ".join(f"{v:+.7e}" for v in row) + "\n")
        for row in z["camera_intrinsics"]:                     # 3x3 K
            f.write(" ".join(f"{v:.6g}" for v in row) + "\n")
print("exported", len(cams), "frames ->", a.out)