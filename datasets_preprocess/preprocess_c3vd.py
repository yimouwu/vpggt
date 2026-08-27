"""Preprocess C3VD colonoscopy dataset → CUT3R-compatible per-frame npz.

Camera model: Olympus CF-HQ190L, Scaramuzza omnidirectional (Table 3).
Effective pinhole K derived from Scaramuzza polynomial:
  - a0 = 769.24 is the near-axis focal length (z→a0 as r→0)
  - cx = 679.54, cy = 543.98 (optical center from calibration)
  - Image size: 1080 × 1350 (H × W)

Key facts:
  - Circular FOV: black corners = outside lens aperture, NOT lens distortion
  - Valid mask  = depth > 0  (depth is 0 outside circular FOV)
  - Occlusion map ≠ valid mask: it marks dynamic self-occlusion (separate meaning)
  - File naming inconsistency:
      color     : {idx}_color.png        (no zero-padding)
      depth     : {idx:04d}_depth.tiff   (4-digit zero-padded)
  - Pose: row-major flattened 4×4 c2w, translation in mm → converted to meters
  - Depth encoding: uint16, linear 0–65535 → 0–100 mm (÷65535×0.1 → meters)

Scaramuzza parameters (C3VD Table 3, Olympus CF-HQ190L):
  a0=769.24, a2=-8.13e-4, a3=-6.26e-7, a4=-1.20e-9
  cx=679.54, cy=543.98
  stretch: e=0.9999, f=2.88e-3, g=-2.96e-3
"""

import argparse
import os
import os.path as osp
import shutil
import numpy as np
import cv2
from tqdm import tqdm

# ── Intrinsics ────────────────────────────────────────────────────────────────
# Derived from Scaramuzza model (C3VD Table 3):
#   Near-axis equivalent pinhole focal length = a0 = 769.24 pixels
#   Optical center: cx=679.54, cy=543.98
# This is valid for near-axis rays; for the circular FOV region (~93% valid
# pixels verified), this approximation is acceptable for reconstruction.

# # Olympus CF-HQ190L, Scaramuzza omnidirectional model
# # cx, cy = optical center (in pixels)
# # a0..a4 = polynomial coefficients (z = a0 + a2*r² + a3*r³ + a4*r⁴)
# # e, f, g = affine/stretch parameters
# SCARAMUZZA_PARAMS = {
#     "width":  1350,
#     "height": 1080,
#     "cx":     679.54,   # optical center x
#     "cy":     543.98,   # optical center y
#     "a0":     769.24,   # polynomial
#     "a2":    -8.13e-4,
#     "a3":    -6.26e-7,
#     "a4":    -1.20e-9,
#     "e":      0.9999,   # stretch
#     "f":      2.88e-3,
#     "g":     -2.96e-3,
# }
C3VD_INTRINSICS = np.array([
    [769.24,   0.0,  679.54],
    [  0.0,  769.24, 543.98],
    [  0.0,    0.0,    1.0 ],
], dtype=np.float32)

# Full Scaramuzza params stored for reference / future undistortion
SCARAMUZZA_PARAMS = {
    "width": 1350, "height": 1080,
    "cx": 679.54,  "cy": 543.98,
    "a0": 769.24,
    "a2": -8.13e-4, "a3": -6.26e-7, "a4": -1.20e-9,
    "e": 0.9999,   "f":  2.88e-3,  "g": -2.96e-3,
}

DEPTH_SCALE = 65535.0 / 0.1   # uint16 → meters  (0–100 mm range)


def read_pose_c2w(line: str) -> np.ndarray:
    """Parse pose.txt line → 4x4 c2w float32, translation in meters.

    C3VD stores pose as row-major flattened matrix where translation
    is in the LAST ROW → need .T to get standard c2w (translation in last col).
    Translation unit: mm → divide by 1000.
    """
    vals = list(map(float, line.strip().split(',')))
    assert len(vals) == 16, f"Expected 16, got {len(vals)}"
    T_stored = np.array(vals, dtype=np.float32).reshape(4, 4)
    c2w = T_stored.T.copy()       
    c2w[:3, 3] /= 1000.0          # mm → meters
    return c2w


def build_file_index(seq_dir: str) -> dict[int, dict]:
    """Index all frames handling the naming inconsistency.

    color : {idx}_color.png       (no zero-padding, e.g. 0_color.png)
    depth : {idx:04d}_depth.tiff  (4-digit padded, e.g. 0000_depth.tiff)

    Returns {frame_idx: {'color': filename, 'depth': filename}}
    Only frames with both color AND depth are included.
    """
    index: dict[int, dict] = {}

    for fname in os.listdir(seq_dir):
        if fname.endswith('_color.png'):
            idx = int(fname.split('_')[0])
            index.setdefault(idx, {})['color'] = fname
        elif fname.endswith('_depth.tiff'):
            idx = int(fname.split('_')[0])
            index.setdefault(idx, {})['depth'] = fname

    return {
        k: v for k, v in index.items()
        if 'color' in v and 'depth' in v
    }


def process_sequence(seq_dir: str, out_dir: str) -> int:
    """Convert one C3VD sequence to CUT3R per-frame format.

    Output per frame i:
      {i:06d}_rgb.png      RGB image (copied as-is, 1080×1350)
      {i:06d}_depth.npy    float32 depth in meters (H×W)
      {i:06d}_mask.npy     bool valid mask: True = depth>0 = inside FOV
      {i:06d}_cam.npz      camera_pose (4×4 c2w), camera_intrinsics (3×3)
    """
    pose_file = osp.join(seq_dir, "pose.txt")
    if not osp.isfile(pose_file):
        print(f"  ⚠️  No pose.txt: {seq_dir}")
        return 0

    with open(pose_file) as fh:
        pose_lines = [l for l in fh.readlines() if l.strip()]

    file_index  = build_file_index(seq_dir)
    sorted_idxs = sorted(file_index.keys())

    n = min(len(sorted_idxs), len(pose_lines))
    if n == 0:
        print(f"  ⚠️  No valid frames: {seq_dir}")
        return 0
    if n < len(pose_lines):
        print(f"  ⚠️  {osp.basename(seq_dir)}: "
              f"{n}/{len(pose_lines)} frames (rgb/depth count mismatch)")

    os.makedirs(out_dir, exist_ok=True)

    for out_i, frame_idx in enumerate(sorted_idxs[:n]):
        files = file_index[frame_idx]

        # ── RGB: copy as-is (circular FOV preserved) ──
        shutil.copy2(
            osp.join(seq_dir, files['color']),
            osp.join(out_dir, f"{out_i:06d}_rgb.png"),
        )

        # ── Depth: uint16 → float32 meters ──
        dep_raw = cv2.imread(
            osp.join(seq_dir, files['depth']),
            cv2.IMREAD_UNCHANGED,
        ).astype(np.float32)
        assert dep_raw is not None and dep_raw.ndim == 2, \
            f"Bad depth: {files['depth']}"

        depth_m = dep_raw / DEPTH_SCALE
        np.save(osp.join(out_dir, f"{out_i:06d}_depth.npy"), depth_m)

        # ── Valid mask: depth > 0 = pixel inside circular FOV ──
        # Note: occlusion.png is NOT used here (it marks dynamic self-occlusion,
        # not the FOV boundary)
        np.save(
            osp.join(out_dir, f"{out_i:06d}_mask.npy"),
            (dep_raw > 0).astype(np.bool_),
        )

        # ── Camera params ──
        np.savez(
            osp.join(out_dir, f"{out_i:06d}_cam.npz"),
            camera_pose=read_pose_c2w(pose_lines[out_i]),
            camera_intrinsics=C3VD_INTRINSICS,
        )

    return n


def main():
    parser = argparse.ArgumentParser(
        description="Preprocess C3VD dataset to CUT3R format"
    )
    parser.add_argument("--c3vd_dir",   default="datasets/raw/c3vd",
                        help="Root dir containing extracted C3VD sequences")
    parser.add_argument("--output_dir", default="datasets/processed/c3vd",
                        help="Output directory for processed data")
    parser.add_argument("--delete_raw", action="store_true",
                        help="Delete raw sequence after processing (saves space)")
    args = parser.parse_args()

    os.makedirs(args.output_dir, exist_ok=True)

    seq_names = sorted([
        d for d in os.listdir(args.c3vd_dir)
        if osp.isdir(osp.join(args.c3vd_dir, d))
    ])
    print(f"Found {len(seq_names)} sequences")

    total = 0
    for seq in tqdm(seq_names, desc="Sequences"):
        # Handle double-nesting: cecum_t1_a/cecum_t1_a/
        inner   = osp.join(args.c3vd_dir, seq, seq)
        seq_dir = inner if osp.isdir(inner) else osp.join(args.c3vd_dir, seq)
        out_dir = osp.join(args.output_dir, seq)

        n = process_sequence(seq_dir, out_dir)
        total += n

        if n > 0:
            tqdm.write(f"  ✅ {seq}: {n} frames")
            if args.delete_raw:
                shutil.rmtree(osp.join(args.c3vd_dir, seq))
                tqdm.write(f"  🗑  raw deleted: {seq}")
        else:
            tqdm.write(f"  ⚠️  {seq}: 0 frames, skipped")

    print(f"\n✅ C3VD preprocessing complete. Total frames: {total}")


if __name__ == "__main__":
    main()