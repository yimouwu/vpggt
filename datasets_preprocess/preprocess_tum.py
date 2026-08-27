"""Preprocess TUM RGB-D fr3 sequences to CUT3R-compatible per-frame npz format."""

import argparse
import os
import os.path as osp
import shutil
import numpy as np
from PIL import Image
from tqdm import tqdm
from scipy.spatial.transform import Rotation as R
from utils.associate import read_file_list, associate

# TUM Freiburg3 camera intrinsics (fixed)
FR3_INTRINSICS = np.array([
    [535.4,   0.0, 320.1],
    [  0.0, 539.2, 247.6],
    [  0.0,   0.0,   1.0],
], dtype=np.float32)

DEPTH_SCALE = 5000.0  # TUM depth PNG: pixel_value / 5000 = meters

SEQUENCES = [
    "rgbd_dataset_freiburg3_walking_halfsphere",
    "rgbd_dataset_freiburg3_sitting_halfsphere",
    "rgbd_dataset_freiburg3_walking_xyz",
    "rgbd_dataset_freiburg3_sitting_xyz",
]


def load_poses(gt_path: str) -> dict[float, np.ndarray]:
    """Parse groundtruth.txt → {timestamp: c2w 4×4 matrix}."""
    poses = {}
    with open(gt_path) as f:
        for line in f:
            if line.startswith('#'):
                continue
            parts = line.strip().split()
            if len(parts) != 8:
                continue
            ts = float(parts[0])
            tx, ty, tz = map(float, parts[1:4])
            qx, qy, qz, qw = map(float, parts[4:8])

            rot = R.from_quat([qx, qy, qz, qw]).as_matrix()
            T = np.eye(4, dtype=np.float32)
            T[:3, :3] = rot
            T[:3,  3] = [tx, ty, tz]
            poses[ts] = T
    return poses


def nearest_pose(
    poses: dict[float, np.ndarray], timestamp: float,
) -> np.ndarray | None:
    """Find pose with nearest timestamp (within 0.02s)."""
    ts_arr = np.array(list(poses.keys()))
    diffs = np.abs(ts_arr - timestamp)
    idx = np.argmin(diffs)
    if diffs[idx] > 0.02:
        return None
    return poses[ts_arr[idx]]


def process_sequence(raw_dir: str, out_dir: str, seq_name: str):
    seq_dir = osp.join(raw_dir, seq_name)
    out_seq = osp.join(out_dir, seq_name)
    os.makedirs(out_seq, exist_ok=True)

    # ── Associate RGB ↔ Depth ──
    rgb_list   = read_file_list(osp.join(seq_dir, "rgb.txt"))
    depth_list = read_file_list(osp.join(seq_dir, "depth.txt"))
    matches = associate(rgb_list, depth_list, offset=0.0, max_difference=0.02)

    # ── Load GT poses ──
    poses = load_poses(osp.join(seq_dir, "groundtruth.txt"))

    frame_idx = 0
    skipped = 0
    for ts_rgb, ts_dep in tqdm(matches, desc=seq_name):
        # Find nearest pose
        c2w = nearest_pose(poses, ts_rgb)
        if c2w is None:
            skipped += 1
            continue

        # ── RGB ──
        rgb_file = rgb_list[ts_rgb][0]  # e.g. "rgb/1341845948.747856.png"
        src_rgb = osp.join(seq_dir, rgb_file)
        dst_rgb = osp.join(out_seq, f"{frame_idx:06d}_rgb.png")
        shutil.copy2(src_rgb, dst_rgb)

        # ── Depth → float32 meters ──
        dep_file = depth_list[ts_dep][0]  # e.g. "depth/1341845948.747899.png"
        depth_png = np.array(Image.open(osp.join(seq_dir, dep_file)), dtype=np.float32)
        depth_m = depth_png / DEPTH_SCALE  # → meters
        depth_m[depth_png == 0] = 0.0      # invalid pixels stay 0
        np.save(osp.join(out_seq, f"{frame_idx:06d}_depth.npy"), depth_m)

        # ── Camera params ──
        np.savez(
            osp.join(out_seq, f"{frame_idx:06d}_cam.npz"),
            camera_pose=c2w.astype(np.float32),
            camera_intrinsics=FR3_INTRINSICS,
        )

        frame_idx += 1

    print(f"  ✅ {seq_name}: {frame_idx} frames saved, {skipped} skipped (no pose)")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--tum_dir", default="datasets/raw",
                        help="Parent dir containing rgbd_dataset_freiburg3_* folders")
    parser.add_argument("--output_dir", default="datasets/processed/tum")
    parser.add_argument("--sequences", nargs="*", default=SEQUENCES)
    args = parser.parse_args()

    os.makedirs(args.output_dir, exist_ok=True)
    for seq in args.sequences:
        if not osp.isdir(osp.join(args.tum_dir, seq)):
            print(f"⚠️  Skipping {seq}: directory not found")
            continue
        process_sequence(args.tum_dir, args.output_dir, seq)

    print("\n✅ TUM preprocessing complete.")


if __name__ == "__main__":
    main()