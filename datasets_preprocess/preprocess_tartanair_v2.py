"""Preprocess TartanAir V2 → per-frame npz, with IMU aligned to camera frames.

Verified format (AbandonedFactory2/Data_hard/P000):
  - RGB:   640×640×3 uint8
  - Depth: RGBA uint8 PNG → .view(float32)[:,:,0], unit=meters
  - Pose:  (N, 7) [x,y,z,qx,qy,qz,qw], NED frame
  - IMU:   ~10× camera rate; acc(M,3), gyro(M,3), imu_time(M,), cam_time(N,)
  - Intrinsics: fx=fy=320, cx=cy=320 (640×640)
"""

import argparse
import os
import os.path as osp
import shutil
import cv2
import numpy as np
from tqdm import tqdm
from scipy.spatial.transform import Rotation as R

INTRINSICS_V2 = np.array([
    [320.0, 0.0, 320.0],
    [0.0, 320.0, 320.0],
    [0.0, 0.0,   1.0],
], dtype=np.float32)

CAMERA   = "lcam_front"
DIFF_MAP = {"Data_easy": "Easy", "Data_hard": "Hard"}


def read_depth_v2(path: str) -> np.ndarray:
    """Read V2 depth: RGBA uint8 PNG → float32 meters, shape (H, W)."""
    img = cv2.imread(path, cv2.IMREAD_UNCHANGED)  # (H, W, 4) uint8
    assert img is not None, f"Failed to read depth: {path}"
    depth = img.view(np.float32)                  # (H, W, 1) float32
    return depth[:, :, 0]                         # (H, W)


def ned_to_opencv(x, y, z, qx, qy, qz, qw) -> np.ndarray:
    """Convert TartanAir NED pose to OpenCV camera-to-world (4×4)."""
    rot = R.from_quat([qx, qy, qz, qw]).as_matrix()
    c2w = np.eye(4, dtype=np.float32)
    c2w[:3, :3] = rot
    c2w[:3,  3] = [x, y, z]
    # NED → standard: swap axes
    w2c = np.linalg.inv(c2w)
    w2c = w2c[[1, 2, 0, 3]]
    return np.linalg.inv(w2c).astype(np.float32)


def align_imu_to_frames(
    imu_dir: str, frame_num: int,
) -> list[dict] | None:
    """Slice IMU data into per-frame segments using cam_time as anchor.

    Returns list of dicts (one per camera frame), each with:
        acc:   (K, 3) float64  - accelerometer samples in this frame window
        gyro:  (K, 3) float64  - gyroscope samples in this frame window
        t_imu: (K,)   float64  - IMU timestamps for these samples
        t_cam: float32         - camera frame timestamp
    """
    try:
        acc      = np.load(osp.join(imu_dir, "acc.npy"))       # (M, 3)
        gyro     = np.load(osp.join(imu_dir, "gyro.npy"))      # (M, 3)
        imu_time = np.load(osp.join(imu_dir, "imu_time.npy"))  # (M,)
        cam_time = np.load(osp.join(imu_dir, "cam_time.npy"))  # (N,)
    except FileNotFoundError as e:
        print(f"  ⚠️  IMU file missing: {e}")
        return None

    assert len(cam_time) == frame_num, (
        f"cam_time length {len(cam_time)} != frame_num {frame_num}"
    )

    frames_imu = []
    for i in range(frame_num):
        t_start = cam_time[i - 1] if i > 0 else imu_time[0]
        t_end   = cam_time[i]

        # IMU samples in [t_start, t_end]
        mask = (imu_time >= t_start) & (imu_time <= t_end)
        frames_imu.append({
            "acc":   acc[mask],
            "gyro":  gyro[mask],
            "t_imu": imu_time[mask],
            "t_cam": float(cam_time[i]),
        })

    return frames_imu


def process_trajectory(traj_dir: str, out_dir: str, save_imu: bool = True) -> int:
    """Convert one V2 trajectory to per-frame files."""
    rgb_dir   = osp.join(traj_dir, f"image_{CAMERA}")
    depth_dir = osp.join(traj_dir, f"depth_{CAMERA}")
    pose_file = osp.join(traj_dir, f"pose_{CAMERA}.txt")
    imu_dir   = osp.join(traj_dir, "imu")

    if not osp.isfile(pose_file):
        print(f"  ⚠️  No pose file in {traj_dir}, skipping")
        return 0

    poses = np.loadtxt(pose_file)
    frame_num = len(poses)

    rgb_files = sorted([
        f for f in os.listdir(rgb_dir) if f.endswith('.png')
    ])
    depth_files = sorted([
        f for f in os.listdir(depth_dir) if f.endswith('.png')
    ])

    n = min(len(rgb_files), len(depth_files), frame_num)
    if n < frame_num:
        print(f"  ⚠️  {traj_dir}: using {n}/{frame_num} frames")

    # Pre-align IMU
    imu_frames = None
    if save_imu and osp.isdir(imu_dir):
        imu_frames = align_imu_to_frames(imu_dir, frame_num)

    os.makedirs(out_dir, exist_ok=True)

    for i in range(n):
        # ── RGB ──
        shutil.copy2(
            osp.join(rgb_dir, rgb_files[i]),
            osp.join(out_dir, f"{i:06d}_rgb.png"),
        )

        # ── Depth → float32 npy ──
        depth = read_depth_v2(osp.join(depth_dir, depth_files[i]))
        np.save(osp.join(out_dir, f"{i:06d}_depth.npy"), depth)

        # ── Pose ──
        c2w = ned_to_opencv(*poses[i])
        np.savez(
            osp.join(out_dir, f"{i:06d}_cam.npz"),
            camera_pose=c2w,
            camera_intrinsics=INTRINSICS_V2,
        )

        # ── IMU (per-frame slice) ──
        if imu_frames is not None:
            frame_imu = imu_frames[i]
            np.savez(
                osp.join(out_dir, f"{i:06d}_imu.npz"),
                acc    = frame_imu["acc"].astype(np.float32),
                gyro   = frame_imu["gyro"].astype(np.float32),
                t_imu  = frame_imu["t_imu"].astype(np.float64),
                t_cam  = np.float32(frame_imu["t_cam"]),
            )

    return n


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--tartanair_dir", default="datasets/raw/tartanair_v2")
    parser.add_argument("--output_dir",    default="datasets/processed/tartanair_v2")
    parser.add_argument("--no_imu", action="store_true")
    args = parser.parse_args()

    os.makedirs(args.output_dir, exist_ok=True)

    envs = sorted([
        d for d in os.listdir(args.tartanair_dir)
        if osp.isdir(osp.join(args.tartanair_dir, d)) and not d.startswith('.')
    ])

    total = 0
    for env in tqdm(envs, desc="Environments"):
        for v2_diff, out_diff in DIFF_MAP.items():
            diff_dir = osp.join(args.tartanair_dir, env, v2_diff)
            if not osp.isdir(diff_dir):
                continue

            trajs = sorted([
                d for d in os.listdir(diff_dir)
                if osp.isdir(osp.join(diff_dir, d)) and d.startswith("P")
            ])

            for traj in tqdm(trajs, desc=f"  {env}/{out_diff}", leave=False):
                out_path = osp.join(args.output_dir, env, out_diff, traj)
                n = process_trajectory(
                    osp.join(diff_dir, traj), out_path,
                    save_imu=not args.no_imu,
                )
                total += n
                if n > 0:
                    tqdm.write(f"  ✅ {env}/{out_diff}/{traj}: {n} frames")

    print(f"\n✅ Done. Total frames: {total}")


if __name__ == "__main__":
    main()