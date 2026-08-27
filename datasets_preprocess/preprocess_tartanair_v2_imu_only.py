"""Re-process IMU for TartanAir V2 -- v2: adds velocity + window start time.

Per-frame npz keys (v1 keys unchanged, three added):
  acc, acc_nograv_body, gyro, t_imu, t_cam        (as before)
  t_start    float64  start of this frame's IMU window (= cam_time[i-1]);
                      closes the head-interval coverage gap in integration.
  vel_world  [n,3]    simulator GT velocity (world frame) at the window's
                      samples; vel_world[0] anchors dead reckoning (a real
                      platform's fix includes velocity).
  ori_world  [n,*]    raw slice of ori_global, stored for diagnostics only.

Per tartanair.org/modalities: the shipped IMU is NOISE-FREE ground truth
(spline-differentiated poses), body frame co-located/synchronized with
lcam_front; realistic noise is to be injected downstream (see imu_dr.py).
"""

import os
import os.path as osp
import numpy as np
from tqdm import tqdm

CAMERA   = "lcam_front"
DIFF_MAP = {"Data_easy": "Easy", "Data_hard": "Hard"}

REQUIRED = {
    "acc":             "acc.npy",
    "acc_nograv_body": "acc_nograv_body.npy",
    "gyro":            "gyro.npy",
    "imu_time":        "imu_time.npy",
    "cam_time":        "cam_time.npy",
}
OPTIONAL = {
    "vel_global": "vel_global.npy",
    "ori_global": "ori_global.npy",
}


def align_imu_to_frames(imu_dir: str, frame_num: int):
    data = {}
    for key, fname in REQUIRED.items():
        path = osp.join(imu_dir, fname)
        if not osp.isfile(path):
            print(f"  missing: {fname}")
            return None
        data[key] = np.load(path)
    for key, fname in OPTIONAL.items():
        path = osp.join(imu_dir, fname)
        data[key] = np.load(path) if osp.isfile(path) else None
        if data[key] is not None and len(data[key]) != len(data["imu_time"]):
            print(f"  length mismatch in {fname}, dropping it")
            data[key] = None

    imu_time = data["imu_time"].astype(np.float64)
    cam_time = data["cam_time"].astype(np.float64)
    if len(cam_time) != frame_num:
        print(f"  cam_time {len(cam_time)} != frame_num {frame_num}")
        return None

    frames = []
    for i in range(frame_num):
        t_start = cam_time[i - 1] if i > 0 else (imu_time[0] - 1e-6)
        t_end = cam_time[i]
        s = np.searchsorted(imu_time, t_start, side="right")
        e = np.searchsorted(imu_time, t_end, side="right")
        if s >= e:
            nearest = int(np.argmin(np.abs(imu_time - t_end)))
            s, e = nearest, nearest + 1
        rec = {
            "acc":             data["acc"][s:e],
            "acc_nograv_body": data["acc_nograv_body"][s:e],
            "gyro":            data["gyro"][s:e],
            "t_imu":           imu_time[s:e],
            "t_cam":           t_end,
            "t_start":         t_start,
        }
        if data["vel_global"] is not None:
            rec["vel_world"] = data["vel_global"][s:e]
        if data["ori_global"] is not None:
            rec["ori_world"] = data["ori_global"][s:e]
        frames.append(rec)

    counts = [len(f["acc"]) for f in frames]
    print(f"  IMU: {len(imu_time)} total -> mean {np.mean(counts):.1f} "
          f"samples/frame (min={min(counts)}, max={max(counts)}) "
          f"vel={'yes' if 'vel_world' in frames[0] else 'NO'}")
    return frames


def process_trajectory_imu(raw_traj_dir: str, out_traj_dir: str) -> int:
    imu_dir = osp.join(raw_traj_dir, "imu")
    if not osp.isdir(imu_dir):
        return 0
    frame_num = len([f for f in os.listdir(out_traj_dir) if f.endswith("_cam.npz")])
    if frame_num == 0:
        return 0
    frames = align_imu_to_frames(imu_dir, frame_num)
    if frames is None:
        return 0
    for i, f in enumerate(frames):
        out = {
            "acc":             f["acc"].astype(np.float32),
            "acc_nograv_body": f["acc_nograv_body"].astype(np.float32),
            "gyro":            f["gyro"].astype(np.float32),
            "t_imu":           f["t_imu"].astype(np.float64),
            "t_cam":           np.float64(f["t_cam"]),
            "t_start":         np.float64(f["t_start"]),
        }
        if "vel_world" in f:
            out["vel_world"] = f["vel_world"].astype(np.float64)
        if "ori_world" in f:
            out["ori_world"] = f["ori_world"].astype(np.float64)
        np.savez(osp.join(out_traj_dir, f"{i:06d}_imu.npz"), **out)
    return frame_num


def main():
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--raw_dir",  default="datasets/raw/tartanair_v2")
    parser.add_argument("--proc_dir", default="datasets/processed/tartanair_v2")
    args = parser.parse_args()

    envs = sorted(d for d in os.listdir(args.raw_dir)
                  if osp.isdir(osp.join(args.raw_dir, d)))
    total = 0
    for env in tqdm(envs, desc="Environments"):
        for v2_diff, out_diff in DIFF_MAP.items():
            diff_dir = osp.join(args.raw_dir, env, v2_diff)
            if not osp.isdir(diff_dir):
                continue
            for traj in sorted(d for d in os.listdir(diff_dir)
                               if osp.isdir(osp.join(diff_dir, d)) and d.startswith("P")):
                raw_path = osp.join(diff_dir, traj)
                proc_path = osp.join(args.proc_dir, env, out_diff, traj)
                if not osp.isdir(proc_path):
                    continue
                n = process_trajectory_imu(raw_path, proc_path)
                total += n
                if n:
                    tqdm.write(f"  ok {env}/{out_diff}/{traj}: {n} frames")
    print(f"\nIMU re-processing complete. Total: {total} frames")


if __name__ == "__main__":
    main()