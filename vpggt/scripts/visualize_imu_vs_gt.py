"""Visualize GT trajectory vs IMU dead-reckoning for a TartanAir V2 sequence.

Usage:
    python scripts/visualize_imu_vs_gt.py \
        --seq ../datasets/processed/tartanair_v2/AbandonedFactory2/Easy/P000 \
        --output ../outputs/figures/imu_vs_gt.png
"""

import argparse
import os
import sys
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.gridspec import GridSpec
from scipy.spatial.transform import Rotation as R
sys.path.insert(0, os.path.dirname(
    os.path.dirname(
        os.path.dirname(os.path.abspath(__file__)))))
from vpggt.datasets.utils.imu_dr import load_axis_map, window_dead_reckoning


GRAVITY_WORLD = np.array([0.0, 0.0, -9.81])


def remove_gravity(acc_body: np.ndarray, R_c2w: np.ndarray) -> np.ndarray:
    """Fallback: subtract gravity using GT rotation when acc_nograv_body unavailable."""
    g_body = R_c2w.T @ GRAVITY_WORLD
    return acc_body - g_body[np.newaxis, :]


def load_sequence(seq_dir: str):
    """Load GT poses and IMU readings from a processed sequence."""
    cam_files = sorted([f for f in os.listdir(seq_dir) if f.endswith('_cam.npz')])
    imu_files = sorted([f for f in os.listdir(seq_dir) if f.endswith('_imu.npz')])
    n = min(len(cam_files), len(imu_files))

    gt_poses, imu_acc_raw, imu_acc_nograv = [], [], []
    imu_gyro, imu_times, cam_times = [], [], []
    has_file_nograv = False

    for i in range(n):
        cam  = np.load(os.path.join(seq_dir, cam_files[i]))
        pose = cam['camera_pose'].astype(np.float64)
        gt_poses.append(pose)

        imu     = np.load(os.path.join(seq_dir, imu_files[i]))
        acc_raw = imu['acc'].astype(np.float64)
        imu_acc_raw.append(acc_raw)

        if 'acc_nograv_body' in imu:
            imu_acc_nograv.append(imu['acc_nograv_body'].astype(np.float64))
            has_file_nograv = True
        else:
            imu_acc_nograv.append(remove_gravity(acc_raw, pose[:3, :3]))

        imu_gyro.append(imu['gyro'].astype(np.float64))
        imu_times.append(imu['t_imu'].astype(np.float64))
        cam_times.append(float(imu['t_cam']))

    return (gt_poses, imu_acc_raw, imu_acc_nograv,
            imu_gyro, imu_times, cam_times, has_file_nograv)


def imu_dead_reckoning(gt_poses, imu_acc_nograv, imu_gyro, imu_times, seq_dir,
                       window=0, start=0, spec="clean", seed=0):
    from vpggt.datasets.utils.imu_dr import IMU_SPECS, draw_imu_biases
    M = load_axis_map()
    c2w = np.stack(gt_poses)
    N = len(gt_poses)
    rng = np.random.default_rng(seed)
    sp = IMU_SPECS.get(spec) if isinstance(spec, str) else spec
    bias = draw_imu_biases(sp, rng) if sp is not None else None
    # ══ expose the corrupted stream so panels (f)(g)(h) show what the
    # integrator actually consumed; otherwise clean and consumer figures are
    # identical in those panels and the reader is misled. ══
    corrupted = None
    if sp is not None:
        rate = 100.0
        r2 = np.random.default_rng(seed + 1)
        corrupted = (
            [g + bias[0] + r2.normal(0.0, sp["gyro_nd"] * np.sqrt(rate), g.shape) for g in imu_gyro],
            [a + bias[1] + r2.normal(0.0, sp["acc_nd"] * np.sqrt(rate), a.shape) for a in imu_acc_nograv],
        )
    kw = dict(M=M, spec=sp, bias=bias, rng=rng)
    if window and window > 0:
        out = [c2w[i].copy() for i in range(start + 1)]
        for s0 in range(start, N - 1, window):
            e0 = min(s0 + window, N - 1)
            dr = window_dead_reckoning(seq_dir, c2w, s0, e0, **kw)
            out.extend([dr[i] for i in range(1, e0 - s0 + 1)])
        return out[:N], corrupted                                            # ══ v5 ══
    dr = window_dead_reckoning(seq_dir, c2w, start, N - 1, **kw)
    return ([c2w[i].copy() for i in range(start)] + [dr[i] for i in range(len(dr))]), corrupted   # ══ v5 ══


def extract_positions_and_orientations(poses):
    positions = np.array([p[:3, 3] for p in poses])
    eulers    = np.array([
        R.from_matrix(p[:3, :3]).as_euler('ZYX', degrees=True) for p in poses
    ])
    return positions, eulers


def plot_all(gt_poses, imu_poses, imu_acc_raw, imu_acc_nograv,
             imu_gyro, imu_times, cam_times, seq_name, output_path,
             gravity_from_file=False, window=0, spec="clean"):

    gt_pos,  gt_euler = extract_positions_and_orientations(gt_poses)
    imu_pos, _        = extract_positions_and_orientations(imu_poses)
    n_frames          = len(gt_poses)

    all_acc_raw  = np.vstack(imu_acc_raw)
    all_acc_ng   = np.vstack(imu_acc_nograv)
    all_gyro     = np.vstack(imu_gyro)
    all_t        = np.concatenate(imu_times)
    t_rel        = all_t - all_t[0]
    acc_raw_norm = np.linalg.norm(all_acc_raw, axis=1)
    acc_ng_norm  = np.linalg.norm(all_acc_ng, axis=1)
    pos_error    = np.linalg.norm(imu_pos - gt_pos, axis=1)
    colors       = ['#e41a1c', '#377eb8', '#4daf4a']

    fig = plt.figure(figsize=(22, 17))
    fig.suptitle(
        f"GT Trajectory vs. IMU Dead-Reckoning  (gravity-compensated)\n"
        f"Sequence: {seq_name}   |   {n_frames} frames",
        fontsize=15, fontweight='bold',
    )
    gs = GridSpec(3, 3, figure=fig, hspace=0.40, wspace=0.33)

    # ── (a) 3D: GT + IMU DR comparison ──
    ax3d = fig.add_subplot(gs[0, 0], projection='3d')
    ax3d.plot(*gt_pos.T,  'b-',  lw=2.0, label='GT', alpha=0.9)
    ax3d.plot(*imu_pos.T, 'r--', lw=1.2, label='IMU DR', alpha=0.7)
    ax3d.scatter(*gt_pos[0],   c='green',  s=120, marker='o', zorder=5, label='Start')
    ax3d.scatter(*gt_pos[-1],  c='blue',   s=100, marker='x', zorder=5, label='End (GT)')
    ax3d.scatter(*imu_pos[-1], c='red',    s=100, marker='^', zorder=5, label='End (DR)')
    ax3d.set_xlabel('X (m)', fontsize=9)
    ax3d.set_ylabel('Y (m)', fontsize=9)
    ax3d.set_zlabel('Z (m)', fontsize=9)
    ax3d.set_title('(a) 3D Trajectory: GT vs IMU DR', fontsize=11)
    ax3d.legend(fontsize=7, loc='upper left')

    # ── (b) XY Top-Down ──
    ax_xy = fig.add_subplot(gs[0, 1])
    ax_xy.plot(gt_pos[:, 0],  gt_pos[:, 1],  'b-',  lw=2.0, label='GT')
    ax_xy.plot(imu_pos[:, 0], imu_pos[:, 1], 'r--', lw=1.2, label='IMU DR', alpha=0.7)
    ax_xy.scatter(*gt_pos[0, :2],  c='green', s=100, marker='o', zorder=5, label='Start')
    ax_xy.scatter(*gt_pos[-1, :2], c='blue',  s=80,  marker='x', zorder=5, label='End (GT)')
    ax_xy.scatter(*imu_pos[-1, :2],c='red',   s=80,  marker='^', zorder=5, label='End (DR)')
    ax_xy.set_xlabel('X (m)', fontsize=10)
    ax_xy.set_ylabel('Y (m)', fontsize=10)
    ax_xy.set_title('(b) Top-Down View (XY)', fontsize=11)
    ax_xy.legend(fontsize=8)
    ax_xy.grid(True, alpha=0.3)

    # ── (c) Drift accumulation ──
    ax_err = fig.add_subplot(gs[0, 2])
    ax_err.plot(pos_error, 'r-', lw=1.5)
    ax_err.fill_between(range(n_frames), pos_error, alpha=0.15, color='red')
    ax_err.set_xlabel('Frame Index', fontsize=10)
    ax_err.set_ylabel('Position Error (m)', fontsize=10)
    ax_err.set_title(f"(c) Drift per frame  |  DR window = {window if window else 'full'}, spec = {spec}", fontsize=11)
    ax_err.grid(True, alpha=0.3)

    # ── (d) GT Position components ──
    ax_pos = fig.add_subplot(gs[1, 0])
    for j, lbl in enumerate(['X', 'Y', 'Z']):
        ax_pos.plot(gt_pos[:, j], color=colors[j], label=lbl, lw=1.2)
    ax_pos.set_xlabel('Frame Index', fontsize=10)
    ax_pos.set_ylabel('Position (m)', fontsize=10)
    ax_pos.set_title('(d) GT Position Components', fontsize=11)
    ax_pos.legend(fontsize=9); ax_pos.grid(True, alpha=0.3)

    # ── (e) GT Orientation ──
    ax_eul = fig.add_subplot(gs[1, 1])
    for j, lbl in enumerate(['Yaw', 'Pitch', 'Roll']):
        ax_eul.plot(gt_euler[:, j], color=colors[j], label=lbl, lw=1.2)
    ax_eul.set_xlabel('Frame Index', fontsize=10)
    ax_eul.set_ylabel('Angle (deg)', fontsize=10)
    ax_eul.set_title('(e) GT Orientation (Euler ZYX)', fontsize=11)
    ax_eul.legend(fontsize=9); ax_eul.grid(True, alpha=0.3)

    # ── (f) Acc norm comparison ──
    ax_acc = fig.add_subplot(gs[1, 2])
    ax_acc.plot(t_rel, acc_raw_norm, color='gray',   lw=0.5, alpha=0.5, label='||acc_raw||')
    ax_acc.plot(t_rel, acc_ng_norm,  color='purple',  lw=0.7, alpha=0.8, label='||acc_nograv||')
    ax_acc.axhline(9.81, color='red', ls='--', lw=1.5, label='g = 9.81')
    ax_acc.set_xlabel('Time (s)', fontsize=10)
    ax_acc.set_ylabel('||acc|| (m/s²)', fontsize=10)
    ax_acc.set_title('(f) Acc Norm: Raw vs Gravity-Free', fontsize=11)
    ax_acc.legend(fontsize=8); ax_acc.grid(True, alpha=0.3)

    # ── (g) Gyroscope ──
    ax_gyro = fig.add_subplot(gs[2, 0])
    n_plot = min(len(t_rel), len(all_gyro))
    for j, lbl in enumerate(['ωx', 'ωy', 'ωz']):
        ax_gyro.plot(t_rel[:n_plot], all_gyro[:n_plot, j],
                     color=colors[j], label=lbl, lw=0.5, alpha=0.7)
    ax_gyro.set_xlabel('Time (s)', fontsize=10)
    ax_gyro.set_ylabel('Angular Velocity (rad/s)', fontsize=10)
    ax_gyro.set_title('(g) Raw Gyroscope Readings', fontsize=11)
    ax_gyro.legend(fontsize=8); ax_gyro.grid(True, alpha=0.3)

    # ── (h) Gravity-compensated acc components ──
    ax_ng = fig.add_subplot(gs[2, 1])
    for j, lbl in enumerate(['ax', 'ay', 'az']):
        ax_ng.plot(t_rel, all_acc_ng[:, j],
                   color=colors[j], label=lbl, lw=0.5, alpha=0.7)
    ax_ng.axhline(0, color='black', ls='--', lw=0.8, alpha=0.5)
    ax_ng.set_xlabel('Time (s)', fontsize=10)
    ax_ng.set_ylabel('Linear Acc (m/s²)', fontsize=10)
    ax_ng.set_title('(h) Gravity-Compensated Acc (body frame)', fontsize=11)
    ax_ng.legend(fontsize=8); ax_ng.grid(True, alpha=0.3)

    # ── (i) Summary ──
    ax_txt = fig.add_subplot(gs[2, 2])
    ax_txt.axis('off')
    traj_len = np.sum(np.linalg.norm(np.diff(gt_pos, axis=0), axis=1))
    dur      = cam_times[-1] - cam_times[0]
    grav_src = 'acc_nograv_body (file)' if gravity_from_file else 'GT-rotation estimate'
    stats = (
        f"Sequence:           {seq_name}\n"
        f"Total frames:       {n_frames}\n"
        f"Traj. length:       {traj_len:.2f} m\n"
        f"Duration:           {dur:.1f} s\n"
        f"Mean speed:         {traj_len/dur:.2f} m/s\n"
        f"IMU samples/frame:  ~{len(all_t)//n_frames}\n"
        f"Mean ||acc_raw||:   {acc_raw_norm.mean():.2f} m/s²\n"
        f"Mean ||acc_ng||:    {acc_ng_norm.mean():.2f} m/s²\n"
        f"Final DR drift:     {pos_error[-1]:.3f} m\n"
        f"Drift / traj:       {pos_error[-1]/traj_len*100:.1f}%\n"
        f"Gravity src:        {grav_src}"
    )
    ax_txt.text(0.04, 0.5, stats, fontsize=10.5, family='monospace',
                va='center',
                bbox=dict(boxstyle='round', facecolor='lightyellow', alpha=0.8))
    ax_txt.set_title('(i) Summary Statistics', fontsize=11)

    os.makedirs(os.path.dirname(os.path.abspath(output_path)), exist_ok=True)
    fig.savefig(output_path, dpi=200, bbox_inches='tight')
    print(f"✅ Saved: {output_path}")
    plt.close()


def main():
    parser = argparse.ArgumentParser(
        description="Visualize GT vs IMU Dead-Reckoning trajectory"
    )
    parser.add_argument("--seq",    required=True,
                        help="Path to processed sequence dir")
    parser.add_argument("--output", default="figures/imu_vs_gt.png")
    parser.add_argument("--window", type=int, default=0,
                        help="re-anchor DR every W frames (0 = full trajectory)") 
    parser.add_argument("--start", type=int, default=5,
                        help="skip spline-boundary frames at sequence start")     
    parser.add_argument("--spec", default="clean",
                        choices=["clean", "mems_consumer", "mems_tactical"])     
    args = parser.parse_args()

    seq_name = (
        os.path.basename(os.path.dirname(args.seq.rstrip('/')))
        + '/' + os.path.basename(args.seq.rstrip('/'))
    )

    print(f"Loading: {args.seq}")
    (gt_poses, imu_acc_raw, imu_acc_nograv,
     imu_gyro, imu_times, cam_times, has_file_nograv) = load_sequence(args.seq)
    print(f"  {len(gt_poses)} frames loaded")
    print(f"  Gravity source: "
          f"{'acc_nograv_body (file)' if has_file_nograv else 'GT-rotation estimate'}")

    print("Running IMU dead-reckoning...")
    imu_poses, corrupted = imu_dead_reckoning(                               # ══ v5 ══
        gt_poses, imu_acc_nograv, imu_gyro, imu_times, args.seq,
        window=args.window, start=args.start, spec=args.spec
    )
    if corrupted is not None:                                                # ══ v5 ══
        imu_gyro, imu_acc_nograv = corrupted[0], corrupted[1]                # ══ v5 ══

    print("Plotting...")
    plot_all(gt_poses, imu_poses, imu_acc_raw, imu_acc_nograv,
             imu_gyro, imu_times, cam_times, seq_name, args.output,
             gravity_from_file=has_file_nograv,
             window=args.window,
             spec=args.spec)


if __name__ == "__main__":
    main()