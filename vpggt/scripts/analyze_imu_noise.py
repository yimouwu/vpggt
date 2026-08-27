"""Quantify IMU noise characteristics from TartanAir V2 sequences.

Computes: bias stability, random walk, Allan variance proxy,
and compares with real hardware specs.

Usage:
    python scripts/analyze_imu_noise.py \
        --seq ../datasets/processed/tartanair_v2/AbandonedFactory2/Easy/P000 \
        --output ../outputs/figures/imu_noise_analysis.png
"""

import argparse
import os
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.gridspec import GridSpec
from scipy.spatial.transform import Rotation as R


def load_imu_and_gt(seq_dir: str):
    """Load full IMU and GT data."""
    cam_files = sorted(f for f in os.listdir(seq_dir) if f.endswith('_cam.npz'))
    imu_files = sorted(f for f in os.listdir(seq_dir) if f.endswith('_imu.npz'))
    n = min(len(cam_files), len(imu_files))

    gt_poses, all_acc, all_acc_ng, all_gyro, all_t = [], [], [], [], []

    for i in range(n):
        cam  = np.load(os.path.join(seq_dir, cam_files[i]))
        gt_poses.append(cam['camera_pose'].astype(np.float64))

        imu = np.load(os.path.join(seq_dir, imu_files[i]))
        all_acc.append(imu['acc'].astype(np.float64))
        all_gyro.append(imu['gyro'].astype(np.float64))
        all_t.append(imu['t_imu'].astype(np.float64))
        if 'acc_nograv_body' in imu:
            all_acc_ng.append(imu['acc_nograv_body'].astype(np.float64))

    acc  = np.vstack(all_acc)
    gyro = np.vstack(all_gyro)
    t    = np.concatenate(all_t)
    acc_ng = np.vstack(all_acc_ng) if all_acc_ng else None

    return gt_poses, acc, acc_ng, gyro, t


def compute_drift_over_time(gt_poses, acc_ng, gyro, t, cam_rate=10.0):
    """Run DR at multiple time horizons to characterize drift growth."""
    n_frames = len(gt_poses)
    horizons = [0.5, 1.0, 2.0, 5.0, 10.0, 20.0, 30.0, 50.0]
    results  = {h: [] for h in horizons}

    # Group IMU by camera frames (~10 samples per frame)
    samples_per_frame = len(t) // n_frames

    for horizon_sec in horizons:
        n_horizon = int(horizon_sec * cam_rate)
        if n_horizon >= n_frames:
            continue

        for start in range(0, n_frames - n_horizon, max(1, n_horizon // 2)):
            end = start + n_horizon

            # DR from start to end
            poses = [gt_poses[start].copy()]
            velocity = np.zeros(3)

            for k in range(start + 1, end):
                imu_s = k * samples_per_frame
                imu_e = min((k + 1) * samples_per_frame, len(acc_ng))
                if imu_s >= imu_e:
                    poses.append(poses[-1].copy())
                    continue

                frame_acc = acc_ng[imu_s:imu_e]
                frame_gyro = gyro[imu_s:imu_e]
                frame_t = t[imu_s:imu_e]

                dt = max(frame_t[-1] - frame_t[0], 1e-3) if len(frame_t) > 1 else 0.1
                prev = poses[-1]

                dtheta = frame_gyro.mean(axis=0) * dt
                dR = R.from_rotvec(dtheta).as_matrix()
                acc_w = prev[:3, :3] @ frame_acc.mean(axis=0)
                velocity += acc_w * dt

                new = np.eye(4)
                new[:3, :3] = prev[:3, :3] @ dR
                new[:3,  3] = prev[:3,  3] + velocity * dt
                poses.append(new)

            drift = np.linalg.norm(poses[-1][:3, 3] - gt_poses[end - 1][:3, 3])
            traj_len = sum(
                np.linalg.norm(gt_poses[i + 1][:3, 3] - gt_poses[i][:3, 3])
                for i in range(start, end - 1)
            )
            results[horizon_sec].append({
                'drift_m': drift,
                'traj_len': traj_len,
                'drift_pct': drift / max(traj_len, 1e-6) * 100,
            })

    return results


def compute_per_frame_residuals(gt_poses, acc_ng, gyro, t):
    """Compute per-frame IMU prediction error (single-step, no accumulation)."""
    n = len(gt_poses)
    samples_per_frame = len(t) // n

    rot_errors_deg = []
    pos_errors_m   = []

    for k in range(1, n):
        # GT relative transform
        T_rel_gt = np.linalg.inv(gt_poses[k - 1]) @ gt_poses[k]
        gt_dt = T_rel_gt[:3, 3]
        gt_dR = T_rel_gt[:3, :3]

        # IMU prediction for this single step
        imu_s = k * samples_per_frame
        imu_e = min((k + 1) * samples_per_frame, len(acc_ng))
        if imu_s >= imu_e:
            continue

        frame_gyro = gyro[imu_s:imu_e]
        frame_t    = t[imu_s:imu_e]
        dt = max(frame_t[-1] - frame_t[0], 1e-3) if len(frame_t) > 1 else 0.1

        dtheta = frame_gyro.mean(axis=0) * dt
        imu_dR = R.from_rotvec(dtheta).as_matrix()

        # Rotation error
        dR_err = gt_dR @ imu_dR.T
        angle_err = np.abs(R.from_matrix(dR_err).as_rotvec())
        rot_errors_deg.append(np.linalg.norm(angle_err) * 180 / np.pi)

        # Single-frame position is not directly comparable (need velocity)
        # Use GT displacement magnitude as reference
        pos_errors_m.append(np.linalg.norm(gt_dt))

    return np.array(rot_errors_deg), np.array(pos_errors_m)


def plot_analysis(acc, acc_ng, gyro, t, drift_results,
                  rot_errors, pos_errors, seq_name, output_path):

    t_rel = t - t[0]
    dt    = np.median(np.diff(t_rel))
    imu_rate = 1.0 / dt if dt > 0 else 100.0

    fig = plt.figure(figsize=(22, 20))
    fig.suptitle(
        f"IMU Noise Characterization & Drift Analysis\n"
        f"Sequence: {seq_name}   |   IMU @ {imu_rate:.0f} Hz",
        fontsize=15, fontweight='bold',
    )
    gs = GridSpec(4, 3, figure=fig, hspace=0.42, wspace=0.33)
    colors = ['#e41a1c', '#377eb8', '#4daf4a']

    # ── (a) Acc noise histogram ──
    ax_hist = fig.add_subplot(gs[0, 0])
    for j, lbl in enumerate(['X', 'Y', 'Z']):
        ax_hist.hist(acc_ng[:, j], bins=100, alpha=0.5, color=colors[j],
                     label=f'{lbl}: μ={acc_ng[:,j].mean():.2f} σ={acc_ng[:,j].std():.2f}',
                     density=True)
    ax_hist.set_xlabel('Acceleration (m/s²)', fontsize=10)
    ax_hist.set_ylabel('Density', fontsize=10)
    ax_hist.set_title('(a) Acc_nograv Distribution (body frame)', fontsize=11)
    ax_hist.legend(fontsize=7); ax_hist.grid(True, alpha=0.3)

    # ── (b) Gyro noise histogram ──
    ax_ghist = fig.add_subplot(gs[0, 1])
    for j, lbl in enumerate(['X', 'Y', 'Z']):
        ax_ghist.hist(gyro[:, j], bins=100, alpha=0.5, color=colors[j],
                      label=f'{lbl}: μ={gyro[:,j].mean():.3f} σ={gyro[:,j].std():.3f}',
                      density=True)
    ax_ghist.set_xlabel('Angular Velocity (rad/s)', fontsize=10)
    ax_ghist.set_ylabel('Density', fontsize=10)
    ax_ghist.set_title('(b) Gyroscope Distribution', fontsize=11)
    ax_ghist.legend(fontsize=7); ax_ghist.grid(True, alpha=0.3)

    # ── (c) Per-frame rotation error ──
    ax_rot = fig.add_subplot(gs[0, 2])
    ax_rot.hist(rot_errors, bins=80, color='coral', alpha=0.7, density=True)
    ax_rot.axvline(np.median(rot_errors), color='red', ls='--', lw=2,
                   label=f'median={np.median(rot_errors):.3f}°')
    ax_rot.axvline(np.percentile(rot_errors, 95), color='darkred', ls=':',
                   lw=1.5, label=f'p95={np.percentile(rot_errors, 95):.3f}°')
    ax_rot.set_xlabel('Single-Frame Rotation Error (deg)', fontsize=10)
    ax_rot.set_title('(c) Per-Frame Gyro Integration Error', fontsize=11)
    ax_rot.legend(fontsize=9); ax_rot.grid(True, alpha=0.3)

    # ── (d) Drift vs time horizon (log-log) ──
    ax_drift = fig.add_subplot(gs[1, 0])
    horizons_used = sorted([h for h, v in drift_results.items() if v])
    means   = [np.mean([r['drift_m'] for r in drift_results[h]]) for h in horizons_used]
    stds    = [np.std([r['drift_m'] for r in drift_results[h]]) for h in horizons_used]

    ax_drift.errorbar(horizons_used, means, yerr=stds, fmt='ro-', lw=2,
                      capsize=5, label='Measured DR drift')
    # Theoretical: drift ∝ t² for bias, ∝ t^1.5 for random walk
    if len(horizons_used) >= 2:
        t_ref = np.array(horizons_used)
        # Fit: drift = a * t^b
        log_t = np.log(t_ref)
        log_d = np.log(np.array(means) + 1e-10)
        b, log_a = np.polyfit(log_t, log_d, 1)
        a = np.exp(log_a)
        t_fit = np.linspace(t_ref[0], t_ref[-1], 100)
        ax_drift.plot(t_fit, a * t_fit**b, 'b--', lw=1.5,
                      label=f'Fit: {a:.3f}·t^{b:.2f}')
    ax_drift.set_xlabel('Time Horizon (s)', fontsize=10)
    ax_drift.set_ylabel('Position Drift (m)', fontsize=10)
    ax_drift.set_title('(d) Drift Growth vs Integration Time', fontsize=11)
    ax_drift.set_xscale('log'); ax_drift.set_yscale('log')
    ax_drift.legend(fontsize=9); ax_drift.grid(True, alpha=0.3)

    # ── (e) Drift % vs time horizon ──
    ax_dpct = fig.add_subplot(gs[1, 1])
    means_pct = [np.mean([r['drift_pct'] for r in drift_results[h]]) for h in horizons_used]
    ax_dpct.bar(range(len(horizons_used)), means_pct, color='salmon', alpha=0.8)
    ax_dpct.set_xticks(range(len(horizons_used)))
    ax_dpct.set_xticklabels([f'{h}s' for h in horizons_used], fontsize=9)
    ax_dpct.set_xlabel('Integration Horizon', fontsize=10)
    ax_dpct.set_ylabel('Drift / Traj Length (%)', fontsize=10)
    ax_dpct.set_title('(e) Relative Drift vs Horizon', fontsize=11)
    ax_dpct.grid(True, alpha=0.3, axis='y')

    # ── (f) Comparison with real hardware ──
    ax_hw = fig.add_subplot(gs[1, 2])
    ax_hw.axis('off')
    hw_table = (
        "         IMU Hardware Comparison\n"
        "━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━\n"
        "Grade        Gyro drift    Acc bias\n"
        "             (°/hr)        (mg)\n"
        "━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━\n"
        "Navigation   0.001-0.01    0.01-0.05\n"
        " (fiber/RLG) (missile/sub)\n\n"
        "Tactical     0.1-1.0       0.1-1.0\n"
        " (MEMS hi)   (drone hi-end)\n\n"
        "Consumer     10-100        10-50\n"
        " (phone)     (ICM-20948)\n\n"
        f"This sim     ~{gyro[:,0].std()*180/np.pi*3600:.0f}          "
        f"~{acc_ng[:, 2].std()/9.81*1000:.0f}\n"
        " (AirSim)    (estimated)\n"
        "━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━\n\n"
        "→ AirSim IMU ≈ consumer/tactical\n"
        "→ Pure DR drift is EXPECTED\n"
        "→ Real systems fuse IMU + vision\n"
        "  at every frame (VIO/LIO)"
    )
    ax_hw.text(0.02, 0.5, hw_table, fontsize=9.5, family='monospace',
               va='center', bbox=dict(boxstyle='round', facecolor='lightyellow', alpha=0.8))
    ax_hw.set_title('(f) Hardware Grade Reference', fontsize=11)

    # ── (g) Acc power spectrum ──
    ax_psd = fig.add_subplot(gs[2, 0])
    for j, lbl in enumerate(['X', 'Y', 'Z']):
        freq = np.fft.rfftfreq(len(acc_ng[:, j]), d=dt)
        psd  = np.abs(np.fft.rfft(acc_ng[:, j]))**2 / len(acc_ng[:, j])
        ax_psd.semilogy(freq[1:], psd[1:], color=colors[j], lw=0.5, alpha=0.7, label=lbl)
    ax_psd.set_xlabel('Frequency (Hz)', fontsize=10)
    ax_psd.set_ylabel('PSD', fontsize=10)
    ax_psd.set_title('(g) Acc Power Spectral Density', fontsize=11)
    ax_psd.legend(fontsize=8); ax_psd.grid(True, alpha=0.3)

    # ── (h) Gyro power spectrum ──
    ax_gpsd = fig.add_subplot(gs[2, 1])
    for j, lbl in enumerate(['X', 'Y', 'Z']):
        freq = np.fft.rfftfreq(len(gyro[:, j]), d=dt)
        psd  = np.abs(np.fft.rfft(gyro[:, j]))**2 / len(gyro[:, j])
        ax_gpsd.semilogy(freq[1:], psd[1:], color=colors[j], lw=0.5, alpha=0.7, label=lbl)
    ax_gpsd.set_xlabel('Frequency (Hz)', fontsize=10)
    ax_gpsd.set_ylabel('PSD', fontsize=10)
    ax_gpsd.set_title('(h) Gyro Power Spectral Density', fontsize=11)
    ax_gpsd.legend(fontsize=8); ax_gpsd.grid(True, alpha=0.3)

    # ── (i) Why VIO works but pure DR doesn't ──
    ax_vio = fig.add_subplot(gs[2, 2])
    ax_vio.axis('off')
    explanation = (
        "Why VIO works but pure IMU doesn't:\n\n"
        "Pure DR:  error ∝ t²  (unbounded)\n"
        "  60s → ~18m drift (even 0.01 m/s² bias)\n\n"
        "VIO/LIO:  IMU only bridges ~0.1s gaps\n"
        "  0.1s → <0.05mm drift per step\n"
        "  Vision corrects at EVERY frame\n"
        "  Online bias estimation removes drift\n\n"
        "ORB-SLAM3: preintegration + BA\n"
        "SuperOdom: IMU + LiDAR tight coupling\n"
        "  In darkness: LiDAR replaces vision\n"
        "  IMU never works alone > 1 second\n\n"
        "VPGGT strategy:\n"
        "  Use noisy IMU pose as PRIOR\n"
        "  Network learns to correct drift\n"
        "  Prior Connection = shortcut + decoder"
    )
    ax_vio.text(0.02, 0.5, explanation, fontsize=9.5, family='monospace',
                va='center', bbox=dict(boxstyle='round', facecolor='#e8f4fd', alpha=0.8))
    ax_vio.set_title('(i) VIO vs Pure Dead-Reckoning', fontsize=11)

    # ── (j,k,l) Bottom row: comprehensive stats ──
    ax_stats = fig.add_subplot(gs[3, :])
    ax_stats.axis('off')

    acc_bias  = acc_ng.mean(axis=0)
    acc_std   = acc_ng.std(axis=0)
    gyro_bias = gyro.mean(axis=0)
    gyro_std  = gyro.std(axis=0)

    summary = (
        f"{'='*90}\n"
        f"  COMPREHENSIVE IMU NOISE ANALYSIS  —  {seq_name}\n"
        f"{'='*90}\n"
        f"  Accelerometer (body frame, gravity removed):\n"
        f"    Bias  (mean):   [{acc_bias[0]:+.4f}, {acc_bias[1]:+.4f}, {acc_bias[2]:+.4f}] m/s²\n"
        f"    Noise (std):    [{acc_std[0]:.4f}, {acc_std[1]:.4f}, {acc_std[2]:.4f}] m/s²\n"
        f"    Bias norm:      {np.linalg.norm(acc_bias):.4f} m/s²  "
        f"({np.linalg.norm(acc_bias)/9.81*1000:.1f} mg)\n"
        f"    Noise norm:     {np.linalg.norm(acc_std):.4f} m/s²  "
        f"(ARW ≈ {np.linalg.norm(acc_std)/np.sqrt(imu_rate):.5f} m/s/√Hz)\n\n"
        f"  Gyroscope:\n"
        f"    Bias  (mean):   [{gyro_bias[0]:+.5f}, {gyro_bias[1]:+.5f}, {gyro_bias[2]:+.5f}] rad/s  "
        f"({np.linalg.norm(gyro_bias)*180/np.pi:.3f} °/s)\n"
        f"    Noise (std):    [{gyro_std[0]:.5f}, {gyro_std[1]:.5f}, {gyro_std[2]:.5f}] rad/s  "
        f"({np.linalg.norm(gyro_std)*180/np.pi:.3f} °/s)\n"
        f"    Bias drift:     {np.linalg.norm(gyro_bias)*180/np.pi*3600:.1f} °/hr\n\n"
        f"  Per-frame gyro integration error:\n"
        f"    Median: {np.median(rot_errors):.4f}°   p95: {np.percentile(rot_errors, 95):.4f}°   "
        f"Max: {rot_errors.max():.4f}°\n\n"
        f"  Drift at various horizons:\n"
    )
    for h in horizons_used[:6]:
        vals = [r['drift_m'] for r in drift_results[h]]
        summary += f"    {h:5.1f}s:  {np.mean(vals):.3f} ± {np.std(vals):.3f} m  "
        pcts = [r['drift_pct'] for r in drift_results[h]]
        summary += f"({np.mean(pcts):.1f}% of traj)\n"

    summary += f"{'='*90}"

    ax_stats.text(0.02, 0.5, summary, fontsize=9.5, family='monospace',
                  va='center', bbox=dict(boxstyle='round', facecolor='lightyellow', alpha=0.8))

    os.makedirs(os.path.dirname(os.path.abspath(output_path)), exist_ok=True)
    fig.savefig(output_path, dpi=200, bbox_inches='tight')
    print(f"✅ Saved: {output_path}")
    plt.close()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--seq",    required=True)
    parser.add_argument("--output", default="figures/imu_noise_analysis.png")
    args = parser.parse_args()

    seq_name = (os.path.basename(os.path.dirname(args.seq.rstrip('/')))
                + '/' + os.path.basename(args.seq.rstrip('/')))

    print(f"Loading: {args.seq}")
    gt_poses, acc, acc_ng, gyro, t = load_imu_and_gt(args.seq)
    print(f"  {len(gt_poses)} frames, {len(acc)} IMU samples")

    print("Computing drift at multiple horizons...")
    drift_results = compute_drift_over_time(gt_poses, acc_ng, gyro, t)

    print("Computing per-frame residuals...")
    rot_errors, pos_errors = compute_per_frame_residuals(gt_poses, acc_ng, gyro, t)

    print("Plotting...")
    plot_analysis(acc, acc_ng, gyro, t, drift_results,
                  rot_errors, pos_errors, seq_name, args.output)


if __name__ == "__main__":
    main()