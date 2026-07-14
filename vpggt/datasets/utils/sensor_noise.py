"""Physical sensor models for pose-prior corruption (VPGGT).

Corrupts a FULL trajectory of c2w poses in TIME ORDER on the raw metric
scale, BEFORE any sampling / first-frame alignment / normalization
(corruption-first). Drift is therefore physically consistent between any
two frames later sampled into a batch: frames far apart in time disagree
more, exactly as on a real platform.

Platform families (field interviews + datasheets):
  uav_imu  : pure-inertial dead reckoning (drone / handheld without vision).
             yaw drifts with TIME (gyro bias, unobservable); roll/pitch
             gravity-bounded; translation error grows with TIME
             (constant velocity bias + white noise).
  av_wheel : automotive wheel odometry + gyro. Translation error grows with
             DISTANCE (wheel scale bias; ZUPT freezes position at rest);
             yaw drifts with TIME; roll/pitch gravity-bounded.
  em_iid   : electromagnetic / optical tracker (endoscopy, mocap). Every
             frame solved independently -> i.i.d., drift-free.

Each drift error = per-sequence constant BIAS (the "proportional to
time/distance" component) + per-frame WHITE noise (the sqrt-t component).
"""

import numpy as np
from scipy.spatial.transform import Rotation


SENSOR_PROFILES = {
    # NDI-Aurora-class EM tracker: sub-mm, sub-degree, isotropic, iid
    "em_iid": dict(
        mode="em_iid",
        pos_std=0.0002,                      # m, per-frame, per-axis
        ang_std=np.radians(0.3),             # rad, per-frame, per-axis
    ),
    # tactical-grade drone / handheld pure-inertial
    "uav_imu": dict(
        mode="uav_imu",
        yaw_bias_std=np.radians(0.5) / 60.0, # rad/s  (~0.5 deg/min class)
        yaw_white_std=np.radians(0.05),      # rad per frame
        rp_white_std=np.radians(0.02),       # rad per frame (gravity-bounded)
        vel_bias_std=0.02,                   # m/s   (accel-bias double integration)
        pos_white_std=0.005,                 # m per frame
    ),
    # automotive wheel odometry + gyro (+ZUPT)
    "av_wheel": dict(
        mode="av_wheel",
        yaw_bias_std=np.radians(0.3) / 60.0, # rad/s
        yaw_white_std=np.radians(0.03),      # rad per frame
        rp_white_std=np.radians(0.02),       # rad per frame (gravity-bounded)
        scale_bias_std=0.01,                 # unitless (1% wheel-scale error)
        trans_frac_white=0.01,               # white noise proportional to step
        pos_floor=0.0005,                    # m, tiny floor (sensor resolution)
    ),
}


def corrupt_trajectory(c2w: np.ndarray, profile: dict,
                       timestamps: np.ndarray = None,
                       default_dt: float = 1.0 / 30.0,
                       rng: np.random.Generator = None) -> np.ndarray:
    """Corrupt a time-ordered trajectory.

    Args:
        c2w:        [N,4,4] float64 camera-to-world poses, TIME-ORDERED.
        profile:    entry of SENSOR_PROFILES.
        timestamps: [N] seconds; None -> uniform default_dt.
        rng:        numpy Generator (seeded by caller for reproducibility).
    Returns:
        [N,4,4] corrupted c2w.
    """
    rng = rng or np.random.default_rng()
    mode = profile["mode"]
    if mode == "em_iid":
        return _corrupt_iid(c2w, profile, rng)
    if mode in ("uav_imu", "av_wheel"):
        return _corrupt_drift(c2w, profile, timestamps, default_dt, rng,
                              distance_scaled=(mode == "av_wheel"))
    raise ValueError(f"unknown mode {mode}")


def _corrupt_iid(c2w, profile, rng):
    N = len(c2w)
    out = c2w.copy()
    out[:, :3, 3] = out[:, :3, 3] + rng.normal(0.0, profile["pos_std"], size=(N, 3))
    d_euler = rng.normal(0.0, profile["ang_std"], size=(N, 3))          # [yaw,pitch,roll]
    dR = Rotation.from_euler("ZYX", d_euler).as_matrix()
    out[:, :3, :3] = dR @ c2w[:, :3, :3]
    return out


def _corrupt_drift(c2w, profile, timestamps, default_dt, rng, distance_scaled):
    N = len(c2w)
    out = np.empty_like(c2w)
    out[0] = c2w[0]                                # dead reckoning starts exact
    # per-sequence constant biases: the ∝t / ∝distance components
    yaw_rate_bias = rng.normal(0.0, profile["yaw_bias_std"])            # rad/s
    vel_bias = rng.normal(0.0, profile.get("vel_bias_std", 0.0), size=3)  # m/s (uav)
    scale_bias = rng.normal(0.0, profile.get("scale_bias_std", 0.0))      # unitless (av)

    for k in range(1, N):
        dt_sec = float(timestamps[k] - timestamps[k - 1]) if timestamps is not None else default_dt
        T_rel = np.linalg.inv(c2w[k - 1]) @ c2w[k]                      # k-1 -> k
        step = float(np.linalg.norm(T_rel[:3, 3]))

        # rotation: yaw = bias*dt (∝t) + white; roll/pitch = small white only
        d_yaw = yaw_rate_bias * dt_sec + rng.normal(0.0, profile["yaw_white_std"])
        d_pitch = rng.normal(0.0, profile["rp_white_std"])
        d_roll = rng.normal(0.0, profile["rp_white_std"])
        dR = Rotation.from_euler("ZYX", [d_yaw, d_pitch, d_roll]).as_matrix()

        # translation
        if distance_scaled:
            # wheel car: scale bias ∝ step + white ∝ step (+floor); ZUPT: step≈0 -> error≈0
            sig = profile["trans_frac_white"] * step + profile["pos_floor"]
            d_t = scale_bias * T_rel[:3, 3] + rng.normal(0.0, sig, size=3)
        else:
            # pure IMU: velocity bias ∝ dt + white per frame; drifts even at hover
            d_t = vel_bias * dt_sec + rng.normal(0.0, profile["pos_white_std"], size=3)

        T_noisy = T_rel.copy()
        T_noisy[:3, :3] = dR @ T_rel[:3, :3]
        T_noisy[:3, 3] = T_rel[:3, 3] + d_t
        out[k] = out[k - 1] @ T_noisy               # chain: coupled dead reckoning
    return out