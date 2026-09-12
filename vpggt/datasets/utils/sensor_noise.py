"""Physical sensor models for pose-prior corruption (VPGGT).

Corrupts a FULL trajectory of c2w poses in TIME ORDER on the raw metric scale,
BEFORE any sampling / first-frame alignment / normalization (corruption-first).

Families are named by their ERROR LAW, not by platform, because the law is what
the network must learn to discount and because a single dataset (TartanAir)
contains randomized aerial, ground and handheld motion:

  drift_time     pure inertial dead reckoning. Yaw is unobservable and drifts
                 with TIME (gyro bias); roll and pitch receive small white increments (a short-window random walk; gravity aiding is NOT modelled);
                 translation error grows linearly with TIME through a velocity-bias term: a pose-level SURROGATE calibrated to
#                the measurement-level integrator's window statistics, not a double-integration model), so the platform drifts
                 even at hover.
  drift_distance wheel odometry aided by a gyro. Translation error grows with
                 DISTANCE (wheel scale error) and a zero-velocity update freezes
                 position at rest; yaw still drifts with time.
  iid            electromagnetic or optical tracker. Every frame is solved
                 independently, so the error is i.i.d. and drift free.

Each drift error = per-sequence constant BIAS (the component proportional to
time or distance) + per-frame WHITE noise (the sqrt-t component). On top of
that a per-sequence GRADE multiplier is drawn log-uniformly, modelling the fact
that different deployments carry different device classes; this is what gives
the network a continuum of prior qualities instead of a single operating point.

[v3.1] Rotation axes. Poses are OpenCV camera-to-world (x right, y down, z = optical
axis). The unbounded heading drift must act about the GRAVITY axis and the bounded
white noise about the two horizontal axes. The world up-axis is estimated from the
trajectory (mean camera -y); when the rig is not level (endoscopy) the estimate is
rejected and the legacy optical-axis parameterization is used and reported.
"""
import numpy as np
from scipy.spatial.transform import Rotation


SENSOR_PROFILES = {
    # Pure inertial, consumer flight-controller class (Bosch BMI088 order:
    # gyro 0.014 deg/s/sqrt(Hz), calibrated turn-on bias ~0.1 deg/s; accel
    # 175 ug/sqrt(Hz), turn-on bias ~3 mg). Covers randomized aerial, legged
    # and handheld motion; the platform is irrelevant, the error law is not.
    "inertial_consumer": dict(
        mode="drift_time",
        # Calibrated against the v5 measurement-level strap-down on TartanAir-V2
        # (scripts/validate_imu_channels, W=24/W=6 two-component fit). The
        # constants absorb the 100 Hz integration floor, which is part of what
        # any real strap-down window prior carries.
        yaw_bias_std=0.00437,                  # rad/s   (fit)
        yaw_white_std=0.00192,                 # rad per frame @10fps (fit)
        rp_white_std=np.radians(0.02),
        vel_bias_std=0.076,                    # m/s     (fit)
        pos_white_std=0.001,                   # m per frame @10fps, small floor
    ),
    # Handheld consumer inertial without any visual fix; drift magnitudes are
    # consistent with raw double-integration studies (RIDI, RoNIN).
    "inertial_handheld": dict(
        mode="drift_time",
        yaw_bias_std=np.radians(1.0) / 60.0,
        yaw_white_std=np.radians(0.08),
        rp_white_std=np.radians(0.03),
        vel_bias_std=0.0045,
        pos_white_std=0.0009,
    ),
    # Automotive wheel odometry plus gyro, with ZUPT. Wheel scale error of the
    # ~1% class follows the UMBmark characterization (Borenstein & Feng 1996).
    "odometric_wheel": dict(
        mode="drift_distance",
        yaw_bias_std=np.radians(0.3) / 60.0,
        yaw_white_std=np.radians(0.03),
        rp_white_std=np.radians(0.02),
        scale_bias_std=0.01,                   # unitless
        trans_frac_white=0.01,                 # white noise proportional to step
        pos_floor=0.0005,                      # m, sensor resolution floor
    ),
    "em_tracker": dict(
        mode="iid",
        # ══ Idealized short-range 6-DoF tracker (mechanism-paper setting). ══
        # This work studies the LIGHT-noise regime by construction; sigma is set
        # so that 30 Hz endoscopic micro-motion (median step 0.04-0.2 mm) stays
        # light over a 24-frame window. Real EM trackers (e.g. NDI Aurora,
        # 0.48 mm RMS) are 5-15x noisier at this step size and fall into the
        # heavy regime that our formulation explicitly excludes: in deployment
        # such frames are dropped by a motion-aware gate (future work; drop
        # strategies for unreliable priors are established practice).
        pos_std=0.00003,                       # m per axis (30 um)
        ang_std=np.radians(0.05),              # rad per axis
    ),
}

# Per-sequence device-grade multiplier. A deployment does not change its IMU
# between frames, but different deployments carry different device classes;
# drawing one multiplier per sequence exposes the network to a continuum of
# prior qualities without inventing scene-dependent sensor physics.
GRADE_LOG_RANGE = (np.log(0.6), np.log(1.8)) #(np.log(0.4), np.log(2.5))

_SCALED_KEYS = ("yaw_bias_std", "yaw_white_std", "rp_white_std", "vel_bias_std",
                "pos_white_std", "scale_bias_std", "trans_frac_white",
                "pos_floor", "pos_std", "ang_std")


def draw_grade(profile: dict, rng: np.random.Generator) -> dict:
    """One log-uniform severity multiplier per sequence, applied to every sigma."""
    g = float(np.exp(rng.uniform(*GRADE_LOG_RANGE)))
    out = dict(profile)
    for k in _SCALED_KEYS:
        if k in out:
            out[k] = out[k] * g
    out["_grade"] = g
    return out


# gravity-referenced rotation noise
def estimate_up_axis(c2w: np.ndarray):
    """Camera-up HEURISTIC (not gravity observability): mean of -y_cam over the trajectory; accepted when its norm
    exceeds 0.5 (consistent attitude), rejected otherwise -> caller uses the camera-axis parameterization. A rig
    that is consistently rolled is accepted with a wrong axis; when gravity metadata exists it must take precedence."""
    up = -c2w[:, :3, 1].mean(0)
    n = np.linalg.norm(up)
    return up / n if n > 0.5 else None


def _rot_noise(c2w_prev: np.ndarray, d_yaw: float, d_pitch: float, d_roll: float, up_world):
    """Rotation perturbation expressed in the PREVIOUS camera frame (it left-multiplies T_rel).
    Heading (unbounded drift) about the gravity axis; pitch/roll (bounded white) about the
    two horizontal axes. Legacy (up_world None): 'ZYX' Euler about the camera axes, i.e.
    the heading term acts about the optical axis."""
    if up_world is None:
        return Rotation.from_euler("ZYX", [d_yaw, d_pitch, d_roll]).as_matrix()
    up = c2w_prev[:3, :3].T @ up_world
    up = up / np.linalg.norm(up)
    e1 = np.cross(up, np.array([1.0, 0.0, 0.0]))
    if np.linalg.norm(e1) < 1e-3:
        e1 = np.cross(up, np.array([0.0, 1.0, 0.0]))
    e1 = e1 / np.linalg.norm(e1)
    e2 = np.cross(up, e1)
    return (Rotation.from_rotvec(d_yaw * up) * Rotation.from_rotvec(d_pitch * e1)
            * Rotation.from_rotvec(d_roll * e2)).as_matrix()
# ═══ [v3.1] end ═══


def corrupt_trajectory(c2w: np.ndarray, profile: dict,
                       timestamps: np.ndarray = None,
                       default_dt: float = 1.0 / 30.0,
                       rng: np.random.Generator = None,
                       sample_grade: bool = True,
                       up_world: np.ndarray = None) -> np.ndarray:                 # [v3.1+] up_world
    """Corrupt a time-ordered trajectory. c2w: [N,4,4] float64, TIME-ORDERED."""
    rng = rng or np.random.default_rng()
    if sample_grade:
        profile = draw_grade(profile, rng)
    mode = profile["mode"]
    if mode == "iid":
        return _corrupt_iid(c2w, profile, rng)
    if mode in ("drift_time", "drift_distance"):
        return _corrupt_drift(c2w, profile, timestamps, default_dt, rng,
                              distance_scaled=(mode == "drift_distance"),
                              up_world=up_world)                                    # [v3.1+]
    raise ValueError(f"unknown mode {mode}")


def _corrupt_iid(c2w, profile, rng):
    N = len(c2w)
    out = c2w.copy()
    out[:, :3, 3] = out[:, :3, 3] + rng.normal(0.0, profile["pos_std"], size=(N, 3))
    d_euler = rng.normal(0.0, profile["ang_std"], size=(N, 3))          # [yaw,pitch,roll]
    dR = Rotation.from_euler("ZYX", d_euler).as_matrix()
    out[:, :3, :3] = dR @ c2w[:, :3, :3]
    return out


def _corrupt_drift(c2w, profile, timestamps, default_dt, rng, distance_scaled, up_world=None):   # [v3.1~] +up_world
    N = len(c2w)
    out = np.empty_like(c2w)
    out[0] = c2w[0]                                # dead reckoning starts exact
    if up_world is None:                                                            # [v3.1+]
        up_world = estimate_up_axis(c2w)                                            # [v3.1+]
    # per-sequence constant biases: the ∝t / ∝distance components
    yaw_rate_bias = rng.normal(0.0, profile["yaw_bias_std"])            # rad/s
    vel_bias = rng.normal(0.0, profile.get("vel_bias_std", 0.0), size=3)  # m/s (uav)
    scale_bias = rng.normal(0.0, profile.get("scale_bias_std", 0.0))      # unitless (av)

    REF_DT = 0.1   # constants are specified at the 10 fps reference rate      # ══ FIX: fps-aware white noise ══
    for k in range(1, N):
        dt_sec = float(timestamps[k] - timestamps[k - 1]) if timestamps is not None else default_dt
        w_scale = np.sqrt(dt_sec / REF_DT)      # white terms are per sqrt-time  # ══ FIX ══
        T_rel = np.linalg.inv(c2w[k - 1]) @ c2w[k]
        step = float(np.linalg.norm(T_rel[:3, 3]))

        # rotation: yaw = bias*dt (∝t) + white; roll/pitch = small white only
        d_yaw = yaw_rate_bias * dt_sec + rng.normal(0.0, profile["yaw_white_std"] * w_scale)   
        d_pitch = rng.normal(0.0, profile["rp_white_std"] * w_scale)                           
        d_roll = rng.normal(0.0, profile["rp_white_std"] * w_scale)                            
        dR = _rot_noise(c2w[k - 1], d_yaw, d_pitch, d_roll, up_world)   # [v3.1~] was: dR = Rotation.from_euler("ZYX", [d_yaw, d_pitch, d_roll]).as_matrix()

        # translation
        if distance_scaled:
            # wheel odometry: scale bias and white noise are proportional to the step.
            # The resolution floor only applies while the wheels actually turn; a
            # parked platform reports zero translation error (true ZUPT), while yaw
            # keeps drifting through the gyro bias above.
            floor = profile["pos_floor"] if step > 5.0 * profile["pos_floor"] else 0.0   # ══ FIX (ZUPT) ══
            sig = profile["trans_frac_white"] * step + floor
            d_t = scale_bias * T_rel[:3, 3] + rng.normal(0.0, sig, size=3)
        else:
            # pure IMU: velocity bias ∝ dt + white per sqrt-time; drifts even at hover
            d_t = vel_bias * dt_sec + rng.normal(0.0, profile["pos_white_std"] * w_scale, size=3)

        T_noisy = T_rel.copy()
        T_noisy[:3, :3] = dR @ T_rel[:3, :3]
        T_noisy[:3, 3] = T_rel[:3, 3] + d_t
        out[k] = out[k - 1] @ T_noisy               # chain: coupled dead reckoning
    return out


def scale_noise_profile(profile: dict, level: float) -> dict:
    level = float(level)
    if not np.isfinite(level) or level < 0:
        raise ValueError("Noise level must be finite and nonnegative")

    out = dict(profile)
    for key in _SCALED_KEYS:
        if key in out:
            value = float(out[key])
            if not np.isfinite(value) or value < 0:
                raise ValueError(f"Invalid noise parameter: {key}={value}")
            out[key] = value * level
    return out