"""Strap-down IMU dead reckoning for TartanAir-V2.  (v4)

Shared by the axis diagnosis, the visualizations, the channel validator and
the eval --prior imu mode.

Facts (tartanair.org/modalities + parameter.yaml, verified empirically):
  - shipped IMU is NOISE-FREE ground truth (spline-differentiated poses),
    100 Hz vs 10 Hz images, body frame co-located/synchronized with
    lcam_front;
  - body frame is NED-aligned; camera frame is OpenCV. DEFAULT_AXIS_MAP is
    the cyclic permutation NED body -> OpenCV cam (vector counterpart of
    w2c[[1,2,0,3]]).  VERIFIED on BOTH channels: gyro brute force AND acc
    brute force select perm=(1,2,0), signs=(1,1,1); vel_world is world-frame
    (identity wins the 48-map search).

v4 = quadrature fix. The shipped rates/accelerations are INSTANTANEOUS
spline derivatives at sample times; a rectangle rule leaves ~0.09 deg/frame
and ~0.27 m per 24-frame window of PIPELINE error that swamps consumer-grade
sensor noise. v4 therefore (i) integrates with trapezoidal quadrature on
SO(3) and on world-frame acceleration, (ii) carries the previous frame's
last sample across the frame boundary (the sample AT t_start belongs to the
previous frame's npz), and (iii) anchors velocity at the window start time
exactly (vel_world[-1] of frame i0). Residual error is O(dt^3) per interval.

Because the stream is noise-free, a realistic sensor prior is produced by
MEASUREMENT-LEVEL corruption (per-sequence turn-on bias + per-sample white
noise at datasheet densities) followed by this strap-down integration; the
pose-level profiles in sensor_noise.py are the cheap training-time
surrogate, calibrated against this pipeline (scripts/validate_imu_channels).
Scale factor (<=0.2%) and axis misalignment (0.01 deg) are omitted as
sub-dominant at window scale.
"""
import json, os
import numpy as np
from scipy.spatial.transform import Rotation

DEFAULT_AXIS_MAP = np.array([[0., 1., 0.],
                             [0., 0., 1.],
                             [1., 0., 0.]])   # NED body -> OpenCV cam (VERIFIED)

# Measurement-level corruption classes (per-axis, body frame).
#   *_bias : 1-sigma of the per-sequence constant (turn-on) bias
#   *_nd   : white-noise density (unit/sqrt(Hz)); per-sample std = nd*sqrt(rate)
# mems_consumer: flight-controller / smartphone MEMS class (Bosch BMI088 /
#   InvenSense ICM-4x order: gyro nd ~0.01 dps/rtHz, calibrated turn-on bias
#   ~0.1 dps; acc nd ~150 ug/rtHz, calibrated turn-on bias ~3 mg).
# mems_tactical: Epson M-G370PDT brief sheet: gyro ARW 0.03 deg/rt-h
#   -> 8.7e-6 rad/s/rtHz, bias repeatability 36 deg/h -> 1.75e-4 rad/s;
#   acc VRW 0.02 m/s/rt-h -> 3.3e-4 (m/s^2)/rtHz, bias repeatability 2 mg
#   -> 1.96e-2 m/s^2.  (Same device class as the public InertialSim
#   TartanAir example; standard error model reimplemented.)
IMU_SPECS = {
    "clean": None,
    "mems_consumer": dict(gyro_bias=np.radians(0.10), gyro_nd=np.radians(0.010),
                          acc_bias=0.030,             acc_nd=2.0e-3),
    "mems_tactical": dict(gyro_bias=1.75e-4,          gyro_nd=8.7e-6,
                          acc_bias=1.96e-2,           acc_nd=3.3e-4),
}


def load_axis_map(path="outputs/imu_axis_map.json"):
    if os.path.exists(path):
        d = json.load(open(path))
        M = np.zeros((3, 3))
        for r, (p, s) in enumerate(zip(d["perm"], d["signs"])):
            M[r, p] = s
        return M
    return DEFAULT_AXIS_MAP


def draw_imu_biases(spec, rng):
    """Per-sequence constant biases, drawn once per scene (seeded by caller)."""
    if spec is None:
        return np.zeros(3), np.zeros(3)
    return (rng.normal(0.0, spec["gyro_bias"], 3),
            rng.normal(0.0, spec["acc_bias"], 3))


def _load_frame(scene_dir, k):
    z = np.load(os.path.join(scene_dir, f"{k:06d}_imu.npz"))
    t = z["t_imu"].astype(np.float64)
    gy = z["gyro"].astype(np.float64)
    ac = z["acc_nograv_body"].astype(np.float64)
    t0 = float(z["t_start"]) if "t_start" in z.files else None
    vel = z["vel_world"].astype(np.float64) if "vel_world" in z.files else None
    tcam = float(z["t_cam"]) if "t_cam" in z.files else None
    return t, gy, ac, t0, vel, tcam     


def _dts(t, z, frame_dt=0.1):        # kept for backward compatibility
    if hasattr(z, "files") and "t_start" in z.files:
        head = float(t[0]) - float(z["t_start"])
    else:
        head = float(np.median(np.diff(t))) if len(t) > 1 else frame_dt / 10.0
    return np.clip(np.diff(t, prepend=t[0] - head), 1e-4, frame_dt)


def integrate_gyro(w, t, t_start=None, w_prev=None):
    """Trapezoidal SO(3) chain with two-sample coning compensation.

    v5: the trapezoid alone ignores the non-commutativity of finite rotations.
    For rate samples at interval endpoints the second-order coning term is
    (dt^2/12) * (w_{j-1} x w_j); without it, aggressive-manoeuvre frames leave
    ~0.4 deg of residual (Tier A p95) that swamps datasheet-grade gyro noise.
    Head interval (t_start, t[0]] uses w_prev (= previous frame's last sample,
    which sits exactly AT t_start) when given, else zero-order-hold."""
    Rm = np.eye(3)
    if t_start is not None and len(t) > 0 and t[0] > t_start:
        dt = t[0] - t_start
        if w_prev is not None:
            dtheta = 0.5 * (w_prev + w[0]) * dt + (dt * dt / 12.0) * np.cross(w_prev, w[0])
        else:
            dtheta = w[0] * dt
        Rm = Rm @ Rotation.from_rotvec(dtheta).as_matrix()
    for j in range(1, len(t)):
        dt = t[j] - t[j - 1]
        dtheta = 0.5 * (w[j - 1] + w[j]) * dt + (dt * dt / 12.0) * np.cross(w[j - 1], w[j])
        Rm = Rm @ Rotation.from_rotvec(dtheta).as_matrix()
    return Rm


def window_dead_reckoning(scene_dir, c2w_gt, i0, i1, M=None, frame_dt=0.1,
                          spec=None, bias=None, rng=None):
    """Second-order strap-down DR over frames [i0, i1]. Returns [n,4,4] c2w.

    The launch fix is (pose, attitude, velocity) at frame i0's timestamp:
    velocity comes from vel_world[-1] of frame i0 (exact at anchor time),
    falling back to GT differencing. Corruption (spec/bias) enters through
    the MEASUREMENTS only; the fix itself is clean, matching the
    relative-pose-prior semantics of a re-anchored window.
    """
    M = DEFAULT_AXIS_MAP if M is None else M
    spec = IMU_SPECS.get(spec, spec) if isinstance(spec, str) else spec
    if spec is not None and rng is None:
        rng = np.random.default_rng()
    if spec is not None and bias is None:
        bias = draw_imu_biases(spec, rng)

    def corrupt(gy, ac, t):
        if spec is None:
            return gy, ac
        rate = 1.0 / max(float(np.median(np.diff(t))) if len(t) > 1 else frame_dt / 10, 1e-4)
        gy = gy + bias[0] + rng.normal(0.0, spec["gyro_nd"] * np.sqrt(rate), gy.shape)
        ac = ac + bias[1] + rng.normal(0.0, spec["acc_nd"] * np.sqrt(rate), ac.shape)
        return gy, ac

    n = i1 - i0 + 1
    poses = np.tile(np.eye(4), (n, 1, 1))
    poses[0] = c2w_gt[i0]
    Rw = c2w_gt[i0][:3, :3].copy()
    p = c2w_gt[i0][:3, 3].copy()

    # anchor sample = frame i0's LAST sample (sits exactly at the anchor time)
    w_prev = a_prev = None
    v = None
    try:
        t0_, gy0_, ac0_, _, vel0_, tcam0_ = _load_frame(scene_dir, i0)      # ══+tcam ══
        if len(t0_) > 0:
            gy0_, ac0_ = corrupt(gy0_, ac0_, t0_)
            w_prev, a_prev = M @ gy0_[-1], M @ ac0_[-1]
        if vel0_ is not None and len(vel0_) > 0:
            v = vel0_[-1].copy()                     # exact v(t_anchor), world frame
            # ══ vel_world is sampled at t_imu, the anchor lives at t_cam. One
            # IMU period of lag costs a*dt ~ 0.06 m/s, which integrates to ~6 mm per
            # frame and to ~0.15 m per 24-frame window, i.e. it DOMINATES the clean
            # dead-reckoning residual and hides datasheet-grade sensor noise.
            if tcam0_ is not None and len(t0_) > 0 and tcam0_ > t0_[-1]:
                v = v + (c2w_gt[i0][:3, :3] @ (M @ ac0_[-1])) * (tcam0_ - t0_[-1])
    except FileNotFoundError:
        pass
    if v is None:
        v = ((c2w_gt[i0 + 1][:3, 3] - c2w_gt[i0][:3, 3]) / frame_dt
             if i0 + 1 < len(c2w_gt) else np.zeros(3))

    t_prev_end = None
    for k in range(i0 + 1, i1 + 1):
        t, gy, ac, t0, _, _ = _load_frame(scene_dir, k)                      # ══ 6-tuple ══
        if len(t) == 0:
            poses[k - i0] = poses[k - i0 - 1]
            continue
        gy, ac = corrupt(gy, ac, t)
        gy = (M @ gy.T).T
        ac = (M @ ac.T).T
        t_start = t0 if t0 is not None else \
            (t_prev_end if t_prev_end is not None else t[0] - frame_dt / 10)
        times = np.concatenate([[t_start], t])
        for j in range(len(t)):
            dt = float(np.clip(times[j + 1] - times[j], 1e-4, frame_dt))
            if w_prev is not None:
                dtheta = 0.5 * (w_prev + gy[j]) * dt + (dt * dt / 12.0) * np.cross(w_prev, gy[j])   # ══ coning ══
            else:
                dtheta = gy[j] * dt
            R_end = Rw @ Rotation.from_rotvec(dtheta).as_matrix()
            a0 = Rw @ (a_prev if a_prev is not None else ac[j])
            a1 = R_end @ ac[j]
            a_w = 0.5 * (a0 + a1)                    # trapezoid, world frame
            p = p + v * dt + 0.5 * a_w * dt * dt
            v = v + a_w * dt
            Rw = R_end
            w_prev, a_prev = gy[j], ac[j]
        t_prev_end = t[-1]
        poses[k - i0, :3, :3] = Rw
        poses[k - i0, :3, 3] = p
    return poses