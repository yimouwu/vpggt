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
                          spec=None, bias=None, rng=None, warn_dt=None):
    """Second-order strap-down DR over frames [i0, i1]. Returns [n,4,4] c2w.

    [v3.4] The integrator tracks its own state time t_state (anchored at frame i0's camera time) and
    integrates from t_state to every later IMU sample; samples at or before t_state are skipped (no
    double counting at frame boundaries), and the state is propagated to each frame's t_cam (ZOH on the
    last sample) before it is read out, so the reported pose is at the camera time regardless of whether
    the npz places its last sample AT t_cam or one period before. Label for the paper: measurement-
    corrupted SIMULATED inertial prior with ORACLE initial state (GT pose/attitude, vel_world) and
    gravity-compensated acceleration (acc_nograv_body). It is not an unaided INS.
    """
    M = DEFAULT_AXIS_MAP if M is None else M
    spec = IMU_SPECS.get(spec, spec) if isinstance(spec, str) else spec
    if spec is not None and rng is None:
        rng = np.random.default_rng()
    if spec is not None and bias is None:
        bias = draw_imu_biases(spec, rng)
    warn_dt = frame_dt if warn_dt is None else warn_dt

    def corrupt(gy, ac, t):
        if spec is None:
            return gy, ac
        rate = 1.0 / max(float(np.median(np.diff(t))) if len(t) > 1 else frame_dt / 10, 1e-4)
        return (gy + bias[0] + rng.normal(0.0, spec["gyro_nd"] * np.sqrt(rate), gy.shape),
                ac + bias[1] + rng.normal(0.0, spec["acc_nd"] * np.sqrt(rate), ac.shape))

    n = i1 - i0 + 1
    poses = np.tile(np.eye(4), (n, 1, 1)); poses[0] = c2w_gt[i0]
    Rw = c2w_gt[i0][:3, :3].copy(); p = c2w_gt[i0][:3, 3].copy()
    state = dict(Rw=Rw, p=p, v=None, w_prev=None, a_prev=None, t=None)

    def step(dt, w, a):
        s = state
        dth = (0.5 * (s["w_prev"] + w) * dt + (dt * dt / 12.0) * np.cross(s["w_prev"], w)) if s["w_prev"] is not None else w * dt
        R_end = s["Rw"] @ Rotation.from_rotvec(dth).as_matrix()
        a_w = 0.5 * (s["Rw"] @ (s["a_prev"] if s["a_prev"] is not None else a) + R_end @ a)
        s["p"] = s["p"] + s["v"] * dt + 0.5 * a_w * dt * dt
        s["v"] = s["v"] + a_w * dt
        s["Rw"], s["w_prev"], s["a_prev"] = R_end, w, a

    try:   # anchor: last sample of frame i0 seeds the trapezoid; velocity fix propagated to the camera time
        t0_, gy0_, ac0_, _, vel0_, tcam0_ = _load_frame(scene_dir, i0)
        if len(t0_) > 0:
            gy0_, ac0_ = corrupt(gy0_, ac0_, t0_)
            state["w_prev"], state["a_prev"] = M @ gy0_[-1], M @ ac0_[-1]
            state["t"] = float(tcam0_) if tcam0_ is not None else float(t0_[-1])
            if vel0_ is not None and len(vel0_) > 0:
                v = vel0_[-1].copy()
                if state["t"] > t0_[-1]:
                    v = v + (state["Rw"] @ state["a_prev"]) * (state["t"] - float(t0_[-1]))
                state["v"] = v
    except FileNotFoundError:
        pass
    if state["v"] is None:   # oracle fallback (GT differencing); documented as such
        state["v"] = (c2w_gt[i0 + 1][:3, 3] - c2w_gt[i0][:3, 3]) / frame_dt if i0 + 1 < len(c2w_gt) else np.zeros(3)

    for k in range(i0 + 1, i1 + 1):
        t, gy, ac, t_start, _, tcam = _load_frame(scene_dir, k)
        if len(t) == 0:
            poses[k - i0] = poses[k - i0 - 1]; continue
        gy, ac = corrupt(gy, ac, t); gy = (M @ gy.T).T; ac = (M @ ac.T).T
        if state["t"] is None:
            state["t"] = float(t_start) if t_start is not None else float(t[0]) - frame_dt / len(t)
        for j in range(len(t)):
            dt = float(t[j]) - state["t"]
            if dt <= 0:                                   # sample at/before the state time: refresh the trapezoid memory only
                state["w_prev"], state["a_prev"] = gy[j], ac[j]; continue
            if dt > warn_dt:
                print(f"[imu_dr] frame {k}: gap {dt:.4f}s > {warn_dt}s between samples")
            step(dt, gy[j], ac[j]); state["t"] = float(t[j])
        t_end = float(tcam) if tcam is not None else float(t[-1])
        if t_end > state["t"]:                            # propagate to the camera timestamp
            step(t_end - state["t"], state["w_prev"], state["a_prev"]); state["t"] = t_end
        poses[k - i0, :3, :3] = state["Rw"]; poses[k - i0, :3, 3] = state["p"]
    return poses