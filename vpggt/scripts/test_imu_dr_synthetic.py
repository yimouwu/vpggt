import os, tempfile, numpy as np
from scipy.spatial.transform import Rotation
from vpggt.datasets.utils.imu_dr import window_dead_reckoning

def _write(dirpath, N, pos, rot, vel, acc_w, gyro_b, hz=100, fps=10):
    """frame k: t_cam=k/fps; IMU samples in (t_cam-1/fps, t_cam], last sample AT t_cam; body = camera (M = I)."""
    for k in range(N):
        tc = k / fps; t = tc - 1 / fps + np.arange(1, hz // fps + 1) / hz
        R = np.stack([rot(ti) for ti in t])                                  # [n,3,3] c2w
        np.savez(os.path.join(dirpath, f"{k:06d}_imu.npz"), t_imu=t, t_start=tc - 1 / fps, t_cam=tc,
                 gyro=np.tile(gyro_b, (len(t), 1)), acc_nograv_body=np.einsum("nji,j->ni", R, acc_w) * 0 + np.stack([R_.T @ acc_w for R_ in R]),
                 vel_world=np.stack([vel(ti) for ti in t]))
    return np.stack([np.block([[rot(k / fps), pos(k / fps)[:, None]], [np.zeros((1, 3)), np.ones((1, 1))]]) for k in range(N)])

def _run(pos, rot, vel, acc_w, gyro_b, tol_p, tol_r):
    with tempfile.TemporaryDirectory() as d:
        c2w = _write(d, 12, pos, rot, vel, acc_w, gyro_b)
        dr = window_dead_reckoning(d, c2w, 1, 11, M=np.eye(3), frame_dt=0.1, spec=None)
        ep = np.linalg.norm(dr[:, :3, 3] - c2w[1:12, :3, 3], axis=-1).max()
        er = max(np.degrees(np.linalg.norm(Rotation.from_matrix(a[:3, :3].T @ b[:3, :3]).as_rotvec())) for a, b in zip(dr, c2w[1:12]))
        assert ep < tol_p and er < tol_r, (ep, er)

def test_constant_velocity():
    v = np.array([1.0, -0.5, 0.2]); _run(lambda t: v * t, lambda t: np.eye(3), lambda t: v, np.zeros(3), np.zeros(3), 1e-9, 1e-9)

def test_constant_acceleration():
    v0, a_ = np.array([0.3, 0.0, 0.1]), np.array([0.5, -0.2, 0.1])
    _run(lambda t: v0 * t + 0.5 * a_ * t * t, lambda t: np.eye(3), lambda t: v0 + a_ * t, a_, np.zeros(3), 1e-9, 1e-9)

def test_constant_angular_rate():
    w = np.array([0.0, 0.0, 1.0])
    _run(lambda t: np.zeros(3), lambda t: Rotation.from_rotvec(w * t).as_matrix(), lambda t: np.zeros(3), np.zeros(3), w, 1e-9, 1e-7)