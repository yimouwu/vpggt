#!/usr/bin/env python3
"""[v3.4] Print the timestamp conventions of the shipped IMU npz for one scene: is the last sample AT t_cam or one
period before? is t_start the previous camera time? are dts monotone? (The v3.4 integrator handles both, but the
paper must state which holds.)"""
import glob, os, sys, numpy as np
scene = sys.argv[1]
for f in sorted(glob.glob(os.path.join(scene, "*_imu.npz")))[:6]:
    z = np.load(f); t = z["t_imu"]; dt = np.diff(t)
    print(os.path.basename(f), f"n={len(t)} t_cam-t_imu[-1]={float(z['t_cam'])-t[-1]:+.5f} t_imu[0]-t_start={t[0]-float(z['t_start']):+.5f} "
          f"dt med={np.median(dt):.5f} min={dt.min():.5f} max={dt.max():.5f} monotone={bool((dt>0).all())} vel_world={'vel_world' in z.files}")