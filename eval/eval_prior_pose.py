#!/usr/bin/env python3
"""Prior-conditioned pose/depth evaluation on CUT3R-processed scenes (v2).

One protocol for all paper stages:
  problem stage : official OmniVGGT weights, --prior none / gt
  ablation stage: our checkpoints (--ckpt, --use_prior_init/--use_global_inject),
                  rows none / gt@ratios / noisy(profile,level) / imu(spec)
  final stage   : best variant vs baselines, same rows

Frames: ONE contiguous strided window per scene, deterministic per --seed
(start >= 1 skips the spline-boundary frame), so drift priors and the IMU
mode are well defined.  Metrics: pairwise RRA/RTA at 2/5/15 deg, AUC@30,
optional depth AbsRel / d<1.25 under a z_far cap.

    python eval/eval_prior_pose.py --data_root datasets/processed/tartanair_v2 \
        --prior imu --spec mems_consumer --eval_depth --z_far 500 \
        --output_txt outputs/eval/v2_imu_consumer.txt
"""
import argparse, glob, os, sys
import cv2
import numpy as np
import torch
from PIL import Image
from safetensors.torch import load_file
from scipy.spatial.transform import Rotation

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from vpggt.models.vpggt import VPGGT
from vpggt.utils.pose_enc import pose_encoding_to_extri_intri, extri_intri_to_pose_encoding
from vpggt.utils.geometry import closed_form_inverse_se3
from vpggt.datasets.utils.sensor_noise import SENSOR_PROFILES, corrupt_trajectory
from vpggt.datasets.utils.imu_dr import IMU_SPECS, load_axis_map, window_dead_reckoning


def discover_scenes(root):
    out = []
    for dirpath, dirnames, filenames in os.walk(root):
        if any(f.endswith("_cam.npz") for f in filenames):
            out.append(dirpath)
            dirnames[:] = []
    return sorted(out)


def load_scene(scene_dir):
    cams = sorted(glob.glob(os.path.join(scene_dir, "*_cam.npz")))
    frames, c2w, K = [], [], []
    for c in cams:
        stem = c[:-len("_cam.npz")]
        rgb = stem + "_rgb.png"
        if not os.path.exists(rgb):
            rgb = stem + "_rgb.jpg"
            if not os.path.exists(rgb):
                continue
        dep = stem + "_depth.npy"
        if not os.path.exists(dep):
            dep = stem + "_depth.png"
        z = np.load(c)
        frames.append((rgb, dep if os.path.exists(dep) else None))
        c2w.append(z["camera_pose"].astype(np.float64))
        K.append(z["camera_intrinsics"].astype(np.float64))
    return frames, np.stack(c2w), np.stack(K)


def read_depth(path):
    if path.endswith(".npy"):
        return np.load(path).astype(np.float32)
    return cv2.imread(path, cv2.IMREAD_UNCHANGED).astype(np.float32) / 100.0  # VKITTI2 uint16 cm


def prep_images(paths, target=518):
    ims, scales = [], []
    for p in paths:
        im = Image.open(p).convert("RGB")
        W, H = im.size
        nw, nh = target, int(round(H * target / W / 14) * 14)
        ims.append(torch.from_numpy(np.asarray(im.resize((nw, nh), Image.BICUBIC),
                   dtype=np.float32) / 255.0).permute(2, 0, 1))
        scales.append((nw / W, nh / H))
    return torch.stack(ims), scales


def rel_angles(c2w_a, c2w_b):
    rot, tra = [], []
    S = len(c2w_a)
    for i in range(S):
        for j in range(i + 1, S):
            Ra = c2w_a[i][:3, :3].T @ c2w_a[j][:3, :3]
            Rb = c2w_b[i][:3, :3].T @ c2w_b[j][:3, :3]
            rot.append(np.degrees(np.linalg.norm(Rotation.from_matrix(Ra.T @ Rb).as_rotvec())))
            ta = c2w_a[i][:3, :3].T @ (c2w_a[j][:3, 3] - c2w_a[i][:3, 3])
            tb = c2w_b[i][:3, :3].T @ (c2w_b[j][:3, 3] - c2w_b[i][:3, 3])
            na, nb = np.linalg.norm(ta), np.linalg.norm(tb)
            if na < 1e-9 or nb < 1e-9:
                tra.append(0.0 if max(na, nb) < 1e-9 else 90.0)
            else:
                tra.append(np.degrees(np.arccos(np.clip(np.dot(ta / na, tb / nb), -1, 1))))
    return np.asarray(rot), np.asarray(tra)


def auc30(rot, tra):
    e = np.maximum(rot, tra)
    return 100 * np.mean([(e < t).mean() for t in np.arange(1, 31)])


def depth_metrics(pred, gt, z_far=0.0):
    m = (gt > 1e-4) & np.isfinite(gt) & (pred > 1e-6)
    if z_far > 0:
        m &= (gt < z_far)
    if m.sum() < 100:
        return None
    p, g = pred[m], gt[m]
    p = p * (np.median(g) / max(np.median(p), 1e-9))
    return float(np.mean(np.abs(p - g) / g)), float(np.mean(np.maximum(p / g, g / p) < 1.25) * 100)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data_root", required=True)
    ap.add_argument("--ckpt", default="checkpoints/OmniVGGT.safetensors")
    ap.add_argument("--use_prior_init", action="store_true")
    ap.add_argument("--use_global_inject", action="store_true")
    ap.add_argument("--use_innov_cond", action="store_true")
    ap.add_argument("--use_innov_gate", action="store_true")
    ap.add_argument("--prior", choices=["none", "gt", "noisy", "imu"], default="gt")
    ap.add_argument("--profile", default="inertial_consumer")
    ap.add_argument("--level", type=float, default=1.0)
    ap.add_argument("--spec", default="mems_consumer", choices=list(IMU_SPECS.keys()))
    ap.add_argument("--ratios", default="0.3,0.5,0.7,1.0")
    ap.add_argument("--depth_ratio", type=float, default=0.0,
                    help="fraction of frames carrying a CLEAN GT depth prior")
    ap.add_argument("--frames", type=int, default=10)
    ap.add_argument("--stride", type=int, default=3)
    ap.add_argument("--max_scenes", type=int, default=100)
    ap.add_argument("--fps", type=float, default=10.0)
    ap.add_argument("--seed", type=int, default=4242)
    ap.add_argument("--eval_depth", action="store_true")
    ap.add_argument("--z_far", type=float, default=0.0)
    ap.add_argument("--output_txt", default=None)
    ap.add_argument("--anchor_gate_t", type=float, default=1.0)
    ap.add_argument("--anchor_gate_r", type=float, default=1.0)
    ap.add_argument("--anchor_gate_f", type=float, default=1.0)
    ap.add_argument("--dump_iters", action="store_true",
                    help="per-iteration IT0..IT3 rows at the LAST ratio, plus per-iter "
                         "translation-norm / delta-norm stats and the gauge-s distribution")
    ap.add_argument("--base_ckpt", default="checkpoints/OmniVGGT.safetensors",
                    help="probe checkpoints lack the depth head; overlay them on the base")
    args = ap.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = VPGGT(enable_camera=True, enable_depth=True, enable_point=False,
                  use_prior_init=args.use_prior_init,
                  use_global_inject=args.use_global_inject,
                  anchor_gate=(args.anchor_gate_t, args.anchor_gate_r, args.anchor_gate_f),
                  use_innov_cond=args.use_innov_cond,
                  use_innov_gate=args.use_innov_gate)
    sd = load_file(args.base_ckpt)
    if args.ckpt != args.base_ckpt:
        over = load_file(args.ckpt) if args.ckpt.endswith(".safetensors") \
            else torch.load(args.ckpt, map_location="cpu")
        sd.update(over)                       # probe keys win, depth head from base
    missing, unexpected = model.load_state_dict(sd, strict=False)
    # trained gate from probe-gamma ckpts: the eval-side gate is a NON-persistent
    # buffer, so load_state_dict ignores it; copy it in explicitly if present.
    gk = "camera_head.anchor_gate_vec"
    if gk in sd and not isinstance(model.camera_head.anchor_gate_vec, torch.nn.Parameter):
        model.camera_head.anchor_gate_vec.data.copy_(sd[gk].view_as(model.camera_head.anchor_gate_vec))
        print(f"[load] trained anchor gate copied from {os.path.basename(args.ckpt)}")
    print(f"[load] base={os.path.basename(args.base_ckpt)} ckpt={os.path.basename(args.ckpt)} "
          f"missing={len(missing)} unexpected={len(unexpected)}")
    model.to(device).eval()

    scenes = discover_scenes(args.data_root)[: args.max_scenes]
    ratios = [0.0] if args.prior == "none" else [float(r) for r in args.ratios.split(",")]
    res = {r: {"rot": [], "tra": [], "ar": [], "dl": []} for r in ratios}
    res["MSTAR"] = {"rot": [], "tra": [], "ar": [], "dl": []}
    it_res = {}          # "IT0".."IT3" -> {"rot": [], "tra": []}
    it_mag = {}          # "ITk" -> mean ||t||; "Dk" -> mean ||delta_t||
    s_stats = []         # per-scene gauge scalar proxy: mean||t_it0|| / mean||t_prior||

    for si, scene in enumerate(scenes):
        frames, c2w_gt, K = load_scene(scene)
        n = len(frames)
        span = (args.frames - 1) * args.stride + 1
        if n < span + 2:
            continue
        rng = np.random.default_rng(args.seed + si)
        start = int(rng.integers(1, n - span))
        idx = start + np.arange(args.frames) * args.stride

        if args.prior == "noisy":
            prof = {k: (v * args.level if isinstance(v, float) else v)
                    for k, v in SENSOR_PROFILES[args.profile].items()}
            c2w_prior_full = corrupt_trajectory(c2w_gt.copy(), prof,
                                                default_dt=1.0 / args.fps,
                                                rng=np.random.default_rng(args.seed + 7 * si + 1),
                                                sample_grade=False)
            c2w_prior = c2w_prior_full[idx]
        elif args.prior == "imu":
            dr = window_dead_reckoning(scene, c2w_gt, int(idx[0]), int(idx[-1]),
                                       M=load_axis_map(), frame_dt=1.0 / args.fps,
                                       spec=args.spec,
                                       rng=np.random.default_rng(args.seed + 7 * si + 1))
            c2w_prior = dr[idx - idx[0]]
        else:
            c2w_prior = c2w_gt[idx].copy()

        ims, scales = prep_images([frames[i][0] for i in idx])
        _, _, H, W = ims.shape
        Ks = K[idx].copy()
        for k_i, (sx, sy) in enumerate(scales):
            Ks[k_i, 0] *= sx
            Ks[k_i, 1] *= sy
        w2c_prior = closed_form_inverse_se3(np.asarray(c2w_prior))[:, :3]

        images = ims[None].to(device)
        extr = torch.from_numpy(w2c_prior[None]).float().to(device)
        intr = torch.from_numpy(Ks[None]).float().to(device)
        dz = torch.zeros(1, args.frames, H, W, 1, device=device)
        mz = torch.zeros(1, args.frames, H, W, device=device)

        gt_dep = None
        if args.eval_depth or args.depth_ratio > 0:
            gt_dep = [cv2.resize(read_depth(frames[i][1]), (W, H),
                                 interpolation=cv2.INTER_NEAREST)
                      if frames[i][1] else np.zeros((H, W), np.float32) for i in idx]

        # clean GT depth prior; input validity mask must exclude sky/far returns
        # (z_far cap + isfinite), otherwise normalize_depth is dominated by sky.
        dep_idx = []
        if args.depth_ratio > 0 and gt_dep is not None:
            dep_idx = list(range(int(round(args.depth_ratio * args.frames))))
            dz = torch.from_numpy(np.stack(gt_dep)[None, ..., None]).float().to(device)
            zcap = args.z_far if args.z_far > 0 else float("inf")
            mz = ((dz[..., 0] > 1e-5) & (dz[..., 0] < zcap) & torch.isfinite(dz[..., 0])).float()

        for r in ratios:
            cam_idx = list(range(int(round(r * args.frames))))
            with torch.no_grad():
                pred = model.inference(images=images, extrinsics=extr, intrinsics=intr,
                                       depth=dz, mask=mz,
                                       depth_prior_index=dep_idx,
                                       camera_prior_index=cam_idx)
                extri, _ = pose_encoding_to_extri_intri(pred["pose_enc"], (H, W))
            hom = np.tile(np.eye(4), (args.frames, 1, 1))
            hom[:, :3] = extri[0].float().cpu().numpy()
            c2w_pred = np.linalg.inv(hom)
            rot, tra = rel_angles(c2w_gt[idx], c2w_pred)
            res[r]["rot"].append(rot)
            res[r]["tra"].append(tra)
            if args.eval_depth:
                dp = pred["depth"][0, ..., 0].float().cpu().numpy()
                for s in range(args.frames):
                    out = depth_metrics(dp[s], gt_dep[s], args.z_far)
                    if out:
                        res[r]["ar"].append(out[0])
                        res[r]["dl"].append(out[1])

            # per-iteration dump at the last ratio: anchor-preservation trace,
            # per-iter magnitudes, and the gauge-s distribution (it0 scale meter).
            if args.dump_iters and r == ratios[-1]:
                prev_t = None
                for li, pe in enumerate(pred["pose_enc_list"]):
                    ei, _ = pose_encoding_to_extri_intri(pe, (H, W))
                    hom_i = np.tile(np.eye(4), (args.frames, 1, 1))
                    hom_i[:, :3] = ei[0].float().cpu().numpy()
                    ri_, ti_ = rel_angles(c2w_gt[idx], np.linalg.inv(hom_i))
                    it_res.setdefault(f"IT{li}", {"rot": [], "tra": []})
                    it_res[f"IT{li}"]["rot"].append(ri_)
                    it_res[f"IT{li}"]["tra"].append(ti_)
                    t_now = pe[0, :, :3].float().cpu().numpy()
                    it_mag.setdefault(f"IT{li}", []).append(float(np.linalg.norm(t_now, axis=-1).mean()))
                    if prev_t is not None:
                        it_mag.setdefault(f"D{li}", []).append(
                            float(np.linalg.norm(t_now - prev_t, axis=-1).mean()))
                    prev_t = t_now
                if args.prior != "none":
                    with torch.no_grad():
                        ne = model.aggregator.normalize_extrinsics(extr)          # [1,S,3,4]
                        pe_prior = extri_intri_to_pose_encoding(
                            ne, intr, (H, W), pose_encoding_type="absT_quaR_FoV")
                    sel = cam_idx if cam_idx else list(range(args.frames))
                    den = float(np.linalg.norm(pe_prior[0, sel, :3].float().cpu().numpy(), axis=-1).mean())
                    num = float(np.linalg.norm(
                        pred["pose_enc_list"][0][0, sel, :3].float().cpu().numpy(), axis=-1).mean())
                    if den > 1e-6:
                        s_stats.append(num / den)
        print(f"[{si + 1}/{len(scenes)}] {os.path.relpath(scene, args.data_root)}")

        rot_p, tra_p = rel_angles(c2w_gt[idx], np.asarray(c2w_prior))
        res["MSTAR"]["rot"].append(rot_p)
        res["MSTAR"]["tra"].append(tra_p)

    header = (
        f"\nprior={args.prior}"
        + (f" profile={args.profile} level={args.level}" if args.prior == "noisy" else "")
        + (f" spec={args.spec}" if args.prior == "imu" else "")
        + f"  data={args.data_root}  ckpt={os.path.basename(args.ckpt)}"
        + f"  frames={args.frames} stride={args.stride} "
          f"scenes<={args.max_scenes} seed={args.seed} depth_ratio={args.depth_ratio}"
        + (f"  anchor=v2 gate=({args.anchor_gate_t},{args.anchor_gate_r},{args.anchor_gate_f})"
           if args.use_prior_init else "  anchor=off")
        + (" innov_cond" if args.use_innov_cond else "")
        + (" innov_gate" if args.use_innov_gate else "")
    )
    col = (f"{'ratio':>6} {'RRA@2':>7} {'RRA@5':>7} {'RRA@15':>7} "
           f"{'RTA@2':>7} {'RTA@5':>7} {'RTA@15':>7} {'AUC@30':>7} "
           f"{'AbsRel':>7} {'d<1.25':>7}")
    lines = [header, col]

    def fmt_row(tag, bucket):
        rot = np.concatenate(bucket["rot"]) if bucket["rot"] else np.array([180.0])
        tra = np.concatenate(bucket["tra"]) if bucket["tra"] else np.array([180.0])
        ar = np.mean(bucket.get("ar", [])) if bucket.get("ar") else float("nan")
        dl = np.mean(bucket.get("dl", [])) if bucket.get("dl") else float("nan")
        return (f"{tag:>6} {100*np.mean(rot<2):>7.2f} {100*np.mean(rot<5):>7.2f} "
                f"{100*np.mean(rot<15):>7.2f} {100*np.mean(tra<2):>7.2f} "
                f"{100*np.mean(tra<5):>7.2f} {100*np.mean(tra<15):>7.2f} "
                f"{auc30(rot, tra):>7.2f} {ar:>7.3f} {dl:>7.2f}")

    for r in ratios:
        lines.append(fmt_row(f"{r:.2f}", res[r]))
    lines.append(fmt_row("prior", res["MSTAR"]))

    if args.dump_iters and it_res:
        for key in sorted(it_res.keys()):
            lines.append(fmt_row(key, it_res[key]))
        mags = " ".join(f"{k}|t|={np.mean(v):.4f}" for k, v in sorted(it_mag.items()) if k.startswith("IT"))
        dels = " ".join(f"{k}|d|={np.mean(v):.4f}" for k, v in sorted(it_mag.items()) if k.startswith("D"))
        lines.append(f"# iter-mag: {mags}")
        lines.append(f"# iter-del: {dels}")
        if s_stats:
            s_arr = np.asarray(s_stats)
            lines.append(f"# gauge-s: med={np.median(s_arr):.3f} "
                         f"p10={np.percentile(s_arr, 10):.3f} p90={np.percentile(s_arr, 90):.3f} "
                         f"n={len(s_arr)}")

    txt = "\n".join(lines)
    print(txt)
    if args.output_txt:
        os.makedirs(os.path.dirname(os.path.abspath(args.output_txt)), exist_ok=True)
        with open(args.output_txt, "a") as f:
            f.write(txt + "\n")


if __name__ == "__main__":
    main()