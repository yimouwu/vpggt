#!/usr/bin/env python3
"""VPGGT benchmark evaluator — protocol v3.4: prior-conditioned pose / depth. (Metric scale = Stage 2, not here.)

rows     final @ each coverage ratio (+ AA/AU/UU pair buckets at partial coverage); 'copy' = copy-on-anchors baseline
         at partial coverage (sim(3)-stitch the vision-only estimate onto the prior over anchored frames, then take the
         prior on those frames: does the model beat stitching?); 'prior' = the input itself; IT0..IT{K-1} (--dump_iters).
metrics  RRA/RTA@{2,5,15}, AUC@{15,30} (= VGGT calculate_auc_np: mean over integer thresholds t=1..T of frac(max(rot,tra)<t)),
         ATE (sim(3), GT units), depth AbsRel / delta<1.25 (median-aligned).
         GT pairs with baseline < EPS_T have no translation direction: excluded from RTA/AUC (n_pairs_T), kept in RRA
         (n_pairs_R). A zero predicted baseline against a moving GT scores 90 deg.
window   ONE contiguous strided window per scene; start frame and noise realization seeded by (--seed, crc32(realpath)),
         so the same window is used from the global root, a per-environment root, or the GLB exporter.
records  <out>/<arch>__<data>__f{F}s{S}.jsonl (aggregate rows) + .windows.jsonl (per window, per pair errors).
"""
from __future__ import annotations
import argparse, glob, hashlib, json, os, subprocess, sys, time, zlib
import cv2, numpy as np, torch
from PIL import Image
from safetensors.torch import load_file
from scipy.spatial.transform import Rotation

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from vpggt.models.vpggt import VPGGT
from vpggt.utils.pose_enc import pose_encoding_to_extri_intri
from vpggt.utils.geometry import closed_form_inverse_se3
from vpggt.datasets.utils.sensor_noise import SENSOR_PROFILES, corrupt_trajectory
from vpggt.datasets.utils.imu_dr import IMU_SPECS, load_axis_map, window_dead_reckoning

PROTOCOL = "v3.4"
BASE = "checkpoints/OmniVGGT.safetensors"
EPS_T = 1e-6
MKEYS = ["RRA2", "RRA5", "RRA15", "RTA2", "RTA5", "RTA15", "AUC15", "AUC30", "n_pairs_R", "n_pairs_T", "ATE", "AbsRel", "d125"]


# ───────────────────────────────────────────── provenance
def git_rev():
    try: return subprocess.check_output(["git", "rev-parse", "--short", "HEAD"], stderr=subprocess.DEVNULL).decode().strip()
    except Exception: return "nogit"

def sha8(path):
    try:
        h = hashlib.sha256()
        with open(path, "rb") as f:
            for chunk in iter(lambda: f.read(1 << 22), b""): h.update(chunk)
        return h.hexdigest()[:8]
    except Exception: return "nofile"

def find_run_meta(ckpt):
    d = os.path.dirname(os.path.abspath(ckpt))
    for _ in range(3):
        f = os.path.join(d, "vpggt_meta.json")
        if os.path.exists(f):
            try: return json.load(open(f))
            except Exception: return {}
        d = os.path.dirname(d)
    return {}


# ───────────────────────────────────────────── data
def discover_scenes(root):
    out = []
    for dirpath, dirnames, filenames in os.walk(root, followlinks=True):
        if any(f.endswith("_cam.npz") for f in filenames):
            out.append(dirpath); dirnames[:] = []
    return sorted(out)

def load_scene(scene_dir):
    """frames [(rgb, depth|None)], c2w [N,4,4], K [N,3,3], ids [N] = frame numbers parsed from the stems."""
    frames, c2w, K, ids = [], [], [], []
    for c in sorted(glob.glob(os.path.join(scene_dir, "*_cam.npz"))):
        stem = c[:-len("_cam.npz")]
        rgb = stem + "_rgb.png"
        if not os.path.exists(rgb):
            rgb = stem + "_rgb.jpg"
            if not os.path.exists(rgb): continue
        dep = stem + "_depth.npy"
        if not os.path.exists(dep): dep = stem + "_depth.png"
        z = np.load(c)
        frames.append((rgb, dep if os.path.exists(dep) else None))
        c2w.append(z["camera_pose"].astype(np.float64)); K.append(z["camera_intrinsics"].astype(np.float64))
        try: ids.append(int(os.path.basename(stem)))
        except ValueError: ids.append(-1)
    return frames, np.stack(c2w), np.stack(K), np.asarray(ids)

def read_depth(path):
    if path.endswith(".npy"): return np.load(path).astype(np.float32)
    return cv2.imread(path, cv2.IMREAD_UNCHANGED).astype(np.float32) / 100.0   # VKITTI2 uint16 cm

def prep_images(paths, target=518):
    ims, scales = [], []
    for p in paths:
        im = Image.open(p).convert("RGB"); W, H = im.size
        nw, nh = target, max(14, int(round(H * target / W / 14) * 14))
        ims.append(torch.from_numpy(np.asarray(im.resize((nw, nh), Image.BICUBIC), dtype=np.float32) / 255.0).permute(2, 0, 1))
        scales.append((nw / W, nh / H))
    return torch.stack(ims), scales

def scene_key(scene):                      # stable identity: the physical directory (symlinked splits resolve to it)
    return zlib.crc32(os.path.realpath(scene).encode())


# ───────────────────────────────────────────── metrics
def pairwise_errors(c2w_gt, c2w_est):
    """rot [P] deg; tra [P] deg (NaN when the GT pair has no baseline); pairs [P,2] (i<j)."""
    # [FIX] Non-finite predictions are failures, not unscorable GT pairs.
    if not np.isfinite(c2w_gt).all() or not np.isfinite(c2w_est).all():
        raise ValueError("Non-finite poses passed to pairwise_errors")

    rot, tra, pairs = [], [], []
    S = len(c2w_gt)
    for i in range(S):
        for j in range(i + 1, S):
            Ra = c2w_gt[i][:3, :3].T @ c2w_gt[j][:3, :3]; Rb = c2w_est[i][:3, :3].T @ c2w_est[j][:3, :3]
            rot.append(np.degrees(np.linalg.norm(Rotation.from_matrix(Ra.T @ Rb).as_rotvec())))
            ta = c2w_gt[i][:3, :3].T @ (c2w_gt[j][:3, 3] - c2w_gt[i][:3, 3])
            tb = c2w_est[i][:3, :3].T @ (c2w_est[j][:3, 3] - c2w_est[i][:3, 3])
            na, nb = np.linalg.norm(ta), np.linalg.norm(tb)
            # [FIX] GT uses a metric validity threshold; prediction has an arbitrary gauge.
            if na < EPS_T:
                tra.append(float("nan"))
            elif nb == 0.0:
                tra.append(90.0)
            else:
                tra.append(
                    np.degrees(
                        np.arccos(
                            np.clip(np.dot(ta / na, tb / nb), -1.0, 1.0)
                        )
                    )
                )
            pairs.append((i, j))
    return np.asarray(rot), np.asarray(tra), np.asarray(pairs, dtype=np.int64).reshape(-1, 2)

def pair_masks(pairs, anchored, S):
    a = np.zeros(S, dtype=bool); a[[i for i in anchored if i < S]] = True
    if pairs.size == 0:
        z = np.zeros(0, dtype=bool); return {"AA": z, "AU": z, "UU": z}
    pi, pj = a[pairs[:, 0]], a[pairs[:, 1]]
    return {"AA": pi & pj, "AU": pi ^ pj, "UU": ~(pi | pj)}

def summarize(rot, tra):
    out = {k: float("nan") for k in MKEYS}
    if rot.size == 0: return out
    ok = np.isfinite(tra)
    out.update(RRA2=100 * np.mean(rot < 2), RRA5=100 * np.mean(rot < 5), RRA15=100 * np.mean(rot < 15),
               n_pairs_R=int(rot.size), n_pairs_T=int(ok.sum()))
    if ok.any():
        tt, e = tra[ok], np.maximum(rot[ok], tra[ok])
        out.update(RTA2=100 * np.mean(tt < 2), RTA5=100 * np.mean(tt < 5), RTA15=100 * np.mean(tt < 15),
                   AUC15=100 * np.mean([(e < t).mean() for t in range(1, 16)]),
                   AUC30=100 * np.mean([(e < t).mean() for t in range(1, 31)]))
    return out

def kabsch(P, Q, with_scale=True):
    """min ||s R P + t - Q||. Returns (s, R, t); s=1 when P has no spread."""
    P, Q = np.asarray(P, float), np.asarray(Q, float); n = len(P)
    muP, muQ = P.mean(0), Q.mean(0); X, Y = P - muP, Q - muQ
    U, D, Vt = np.linalg.svd(Y.T @ X / n); Sg = np.eye(3)
    if np.linalg.det(U) * np.linalg.det(Vt) < 0: Sg[2, 2] = -1.0
    R = U @ Sg @ Vt; varP = float((X ** 2).sum()) / n
    s = float((D * np.diag(Sg)).sum() / varP) if (with_scale and varP > 1e-16) else 1.0
    return s, R, muQ - s * R @ muP

def sim3_apply(c2w, s, R, t):
    out = c2w.copy(); out[:, :3, :3] = R @ c2w[:, :3, :3]; out[:, :3, 3] = s * (R @ c2w[:, :3, 3].T).T + t
    return out

def ate_rmse(pred_c2w, gt_c2w, with_scale=True):
    if len(pred_c2w) < 3: return float("nan")
    P, Q = pred_c2w[:, :3, 3], gt_c2w[:, :3, 3]; s, R, t = kabsch(P, Q, with_scale)
    return float(np.sqrt((((s * (R @ P.T).T + t) - Q) ** 2).sum(1).mean()))

def copy_on_anchors(c2w_vis, c2w_prior, anchored):
    """Training-free fusion: stitch the vision-only trajectory onto the prior (sim(3) over >=3 anchored frames), then
    overwrite anchored frames with the prior. None when not enough anchors."""
    A = [int(i) for i in anchored]
    if len(A) < 3: return None
    s, R, t = kabsch(c2w_vis[A][:, :3, 3], c2w_prior[A][:, :3, 3], True)
    if not (np.isfinite(s) and s > 0): return None
    out = sim3_apply(c2w_vis, s, R, t); out[A] = c2w_prior[A]
    return out

def depth_metrics(pred, gt, z_far=0.0):
    m = (gt > 1e-4) & np.isfinite(gt) & (pred > 1e-6)
    if z_far > 0: m &= gt < z_far
    if m.sum() < 100: return None
    p, g = pred[m].astype(np.float64), gt[m].astype(np.float64)
    p = p * (np.median(g) / max(np.median(p), 1e-9))
    return float(np.mean(np.abs(p - g) / g)), float(np.mean(np.maximum(p / g, g / p) < 1.25) * 100)


# ───────────────────────────────────────────── aggregation
def new_bucket(): return {"rot": [], "tra": [], "pairs": [], "cam": [], "ate": [], "ar": [], "dl": []}

def agg(b, S, mask_name=None):
    if not b["rot"]: return {k: float("nan") for k in MKEYS}
    if mask_name is None:
        rot, tra = np.concatenate(b["rot"]), np.concatenate(b["tra"])
    else:
        rr, tt = [], []
        for r_, t_, p_, c_ in zip(b["rot"], b["tra"], b["pairs"], b["cam"]):
            mk = pair_masks(p_, c_.tolist(), S)[mask_name]; rr.append(r_[mk]); tt.append(t_[mk])
        rot, tra = np.concatenate(rr), np.concatenate(tt)
    row = summarize(rot, tra)
    if mask_name is None:                                     # window-level quantities are NOT copied into pair buckets
        for key, src in (("ATE", "ate"), ("AbsRel", "ar"), ("d125", "dl")):
            v = [x for x in b[src] if np.isfinite(x)]; row[key] = float(np.mean(v)) if v else float("nan")
    return row

def _jsonable(arr):
    # [FIX] Preserve precision; round only for display.
    return [
        None if not np.isfinite(x) else float(x)
        for x in arr
    ]


# ───────────────────────────────────────────── main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--arch", required=True); ap.add_argument("--ckpt", default=BASE); ap.add_argument("--base_ckpt", default=BASE)
    ap.add_argument("--tag", default=""); ap.add_argument("--out_dir", default="outputs/bench/adhoc")
    ap.add_argument("--use_prior_init", action="store_true"); ap.add_argument("--num_iterations", type=int, default=None)
    ap.add_argument("--allow_flag_mismatch", action="store_true")
    ap.add_argument("--allow_missing", action="store_true", help="tolerate missing keys (pure-vision VGGT-1B base; none rows only)")
    ap.add_argument("--data_root", required=True); ap.add_argument("--data_name", default=None)
    ap.add_argument("--frames", type=int, default=10); ap.add_argument("--stride", type=int, default=3)
    ap.add_argument("--max_scenes", type=int, default=100); ap.add_argument("--fps", type=float, default=10.0)
    ap.add_argument("--seed", type=int, default=4242); ap.add_argument("--amp", action="store_true")
    ap.add_argument("--prior", choices=["none", "gt", "noisy", "imu"], default="gt")
    ap.add_argument("--profile", default="inertial_consumer"); ap.add_argument("--level", type=float, default=1.0)
    ap.add_argument("--spec", default="mems_consumer", choices=list(IMU_SPECS.keys()))
    ap.add_argument("--ratios", default="1.0"); ap.add_argument("--depth_ratio", type=float, default=0.0)
    ap.add_argument("--eval_depth", action="store_true"); ap.add_argument("--z_far", type=float, default=0.0)
    ap.add_argument("--dump_iters", action="store_true"); ap.add_argument("--no_copy_row", action="store_true")
    ap.add_argument("--save_glb", action="store_true")
    ap.add_argument("--visual_scenes", type=int, default=1,
                    help="Number of valid scenes to visualize; -1 means all")
    ap.add_argument("--wandb", action="store_true")
    ap.add_argument("--wandb_entity", default="vpggt")
    ap.add_argument("--wandb_project", default="vpggt")
    args = ap.parse_args()

    # [K] Normal evaluation uses the checkpoint's training configuration.
    checkpoint_meta = find_run_meta(args.ckpt)
    checkpoint_K = checkpoint_meta.get("flags", {}).get("camera_iterations", 4)

    if args.num_iterations is None:
        args.num_iterations = checkpoint_K
    elif args.num_iterations != checkpoint_K and not args.allow_flag_mismatch:
        raise SystemExit(
            "Evaluation K differs from training K. "
            "Use --allow_flag_mismatch only for an explicit diagnostic."
        )
    data_name = args.data_name or os.path.basename(os.path.normpath(args.data_root))
    device = "cuda" if torch.cuda.is_available() else "cpu"
    eval_id = f"{time.strftime('%Y%m%dT%H%M%S')}-{git_rev()}-{os.getpid()}"

    # ── model + hygiene
    model = VPGGT(enable_camera=True, enable_depth=True, enable_point=False, use_prior_init=args.use_prior_init, enable_checkpoint=False)
    load_any = lambda p: load_file(p) if p.endswith(".safetensors") else torch.load(p, map_location="cpu")
    sd = load_any(args.base_ckpt)
    if os.path.abspath(args.ckpt) != os.path.abspath(args.base_ckpt):
        sd.update(load_any(args.ckpt))                                  # candidate keys win; depth head from base if absent
    meta = checkpoint_meta; problems = []
    tf = meta.get("flags", {}).get("use_prior_init")
    if tf is not None and bool(tf) != args.use_prior_init:
        problems.append(f"trained with use_prior_init={tf} but evaluating with {args.use_prior_init}")
    if problems and not args.allow_flag_mismatch:
        raise SystemExit("[FATAL] flag/checkpoint mismatch:\n  - " + "\n  - ".join(problems))
    missing, unexpected = model.load_state_dict(sd, strict=False)
    bad_u = [k for k in unexpected if not k.startswith(("point_head.", "track_head."))]
    if bad_u or (missing and not args.allow_missing):
        raise SystemExit(f"[FATAL] weight mismatch: missing={missing[:8]} unexpected={bad_u[:8]} (use --allow_missing only for pure-vision bases)")
    if missing and args.prior != "none":
        raise SystemExit("[FATAL] --allow_missing base (untrained prior modules) may only run --prior none")
    model.to(device).eval()
    ck_sha, base_sha = sha8(args.ckpt), sha8(args.base_ckpt)
    print(f"[load] arch={args.arch} ckpt={args.ckpt}[{ck_sha}] base=[{base_sha}] missing={len(missing)} unexpected={len(unexpected)}")

    scenes = discover_scenes(args.data_root)[: args.max_scenes]
    if not scenes: raise SystemExit(f"[FATAL] no scenes under {args.data_root}")
    ratios = [0.0] if args.prior == "none" else [float(r) for r in args.ratios.split(",")]
    partial = [r for r in ratios if 0.0 < r < 1.0]
    res = {r: new_bucket() for r in ratios}; res["prior"] = new_bucket(); res_copy = {r: new_bucket() for r in partial}
    it_res, it_mag, gauge_s, t0_norm, n_used, windows = {}, {}, [], [], 0, []
    glb_files = []  # [VIS]
    amp = torch.amp.autocast("cuda", dtype=torch.bfloat16) if (args.amp and device == "cuda") else torch.amp.autocast("cuda", enabled=False)
    S = args.frames

    for si, scene in enumerate(scenes):
        frames, c2w_gt, K, ids = load_scene(scene)
        n, span = len(frames), (S - 1) * args.stride + 1
        if n < span:
            continue  # [FIX] Exactly one full window is also valid.
        key = scene_key(scene)
        rng = np.random.default_rng([args.seed, key]); noise_rng = np.random.default_rng([args.seed, key, 1])
        start = int(rng.integers(0, n - span + 1)); idx = start + np.arange(S) * args.stride
        rel = os.path.relpath(scene, args.data_root)

        # ── prior in METRIC units, before any normalization
        if args.prior == "noisy":
            prof = {k: (v * args.level if isinstance(v, float) else v) for k, v in SENSOR_PROFILES[args.profile].items()}
            c2w_prior = corrupt_trajectory(c2w_gt.copy(), prof, default_dt=1.0 / args.fps, rng=noise_rng, sample_grade=False)[idx]
        elif args.prior == "imu":
            if not np.array_equal(ids, np.arange(n)):
                raise SystemExit(f"[FATAL] {scene}: frame numbers are not contiguous; imu npz indexing would be misaligned")
            dr = window_dead_reckoning(scene, c2w_gt, int(idx[0]), int(idx[-1]), M=load_axis_map(), frame_dt=1.0 / args.fps,
                                       spec=args.spec, rng=noise_rng)
            c2w_prior = dr[idx - idx[0]]
        else:
            c2w_prior = c2w_gt[idx].copy()
        c2w_prior = np.asarray(c2w_prior)

        ims, scales = prep_images([frames[i][0] for i in idx]); _, _, H, W = ims.shape
        Ks = K[idx].copy()
        for k_i, (sx, sy) in enumerate(scales): Ks[k_i, 0] *= sx; Ks[k_i, 1] *= sy
        images = ims[None].to(device)
        extr = torch.from_numpy(closed_form_inverse_se3(c2w_prior)[:, :3][None]).float().to(device)
        intr = torch.from_numpy(Ks[None]).float().to(device)
        dz = torch.zeros(1, S, H, W, 1, device=device); mz = torch.zeros(1, S, H, W, device=device)
        gt_dep, dep_idx = None, []
        if args.eval_depth or args.depth_ratio > 0:
            gt_dep = [cv2.resize(read_depth(frames[i][1]), (W, H), interpolation=cv2.INTER_NEAREST) if frames[i][1] else np.zeros((H, W), np.float32) for i in idx]
        if args.depth_ratio > 0 and gt_dep is not None:
            dep_idx = list(range(int(round(args.depth_ratio * S))))
            dz = torch.from_numpy(np.stack(gt_dep)[None, ..., None]).float().to(device)
            zcap = args.z_far if args.z_far > 0 else float("inf")
            mz = ((dz[..., 0] > 1e-5) & (dz[..., 0] < zcap) & torch.isfinite(dz[..., 0])).float()

        def to_c2w(pe):
            ei, _ = pose_encoding_to_extri_intri(pe, (H, W))
            hom = np.tile(np.eye(4), (S, 1, 1)); hom[:, :3] = ei[0].float().cpu().numpy()
            return np.linalg.inv(hom)

        win = {"eval_id": eval_id, "arch": args.arch, "ckpt_sha8": ck_sha, "data": data_name, "scene": rel, "key": int(key),
               "start": start, "idx": idx.tolist(), "prior": args.prior, "rows": {}}
        c2w_vis = None
        if partial and not args.no_copy_row:
            with torch.no_grad(), amp:
                c2w_vis = to_c2w(model.inference(images=images, extrinsics=extr, intrinsics=intr, depth=dz, mask=mz,
                                                 depth_prior_index=dep_idx, camera_prior_index=[], num_iterations=args.num_iterations)["pose_enc"])

        for r in ratios:
            cam_idx = list(range(int(round(r * S))))
            with torch.no_grad(), amp:
                pred = model.inference(images=images, extrinsics=extr, intrinsics=intr, depth=dz, mask=mz,
                                       depth_prior_index=dep_idx, camera_prior_index=cam_idx, num_iterations=args.num_iterations)
            c2w_pred = to_c2w(pred["pose_enc"])
            # [VIS] begin: export actual model predictions, not GT-depth-assisted reconstructions.
            if args.save_glb and (
                args.visual_scenes < 0 or n_used < args.visual_scenes
            ):
                from vpggt.utils.misc import select_first_batch
                from visual_util import get_world_points_from_depth, predictions_to_glb

                glb_dir = os.path.join(args.out_dir, "glb", eval_id)
                os.makedirs(glb_dir, exist_ok=True)

                glb_path = os.path.join(
                    glb_dir,
                    f"scene-{key}_start-{start}_ratio-{r:.3f}.glb",
                )

                pred_0 = select_first_batch(pred)
                get_world_points_from_depth(pred_0)
                glb = predictions_to_glb(
                    pred_0,
                    conf_thres=0.0,
                    filter_by_frames="All",
                    mask_white_bg=False,
                    show_cam=True,
                    mask_sky=False,
                    target_dir=glb_dir,
                    prediction_mode="Predicted Depth",
                )
                glb.export(file_obj=glb_path)
                glb_files.append(glb_path)

                del glb, pred_0
            # [VIS] end
            rot, tra, pairs = pairwise_errors(c2w_gt[idx], c2w_pred)
            b = res[r]; b["rot"].append(rot); b["tra"].append(tra); b["pairs"].append(pairs); b["cam"].append(np.asarray(cam_idx))
            b["ate"].append(ate_rmse(c2w_pred, c2w_gt[idx]))
            win["rows"][f"final@{r:.2f}"] = {"cam_idx": cam_idx, "rot": _jsonable(rot), "tra": _jsonable(tra)}
            if args.eval_depth and gt_dep is not None and "depth" in pred:
                dp = pred["depth"][0, ..., 0].float().cpu().numpy()
                for s_i in range(S):
                    o = depth_metrics(dp[s_i], gt_dep[s_i], args.z_far)
                    if o: b["ar"].append(o[0]); b["dl"].append(o[1])
            if 0.0 < r < 1.0 and c2w_vis is not None:
                c2w_copy = copy_on_anchors(c2w_vis, c2w_prior, cam_idx)
                if c2w_copy is not None:
                    rc, tc, pc = pairwise_errors(c2w_gt[idx], c2w_copy); bc = res_copy[r]
                    bc["rot"].append(rc); bc["tra"].append(tc); bc["pairs"].append(pc); bc["cam"].append(np.asarray(cam_idx))
                    bc["ate"].append(ate_rmse(c2w_copy, c2w_gt[idx]))
                    win["rows"][f"copy@{r:.2f}"] = {"cam_idx": cam_idx, "rot": _jsonable(rc), "tra": _jsonable(tc)}
            if args.dump_iters and r == ratios[-1]:
                prev_t = None
                for li, pe in enumerate(pred["pose_enc_list"]):
                    ri_, ti_, pr_ = pairwise_errors(c2w_gt[idx], to_c2w(pe))
                    ib = it_res.setdefault(f"IT{li}", new_bucket())
                    ib["rot"].append(ri_); ib["tra"].append(ti_); ib["pairs"].append(pr_); ib["cam"].append(np.asarray(cam_idx))
                    win["rows"][f"IT{li}"] = {"cam_idx": cam_idx, "rot": _jsonable(ri_), "tra": _jsonable(ti_)}
                    t_now = pe[0, :, :3].float().cpu().numpy()
                    it_mag.setdefault(f"IT{li}", []).append(float(np.linalg.norm(t_now, axis=-1).mean()))
                    if prev_t is not None: it_mag.setdefault(f"D{li}", []).append(float(np.linalg.norm(t_now - prev_t, axis=-1).mean()))
                    prev_t = t_now
                gs = getattr(model.camera_head, "last_gauge_s", None); t0 = getattr(model.camera_head, "last_t0_norm", None)
                if gs is not None: gauge_s.append(float(gs.mean()))
                if t0 is not None: t0_norm.append(float(t0.mean()))
        rp, tp, pp = pairwise_errors(c2w_gt[idx], c2w_prior)
        res["prior"]["rot"].append(rp); res["prior"]["tra"].append(tp); res["prior"]["pairs"].append(pp)
        res["prior"]["cam"].append(np.arange(S)); res["prior"]["ate"].append(ate_rmse(c2w_prior, c2w_gt[idx]))
        win["rows"]["prior"] = {"cam_idx": list(range(S)), "rot": _jsonable(rp), "tra": _jsonable(tp)}
        windows.append(win); n_used += 1
        print(f"[{si + 1}/{len(scenes)}] {rel} start={start}")

    # ── report
    flags = {"use_prior_init": args.use_prior_init}
    train_K = meta.get("flags", {}).get("camera_iterations")
    hdr = (f"\nprotocol={PROTOCOL} eval_id={eval_id} arch={args.arch} ckpt={args.ckpt}[{ck_sha}] base={args.base_ckpt}[{base_sha}] tag=\"{args.tag}\""
           f"\n  flags anchor={int(args.use_prior_init)} K={args.num_iterations} train_K={train_K} prior={args.prior}"
           + (f" profile={args.profile} level={args.level}" if args.prior == "noisy" else "") + (f" spec={args.spec}" if args.prior == "imu" else "")
           + f" depth_ratio={args.depth_ratio}\n  data={data_name} root={args.data_root} frames={S} stride={args.stride} seed={args.seed} used={n_used}/{len(scenes)} amp={int(args.amp)}"
           + (f"\n  train_meta exp={meta.get('exp_name')} git={meta.get('git')} flags={meta.get('flags')}" if meta else ""))
    cols = f"{'row':>10} {'RRA@2':>7} {'RRA@5':>7} {'RRA@15':>7} {'RTA@2':>7} {'RTA@5':>7} {'RTA@15':>7} {'AUC@15':>7} {'AUC@30':>7} {'nR':>6} {'nT':>6} {'ATE':>8} {'AbsRel':>7} {'d1.25':>7}"
    fmt = lambda tag, m: (f"{tag:>10} {m['RRA2']:>7.2f} {m['RRA5']:>7.2f} {m['RRA15']:>7.2f} {m['RTA2']:>7.2f} {m['RTA5']:>7.2f} {m['RTA15']:>7.2f} "
                          f"{m['AUC15']:>7.2f} {m['AUC30']:>7.2f} {m['n_pairs_R']:>6} {m['n_pairs_T']:>6} {m['ATE']:>8.4f} {m['AbsRel']:>7.3f} {m['d125']:>7.2f}")
    lines, records = [hdr, cols], []

    def emit(row, m, ratio):
        records.append({"protocol": PROTOCOL, "eval_id": eval_id, "ts": time.strftime("%Y-%m-%dT%H:%M:%S"), "arch": args.arch,
                        "ckpt": args.ckpt, "ckpt_sha8": ck_sha, "base_ckpt": args.base_ckpt, "base_sha8": base_sha, "tag": args.tag,
                        "git": git_rev(), "flags": flags, "K": args.num_iterations, "train_K": train_K, "train_meta": meta,
                        "data": {"name": data_name, "root": args.data_root, "frames": S, "stride": args.stride, "seed": args.seed,
                                 "max_scenes": args.max_scenes, "n_used": n_used, "amp": bool(args.amp)},
                        "prior": {"kind": args.prior, "profile": args.profile if args.prior == "noisy" else "",
                                  "level": args.level if args.prior == "noisy" else 0.0, "spec": args.spec if args.prior == "imu" else "",
                                  "ratio": ratio, "depth_ratio": args.depth_ratio},
                        "row": row, "metrics": m})

    for r in ratios:
        m = agg(res[r], S); lines.append(fmt(f"{r:.2f}", m)); emit("final", m, r)
        if 0.0 < r < 1.0:
            for mk in ("AA", "AU", "UU"):
                m = agg(res[r], S, mk); lines.append(fmt(f"{r:.2f}:{mk}", m)); emit(f"final:{mk}", m, r)
            if res_copy[r]["rot"]:
                m = agg(res_copy[r], S); lines.append(fmt(f"copy{r:.2f}", m)); emit("copy", m, r)
                for mk in ("AA", "AU", "UU"):
                    m = agg(res_copy[r], S, mk); lines.append(fmt(f"copy{r:.2f}:{mk}", m)); emit(f"copy:{mk}", m, r)
    m = agg(res["prior"], S); lines.append(fmt("prior", m)); emit("prior", m, 1.0)
    if args.dump_iters:
        for key_ in sorted(it_res):
            m = agg(it_res[key_], S); lines.append(fmt(key_, m)); emit(key_, m, ratios[-1])
        lines.append("# iter-mag: " + " ".join(f"{k}|t|={np.mean(v):.4f}" for k, v in sorted(it_mag.items()) if k.startswith("IT")))
        lines.append("# iter-del: " + " ".join(f"{k}|d|={np.mean(v):.4f}" for k, v in sorted(it_mag.items()) if k.startswith("D")))
        if gauge_s:
            g = np.asarray(gauge_s); t0 = np.asarray(t0_norm) if t0_norm else np.asarray([np.nan])
            lines.append(f"# gauge-s: med={np.median(g):.3f} p10={np.percentile(g, 10):.3f} p90={np.percentile(g, 90):.3f} n={len(g)} | IT0 |t_0|: med={np.nanmedian(t0):.4f}")
            records[-1]["metrics"]["gauge_s_med"] = float(np.median(g)); records[-1]["metrics"]["t0_norm_med"] = float(np.nanmedian(t0))
    txt = "\n".join(lines); print(txt)
    os.makedirs(args.out_dir, exist_ok=True)
    stem = os.path.join(args.out_dir, f"{args.arch}__{data_name}__f{S}s{args.stride}")
    with open(stem + ".txt", "a") as f: f.write(txt + "\n")
    with open(stem + ".jsonl", "a") as f:
        for rec in records: f.write(json.dumps(rec, sort_keys=True, default=str) + "\n")
    with open(stem + ".windows.jsonl", "a") as f:
        for w in windows: f.write(json.dumps(w, default=str) + "\n")
    print(f"[out] {stem}.txt / .jsonl / .windows.jsonl (+{len(records)} rows, {len(windows)} windows)")
    
    # [LOG / VIS] begin
    if args.wandb:
        import wandb

        state_path = os.path.join(
            os.path.dirname(os.path.abspath(args.ckpt)),
            "train_state.json",
        )
        checkpoint_step = 0
        if os.path.isfile(state_path):
            with open(state_path, "r") as f:
                checkpoint_step = json.load(f).get("global_step", 0)

        training_run_id = meta.get("wandb_run_id")
        evaluation_run_id = (
            f"{training_run_id}-eval"
            if training_run_id else f"eval-{args.arch}-{ck_sha}"
        )

        run = wandb.init(
            project=args.wandb_project,
            entity=args.wandb_entity,
            id=evaluation_run_id,
            resume="allow",
            name=f"{meta.get('exp_name', args.arch)}-eval",
            job_type="eval",
        )
        run.define_metric("checkpoint_step")
        run.define_metric("eval/*", step_metric="checkpoint_step")

        condition = args.prior
        if args.prior == "noisy":
            condition += f"-{args.profile}-level{args.level:g}"
        elif args.prior == "imu":
            condition += f"-{args.spec}"

        prefix = (
            f"{data_name}/f{S}s{args.stride}/K{args.num_iterations}/"
            f"seed{args.seed}/{condition}/depth{args.depth_ratio:g}"
        )

        values = {"checkpoint_step": checkpoint_step}
        for record in records:
            row_prefix = (
                f"eval/{prefix}/{record['row']}/"
                f"ratio{record['prior']['ratio']:g}"
            )
            for name, value in record["metrics"].items():
                if isinstance(value, (int, float, np.integer, np.floating)):
                    if np.isfinite(value):
                        values[f"{row_prefix}/{name}"] = float(value)

        run.log(values)

        artifact = wandb.Artifact(
            f"evaluation-{eval_id}",
            type="evaluation",
            metadata={
                "checkpoint_sha8": ck_sha,
                "checkpoint_step": checkpoint_step,
                "protocol": PROTOCOL,
                "arguments": vars(args),
            },
        )
        artifact.add_file(stem + ".txt")
        artifact.add_file(stem + ".jsonl")
        artifact.add_file(stem + ".windows.jsonl")

        for path in glb_files:
            artifact.add_file(
                path,
                name=os.path.join("glb", os.path.basename(path)),
            )
            run.log({
                "checkpoint_step": checkpoint_step,
                f"eval_media/{prefix}": wandb.Object3D(path),
            })

        run.log_artifact(artifact)
        run.finish()
    # [LOG / VIS] end


if __name__ == "__main__":
    main()