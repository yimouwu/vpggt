#!/usr/bin/env python3
"""VPGGT benchmark evaluator (v3.1): prior-conditioned pose / depth / metric scale.

One protocol for every stage of the paper (problem study, ablations, final):
  rows    final estimate per prior-coverage ratio (+ AA/AU/UU pair buckets at
          partial coverage), the prior itself (ceiling M*), IT0..IT{K-1}.
  metrics RRA/RTA @2/5/15 deg, AUC@15/30, ATE (sim3, GT units); with --metric the
          metric scale alpha recovered from whatever metric evidence exists
          (pose prior >=2 anchored frames -> metric depth prior >=1 frame -> learned
          scale head -> none), scale_err, ATE_m (metres), AbsRel_m / d125_m.
  window  ONE contiguous strided window per scene, deterministic per --seed.
Provenance: every block header and JSONL record carries --arch, ckpt path + sha8,
--tag, flags, K, git rev and the training run meta (vpggt_meta.json) if present.
Output: <out_dir>/<arch>__<data_name>__f{F}s{S}.{txt,jsonl}   (append mode)

  python eval/eval_prior_pose.py --arch C2 --ckpt outputs/abl-C2-prc-full/checkpoint-epoch-2/model.safetensors \
      --use_prior_init --data_root datasets/processed/tartanair_v2 --data_name v2 \
      --prior imu --spec mems_consumer --ratios 1.0 --dump_iters --metric --out_dir outputs/bench/abl
"""
from __future__ import annotations
import argparse, glob, hashlib, json, os, subprocess, sys, time
import cv2
import numpy as np
import torch
from PIL import Image
from safetensors.torch import load_file
from scipy.spatial.transform import Rotation

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from vpggt.models.vpggt import VPGGT
from vpggt.utils.pose_enc import pose_encoding_to_extri_intri
from vpggt.utils.geometry import closed_form_inverse_se3
from vpggt.datasets.utils.sensor_noise import SENSOR_PROFILES, corrupt_trajectory
from vpggt.datasets.utils.imu_dr import IMU_SPECS, load_axis_map, window_dead_reckoning

BASE = "checkpoints/OmniVGGT.safetensors"
MKEYS = ["RRA2", "RRA5", "RRA15", "RTA2", "RTA5", "RTA15", "AUC15", "AUC30", "n_pairs",
         "ATE", "ATE_m", "scale_err", "AbsRel", "d125", "AbsRel_m", "d125_m"]


# ───────────────────────────────────────────────────────────── provenance
def git_rev():
    try:
        return subprocess.check_output(["git", "rev-parse", "--short", "HEAD"], stderr=subprocess.DEVNULL).decode().strip()
    except Exception:
        return "nogit"


def sha8(path):
    try:
        h = hashlib.sha256()
        with open(path, "rb") as f:
            for chunk in iter(lambda: f.read(1 << 22), b""):
                h.update(chunk)
        return h.hexdigest()[:8]
    except Exception:
        return "nofile"


def find_run_meta(ckpt):
    d = os.path.dirname(os.path.abspath(ckpt))
    for _ in range(3):
        f = os.path.join(d, "vpggt_meta.json")
        if os.path.exists(f):
            try:
                return json.load(open(f))
            except Exception:
                return {}
        d = os.path.dirname(d)
    return {}


# ───────────────────────────────────────────────────────────────── data
def discover_scenes(root):
    out = []
    for dirpath, dirnames, filenames in os.walk(root, followlinks=True):
        if any(f.endswith("_cam.npz") for f in filenames):
            out.append(dirpath); dirnames[:] = []
    return sorted(out)


def load_scene(scene_dir):
    frames, c2w, K = [], [], []
    for c in sorted(glob.glob(os.path.join(scene_dir, "*_cam.npz"))):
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
        c2w.append(z["camera_pose"].astype(np.float64)); K.append(z["camera_intrinsics"].astype(np.float64))
    return frames, np.stack(c2w), np.stack(K)


def read_depth(path):
    if path.endswith(".npy"):
        return np.load(path).astype(np.float32)
    return cv2.imread(path, cv2.IMREAD_UNCHANGED).astype(np.float32) / 100.0   # VKITTI2 uint16 cm


def prep_images(paths, target=518):
    ims, scales = [], []
    for p in paths:
        im = Image.open(p).convert("RGB"); W, H = im.size
        nw, nh = target, max(14, int(round(H * target / W / 14) * 14))
        ims.append(torch.from_numpy(np.asarray(im.resize((nw, nh), Image.BICUBIC), dtype=np.float32) / 255.0).permute(2, 0, 1))
        scales.append((nw / W, nh / H))
    return torch.stack(ims), scales


# ─────────────────────────────────────────────────────────────── metrics
def pairwise_errors(c2w_a, c2w_b):
    """Relative rotation / translation-direction errors for all i<j pairs (+ pair indices)."""
    rot, tra, pairs = [], [], []
    S = len(c2w_a)
    for i in range(S):
        for j in range(i + 1, S):
            Ra = c2w_a[i][:3, :3].T @ c2w_a[j][:3, :3]; Rb = c2w_b[i][:3, :3].T @ c2w_b[j][:3, :3]
            rot.append(np.degrees(np.linalg.norm(Rotation.from_matrix(Ra.T @ Rb).as_rotvec())))
            ta = c2w_a[i][:3, :3].T @ (c2w_a[j][:3, 3] - c2w_a[i][:3, 3])
            tb = c2w_b[i][:3, :3].T @ (c2w_b[j][:3, 3] - c2w_b[i][:3, 3])
            na, nb = np.linalg.norm(ta), np.linalg.norm(tb)
            tra.append((0.0 if max(na, nb) < 1e-9 else 90.0) if (na < 1e-9 or nb < 1e-9)
                       else np.degrees(np.arccos(np.clip(np.dot(ta / na, tb / nb), -1.0, 1.0))))
            pairs.append((i, j))
    return np.asarray(rot), np.asarray(tra), np.asarray(pairs, dtype=np.int64).reshape(-1, 2)


def pair_masks(pairs, anchored, S):
    a = np.zeros(S, dtype=bool); a[[i for i in anchored if i < S]] = True
    if pairs.size == 0:
        z = np.zeros(0, dtype=bool); return {"AA": z, "AU": z, "UU": z}
    pi, pj = a[pairs[:, 0]], a[pairs[:, 1]]
    return {"AA": pi & pj, "AU": pi ^ pj, "UU": ~(pi | pj)}


def summarize(rot, tra):
    if rot.size == 0:
        return {k: float("nan") for k in MKEYS[:9]}
    e = np.maximum(rot, tra)
    return {"RRA2": 100 * np.mean(rot < 2), "RRA5": 100 * np.mean(rot < 5), "RRA15": 100 * np.mean(rot < 15),
            "RTA2": 100 * np.mean(tra < 2), "RTA5": 100 * np.mean(tra < 5), "RTA15": 100 * np.mean(tra < 15),
            "AUC15": 100 * np.mean([(e < t).mean() for t in range(1, 16)]),
            "AUC30": 100 * np.mean([(e < t).mean() for t in range(1, 31)]), "n_pairs": int(rot.size)}


def kabsch(P, Q, with_scale=True):
    """min_{s,R,t} ||s R P + t - Q||. P,Q: [N,3]. Returns (s, R, t)."""
    P, Q = np.asarray(P, float), np.asarray(Q, float); n = len(P)
    muP, muQ = P.mean(0), Q.mean(0); X, Y = P - muP, Q - muQ
    U, D, Vt = np.linalg.svd(Y.T @ X / n)
    Sg = np.eye(3)
    if np.linalg.det(U) * np.linalg.det(Vt) < 0:
        Sg[2, 2] = -1.0
    R = U @ Sg @ Vt
    varP = float((X ** 2).sum()) / n
    s = float((D * np.diag(Sg)).sum() / varP) if (with_scale and varP > 1e-16) else 1.0
    return s, R, muQ - s * R @ muP


def fit_scale(P, Q):
    """Scale mapping P -> Q: LS similarity for >=3 points, ratio of spans otherwise."""
    if len(P) >= 3:
        return kabsch(P, Q, True)[0]
    dP, dQ = np.linalg.norm(P[1:] - P[0], axis=-1).sum(), np.linalg.norm(Q[1:] - Q[0], axis=-1).sum()
    return float(dQ / dP) if dP > 1e-12 else float("nan")


def ate_rmse(pred_c2w, gt_c2w, with_scale):
    if len(pred_c2w) < 3:
        return float("nan")
    P, Q = pred_c2w[:, :3, 3], gt_c2w[:, :3, 3]
    s, R, t = kabsch(P, Q, with_scale)
    return float(np.sqrt((((s * (R @ P.T).T + t) - Q) ** 2).sum(1).mean()))


# ═══ [v3.1] begin: metric readout with source priority ═══
def metric_readout(pred_c2w, gt_c2w_metric, prior_c2w_metric=None, anchored=(),
                   pred_depth=None, prior_depth=None, depth_frames=(), depth_mask=None, learned_alpha=None):
    """alpha = metres per model-gauge unit, from whatever METRIC evidence exists, in priority:
       'pose'    metric pose prior on >=2 anchored frames (sim3 fit of pred->prior positions)
       'depth'   metric depth prior on >=1 frame (ratio of sums over valid pixels; pose & depth share the gauge)
       'learned' scale head (Stage S) when present
       'none'    stays up-to-scale (as VGGT)
    alpha_star: oracle pred->GT.  scale_err = |alpha/alpha_star - 1|;  ATE_m: SE(3)-aligned ATE in metres."""
    out = {"alpha_hat": float("nan"), "scale_err": float("nan"), "ATE_m": float("nan"), "scale_src": "none"}
    a_star = fit_scale(pred_c2w[:, :3, 3], gt_c2w_metric[:, :3, 3])
    a_hat, src = float("nan"), "none"
    A = [i for i in anchored if i < len(pred_c2w)]
    if prior_c2w_metric is not None and len(A) >= 2:
        a_hat, src = fit_scale(pred_c2w[A][:, :3, 3], prior_c2w_metric[A][:, :3, 3]), "pose"
    if not np.isfinite(a_hat) and pred_depth is not None and prior_depth is not None and len(depth_frames) > 0:
        num = den = 0.0
        for f in depth_frames:
            m = depth_mask[f] > 0
            if m.sum() >= 100:
                num += float(prior_depth[f][m].sum()); den += float(pred_depth[f][m].sum())
        if den > 1e-9:
            a_hat, src = num / den, "depth"
    if not np.isfinite(a_hat) and learned_alpha is not None and np.isfinite(learned_alpha):
        a_hat, src = float(learned_alpha), "learned"
    if not (np.isfinite(a_hat) and np.isfinite(a_star)) or abs(a_star) < 1e-12:
        return out
    scaled = pred_c2w.copy(); scaled[:, :3, 3] *= a_hat
    return {"alpha_hat": float(a_hat), "scale_err": float(abs(a_hat / a_star - 1.0)),
            "ATE_m": ate_rmse(scaled, gt_c2w_metric, with_scale=False), "scale_src": src}
# ═══ [v3.1] end ═══


def depth_metrics(pred, gt, z_far=0.0, scale=None):
    m = (gt > 1e-4) & np.isfinite(gt) & (pred > 1e-6)
    if z_far > 0:
        m &= gt < z_far
    if m.sum() < 100:
        return None
    p, g = pred[m].astype(np.float64), gt[m].astype(np.float64)
    p = p * (np.median(g) / max(np.median(p), 1e-9)) if scale is None else p * float(scale)
    return float(np.mean(np.abs(p - g) / g)), float(np.mean(np.maximum(p / g, g / p) < 1.25) * 100)


# ──────────────────────────────────────────────────────────────── main
def new_bucket():
    return {"rot": [], "tra": [], "pairs": [], "cam": [], "ate": [], "ate_m": [], "sc": [],
            "ar": [], "dl": [], "arm": [], "dlm": [], "src": []}                                  # [v3.1~] +src


def agg(b, S, mask_name=None):
    if not b["rot"]:
        return {k: float("nan") for k in MKEYS}
    if mask_name is None:
        rot, tra = np.concatenate(b["rot"]), np.concatenate(b["tra"])
    else:
        rr, tt = [], []
        for r_, t_, p_, c_ in zip(b["rot"], b["tra"], b["pairs"], b["cam"]):
            mk = pair_masks(p_, c_.tolist(), S)[mask_name]; rr.append(r_[mk]); tt.append(t_[mk])
        rot, tra = np.concatenate(rr), np.concatenate(tt)
    row = summarize(rot, tra)
    for key, src in (("ATE", "ate"), ("ATE_m", "ate_m"), ("scale_err", "sc"), ("AbsRel", "ar"),
                     ("d125", "dl"), ("AbsRel_m", "arm"), ("d125_m", "dlm")):
        v = [x for x in b[src] if np.isfinite(x)]
        row[key] = float(np.mean(v)) if v else float("nan")
    row["scale_src"] = {s: b["src"].count(s) for s in ("pose", "depth", "learned", "none")} if b["src"] else {}   # [v3.1+]
    return row


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--arch", required=True, help="architecture label, e.g. omnivggt | vggt | A1 | C1 | C2 | S")
    ap.add_argument("--ckpt", default=BASE); ap.add_argument("--base_ckpt", default=BASE,
                    help="checkpoints without depth head are overlaid on the base (depth columns stay comparable)")
    ap.add_argument("--tag", default=""); ap.add_argument("--out_dir", default="outputs/bench/adhoc")
    ap.add_argument("--use_prior_init", action="store_true"); ap.add_argument("--no_inject", action="store_true")
    ap.add_argument("--use_global_inject", action="store_true")
    ap.add_argument("--use_scale_head", action="store_true", help="model carries a Stage-S scale readout head")   # [v3.1+]
    ap.add_argument("--num_iterations", type=int, default=4); ap.add_argument("--allow_flag_mismatch", action="store_true")
    ap.add_argument("--data_root", required=True); ap.add_argument("--data_name", default=None)
    ap.add_argument("--frames", type=int, default=10); ap.add_argument("--stride", type=int, default=3)
    ap.add_argument("--max_scenes", type=int, default=100); ap.add_argument("--fps", type=float, default=10.0)
    ap.add_argument("--seed", type=int, default=4242); ap.add_argument("--amp", action="store_true")
    ap.add_argument("--prior", choices=["none", "gt", "noisy", "imu"], default="gt")
    ap.add_argument("--profile", default="inertial_consumer"); ap.add_argument("--level", type=float, default=1.0)
    ap.add_argument("--spec", default="mems_consumer", choices=list(IMU_SPECS.keys()))
    ap.add_argument("--ratios", default="1.0"); ap.add_argument("--depth_ratio", type=float, default=0.0)
    ap.add_argument("--eval_depth", action="store_true"); ap.add_argument("--z_far", type=float, default=0.0)
    ap.add_argument("--dump_iters", action="store_true"); ap.add_argument("--metric", action="store_true")
    args = ap.parse_args()
    data_name = args.data_name or os.path.basename(os.path.normpath(args.data_root))
    device = "cuda" if torch.cuda.is_available() else "cpu"

    # ── model + flag/checkpoint hygiene
    model = VPGGT(enable_camera=True, enable_depth=True, enable_point=False, use_prior_init=args.use_prior_init,
                  inject_camera_prior=not args.no_inject, use_global_inject=args.use_global_inject,
                  camera_iterations=args.num_iterations, enable_scale=args.use_scale_head, enable_checkpoint=False)   # [v3.1~] +enable_scale
    load_any = lambda p: load_file(p) if p.endswith(".safetensors") else torch.load(p, map_location="cpu")
    sd = load_any(args.base_ckpt)
    if os.path.abspath(args.ckpt) != os.path.abspath(args.base_ckpt):
        sd.update(load_any(args.ckpt))                       # candidate keys win; depth head from base if absent
    meta = find_run_meta(args.ckpt)
    problems = []
    has_dense = "aggregator.camera_adapters_global.0.weight" in sd
    if args.use_global_inject != has_dense:
        problems.append(f"--use_global_inject={args.use_global_inject} but checkpoint has dense adapters={has_dense}")
    has_scale = "scale_head.mlp.fc1.weight" in sd                                                               # [v3.1+]
    if args.use_scale_head and not has_scale:                                                                  # [v3.1+]
        problems.append("--use_scale_head but checkpoint has no scale_head weights")                           # [v3.1+]
    for k, v in (("use_prior_init", args.use_prior_init), ("inject_camera_prior", not args.no_inject)):
        if meta.get("flags", {}).get(k) is not None and bool(meta["flags"][k]) != bool(v):
            problems.append(f"trained with {k}={meta['flags'][k]} but evaluating with {v}")
    if problems and not args.allow_flag_mismatch:
        raise SystemExit("[FATAL] flag/checkpoint mismatch:\n  - " + "\n  - ".join(problems))
    missing, unexpected = model.load_state_dict(sd, strict=False)
    model.to(device).eval()
    ck_sha, base_sha = sha8(args.ckpt), sha8(args.base_ckpt)
    print(f"[load] arch={args.arch} ckpt={args.ckpt}[{ck_sha}] base=[{base_sha}] missing={len(missing)} unexpected={len(unexpected)}")

    scenes = discover_scenes(args.data_root)[: args.max_scenes]
    if not scenes:
        raise SystemExit(f"[FATAL] no scenes under {args.data_root}")
    ratios = [0.0] if args.prior == "none" else [float(r) for r in args.ratios.split(",")]
    res = {r: new_bucket() for r in ratios}; res["prior"] = new_bucket()
    it_res, it_mag, gauge_s, n_used = {}, {}, [], 0
    amp = torch.amp.autocast("cuda", dtype=torch.bfloat16) if (args.amp and device == "cuda") else torch.amp.autocast("cuda", enabled=False)
    S = args.frames

    for si, scene in enumerate(scenes):
        frames, c2w_gt, K = load_scene(scene)
        n, span = len(frames), (S - 1) * args.stride + 1
        if n < span + 2:
            continue
        rng = np.random.default_rng(args.seed + si)
        start = int(rng.integers(1, n - span)); idx = start + np.arange(S) * args.stride
        # ── prior in METRIC units, before any normalization
        if args.prior == "noisy":
            prof = {k: (v * args.level if isinstance(v, float) else v) for k, v in SENSOR_PROFILES[args.profile].items()}
            c2w_prior = corrupt_trajectory(c2w_gt.copy(), prof, default_dt=1.0 / args.fps,
                                           rng=np.random.default_rng(args.seed + 7 * si + 1), sample_grade=False)[idx]
        elif args.prior == "imu":
            dr = window_dead_reckoning(scene, c2w_gt, int(idx[0]), int(idx[-1]), M=load_axis_map(), frame_dt=1.0 / args.fps,
                                       spec=args.spec, rng=np.random.default_rng(args.seed + 7 * si + 1))
            c2w_prior = dr[idx - idx[0]]
        else:
            c2w_prior = c2w_gt[idx].copy()
        c2w_prior = np.asarray(c2w_prior)

        ims, scales = prep_images([frames[i][0] for i in idx]); _, _, H, W = ims.shape
        Ks = K[idx].copy()
        for k_i, (sx, sy) in enumerate(scales):
            Ks[k_i, 0] *= sx; Ks[k_i, 1] *= sy
        images = ims[None].to(device)
        extr = torch.from_numpy(closed_form_inverse_se3(c2w_prior)[:, :3][None]).float().to(device)
        intr = torch.from_numpy(Ks[None]).float().to(device)
        dz = torch.zeros(1, S, H, W, 1, device=device); mz = torch.zeros(1, S, H, W, device=device)
        gt_dep, dep_idx = None, []
        if args.eval_depth or args.depth_ratio > 0:
            gt_dep = [cv2.resize(read_depth(frames[i][1]), (W, H), interpolation=cv2.INTER_NEAREST)
                      if frames[i][1] else np.zeros((H, W), np.float32) for i in idx]
        if args.depth_ratio > 0 and gt_dep is not None:                   # clean GT depth prior (paper scope)
            dep_idx = list(range(int(round(args.depth_ratio * S))))
            dz = torch.from_numpy(np.stack(gt_dep)[None, ..., None]).float().to(device)
            zcap = args.z_far if args.z_far > 0 else float("inf")
            mz = ((dz[..., 0] > 1e-5) & (dz[..., 0] < zcap) & torch.isfinite(dz[..., 0])).float()

        for r in ratios:
            cam_idx = list(range(int(round(r * S))))
            with torch.no_grad(), amp:
                pred = model.inference(images=images, extrinsics=extr, intrinsics=intr, depth=dz, mask=mz,
                                       depth_prior_index=dep_idx, camera_prior_index=cam_idx, num_iterations=args.num_iterations)
            def to_c2w(pe):
                ei, _ = pose_encoding_to_extri_intri(pe, (H, W))
                hom = np.tile(np.eye(4), (S, 1, 1)); hom[:, :3] = ei[0].float().cpu().numpy()
                return np.linalg.inv(hom)
            c2w_pred = to_c2w(pred["pose_enc"])
            rot, tra, pairs = pairwise_errors(c2w_gt[idx], c2w_pred)
            b = res[r]; b["rot"].append(rot); b["tra"].append(tra); b["pairs"].append(pairs); b["cam"].append(np.asarray(cam_idx))
            b["ate"].append(ate_rmse(c2w_pred, c2w_gt[idx], with_scale=True))
            alpha = None
            dp = pred["depth"][0, ..., 0].float().cpu().numpy() if "depth" in pred else None
            if args.metric:                                                                                # [v3.1~] was: if args.metric and args.prior != "none" and len(cam_idx) >= 2:
                learned = float(np.exp(pred["scale_log"][0].float().cpu())) if "scale_log" in pred else None   # [v3.1+]
                mr = metric_readout(c2w_pred, c2w_gt[idx],
                                    prior_c2w_metric=c2w_prior if args.prior != "none" else None, anchored=cam_idx,
                                    pred_depth=dp, prior_depth=dz[0, ..., 0].cpu().numpy() if dep_idx else None,
                                    depth_frames=dep_idx, depth_mask=mz[0].cpu().numpy() if dep_idx else None,
                                    learned_alpha=learned)                                                 # [v3.1~]
                b["sc"].append(mr["scale_err"]); b["ate_m"].append(mr["ATE_m"]); b["src"].append(mr["scale_src"]); alpha = mr["alpha_hat"]
            if args.eval_depth and gt_dep is not None and dp is not None:
                for s_i in range(S):
                    o = depth_metrics(dp[s_i], gt_dep[s_i], args.z_far)
                    if o: b["ar"].append(o[0]); b["dl"].append(o[1])
                    if alpha is not None and np.isfinite(alpha):
                        om = depth_metrics(dp[s_i], gt_dep[s_i], args.z_far, scale=alpha)
                        if om: b["arm"].append(om[0]); b["dlm"].append(om[1])
            if args.dump_iters and r == ratios[-1]:
                prev_t = None
                for li, pe in enumerate(pred["pose_enc_list"]):
                    ri_, ti_, pr_ = pairwise_errors(c2w_gt[idx], to_c2w(pe))
                    ib = it_res.setdefault(f"IT{li}", new_bucket())
                    ib["rot"].append(ri_); ib["tra"].append(ti_); ib["pairs"].append(pr_); ib["cam"].append(np.asarray(cam_idx))
                    t_now = pe[0, :, :3].float().cpu().numpy()
                    it_mag.setdefault(f"IT{li}", []).append(float(np.linalg.norm(t_now, axis=-1).mean()))
                    if prev_t is not None:
                        it_mag.setdefault(f"D{li}", []).append(float(np.linalg.norm(t_now - prev_t, axis=-1).mean()))
                    prev_t = t_now
                gs = getattr(model.camera_head, "last_gauge_s", None)
                if gs is not None:
                    gauge_s.append(float(gs.mean()))
        rp, tp, pp = pairwise_errors(c2w_gt[idx], c2w_prior)
        res["prior"]["rot"].append(rp); res["prior"]["tra"].append(tp); res["prior"]["pairs"].append(pp)
        res["prior"]["cam"].append(np.arange(S)); res["prior"]["ate"].append(ate_rmse(c2w_prior, c2w_gt[idx], True))
        n_used += 1
        print(f"[{si + 1}/{len(scenes)}] {os.path.relpath(scene, args.data_root)}")

    # ── report
    flags = {"use_prior_init": args.use_prior_init, "inject_camera_prior": not args.no_inject,
             "use_global_inject": args.use_global_inject, "use_scale_head": args.use_scale_head}          # [v3.1~]
    hdr = (f"\narch={args.arch} ckpt={args.ckpt}[{ck_sha}] base={args.base_ckpt}[{base_sha}] tag=\"{args.tag}\" git={git_rev()}"
           f"\n  flags anchor={int(flags['use_prior_init'])} inject={int(flags['inject_camera_prior'])} dense={int(flags['use_global_inject'])} scale_head={int(flags['use_scale_head'])} K={args.num_iterations}"
           f"  prior={args.prior}" + (f" profile={args.profile} level={args.level}" if args.prior == "noisy" else "")
           + (f" spec={args.spec}" if args.prior == "imu" else "") + f" depth_ratio={args.depth_ratio}"
           f"\n  data={data_name} root={args.data_root} frames={S} stride={args.stride} seed={args.seed} used={n_used}/{len(scenes)} amp={int(args.amp)}"
           + (f"\n  train_meta exp={meta.get('exp_name')} git={meta.get('git')} flags={meta.get('flags')}" if meta else ""))
    cols = (f"{'row':>10} {'RRA@2':>7} {'RRA@5':>7} {'RRA@15':>7} {'RTA@2':>7} {'RTA@5':>7} {'RTA@15':>7} "
            f"{'AUC@15':>7} {'AUC@30':>7} {'ATE':>8} {'ATEm':>8} {'sclErr':>7} {'AbsRel':>7} {'d1.25':>7} {'AbsRelm':>7}")
    fmt = lambda tag, m: (f"{tag:>10} {m['RRA2']:>7.2f} {m['RRA5']:>7.2f} {m['RRA15']:>7.2f} {m['RTA2']:>7.2f} {m['RTA5']:>7.2f} "
                          f"{m['RTA15']:>7.2f} {m['AUC15']:>7.2f} {m['AUC30']:>7.2f} {m['ATE']:>8.4f} {m['ATE_m']:>8.4f} "
                          f"{m['scale_err']:>7.4f} {m['AbsRel']:>7.3f} {m['d125']:>7.2f} {m['AbsRel_m']:>7.3f}")
    lines, records = [hdr, cols], []

    def emit(row, m, ratio):
        records.append({"ts": time.strftime("%Y-%m-%dT%H:%M:%S"), "arch": args.arch, "ckpt": args.ckpt, "ckpt_sha8": ck_sha,
                        "base_ckpt": args.base_ckpt, "base_sha8": base_sha, "tag": args.tag, "git": git_rev(), "flags": flags,
                        "K": args.num_iterations, "train_meta": meta,
                        "data": {"name": data_name, "root": args.data_root, "frames": S, "stride": args.stride,
                                 "seed": args.seed, "max_scenes": args.max_scenes, "n_used": n_used, "amp": bool(args.amp)},
                        "prior": {"kind": args.prior, "profile": args.profile if args.prior == "noisy" else "",
                                  "level": args.level if args.prior == "noisy" else 0.0,
                                  "spec": args.spec if args.prior == "imu" else "", "ratio": ratio, "depth_ratio": args.depth_ratio},
                        "row": row, "metrics": m})

    for r in ratios:
        m = agg(res[r], S); lines.append(fmt(f"{r:.2f}", m)); emit("final", m, r)
        if 0.0 < r < 1.0:
            for mk in ("AA", "AU", "UU"):
                m = agg(res[r], S, mk); lines.append(fmt(f"{r:.2f}:{mk}", m)); emit(f"final:{mk}", m, r)
    m = agg(res["prior"], S); lines.append(fmt("prior", m)); emit("prior", m, 1.0)
    if args.dump_iters:
        for key in sorted(it_res):
            m = agg(it_res[key], S); lines.append(fmt(key, m)); emit(key, m, ratios[-1])
        lines.append("# iter-mag: " + " ".join(f"{k}|t|={np.mean(v):.4f}" for k, v in sorted(it_mag.items()) if k.startswith("IT")))
        lines.append("# iter-del: " + " ".join(f"{k}|d|={np.mean(v):.4f}" for k, v in sorted(it_mag.items()) if k.startswith("D")))
        if gauge_s:
            g = np.asarray(gauge_s)
            lines.append(f"# gauge-s: med={np.median(g):.3f} p10={np.percentile(g, 10):.3f} p90={np.percentile(g, 90):.3f} n={len(g)}")
            records[-1]["metrics"]["gauge_s_med"] = float(np.median(g))
    if args.metric:                                                                                            # [v3.1+]
        lines.append("# scale-src: " + " ".join(f"{r:.2f}:{agg(res[r], S)['scale_src']}" for r in ratios))     # [v3.1+]
    txt = "\n".join(lines); print(txt)
    os.makedirs(args.out_dir, exist_ok=True)
    stem = os.path.join(args.out_dir, f"{args.arch}__{data_name}__f{S}s{args.stride}")
    with open(stem + ".txt", "a") as f:
        f.write(txt + "\n")
    with open(stem + ".jsonl", "a") as f:
        for rec in records:
            f.write(json.dumps(rec, sort_keys=True, default=str) + "\n")
    print(f"[out] {stem}.txt / .jsonl  (+{len(records)} rows)")


if __name__ == "__main__":
    main()