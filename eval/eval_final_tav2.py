#!/usr/bin/env python3
"""Final-task evaluation reusing the existing v3.5 data/metric functions."""

import argparse
import csv
import hashlib
import importlib.util
import inspect
import json
import os
import random
import sys
import time
from pathlib import Path

import cv2
import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

spec = importlib.util.spec_from_file_location(
    "legacy_pose_protocol", ROOT / "eval/eval_prior_pose.py"
)
E = importlib.util.module_from_spec(spec)
spec.loader.exec_module(E)

PROTOCOL = "v3.5-functions+metric-r1"
CONDITIONS = {
    "rgb": (False, False, False),
    "ce":  (True,  False, False),
    "cn":  (True,  False, True),
    "d":   (False, True,  False),
    "ced": (True,  True,  False),
    "cnd": (True, True, True),
}


def require(ok, message):
    if not ok:
        raise RuntimeError(message)


def sha(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for block in iter(lambda: f.read(1 << 22), b""):
            h.update(block)
    return h.hexdigest()


def object_sha(value):
    return hashlib.sha256(
        json.dumps(value, sort_keys=True, separators=(",", ":")).encode()
    ).hexdigest()


def arrays_sha(*values):
    h = hashlib.sha256()
    for value in values:
        if value is None:
            h.update(b"NONE")
        else:
            a = np.ascontiguousarray(value)
            h.update(str(a.dtype).encode())
            h.update(str(a.shape).encode())
            h.update(a.tobytes())
    return h.hexdigest()


def checkpoint_sha(path):
    path = Path(path).resolve()
    if path.is_file():
        return sha(path)
    require(path.is_dir(), f"Missing checkpoint: {path}")
    files = sorted(
        list(path.glob("*.safetensors")) + list(path.glob("*.json"))
    )
    require(
        any(p.suffix == ".safetensors" for p in files),
        "MapAnything needs a local HF snapshot with config and weights",
    )
    return object_sha({p.name: sha(p) for p in files})


def source_tree_sha(folder):
    folder = Path(folder)
    return object_sha({
        str(p.relative_to(folder)): sha(p)
        for p in sorted(folder.rglob("*.py"))
    })


def write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + f".{os.getpid()}.tmp")
    tmp.write_text(
        json.dumps(E.finite_json(value), indent=2, allow_nan=False),
        encoding="utf-8",
    )
    tmp.replace(path)


def cpu(x):
    return x.detach().float().cpu().numpy().copy()


def clone(x):
    if torch.is_tensor(x):
        return x.clone()
    if isinstance(x, dict):
        return {k: clone(v) for k, v in x.items()}
    if isinstance(x, list):
        return [clone(v) for v in x]
    if isinstance(x, tuple):
        return tuple(clone(v) for v in x)
    return x


def domain_config(args):
    rows = []
    for raw in Path(args.manifest).read_text().splitlines():
        text = raw.partition("#")[0].strip()
        if not text:
            continue
        fields = text.split()
        require(len(fields) == 8, f"Bad manifest row: {raw}")
        if fields[1] == args.domain:
            rows.append(fields)
    require(len(rows) == 1, "Select one unique domain from the manifest")
    role, name, root, profile, fps, zfar, imu, divisor = rows[0]
    return {
        "role": role,
        "name": args.dataset_name or name,
        "root": str(Path(args.data_root or root).resolve()),
        "profile": profile,
        "fps": float(fps),
        "z_far": float(zfar),
        "png_divisor": None if divisor == "-" else float(divisor),
    }


class Backend:
    def __init__(self, args):
        self.args = args
        if args.model_root:
            sys.path.insert(0, str(Path(args.model_root).resolve()))

        if args.method == "mapanything":
            from mapanything.models import MapAnything
            from safetensors.torch import load_file
            model_dir = Path(args.ckpt).resolve()
            config = json.loads((model_dir / "config.json").read_text())
            config["encoder_config"]["torch_hub_pretrained"] = False
            self.model = MapAnything(**config)
            state = load_file(
                str(model_dir / "model.safetensors"), device="cpu"
            )
            self.model.load_state_dict(state, strict=True)
            del state
            print("[map] complete checkpoint loaded strictly", flush=True)
            self.decoder = None
            self.unused = []
        else:
            if args.method in ("vpggt", "prc"):
                self.model = E.VPGGT(
                    enable_camera=True,
                    enable_depth=True,
                    enable_point=False,
                    use_prior_init=True,
                    enable_scale=args.method == "vpggt",
                    enable_checkpoint=False,
                )
                self.decoder = E.pose_encoding_to_extri_intri
                meta = E.find_run_meta(args.ckpt)
                flags = meta.get("flags", {})
                require(
                    flags.get("camera_iterations", 4) == 4,
                    "Checkpoint training K is not 4",
                )
                require(
                    flags.get("use_prior_init", True),
                    "This checkpoint was not configured with PRC",
                )
            elif args.method == "omni":
                from omnivggt.models.omnivggt import OmniVGGT
                from omnivggt.utils.pose_enc import (
                    pose_encoding_to_extri_intri,
                )
                self.model = OmniVGGT(enable_point=False)
                self.decoder = pose_encoding_to_extri_intri
            else:
                from vggt.models.vggt import VGGT
                from vggt.utils.pose_enc import pose_encoding_to_extri_intri
                self.model = VGGT()
                self.model.point_head = None
                self.model.track_head = None
                self.decoder = pose_encoding_to_extri_intri

            if args.ckpt.endswith(".safetensors"):
                from safetensors.torch import load_file
                state = load_file(args.ckpt, device="cpu")
            else:
                state = torch.load(
                    args.ckpt, map_location="cpu", weights_only=True
                )
            if isinstance(state, dict) and "state_dict" in state:
                state = state["state_dict"]
            require(
                isinstance(state, dict)
                and all(torch.is_tensor(v) for v in state.values()),
                "Expected a flat tensor state_dict",
            )
            missing, unexpected = self.model.load_state_dict(
                state, strict=False
            )
            bad = [
                k for k in unexpected
                if not k.startswith(("point_head.", "track_head."))
            ]
            require(
                not missing and not bad,
                f"Checkpoint mismatch: missing={missing}, unexpected={bad}",
            )
            self.unused = unexpected
            del state

        self.model.cuda().eval().requires_grad_(False)
        torch.set_float32_matmul_precision("highest")
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
        torch.backends.cudnn.benchmark = False

        module_file = Path(inspect.getfile(type(self.model))).resolve()
        package = module_file.parents[1]
        if args.method == "mapanything":
            package = module_file.parents[2]
        self.provenance = {
            "backend": f"{type(self.model).__module__}.{type(self.model).__name__}",
            "model_source": str(module_file),
            "model_source_tree_sha256": source_tree_sha(package),
            "unused_point_tracking_keys": self.unused,
        }

    def decode(self, pred, hw):
        # Same CPU float64 pose decoding policy as the existing evaluator.
        pe = pred["pose_enc"].detach().to("cpu", torch.float64)
        extr, intr = self.decoder(pe, hw)
        S = pe.shape[1]
        H = np.tile(np.eye(4), (S, 1, 1))
        H[:, :3] = extr[0].numpy()
        return {
            "C": np.linalg.inv(H),
            "K": intr[0].numpy().copy(),
            "D": cpu(pred["depth"])[0, ..., 0],
        }

    @torch.inference_mode()
    def __call__(self, images, K_input, C_input, D_input, mask):
        a = self.args
        S, _, H, W = images.shape
        im = images[None].cuda()
        ci = list(range(S)) if C_input is not None else []
        di = list(range(S)) if D_input is not None else []

        if a.method == "mapanything":
            require(
                D_input is None or K_input is not None,
                "MapAnything Z-depth requires K; do not relabel K+D as D-only",
            )
            from uniception.models.encoders.image_normalizations import (
                IMAGE_NORMALIZATION_DICT,
            )
            norm_type = getattr(self.model.encoder, "data_norm_type", "dinov2")
            normalization = IMAGE_NORMALIZATION_DICT[norm_type]
            mean = torch.as_tensor(
                normalization.mean, device="cuda"
            ).reshape(1, 3, 1, 1)
            std = torch.as_tensor(
                normalization.std, device="cuda"
            ).reshape(1, 3, 1, 1)

            views = []
            for i in range(S):
                view = {
                    "img": (im[:, i] - mean) / std,
                    "data_norm_type": [norm_type],
                }
                if K_input is not None:
                    view["intrinsics"] = torch.tensor(
                        K_input[i:i+1], dtype=torch.float32, device="cuda"
                    )
                if C_input is not None:
                    view["camera_poses"] = torch.tensor(
                        C_input[i:i+1], dtype=torch.float32, device="cuda"
                    )
                    view["is_metric_scale"] = torch.tensor(
                        [True], device="cuda"
                    )
                if D_input is not None:
                    # Current official preprocessing expects [B,H,W].
                    view["depth_z"] = torch.tensor(
                        D_input[i:i+1], dtype=torch.float32, device="cuda"
                    )
                views.append(view)

            out = self.model.infer(
                views,
                memory_efficient_inference=True,
                minibatch_size=1,
                use_amp=False,
                apply_mask=False,
                mask_edges=False,
                apply_confidence_mask=False,
            )
            require(len(out) == S, "MapAnything view count mismatch")
            result = {
                "C": np.stack([cpu(p["camera_poses"])[0] for p in out]),
                "K": np.stack([cpu(p["intrinsics"])[0] for p in out]),
                "D": np.stack([cpu(p["depth_z"])[0, ..., 0] for p in out]),
                "Pcam_m": np.stack([cpu(p["pts3d_cam"])[0] for p in out]),
            }
            # These outputs are already metric. Never multiply again.
            result["C_m"] = result["C"].copy()
            result["D_m"] = result["D"].copy()
            return result

        if a.method == "vggt":
            require(not ci and not di, "VGGT supports RGB-only here")
            pred = self.model(im)
        else:
            extr = torch.eye(4, device="cuda")[:3]
            extr = extr[None, None].repeat(1, S, 1, 1)
            intr = torch.eye(3, device="cuda")[None, None].repeat(1, S, 1, 1)
            dz = torch.zeros(1, S, H, W, 1, device="cuda")
            mz = torch.zeros(1, S, H, W, device="cuda")

            if ci:
                extr = torch.from_numpy(
                    E.closed_form_inverse_se3(C_input)[:, :3][None]
                ).float().cuda()
                intr = torch.from_numpy(K_input[None].copy()).float().cuda()
            if di:
                dz = torch.from_numpy(
                    D_input[None, ..., None].copy()
                ).float().cuda()
                mz = torch.from_numpy(mask[None].copy()).float().cuda()

            kwargs = dict(
                images=im, extrinsics=extr, intrinsics=intr,
                depth=dz, mask=mz,
            )
            if a.method == "omni":
                pred = self.model.inference(
                    **kwargs,
                    camera_gt_index=ci,
                    depth_gt_index=di,
                )
            else:
                pred = self.model.inference(
                    **kwargs,
                    camera_prior_index=ci,
                    depth_prior_index=di,
                    num_iterations=4,
                    pose_is_metric=bool(ci),
                    depth_is_metric=bool(di),
                )

        result = self.decode(pred, (H, W))
        if a.method == "vpggt":
            factor = pred["metric_scaling_factor"]
            require(factor.numel() == 1, "Expected one shared window scale")
            factor = float(factor.detach().float().cpu().item())
            require(np.isfinite(factor) and factor > 0, "Invalid scale")
            converted = self.decode(self.model.to_metric(clone(pred)), (H, W))
            np.testing.assert_allclose(
                converted["D"], result["D"] * factor, rtol=2e-5, atol=1e-7
            )
            np.testing.assert_allclose(
                converted["C"][:, :3, 3],
                result["C"][:, :3, 3] * factor,
                rtol=2e-5, atol=1e-7,
            )
            np.testing.assert_allclose(
                converted["C"][:, :3, :3], result["C"][:, :3, :3],
                rtol=2e-5, atol=1e-7,
            )
            result.update(
                C_m=converted["C"], D_m=converted["D"],
                metric_factor=np.asarray(factor),
            )

        if a.prior_scale_fit:
            require(C_input is not None, "Prior scale fitting needs cameras")
            i, j = np.triu_indices(S, 1)
            b_prior = np.linalg.norm(
                C_input[j, :3, 3] - C_input[i, :3, 3], axis=1
            )
            b_pred = np.linalg.norm(
                result["C"][j, :3, 3] - result["C"][i, :3, 3], axis=1
            )
            valid = b_prior >= E.EPS_T
            require(
                valid.any() and np.all(b_pred[valid] > 0),
                "Prior scale fit is undefined for these baselines",
            )
            factor = float(np.exp(np.median(
                np.log(b_prior[valid]) - np.log(b_pred[valid])
            )))
            require(np.isfinite(factor) and factor > 0, "Invalid prior scale")
            C_m = result["C"].copy()
            C_m[:, :3, 3] *= factor
            result.update(
                C_m=C_m,
                D_m=result["D"].astype(np.float64) * factor,
                prior_fit_factor=np.asarray(factor),
            )
        return result


def gt_mask(depth, z_far):
    mask = np.isfinite(depth) & (depth > 1e-4)
    if z_far > 0:
        mask &= depth < z_far
    return mask


def local_points(depth, K, mask):
    v, u = np.nonzero(mask)
    pixels = np.column_stack([u, v, np.ones(len(u))])
    rays = pixels @ np.linalg.inv(K).T
    return rays * depth[mask, None]


def score(pred, C_gt, K_gt, D_gt, z_far, supplied_depth):
    require(np.isfinite(pred["C"]).all(), "Nonfinite predicted poses")
    require(np.isfinite(pred["K"]).all(), "Nonfinite predicted intrinsics")
    require(pred["D"].shape == D_gt.shape, "Depth grid mismatch")
    rot, tra, pairs = E.pairwise_errors(C_gt, pred["C"])

    result = {
        "rot": E._jsonable(rot),
        "tra": E._jsonable(tra),
        "pairs": pairs.tolist(),
        "ATE_sim3": E.ate_rmse(pred["C"], C_gt, with_scale=True),
        "ATE_SE3_m": None,
        "ScaleAbsRel_pct": None,
        "depth_frames": [],
        "depth_support": [],
    }
    metric = "C_m" in pred
    if metric:
        require(np.isfinite(pred["C_m"]).all(), "Nonfinite metric poses")
        result["ATE_SE3_m"] = E.ate_rmse(
            pred["C_m"], C_gt, with_scale=False
        )

    sum_gt = sum_pred = 0.0
    n_points = 0
    for j in range(len(D_gt)):
        m = gt_mask(D_gt[j], z_far)
        aligned = E.depth_metrics(pred["D"][j], D_gt[j], z_far)
        result["depth_support"].append({
            "frame": j, "mask_sha256": arrays_sha(m),
            "eligible": aligned is not None, "valid_pixels": int(m.sum()),
        })
        if aligned is None:
            continue
        ar, delta = aligned
        row = {
            "frame": j, "AbsRel": ar, "d125": delta,
            "supplied": supplied_depth,
            "MetricAbsRel": None,
        }
        if metric:
            p = np.asarray(pred["D_m"][j][m], dtype=np.float64)
            g = np.asarray(D_gt[j][m], dtype=np.float64)
            require(
                np.isfinite(p).all() and np.all(p > 0),
                "Invalid metric depth on GT-valid support",
            )
            row["MetricAbsRel"] = float(np.mean(np.abs(p - g) / g))
            Xg = local_points(D_gt[j], K_gt[j], m)
            Xp = (
                np.asarray(pred["Pcam_m"][j][m], dtype=np.float64)
                if "Pcam_m" in pred
                else local_points(pred["D_m"][j], pred["K"][j], m)
            )
            require(np.isfinite(Xp).all(), "Invalid metric local geometry")
            Tg = np.linalg.inv(C_gt[0]) @ C_gt[j]
            Tp = np.linalg.inv(pred["C_m"][0]) @ pred["C_m"][j]
            Xg = Xg @ Tg[:3, :3].T + Tg[:3, 3]
            Xp = Xp @ Tp[:3, :3].T + Tp[:3, 3]
            sum_gt += float(np.linalg.norm(Xg, axis=1).sum())
            sum_pred += float(np.linalg.norm(Xp, axis=1).sum())
            n_points += len(Xg)
        result["depth_frames"].append(row)

    if metric and n_points:
        require(sum_gt > 0 and np.isfinite(sum_pred), "Invalid point scale")
        result.update({
            "ScaleAbsRel_pct": 100.0 * abs(sum_pred / sum_gt - 1.0),
            "mean_gt_point_radius_m": sum_gt / n_points,
            "mean_pred_point_radius_m": sum_pred / n_points,
        })
    return E.finite_json(result)


def average(values):
    values = [v for v in values if v is not None]
    return float(np.mean(values)) if values else None


def aggregate(rows, context):
    rot = np.concatenate([np.asarray(r["rot"], float) for r in rows])
    tra = np.concatenate([np.asarray(r["tra"], float) for r in rows])
    metrics = E.summarize(rot, tra)
    depth = [d for r in rows for d in r["depth_frames"]]
    metrics.update({
        "ATE": average([r["ATE_sim3"] for r in rows]),
        "AbsRel": average([d["AbsRel"] for d in depth]),
        "d125": average([d["d125"] for d in depth]),
        "MetricAbsRel": average([d["MetricAbsRel"] for d in depth]),
        "ScaleAbsRel_pct": average([r["ScaleAbsRel_pct"] for r in rows]),
        "ATE_SE3_m": average([r["ATE_SE3_m"] for r in rows]),
        "n_windows": len(rows),
        "n_scenes": len({r["scene_id"] for r in rows}),
        "n_depth_frames": len(depth),
        "n_metric_windows": sum(r["ScaleAbsRel_pct"] is not None for r in rows),
    })
    if metrics["ATE_SE3_m"] is not None:
        metrics["ATE_SE3_mm"] = 1000.0 * metrics["ATE_SE3_m"]
    if rows[0].get("prior_rot") is not None:
        prior = E.summarize(
            np.concatenate([np.asarray(r["prior_rot"], float) for r in rows]),
            np.concatenate([np.asarray(r["prior_tra"], float) for r in rows]),
        )
        for key in ("RRA5", "RTA5", "AUC30"):
            metrics["prior_" + key] = prior[key]
    return E.finite_json({
        **context,
        **metrics,
        "window_digest": object_sha([
            (r["window_id"], r["content_sha256"]) for r in rows
        ]),
        "supplied_digest": object_sha([
            (r["window_id"], r["supplied_sha256"]) for r in rows
        ]),
        "depth_support_digest": object_sha([
            (r["window_id"], r["depth_support"]) for r in rows
        ]),
        "pair_support_digest": object_sha([
            (r["window_id"], r["pairs"],
             [v is not None for v in r["tra"]]) for r in rows
        ]),
    })


def main(args):
    os.chdir(ROOT)
    cv2.setNumThreads(1)
    require(args.frames >= 1 and args.stride >= 1, "Invalid frame settings")
    require(args.windows_per_scene >= 1, "Invalid window count")
    require(
        len(args.conditions) == len(set(args.conditions)),
        "Duplicate conditions",
    )
    if args.method == "vggt":
        require(args.conditions == ["rgb"], "VGGT: RGB-only")
    if args.method == "mapanything":
        require("d" not in args.conditions, "MapAnything D-only is not supported")
    if args.frames == 1:
        require(
            set(args.conditions) <= {"rgb", "d"},
            "Single-frame task uses RGB or D-only, not camera-prior pose evaluation",
        )
    if args.prior_scale_fit:
        require(
            args.method == "prc"
            and set(args.conditions) <= {"ce", "cn", "ced"},
            "Prior-scale baseline: PRC-only with supplied cameras",
        )

    cfg = domain_config(args)
    scenes = E.discover_scenes(cfg["root"])
    require(scenes, f"No scenes under {cfg['root']}")
    if args.smoke:
        scenes = scenes[:1]

    scene_data = []
    plan = []
    seen = set()
    for scene in scenes:
        sid = E.scene_identity(scene)
        require(sid not in seen, f"Duplicate physical scene: {sid}")
        seen.add(sid)
        frames, C, K, ids = E.load_scene(scene)
        starts = E.window_starts(
            len(frames), args.frames, args.stride,
            1 if args.smoke else args.windows_per_scene,
        )
        scene_data.append((scene, sid, frames, C, K, ids, starts))
        plan.append({
            "scene_id": sid, "n_frames": len(frames), "starts": starts,
            "status": "eligible" if starts else "skipped_gt_too_short",
        })
    expected = sum(len(p["starts"]) for p in plan)
    require(expected > 0, "No valid windows")
    print(json.dumps({"domain": cfg, "windows": expected, "plan": plan}, indent=2))
    if args.plan_only:
        return

    require(torch.cuda.is_available(), "CUDA required")
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    torch.cuda.manual_seed_all(args.seed)

    out = Path(args.out).resolve()
    out.mkdir(parents=True, exist_ok=True)

    # Prevent two workers from writing the same run.
    import fcntl
    lock = (out / ".lock").open("a")
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)

    print(
        f"[build] method={args.method} out={out} "
        f"CUDA_VISIBLE_DEVICES={os.environ.get('CUDA_VISIBLE_DEVICES')}",
        flush=True,
    )
    backend = Backend(args)
    method = "prc-fit" if args.prior_scale_fit else args.method
    pins = {
        "protocol": PROTOCOL,
        "method": method,
        "checkpoint_sha256": checkpoint_sha(args.ckpt),
        "legacy_evaluator_sha256": sha(ROOT / "eval/eval_prior_pose.py"),
        "worker_sha256": sha(__file__),
        "vpggt_package_sha256": source_tree_sha(ROOT / "vpggt"),
        "manifest_sha256": sha(args.manifest),
        "domain": cfg,
        "plan": plan,
        "frames": args.frames,
        "stride": args.stride,
        "seed": args.seed,
        "smoke": args.smoke,
        "precision": "autocast_off_tf32_off",
        "torch": str(torch.__version__),
        **backend.provenance,
    }
    pinfile = out / "run.json"
    if pinfile.exists():
        require(json.loads(pinfile.read_text()) == pins, "Resume pin mismatch")
    else:
        write_json(pinfile, pins)

    summaries = []
    for condition in args.conditions:
        use_cam, use_depth, noisy = CONDITIONS[condition]
        folder = out / condition
        folder.mkdir(exist_ok=True)
        rows = []
        for scene, sid, frames, C, K, ids, starts in scene_data:
            Cprior = C
            if noisy:
                profile = E.scale_noise_profile(
                    E.SENSOR_PROFILES[cfg["profile"]], 1.0
                )
                rng = np.random.default_rng([
                    args.seed, E.scene_key(scene), 1
                ])
                Cprior = np.asarray(E.corrupt_trajectory(
                    C.copy(), profile,
                    default_dt=1.0 / cfg["fps"],
                    rng=rng, sample_grade=False,
                ))
            for start in starts:
                idx = start + np.arange(args.frames) * args.stride
                ims, scales = E.prep_images([frames[i][0] for i in idx])
                _, _, H, W = ims.shape
                Kg = K[idx].copy()
                for j, (sx, sy) in enumerate(scales):
                    Kg[j, 0] *= sx
                    Kg[j, 1] *= sy
                Cg = C[idx].copy()
                Dg = np.stack([
                    cv2.resize(
                        E.read_depth(frames[i][1], cfg["png_divisor"]),
                        (W, H), interpolation=cv2.INTER_NEAREST,
                    )
                    for i in idx
                ])
                valid = gt_mask(Dg, cfg["z_far"])
                if use_depth:
                    require(
                        valid.reshape(args.frames, -1).any(1).all(),
                        "A declared depth prior has no valid pixels",
                    )
                Cp = Cprior[idx].copy() if use_cam else None
                Kp = Kg.copy() if use_cam else None
                Dp = np.where(valid, Dg, 0).astype(np.float32) \
                    if use_depth else None
                Mp = valid.astype(np.float32) if use_depth else None

                wid = f"{sid}|start={start}|f={args.frames}|s={args.stride}"
                content = arrays_sha(ims.numpy(), Cg, Kg, Dg)
                supplied = arrays_sha(ims.numpy(), Cp, Kp, Dp, Mp)
                key = hashlib.sha256(wid.encode()).hexdigest()[:20]
                record_path = folder / f"{key}.json"

                if record_path.exists():
                    row = json.loads(record_path.read_text())
                    require(
                        row["window_id"] == wid
                        and row["content_sha256"] == content
                        and row["supplied_sha256"] == supplied,
                        f"Cached window mismatch: {wid}",
                    )
                    if row.get("prediction_file"):
                        require(
                            sha(folder / row["prediction_file"])
                            == row["prediction_sha256"],
                            "Prediction cache changed",
                        )
                else:
                    torch.cuda.synchronize()
                    started = time.perf_counter()
                    pred = backend(ims, Kp, Cp, Dp, Mp)
                    torch.cuda.synchronize()
                    seconds = time.perf_counter() - started
                    row = score(
                        pred, Cg, Kg, Dg, cfg["z_far"], use_depth
                    )
                    row.update({
                        "window_id": wid, "scene_id": sid,
                        "source_indices": idx.tolist(),
                        "frame_files": [Path(frames[i][0]).name for i in idx],
                        "condition": condition,
                        "content_sha256": content,
                        "supplied_sha256": supplied,
                        "seconds_inference_and_output_conversion": seconds,
                    })
                    if use_cam:
                        rr, tt, _ = E.pairwise_errors(Cg, Cp)
                        row["prior_rot"] = E._jsonable(rr)
                        row["prior_tra"] = E._jsonable(tt)
                    if args.save_predictions:
                        filename = f"{key}.npz"
                        temporary = folder / (filename + ".tmp")
                        with temporary.open("wb") as f:
                            np.savez(f, **pred)
                        temporary.replace(folder / filename)
                        row["prediction_file"] = filename
                        row["prediction_sha256"] = sha(folder / filename)
                    write_json(record_path, row)
                    del pred

                rows.append(row)
                print(
                    f"[{method}/{cfg['name']}/{condition}] "
                    f"{len(rows)}/{expected} {wid}", flush=True
                )
                write_json(out / "coverage.json", {
                    "status": "running", "active_condition": condition,
                    "completed": len(rows), "planned": expected,
                    "completed_conditions": [s["condition"] for s in summaries],
                })

        require(len(rows) == expected, "Incomplete condition")
        context = {
            "protocol": PROTOCOL, "method": method,
            "data": cfg["name"], "condition": condition,
            "frames": args.frames, "stride": args.stride,
            "seed": args.seed, "domain_config": cfg,
            "precision": pins["precision"],
            "checkpoint_sha256": pins["checkpoint_sha256"],
            "legacy_evaluator_sha256": pins["legacy_evaluator_sha256"],
            "worker_sha256": pins["worker_sha256"],
            "status": "complete", "smoke": args.smoke,
        }
        summary = aggregate(rows, context)
        summaries.append(summary)
        write_json(out / "summary.json", summaries)
        print("[SUMMARY]", json.dumps(summary), flush=True)

    write_json(out / "coverage.json", {
        "status": "complete", "planned_windows_per_condition": expected,
        "conditions": args.conditions, "smoke": args.smoke,
    })


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--manifest", default="configs/eval_stage1_domains.txt")
    p.add_argument("--domain", required=True)
    p.add_argument("--data_root")
    p.add_argument("--dataset_name")
    p.add_argument(
        "--method", required=True,
        choices=["vpggt", "prc", "omni", "mapanything", "vggt"],
    )
    p.add_argument("--ckpt", required=True)
    p.add_argument("--model_root")
    p.add_argument("--out", required=True)
    p.add_argument("--conditions", nargs="+", choices=list(CONDITIONS),
                   default=["rgb", "ce", "cn"])
    p.add_argument("--frames", type=int, default=10)
    p.add_argument("--stride", type=int, default=3)
    p.add_argument("--windows_per_scene", type=int, default=10)
    p.add_argument("--seed", type=int, default=4242)
    p.add_argument("--prior_scale_fit", action="store_true")
    p.add_argument("--save_predictions", action="store_true")
    p.add_argument("--smoke", action="store_true")
    p.add_argument("--plan_only", action="store_true")
    a = p.parse_args()
    try:
        main(a)
    except Exception as exc:
        write_json(Path(a.out) / "failure.json", {
            "status": "failed", "error": repr(exc),
        })
        raise