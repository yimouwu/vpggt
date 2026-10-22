#!/usr/bin/env python3
# Unified, standalone inference and visualization entry point.
# Model/data functions were migrated from the working local scripts.
import argparse
import copy
import gc
import hashlib
import inspect
import json
import re
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import torch
from PIL import Image, ImageDraw, ImageFont


DATASET_PRESETS = {
    "tartanair_v2": {"z_far": 500.0},
    "vkitti2": {
        "z_far": 655.0,
        "depth_template": "{stem}_depth.png",
        "depth_png_scale": 100.0,
    },
    "tum": {"z_far": 10.0},
    "c3vd": {"z_far": 0.15},
}


def write_json(path, obj):
    Path(path).write_text(
        json.dumps(obj, indent=2, ensure_ascii=False, default=str),
        encoding="utf-8",
    )

def file_sha256(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for block in iter(lambda: f.read(8 * 1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()

def arrays_sha256(arrays):
    h = hashlib.sha256()
    for name in sorted(arrays):
        a = np.ascontiguousarray(arrays[name])
        h.update(name.encode())
        h.update(str(a.dtype).encode())
        h.update(str(a.shape).encode())
        h.update(a.tobytes())
    return h.hexdigest()

def natural_key(path):
    return [
        int(x) if x.isdigit() else x.lower()
        for x in re.split(r"(\d+)", str(path))
    ]

def homogeneous(matrix):
    matrix = np.asarray(matrix, dtype=np.float64)
    if matrix.shape == (3, 4):
        matrix = np.vstack([matrix, [0.0, 0.0, 0.0, 1.0]])
    if matrix.shape != (4, 4) or not np.isfinite(matrix).all():
        raise ValueError("Expected a finite 3x4 or 4x4 camera matrix")
    if not np.allclose(matrix[3], [0, 0, 0, 1], atol=1e-5):
        raise ValueError("Invalid homogeneous row")
    R = matrix[:3, :3]
    if (
        not np.allclose(R.T @ R, np.eye(3), atol=2e-3)
        or not np.isclose(np.linalg.det(R), 1.0, atol=2e-3)
    ):
        raise ValueError("Camera rotation is not a valid SO(3) matrix")
    return matrix

def list_images(args):
    root = Path(args.scene_dir)
    paths = sorted(root.glob(args.rgb_glob), key=natural_key)
    if not paths:
        examples = [
            str(p.relative_to(root))
            for p in sorted(root.rglob("*"))[:30]
        ]
        raise RuntimeError(
            f"No images match {args.rgb_glob!r} in {root}\n"
            f"Example entries: {examples}\n"
            "Set --rgb_glob/--rgb_suffix and the file templates explicitly."
        )
    return paths

def stem_of(path, args):
    if not path.name.endswith(args.rgb_suffix):
        raise ValueError(
            f"{path.name} does not end with {args.rgb_suffix!r}"
        )
    return path.name[:-len(args.rgb_suffix)]

def related_path(args, template, stem):
    return Path(args.scene_dir) / template.format(stem=stem)

def inspect_scene(args):
    paths = list_images(args)
    first = paths[0]
    stem = stem_of(first, args)
    with Image.open(first) as image:
        print("RGB count:", len(paths))
        print("First RGB:", first)
        print("Original image size W,H:", image.size)
    camera_path = related_path(args, args.camera_template, stem)
    if camera_path.exists():
        with np.load(camera_path, allow_pickle=False) as camera:
            print("Camera file:", camera_path)
            for key in camera.files:
                a = camera[key]
                print(" ", key, a.shape, a.dtype)
    else:
        print("Camera file not found:", camera_path)
    depth_path = related_path(args, args.depth_template, stem)
    if depth_path.exists():
        d = np.asarray(
            read_depth_file(depth_path, args.depth_png_scale),
            dtype=np.float32,
        ) * args.depth_to_m
        good = np.isfinite(d) & (d > 0)
        print("Depth file:", depth_path)
        print("Depth shape/dtype:", d.shape, d.dtype)
        if good.any():
            pos = d[good]
            p1, p50, p99 = np.percentile(pos, [1, 50, 99])
            dmax = float(pos.max())
            print(f"Positive-depth p1/p50/p99/max: {p1:.4g} {p50:.4g} {p99:.4g} {dmax:.6g}")
            print(f"Fraction at max: {(pos >= dmax * (1 - 1e-6)).mean():.3%} (large => sentinel or saturation)")
            print(f"Fraction >= 6e4 (float16 far-plane sentinel): {(pos >= 6e4).mean():.3%}")
            if args.z_far is not None:
                print(f"Fraction >= z_far={args.z_far}: {(pos >= args.z_far).mean():.3%}")
    else:
        print("Depth file not found:", depth_path)
    print("This inspection does NOT infer units or pose convention.")

def load_scene(args):
    paths = list_images(args)
    positions = choose_positions(args, len(paths))
    selected = [paths[i] for i in positions]
    stems = [stem_of(p, args) for p in selected]
    S = len(selected)

    camera_indices = choose_priors(
        args.camera_indices, S, args.camera_ratio, require_first=True)
    depth_indices = choose_priors(
        args.depth_indices, S, args.depth_ratio, require_first=False)
    n_cam, n_dep = len(camera_indices), len(depth_indices)

    override = None
    if args.camera_prior_npz:
        if n_cam == 0:
            raise ValueError("An external camera prior was supplied but C=0")
        with np.load(args.camera_prior_npz, allow_pickle=False) as z:
            names = [str(x) for x in z["stems"].tolist()]
            poses = np.asarray(z["c2w_m"], dtype=np.float64)
        if len(set(names)) != len(names) or poses.shape != (len(names), 4, 4):
            raise ValueError("Invalid external prior: expected stems and c2w_m")
        override = dict(zip(names, poses))

    with Image.open(selected[0]) as image:
        W0, H0 = image.size
    W = args.target_width
    if W <= 0 or W % 14:
        raise ValueError("--target_width must be positive and divisible by 14")
    H = max(14, int(round(H0 * W / W0 / 14.0)) * 14)

    rgb_list = []
    extrinsics = np.tile(np.eye(4, dtype=np.float32)[:3], (S, 1, 1))
    intrinsics = np.tile(np.eye(3, dtype=np.float32), (S, 1, 1))
    depth = np.zeros((S, H, W, 1), dtype=np.float32)
    mask = np.zeros((S, H, W), dtype=bool)
    
    depth_stats = []   # per supplied depth view: what the model will actually receive

    for j, (path, stem) in enumerate(zip(selected, stems)):
        with Image.open(path) as image:
            image = image.convert("RGB")
            if image.size != (W0, H0):
                raise ValueError("Mixed source resolutions need an explicit loader")
            resized = image.resize((W, H), Image.Resampling.BICUBIC)
            rgb_list.append(
                np.asarray(resized, dtype=np.float32).transpose(2, 0, 1) / 255.0
            )

        if j in camera_indices:
            camera_path = related_path(args, args.camera_template, stem)
            with np.load(camera_path, allow_pickle=False) as camera:
                K = np.asarray(camera[args.intrinsics_key], dtype=np.float64).copy()
                if override is None:
                    T = homogeneous(camera[args.pose_key])
                    T[:3, 3] *= args.pose_to_m
                    E = np.linalg.inv(T) if args.pose_convention == "c2w" else T
                else:
                    if stem not in override:
                        raise KeyError(f"Missing external prior for {stem}")
                    # External prior contract: OpenCV C2W, translations in meters.
                    E = np.linalg.inv(homogeneous(override[stem]))
            if (
                K.shape != (3, 3)
                or not np.isfinite(K).all()
                or K[0, 0] <= 0
                or K[1, 1] <= 0
            ):
                raise ValueError(f"Invalid intrinsics: {camera_path}")
            K[0] *= W / W0
            K[1] *= H / H0
            extrinsics[j] = E[:3].astype(np.float32)
            intrinsics[j] = K.astype(np.float32)

        if j in depth_indices:
            depth_path = related_path(args, args.depth_template, stem)
            d = np.asarray(
                read_depth_file(depth_path, args.depth_png_scale), dtype=np.float32
            ).squeeze()
            if d.shape != (H0, W0):
                raise ValueError(f"Depth/RGB shape mismatch: {depth_path}")
            d = d * args.depth_to_m
            valid = np.isfinite(d) & (d > 0)
            mask_path = related_path(args, args.mask_template, stem)
            if mask_path.exists():
                m = read_mask_file(mask_path).squeeze()
                if m.shape != d.shape:
                    raise ValueError(f"Mask/depth shape mismatch: {mask_path}")
                valid &= m > 0

            # Audit BEFORE the far limit. Far-plane sentinels (TartanAir: float16
            # max 65504; VKITTI2: 655.35 m) must never reach normalize_depth().
            # The evaluator removes them with the per-dataset z_far (paper Table 7);
            # the demo must do exactly the same.
            pos = d[valid]
            stat = {"stem": stem}
            if pos.size:
                p50, p99 = np.percentile(pos, [50, 99]).tolist()
                dmax = float(pos.max())
                pinned = float((pos >= dmax * (1 - 1e-6)).mean())   # sentinel/saturation
                stat.update(
                    p50=p50, p99=p99, max=dmax, frac_at_max=pinned,
                    frac_removed_by_z_far=(
                        float((pos >= args.z_far).mean())
                        if args.z_far is not None else None
                    ),
                )
                sentinel = dmax >= 6e4 or (pinned > 5e-3 and dmax > 20 * p50)
                if args.z_far is None and sentinel:
                    raise ValueError(
                        f"{depth_path}: far-plane sentinel detected (max={dmax:.4g}, "
                        f"median={p50:.4g}, {pinned:.1%} of pixels at max). Pass --z_far: "
                        "TartanAir-V2 500, VKITTI2 655, TUM 10, C3VD 0.15."
                    )
            if args.z_far is not None:
                valid &= d < args.z_far
            stat["fed_valid_fraction"] = float(valid.mean())
            depth_stats.append(stat)

            d = np.where(valid, d, 0).astype(np.float32)
            d = np.asarray(
                Image.fromarray(d).resize((W, H), Image.Resampling.NEAREST)
            )
            valid = np.asarray(
                Image.fromarray(valid.astype(np.uint8)).resize(
                    (W, H), Image.Resampling.NEAREST
                )
            ).astype(bool)
            depth[j, ..., 0] = d
            mask[j] = valid
            
            # Exact processed-grid statistics used by inference.
            fed = d[valid]
            stat["processed_size_wh"] = [W, H]
            stat["processed_valid_pixels"] = int(valid.sum())
            stat["processed_valid_fraction"] = float(valid.mean())
            stat["processed_valid_mean"] = (
                float(fed.mean(dtype=np.float64)) if fed.size else None
            )
            stat["processed_valid_max"] = (
                float(fed.max()) if fed.size else None
            )

            if fed.size:
                if not np.isfinite(fed).all() or np.any(fed <= 0):
                    raise RuntimeError(f"Invalid supplied depth after preprocessing: {stem}")
                if args.z_far is not None and np.any(fed >= args.z_far):
                    raise RuntimeError(f"Depth limit violation after preprocessing: {stem}")

    arrays = {
        "images": np.stack(rgb_list).astype(np.float32),
        "camera_prior_index": np.asarray(camera_indices, dtype=np.int64),
        "depth_prior_index": np.asarray(depth_indices, dtype=np.int64),
        "frame_stems": np.asarray(stems),
        "source_positions": np.asarray(positions, dtype=np.int64),
        "pose_is_metric": np.asarray(args.pose_is_metric),
        "depth_is_metric": np.asarray(args.depth_is_metric),
    }
    if n_cam:
        arrays["prior_extrinsic_w2c"] = extrinsics
        arrays["prior_intrinsic"] = intrinsics
    if n_dep:
        arrays["prior_depth"] = depth
        arrays["prior_depth_mask"] = mask

    tensors = {
        "images": torch.from_numpy(arrays["images"]),
        "extrinsics": torch.from_numpy(extrinsics) if n_cam else None,
        "intrinsics": torch.from_numpy(intrinsics) if n_cam else None,
        "depth": torch.from_numpy(depth) if n_dep else None,
        "mask": torch.from_numpy(mask) if n_dep else None,
    }
    meta = {
        "scene": str(Path(args.scene_dir).resolve()),
        "source_positions": positions,
        "frame_stems": stems,
        "source_rgb_files": [str(p.resolve()) for p in selected],
        "original_size_wh": [W0, H0],
        "processed_size_wh": [W, H],
        "camera_prior_index": camera_indices,
        "depth_prior_index": depth_indices,
        "pose_source": "external" if override is not None else "dataset_gt",
        "external_prior_sha256": (
            file_sha256(args.camera_prior_npz) if override is not None else None
        ),
        "input_sha256": arrays_sha256(arrays),
        "z_far": args.z_far,
        "supplied_depth_stats": depth_stats,
        "preprocessing": "RGB bicubic; depth/mask nearest; row-scaled intrinsics",
    }
    return tensors, arrays, meta

def load_state_dict(path):
    if str(path).endswith(".safetensors"):
        from safetensors.torch import load_file
        state = load_file(str(path), device="cpu")
    else:
        state = torch.load(path, map_location="cpu", weights_only=True)
        for key in ("state_dict", "model"):
            if isinstance(state, dict) and isinstance(state.get(key), dict):
                state = state[key]
                break
    if not state or not all(isinstance(v, torch.Tensor) for v in state.values()):
        raise ValueError("Expected a complete tensor state_dict")

    while True:
        prefix = next(
            (p for p in ("module.", "_orig_mod.")
             if all(k.startswith(p) for k in state)),
            None,
        )
        if prefix is None:
            break
        state = {k[len(prefix):]: v for k, v in state.items()}
    return state

def pack_predictions(predictions, metric, stems):
    from vpggt.utils.pose_enc import pose_encoding_to_extri_intri

    E, K = pose_encoding_to_extri_intri(
        predictions["pose_enc"].float(),
        predictions["images"].shape[-2:],
    )
    packed = {}
    for key, value in predictions.items():
        if isinstance(value, torch.Tensor):
            value = value.detach()
            if value.is_floating_point():
                value = value.float()
            packed[key] = value.cpu().numpy()[0].copy()

    packed["extrinsic"] = E.detach().float().cpu().numpy()[0].copy()
    packed["intrinsic"] = K.detach().float().cpu().numpy()[0].copy()
    packed["frame_stems"] = np.asarray(stems)
    packed["units"] = np.asarray("m" if metric else "arbitrary")
    packed["metric_applied"] = np.asarray(metric)

    for key in ("pose_enc", "depth", "world_points", "extrinsic", "intrinsic"):
        if key in packed and not np.isfinite(packed[key]).all():
            raise RuntimeError(f"Non-finite prediction: {key}")
    if np.any(packed["depth"] <= 0):
        raise RuntimeError("Non-positive predicted depth")
    return packed

def run_inference(args, out):
    from vpggt.models.vpggt import VPGGT

    tensors, inputs, meta = load_scene(args)
    np.savez_compressed(out / "inputs.npz", **inputs)

    state = load_state_dict(args.checkpoint)
    has_encoder = any(k.startswith("aggregator.scale_encoder.") for k in state)
    has_head = any(k.startswith("scale_head.") for k in state)
    if has_encoder != has_head:
        raise RuntimeError("Incomplete scale branch in checkpoint")
    enable_scale = has_head if args.scale == "auto" else args.scale == "on"
    if enable_scale != has_head:
        raise RuntimeError(
            "Requested scale mode disagrees with checkpoint. "
            "Do not ignore scale keys or initialize them randomly at inference."
        )

    ignored = [k for k in state if k.startswith("track_head.")]
    for key in ignored:
        del state[key]

    model = VPGGT(
        use_prior_init=args.prc == "on",
        enable_scale=enable_scale,
        enable_checkpoint=False,
    )
    model.load_state_dict(state, strict=True)
    del state
    model = model.cuda().eval()

    model_inputs = {
        key: value.cuda() if value is not None else None
        for key, value in tensors.items()
    }

    torch.cuda.reset_peak_memory_stats()
    torch.cuda.synchronize()
    start = time.perf_counter()

    with torch.inference_mode():
        with torch.autocast(
            "cuda", dtype=torch.bfloat16, enabled=args.amp == "bf16"
        ):
            original = model.inference(
                **model_inputs,
                camera_prior_index=meta["camera_prior_index"],
                depth_prior_index=meta["depth_prior_index"],
                num_iterations=args.num_iterations,
                pose_is_metric=args.pose_is_metric,
                depth_is_metric=args.depth_is_metric,
            )
        torch.cuda.synchronize()
        elapsed = time.perf_counter() - start

        raw = pack_predictions(original, False, meta["frame_stems"])
        np.savez_compressed(out / "predictions_raw.npz", **raw)

        final = raw
        if enable_scale:
            factor = original["metric_scaling_factor"]
            if not torch.isfinite(factor).all() or not (factor > 0).all():
                raise RuntimeError("Invalid metric scaling factor")
            converted = model.to_metric(clone_tensors(original))  # exactly once
            final = pack_predictions(converted, True, meta["frame_stems"])
            np.savez_compressed(out / "predictions_metric.npz", **final)
            s = float(factor.reshape(-1)[0])
            np.testing.assert_allclose(
                final["depth"], raw["depth"] * s, rtol=2e-5, atol=1e-7
            )
            verify_scale_conversion(raw, final, s)
            meta["metric_scaling_factor"] = s
            meta["scale_prior_valid"] = (
                original["scale_prior_valid"].detach().cpu().tolist()
            )
            if "scale_prior_factors" in original:
                factors = (
                    original["scale_prior_factors"]
                    .detach().float().cpu().numpy()[0]
                )
                coverage = (
                    original["scale_prior_coverage"]
                    .detach().float().cpu().numpy()[0]
                )
                valid_flags = (
                    original["scale_prior_valid"]
                    .detach().bool().cpu().numpy()[0]
                )

                def safe_log(x):
                    x = float(x)
                    return float(np.log(x)) if np.isfinite(x) and x > 0 else None

                meta["scale_token_inputs"] = {
                    "normalization_factors_C_D": factors.tolist(),
                    "log_a_C": safe_log(factors[0]),
                    "log_a_D": safe_log(factors[1]),
                    "coverage_C_D": coverage.tolist(),
                    "valid_C_D": valid_flags.tolist(),
                    "note": (
                        "Normalization statistics are recorded even when metric "
                        "conditioning is disabled. An invalid modality uses the "
                        "encoder placeholder; its recorded factor need not be 1. "
                        "Coverage is view-based for cameras and valid-pixel-based "
                        "for depth."
                    ),
                }


            del converted

    meta.update({
        "checkpoint": str(Path(args.checkpoint).resolve()),
        "checkpoint_sha256": file_sha256(args.checkpoint),
        "prc": args.prc,
        "enable_scale": enable_scale,
        "metric_applied": enable_scale,
        "amp": args.amp,
        "inference_seconds": elapsed,
        "peak_gpu_allocated_bytes": torch.cuda.max_memory_allocated(),
        "ignored_checkpoint_keys": ignored,
        "arguments": vars(args),
        "status": "inference_complete",
    })
    write_json(out / "run.json", meta)

    del model, original, model_inputs
    gc.collect()
    torch.cuda.empty_cache()
    return final

def c2w_from_predictions(pred):
    S = len(pred["extrinsic"])
    E = np.tile(np.eye(4, dtype=np.float64), (S, 1, 1))
    E[:, :3] = pred["extrinsic"]
    return np.linalg.inv(E)

def make_cloud(pred, use_point_map):
    images = np.clip(pred["images"].transpose(0, 2, 3, 1), 0, 1)
    colors = np.rint(images * 255).astype(np.uint8)
    S, H, W, _ = colors.shape

    if use_point_map:
        points = pred["world_points"]
        confidence = pred["world_points_conf"].reshape(S, H, W)
        valid = np.isfinite(points).all(-1)
    else:
        d = pred["depth"].reshape(S, H, W)
        yy, xx = np.mgrid[:H, :W]
        pixels = np.stack([xx, yy, np.ones_like(xx)], axis=-1)
        rays = np.einsum(
            "sij,hwj->shwi", np.linalg.inv(pred["intrinsic"]), pixels
        )
        camera_points = rays * d[..., None]
        C = c2w_from_predictions(pred)
        points = (
            np.einsum("sij,shwj->shwi", C[:, :3, :3], camera_points)
            + C[:, None, None, :3, 3]
        )
        confidence = pred["depth_conf"].reshape(S, H, W)
        valid = (d > 0) & np.isfinite(points).all(-1)

    valid &= np.isfinite(confidence) & (confidence > 0)
    return (
        points.reshape(-1, 3).astype(np.float32),
        colors.reshape(-1, 3),
        confidence.reshape(-1),
        valid.reshape(-1),
        np.repeat(np.arange(S), H * W),
    )

def write_ply(path, points, colors):
    vertices = np.empty(len(points), dtype=[
        ("x", "<f4"), ("y", "<f4"), ("z", "<f4"),
        ("red", "u1"), ("green", "u1"), ("blue", "u1"),
    ])
    for j, key in enumerate(("x", "y", "z")):
        vertices[key] = points[:, j]
    for j, key in enumerate(("red", "green", "blue")):
        vertices[key] = colors[:, j]
    header = (
        "ply\nformat binary_little_endian 1.0\n"
        f"element vertex {len(points)}\n"
        "property float x\nproperty float y\nproperty float z\n"
        "property uchar red\nproperty uchar green\nproperty uchar blue\n"
        "end_header\n"
    )
    with Path(path).open("wb") as f:
        f.write(header.encode("ascii"))
        vertices.tofile(f)

def read_npz(path):
    with np.load(path, allow_pickle=False) as z:
        return {k: z[k] for k in z.files}

def cpu_predictions(pred, decoder, metric):
    E, K = decoder(
        pred["pose_enc"].float(),
        pred["images"].shape[-2:],
    )
    result = {}
    for key, value in pred.items():
        if isinstance(value, torch.Tensor):
            value = value.detach()
            if value.is_floating_point():
                value = value.float()
            result[key] = value.cpu().numpy()[0].copy()

    result["extrinsic"] = E.detach().float().cpu().numpy()[0].copy()
    result["intrinsic"] = K.detach().float().cpu().numpy()[0].copy()
    result["units"] = np.asarray("m" if metric else "arbitrary")
    result["metric_applied"] = np.asarray(metric)

    for key in ("depth", "pose_enc", "extrinsic", "intrinsic"):
        if not np.isfinite(result[key]).all():
            raise RuntimeError(f"Non-finite output: {key}")
    if (result["depth"] <= 0).any():
        raise RuntimeError("Non-positive predicted depth")
    return result

def infer_omni(args, out):
    root = Path(args.omni_root).resolve()
    if not (root / "omnivggt").is_dir():
        raise FileNotFoundError(f"No omnivggt package under {root}")
    sys.path.insert(0, str(root))

    from omnivggt.models.omnivggt import OmniVGGT
    from omnivggt.utils.pose_enc import pose_encoding_to_extri_intri

    tensors, inputs, meta = load_scene(args)
    np.savez_compressed(out / "inputs.npz", **inputs)

    model = OmniVGGT()
    state = load_state_dict(args.checkpoint)
    model.load_state_dict(state, strict=True)
    del state
    model.cuda().eval()

    # Official OmniVGGT expects batched geometry tensors.
    images = tensors["images"][None].cuda()
    B, S, _, H, W = images.shape

    def batched(value):
        return None if value is None else value[None].cuda()

    E = batched(tensors["extrinsics"])
    K = batched(tensors["intrinsics"])
    D = batched(tensors["depth"])
    M = batched(tensors["mask"])

    # Empty placeholders, not GT, when depth is absent.
    if D is None:
        D = torch.zeros(B, S, H, W, 1, device="cuda")
        M = torch.zeros(B, S, H, W, device="cuda")

    torch.cuda.synchronize()
    started = time.perf_counter()
    with torch.inference_mode():
        with torch.autocast(
            "cuda", dtype=torch.bfloat16, enabled=args.amp == "bf16"
        ):
            prediction = model.inference(
                images=images,
                extrinsics=E,
                intrinsics=K,
                depth=D,
                mask=M,
                camera_gt_index=meta["camera_prior_index"],
                depth_gt_index=meta["depth_prior_index"],
            )
        torch.cuda.synchronize()
        elapsed = time.perf_counter() - started
        packed = cpu_predictions(
            prediction, pose_encoding_to_extri_intri, metric=False
        )

    packed["frame_stems"] = inputs["frame_stems"]
    np.savez_compressed(out / "predictions_raw.npz", **packed)
    meta.update({
        "arguments": vars(args),
        "model": "official_omnivggt",
        "checkpoint_sha256": file_sha256(args.checkpoint),
        "inference_seconds": elapsed,
        "metric_applied": False,
    })
    write_json(out / "run.json", meta)

    del model, prediction, images, E, K, D, M
    gc.collect()
    torch.cuda.empty_cache()
    return packed

def equal_axes(ax, arrays):
    points = np.concatenate(arrays, axis=0)
    center = (points.max(0) + points.min(0)) / 2
    radius = max(float(np.ptp(points, axis=0).max()) / 2, 1e-5)
    ax.set_xlim(center[0] - radius, center[0] + radius)
    ax.set_ylim(center[1] - radius, center[1] + radius)
    ax.set_zlim(center[2] - radius, center[2] + radius)
    ax.set_box_aspect((1, 1, 1))

def plot_trajectories(curves, title, path, units="m"):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig = plt.figure(figsize=(7.0, 5.5))
    ax = fig.add_subplot(111, projection="3d")
    for label, points, color in curves:
        ax.plot(*points.T, "-o", color=color, markersize=3, label=label)
    equal_axes(ax, [x[1] for x in curves])
    ax.set_xlabel(f"X ({units})")
    ax.set_ylabel(f"Y ({units})")
    ax.set_zlabel(f"Z ({units})")
    ax.set_title(title, fontsize=10)
    ax.legend()
    fig.savefig(path, dpi=220, bbox_inches="tight")
    plt.close(fig)

def fit_similarity(source, target):
    # Diagnostic only. Never use this as a metric-scale result.
    mx, my = source.mean(0), target.mean(0)
    X, Y = source - mx, target - my
    if np.linalg.matrix_rank(X) < 2 or np.linalg.matrix_rank(Y) < 2:
        return None
    variance = np.sum(X * X)
    if variance < 1e-12:
        return None
    U, singular, Vt = np.linalg.svd(X.T @ Y)
    sign = np.ones(3)
    sign[-1] = np.linalg.det(Vt.T @ U.T)
    R = Vt.T @ np.diag(sign) @ U.T
    scale = float(np.dot(singular, sign) / variance)
    if not np.isfinite(scale) or scale <= 0:
        return None
    translation = my - scale * (R @ mx)
    aligned = scale * (source @ R.T) + translation
    return aligned, scale, R, translation

def export_diagnostics(pred, supplied, target, out, display_range=None):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.colors import Normalize

    out.mkdir(parents=True, exist_ok=True)
    for name in ("rgb", "depth_gt", "depth_pred", "depth_compare"):
        (out / name).mkdir(exist_ok=True)

    gt = target["prior_depth"][..., 0]
    valid = target["prior_depth_mask"].astype(bool)
    depth = pred["depth"][..., 0]
    if depth.shape != gt.shape:
        raise RuntimeError("Prediction and target depth grids differ")

    metric = bool(np.asarray(pred["metric_applied"]).item())
    aligned = depth.copy()
    scales = []
    diagnostic_absrel = []
    for i in range(len(depth)):
        mask = valid[i]
        if not mask.any():
            scales.append(None)
            diagnostic_absrel.append(None)
            continue
        if not np.isfinite(depth[i][mask]).all() or (depth[i][mask] <= 0).any():
            raise RuntimeError("Invalid prediction on GT-valid support")
        scale = float(np.median(gt[i][mask]) / np.median(depth[i][mask]))
        scales.append(scale)
        aligned[i] *= scale
        diagnostic_absrel.append(float(np.mean(
            np.abs(aligned[i][mask] - gt[i][mask]) / gt[i][mask]
        )))

    if not valid.any():
        raise RuntimeError("No GT-valid depth pixels")
    lo, hi = np.percentile(gt[valid], [1, 99]).astype(float)
    if display_range is not None:
        lo, hi = map(float, display_range)
    if hi <= lo:
        hi = lo + max(abs(lo) * 0.01, 1e-4)
    norm = Normalize(lo, hi, clip=True)
    cmap = plt.get_cmap("viridis")

    # Metric model: show native metric output.
    # Nonmetric model: show explicitly labelled median-aligned depth.
    display_depth = depth if metric else aligned
    mode = "metric" if metric else "median_aligned"
    pred_title = (
        "Prediction: native metric"
        if metric else "Prediction: per-frame median aligned"
    )

    def depth_image(array, mask):
        colors = np.rint(cmap(norm(array))[..., :3] * 255).astype(np.uint8)
        colors[~mask] = 0
        return colors

    for i, stem in enumerate(supplied["frame_stems"]):
        stem = str(stem)
        rgb = np.rint(
            np.clip(pred["images"][i].transpose(1, 2, 0), 0, 1) * 255
        ).astype(np.uint8)
        Image.fromarray(rgb).save(out / "rgb" / f"{stem}.png")

        # Same GT-valid support for the paired diagnostic images.
        gt_png = depth_image(gt[i], valid[i])
        pred_png = depth_image(display_depth[i], valid[i])
        Image.fromarray(gt_png).save(out / "depth_gt" / f"{stem}.png")
        Image.fromarray(pred_png).save(
            out / "depth_pred" / f"{stem}_{mode}.png"
        )

        fig, axes = plt.subplots(
            1, 3, figsize=(12, 3.5), constrained_layout=True
        )
        for ax, image, title in zip(
            axes, (rgb, gt_png, pred_png),
            ("RGB", "GT depth", pred_title)
        ):
            ax.imshow(image)
            ax.set_title(title, fontsize=10)
            ax.set_axis_off()
        sm = plt.cm.ScalarMappable(norm=norm, cmap=cmap)
        fig.colorbar(sm, ax=list(axes[1:]), shrink=0.85, label="Depth (m)")
        fig.savefig(out / "depth_compare" / f"{stem}.png", dpi=180)
        plt.close(fig)

    G = c2w_from_predictions({
        "extrinsic": target["prior_extrinsic_w2c"]
    })
    P = c2w_from_predictions(pred)

    # All GT/prior trajectories use the same rigid change of coordinates.
    # Do not independently move a noisy prior's first frame to the origin.
    world_to_gt0 = np.linalg.inv(G[0])
    gt_local = world_to_gt0[None] @ G
    gt_centers = gt_local[:, :3, 3]

    curves = [("GT", gt_centers, "black")]
    indices = supplied["camera_prior_index"].astype(int)
    saved_trajectories = {
        "gt_c2w_m": G,
        "pred_c2w_native": P,
        "camera_prior_index": indices,
    }
    if len(indices):
        Q = c2w_from_predictions({
            "extrinsic": supplied["prior_extrinsic_w2c"][indices]
        })
        prior_centers = (world_to_gt0[None] @ Q)[:, :3, 3]
        curves.append(("Supplied camera prior", prior_centers, "tab:orange"))
        saved_trajectories["supplied_c2w_m"] = Q

    plot_trajectories(
        curves,
        "GT and supplied camera prior — common GT-first-camera coordinates",
        out / "trajectory_prior_vs_gt.png",
    )

    report = {
        "frame_count": len(depth),
        "image_shape_shw": list(depth.shape),
        "dense_pixel_count": int(depth.size),
        "metric_applied": metric,
        "depth_display_mode": mode,
        "depth_display_range_m": [lo, hi],
        "gt_valid_depth_pixels": int(valid.sum()),
        "median_alignment_factors_per_frame": scales,
        "median_aligned_absrel_per_frame_DIAGNOSTIC": diagnostic_absrel,
        "note": (
            "Diagnostic only, not a replacement for the established evaluator. "
            "Trajectory Sim(3) fitting uses GT and is shape-only."
        ),
    }

    if metric:
        pred_local = np.linalg.inv(P[0])[None] @ P
        plot_trajectories(
            curves + [("Prediction", pred_local[:, :3, 3], "tab:blue")],
            "Prediction aligned by first-camera pose only — no scale fit",
            out / "trajectory_prediction_no_scale_fit.png",
        )
        report["native_metric_absrel_per_frame_DIAGNOSTIC"] = [
            float(np.mean(np.abs(depth[i][valid[i]] - gt[i][valid[i]])
                          / gt[i][valid[i]]))
            if valid[i].any() else None
            for i in range(len(depth))
        ]

    fitted = fit_similarity(P[:, :3, 3], gt_centers)
    if fitted is not None:
        aligned_centers, scale, R, t = fitted
        plot_trajectories(
            [("GT", gt_centers, "black"),
             ("Prediction: Sim(3) aligned", aligned_centers, "tab:blue")],
            "Trajectory shape diagnostic — GT-fitted Sim(3), NOT metric accuracy",
            out / "trajectory_shape_sim3_DIAGNOSTIC.png",
        )
        report["trajectory_sim3_DIAGNOSTIC"] = {
            "scale": scale, "rotation": R.tolist(), "translation": t.tolist()
        }
    else:
        report["trajectory_sim3_DIAGNOSTIC"] = (
            "Skipped: insufficient/non-collinear camera-center support."
        )

    confidence = pred["depth_conf"]
    good_conf = confidence[np.isfinite(confidence)]
    report["depth_confidence_percentiles"] = (
        np.percentile(good_conf, [0, 1, 50, 99, 100]).tolist()
        if good_conf.size else []
    )
    report["predicted_depth_percentiles"] = np.percentile(
        depth, [0, 1, 50, 99, 100]
    ).tolist()
    np.savez_compressed(out / "trajectories.npz", **saved_trajectories)
    write_json(out / "diagnostic.json", report)
    print(json.dumps(report, indent=2), flush=True)

def make_gt_prediction(target):
    return {
        "images": target["images"],
        "depth": target["prior_depth"],
        "depth_conf": target["prior_depth_mask"].astype(np.float32),
        "extrinsic": target["prior_extrinsic_w2c"],
        "intrinsic": target["prior_intrinsic"],
        "units": np.asarray("m"),
        "metric_applied": np.asarray(True),
    }

def viewer(pred, args, out, measurements):
    import viser
    import viser.transforms as vtf

    xyz, rgb, confidence, valid, frame_ids = make_cloud(
        pred, args.use_point_map
    )
    valid = background_valid(valid, rgb, args)
    valid = apply_display_file_masks(valid, pred, args, out)
    ids = np.flatnonzero(valid)
    if ids.size == 0:
        raise RuntimeError("No valid points to display")

    # Deterministic priority used only when a display point cap is active.
    priority = (np.random.default_rng(args.seed).permutation(ids)
                if args.max_points > 0 else ids)
    valid_confidence = confidence[ids]

    center = np.median(xyz[ids], axis=0)
    xyz = xyz - center
    radius = max(
        float(np.percentile(np.linalg.norm(xyz[ids], axis=1), 80)), 1e-4
    )
    C = c2w_from_predictions(pred)
    C[:, :3, 3] -= center
    S, _, H, W = pred["images"].shape

    server = viser.ViserServer(host=args.host, port=args.port)
    measurement_labels, stamp_measurements = attach_measurements(
        server, pred, args, out, center, measurements)
    server.gui.add_markdown(
        f"**Output units:** {str(np.asarray(pred['units']).item())}\n\n"
        f"**Already metric:** {bool(np.asarray(pred['metric_applied']).item())}\n\n"
        f"**Raw-to-metric factor metadata:** "
        f"{np.asarray(pred.get('metric_scaling_factor', 'N/A')).tolist()}")
    server.gui.add_markdown(
        f"**Source:** {args.view_source}\n\n"
        f"**Dense grid:** {len(xyz):,} points\n\n"
        f"**Valid:** {len(ids):,}\n\n"
        "**Display only. No masks or subsampling are used for metrics.**"
    )
    status = server.gui.add_markdown("")
    drop = server.gui.add_slider(
        "Drop lowest confidence (%)",
        min=0, max=99.9, step=0.1, initial_value=args.conf_percentile,
    )
    select = server.gui.add_dropdown(
        "Point frames", options=["All"] + [str(i) for i in range(S)],
        initial_value="All",
    )
    cap = server.gui.add_checkbox(
        f"Point budget: {args.max_points:,} (0 = unlimited)",
        initial_value=args.max_points > 0,
    )
    cap.disabled = args.max_points == 0
    size = server.gui.add_slider(
        "Point size / scene radius",
        min=0.00005, max=0.005, step=0.00005, initial_value=args.point_size_ratio,
    )
    frustum_size = server.gui.add_slider(
        "Camera size / scene radius",
        min=0.002, max=0.15, step=0.002, initial_value=args.camera_size_ratio,
    )
    show_cameras = server.gui.add_checkbox("Show cameras", initial_value=True)
    camera_id = server.gui.add_dropdown(
        "Camera", options=[str(i) for i in range(S)], initial_value="0"
    )
    jump = server.gui.add_button("Go to selected camera")
    reset = server.gui.add_button("Reset overview")
    capture = server.gui.add_button("Save screenshot")
    image0 = np.rint(
        np.clip(pred["images"][0].transpose(1, 2, 0), 0, 1) * 255
    ).astype(np.uint8)
    preview = server.gui.add_image(image0, label="Selected camera RGB")

    def select_display_points():
        threshold = float(
            np.percentile(valid_confidence, drop.value)
        )

        keep = confidence[priority] >= threshold

        if select.value != "All":
            keep &= frame_ids[priority] == int(select.value)

        picked = priority[keep]
        eligible = len(picked)

        if cap.value and args.max_points > 0:
            picked = picked[:args.max_points]

        return picked, eligible, threshold

    options = {}
    if "precision" in inspect.signature(
        server.scene.add_point_cloud
    ).parameters:
        options["precision"] = "float32"

    initial_ids, initial_eligible, initial_threshold = (
        select_display_points()
    )

    cloud = server.scene.add_point_cloud(
        "/cloud",
        points=np.ascontiguousarray(
            xyz[initial_ids], dtype=np.float32
        ),
        colors=np.ascontiguousarray(
            rgb[initial_ids], dtype=np.uint8
        ),
        point_size=radius * size.value,
        point_shape="circle",
        **options,
    )

    def refresh_status(picked, eligible, threshold):
        status.content = (
            f"After confidence/frame filter: **{eligible:,}**\n\n"
            f"Actually displayed: **{len(picked):,}**\n\n"
            f"Confidence threshold: **{threshold:.6g}**"
        )

        print(
            f"[viewer] displayed={len(picked):,}, "
            f"eligible={eligible:,}, "
            f"xyz+rgb array bytes≈{len(picked) * 15:,}",
            flush=True,
        )

    refresh_status(
        initial_ids,
        initial_eligible,
        initial_threshold,
    )

    def update():
        picked, eligible, threshold = select_display_points()

        with server.atomic():
            cloud.points = np.ascontiguousarray(
                xyz[picked], dtype=np.float32
            )
            cloud.colors = np.ascontiguousarray(
                rgb[picked], dtype=np.uint8
            )

        refresh_status(picked, eligible, threshold)

    def go_to(client, i):
        if client is None:
            return
        T = vtf.SE3.from_matrix(C[i])
        K = pred["intrinsic"][i]
        client.camera.position = T.translation()
        client.camera.wxyz = T.rotation().wxyz
        client.camera.fov = float(2 * np.arctan(H / (2 * K[1, 1])))

    frustums = []

    def attach(frustum, index):
        @frustum.on_click
        def clicked(event):
            camera_id.value = str(index)
            go_to(event.client, index)

    for i in range(S):
        T = vtf.SE3.from_matrix(C[i])
        K = pred["intrinsic"][i]
        image = np.rint(
            np.clip(pred["images"][i].transpose(1, 2, 0), 0, 1) * 255
        ).astype(np.uint8)
        frustum = server.scene.add_camera_frustum(
            f"/cameras/{i}",
            fov=float(2 * np.arctan(H / (2 * K[1, 1]))),
            aspect=float(W * K[1, 1] / (H * K[0, 0])),
            scale=radius * frustum_size.value,
            image=image,
            wxyz=T.rotation().wxyz,
            position=T.translation(),
        )
        attach(frustum, i)
        frustums.append(frustum)

    def overview(client):
        if hasattr(client.camera, 'near'):
            client.camera.near = max(radius * 1e-5, 1e-7)
        if args.viewpoint_json:
            v = json.loads(Path(args.viewpoint_json).read_text())
            old_center = np.asarray(v.get('center_subtracted',
                v.get('display_center_subtracted', [0, 0, 0])))
            position = v.get('position', v.get('camera_position'))
            quaternion = v.get('wxyz', v.get('camera_wxyz'))
            client.camera.position = np.asarray(position) + old_center - center
            client.camera.wxyz = np.asarray(quaternion)
            client.camera.fov = float(v['fov'])
        else:
            client.camera.up_direction = (0, -1, 0)
            client.camera.position = (radius, -0.6 * radius, -2 * radius)
            client.camera.look_at = (0, 0, 0)

    @server.on_client_connect
    def connected(client):
        overview(client)

    @drop.on_update
    def change_drop(_):
        update()

    @select.on_update
    def change_frame(_):
        update()

    @cap.on_update
    def change_cap(_):
        update()

    @size.on_update
    def change_size(_):
        cloud.point_size = radius * size.value

    @frustum_size.on_update
    def change_frustum_size(_):
        for frustum in frustums:
            frustum.scale = radius * frustum_size.value

    @show_cameras.on_update
    def change_cameras(_):
        for frustum in frustums:
            frustum.visible = show_cameras.value

    @camera_id.on_update
    def change_preview(_):
        i = int(camera_id.value)
        preview.image = np.rint(
            np.clip(pred["images"][i].transpose(1, 2, 0), 0, 1) * 255
        ).astype(np.uint8)

    @jump.on_click
    def jump_to_camera(event):
        go_to(event.client, int(camera_id.value))

    @reset.on_click
    def reset_view(event):
        if event.client is not None:
            overview(event.client)

    @capture.on_click
    def save_capture(event):
        if event.client is None:
            return
        client = event.client
        render = getattr(client, "get_render", None)
        if render is None:
            render = client.camera.get_render
        for label in measurement_labels:
            label.visible = False
        try:
            image = render(height=args.capture_height,
                           width=args.capture_width, transport_format="png")
        finally:
            for label in measurement_labels:
                label.visible = True
        image = stamp_measurements(image, client)
        folder = out / "screenshots"
        folder.mkdir(exist_ok=True)
        name = str(time.time_ns())
        Image.fromarray(image).save(folder / f"{name}.png")
        write_json(folder / f"{name}.json", {
            "source": args.view_source,
            "measurements": measurements,
            "point_size_ratio": size.value,
            "camera_size_ratio": frustum_size.value,
            "cameras_visible": show_cameras.value,
            "render_size": [args.capture_width, args.capture_height],
            "position": np.asarray(client.camera.position).tolist(),
            "wxyz": np.asarray(client.camera.wxyz).tolist(),
            "fov": float(client.camera.fov),
            "center_subtracted": center.tolist(),
            "point_size": radius * size.value,
            "confidence_drop_percentile": drop.value,
            "point_cap_active": cap.value,
            "max_points": args.max_points,
            "frame": select.value,
        })

    # update()
    print(f"Viewer: http://127.0.0.1:{args.port}", flush=True)
    try:
        while True:
            time.sleep(0.5)
    except KeyboardInterrupt:
        pass

def choose_positions(args, count):
    if args.frames is not None:
        positions = list(args.frames)
    else:
        end = count if args.end is None else args.end
        if not 0 <= args.start < end <= count:
            raise ValueError("Invalid half-open source range [start, end)")
        if args.stride < 1 or args.max_frames < 0:
            raise ValueError("stride must be >0; max_frames must be >=0")
        positions = list(range(args.start, end, args.stride))
        if args.max_frames > 0:
            positions = positions[:args.max_frames]
    if (
        not positions
        or len(set(positions)) != len(positions)
        or any(i < 0 or i >= count for i in positions)
    ):
        raise ValueError("Frame positions must be nonempty, unique and in range")
    return positions


def choose_priors(explicit, count, ratio, require_first):
    indices = (
        list(range(int(round(count * ratio / 100.0))))
        if explicit is None else list(explicit)
    )
    if len(set(indices)) != len(indices):
        raise ValueError("Duplicate supplied-view indices")
    if any(i < 0 or i >= count for i in indices):
        raise ValueError("Supplied-view index outside the selected window")
    indices = sorted(indices)
    if require_first and indices and indices[0] != 0:
        raise ValueError("Camera priors must include selected frame 0")
    return indices


def read_depth_file(path, png_scale):
    path = Path(path)
    if path.suffix.lower() == ".npy":
        return np.load(path, allow_pickle=False)
    if path.suffix.lower() == ".png":
        if png_scale is None or png_scale <= 0:
            raise ValueError(
                "PNG depth requires an explicit positive --depth_png_scale. "
                "Check the preprocessing code; do not guess the divisor."
            )
        with Image.open(path) as image:
            return np.asarray(image, dtype=np.float32) / png_scale
    raise ValueError(f"Unsupported depth format: {path}")


def read_mask_file(path):
    if Path(path).suffix.lower() == ".npy":
        return np.load(path, allow_pickle=False)
    with Image.open(path) as image:
        return np.asarray(image)


def clone_tensors(value):
    if isinstance(value, torch.Tensor):
        return value.clone()
    if isinstance(value, dict):
        return {k: clone_tensors(v) for k, v in value.items()}
    if isinstance(value, list):
        return [clone_tensors(v) for v in value]
    if isinstance(value, tuple):
        return tuple(clone_tensors(v) for v in value)
    return value


def verify_scale_conversion(raw, metric, scale):
    if not np.isfinite(scale) or scale <= 0:
        raise ValueError("Invalid metric factor")
    for key in ("depth", "world_points"):
        if key in raw:
            np.testing.assert_allclose(
                metric[key], raw[key] * scale, rtol=2e-5, atol=1e-7
            )
    np.testing.assert_allclose(
        metric["extrinsic"][..., 3],
        raw["extrinsic"][..., 3] * scale, rtol=2e-5, atol=1e-7
    )
    np.testing.assert_allclose(
        metric["extrinsic"][..., :3],
        raw["extrinsic"][..., :3], rtol=2e-5, atol=1e-7
    )
    for key in ("intrinsic", "depth_conf", "world_points_conf"):
        if key in raw:
            np.testing.assert_allclose(
                metric[key], raw[key], rtol=2e-5, atol=1e-7
            )


def is_metric(pred):
    return (
        bool(np.asarray(pred["metric_applied"]).item())
        and str(np.asarray(pred["units"]).item()) == "m"
    )


def prepare_prediction(pred):
    required = ("images", "depth", "extrinsic", "intrinsic")
    for key in required:
        if key not in pred:
            raise KeyError(f"Prediction archive missing {key}")
    S, C, H, W = pred["images"].shape
    if C != 3:
        raise ValueError("Expected images [S,3,H,W]")
    if pred["depth"].shape not in ((S, H, W), (S, H, W, 1)):
        raise ValueError("Depth and image grids differ")
    pred["depth"] = pred["depth"].reshape(S, H, W, 1)
    if pred["extrinsic"].shape != (S, 3, 4):
        raise ValueError("Expected OpenCV W2C extrinsic [S,3,4]")
    if pred["intrinsic"].shape != (S, 3, 3):
        raise ValueError("Expected intrinsic [S,3,3]")
    pred.setdefault("depth_conf", np.ones((S, H, W), np.float32))
    pred.setdefault("frame_stems", np.asarray([f"{i:06d}" for i in range(S)]))
    pred.setdefault("units", np.asarray("arbitrary"))
    pred.setdefault("metric_applied", np.asarray(False))
    if bool(np.asarray(pred["metric_applied"]).item()) and not is_metric(pred):
        raise ValueError("Metric flag and output units disagree")
    return pred


def choose_prediction_file(run, space):
    raw = run / "predictions_raw.npz"
    metric = run / "predictions_metric.npz"
    path = metric if space == "metric" else raw
    if space == "auto":
        path = metric if metric.exists() else raw
    if not path.exists():
        raise FileNotFoundError(path)
    return path


def load_frozen_targets(run, meta, supplied, pred, parser):
    path = run / "targets.npz"
    if path.exists():
        target = read_npz(path)
    else:
        cfg = vars(parser.parse_args([]))
        cfg.update(meta["arguments"])
        cfg["scene_dir"] = meta.get("scene", cfg["scene_dir"])
        cfg["frames"] = supplied["source_positions"].astype(int).tolist()
        cfg["camera_ratio"] = cfg["depth_ratio"] = 100.0
        cfg["camera_indices"] = cfg["depth_indices"] = None
        cfg["camera_prior_npz"] = None
        print("Loading GT separately; these tensors are NOT sent to the model.")
        _, target, _ = load_scene(argparse.Namespace(**cfg))

    np.testing.assert_array_equal(
        target["frame_stems"], supplied["frame_stems"]
    )
    np.testing.assert_allclose(
        target["images"], supplied["images"], rtol=0, atol=0
    )
    np.testing.assert_allclose(
        target["images"], pred["images"], rtol=0, atol=1e-7
    )
    if not path.exists():
        temporary = path.with_name(f"targets.{time.time_ns()}.tmp")
        with temporary.open("wb") as file:
            np.savez_compressed(file, **target)
        temporary.replace(path)
    return target


def depth_limits(depth, valid, low=None, high=None):
    if not valid.any():
        raise ValueError("No valid depth for visualization")
    a, b = np.percentile(depth[valid], [1, 99]).astype(float)
    a = a if low is None else float(low)
    b = b if high is None else float(high)
    if b <= a:
        if low is not None or high is not None:
            raise ValueError("depth_vmax must exceed depth_vmin")
        b = a + max(abs(a) * 0.01, 1e-4)
    return a, b


def export_assets(pred, supplied, target, args, out):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.colors import Normalize

    out.mkdir(parents=True, exist_ok=True)
    common = None
    if target is not None:
        gt = target["prior_depth"][..., 0]
        valid_gt = target["prior_depth_mask"].astype(bool)
        common = depth_limits(
            gt, valid_gt, args.depth_vmin, args.depth_vmax
        )
        export_diagnostics(pred, supplied, target, out, display_range=common)

    depth = pred["depth"][..., 0]
    valid = np.isfinite(depth) & (depth > 0)
    native_range = (
        common if common is not None and is_metric(pred)
        else depth_limits(
            depth, valid,
            args.depth_vmin if target is None else None,
            args.depth_vmax if target is None else None,
        )
    )
    cmap = plt.get_cmap("viridis")

    def colorize(values, mask, limits):
        colors = np.rint(
            cmap(Normalize(*limits, clip=True)(values))[..., :3] * 255
        ).astype(np.uint8)
        colors[~mask] = 0
        return colors

    for folder in ("rgb", "depth_pred_native", "depth_float", "depth_input"):
        (out / folder).mkdir(exist_ok=True)

    supplied_depth_ids = (
        set(supplied["depth_prior_index"].astype(int).tolist())
        if supplied is not None else set()
    )
    C = c2w_from_predictions(pred)
    camera_arrays = {
        "frame_stems": pred["frame_stems"],
        "pred_c2w_native": C,
        "pred_K": pred["intrinsic"],
        "pred_units": pred["units"],
    }

    for i, name in enumerate(pred["frame_stems"]):
        name = str(name)
        if Path(name).name != name:
            raise ValueError(f"Unsafe frame stem: {name}")
        image = np.rint(
            np.clip(pred["images"][i].transpose(1, 2, 0), 0, 1) * 255
        ).astype(np.uint8)
        Image.fromarray(image).save(out / "rgb" / f"{name}.png")
        Image.fromarray(colorize(depth[i], valid[i], native_range)).save(
            out / "depth_pred_native" / f"{name}.png"
        )
        np.save(out / "depth_float" / f"{name}.npy", depth[i])

        if i in supplied_depth_ids:
            d = supplied["prior_depth"][i, ..., 0]
            m = supplied["prior_depth_mask"][i].astype(bool)
            limits = common
            if limits is None:
                limits = depth_limits(
                    supplied["prior_depth"][..., 0],
                    supplied["prior_depth_mask"].astype(bool),
                    args.depth_vmin, args.depth_vmax,
                )
            Image.fromarray(colorize(d, m, limits)).save(
                out / "depth_input" / f"{name}.png"
            )

    if supplied is not None:
        ci = supplied["camera_prior_index"].astype(int)
        camera_arrays["camera_prior_index"] = ci
        if len(ci):
            camera_arrays["supplied_c2w_m"] = c2w_from_predictions({
                "extrinsic": supplied["prior_extrinsic_w2c"][ci]
            })
            camera_arrays["supplied_K"] = supplied["prior_intrinsic"][ci]
    if target is not None:
        camera_arrays["gt_c2w_m"] = c2w_from_predictions({
            "extrinsic": target["prior_extrinsic_w2c"]
        })
        camera_arrays["gt_K"] = target["prior_intrinsic"]

    np.savez_compressed(out / "cameras.npz", **camera_arrays)
    plot_trajectories(
        [("Prediction", C[:, :3, 3], "tab:blue")],
        "Native predicted trajectory — no GT alignment",
        out / "trajectory_pred_native.png",
        units=str(np.asarray(pred["units"]).item()),
    )
    write_json(out / "native_depth_display.json", {
        "range": native_range,
        "units": str(np.asarray(pred["units"]).item()),
        "alignment": "none",
        "prediction_support": "all finite positive predicted depths",
        "input_depth_indices": sorted(supplied_depth_ids),
        "note": "depth_input contains supplied views only; it is not GT coverage.",
    })


def apply_display_file_masks(valid, pred, args, out):
    directory = getattr(args, "display_mask_dir", None)
    if directory is None:
        return valid

    root = Path(directory).expanduser().resolve()
    if not root.is_dir():
        raise FileNotFoundError(f"Display-mask directory missing: {root}")

    S, _, H, W = pred["images"].shape
    keep = np.asarray(valid, dtype=bool).reshape(S, H, W).copy()
    records = []

    for i, value in enumerate(pred["frame_stems"]):
        stem = str(value)
        if Path(stem).name != stem:
            raise ValueError(f"Unsafe frame stem: {stem}")

        path = root / args.display_mask_template.format(stem=stem)
        if not path.is_file():
            raise FileNotFoundError(
                f"Required display mask missing for frame {stem}: {path}"
            )

        m = np.asarray(read_mask_file(path))
        if m.ndim == 3 and m.shape[-1] == 1:
            m = m[..., 0]
        if m.ndim != 2:
            raise ValueError(
                f"Expected a 2D display mask, got {m.shape}: {path}"
            )

        source_shape = list(m.shape)
        m = np.isfinite(m) & (m > 0)

        if m.shape != (H, W):
            if not args.display_mask_resize:
                raise ValueError(
                    f"Mask grid {m.shape} differs from processed grid "
                    f"{(H, W)}: {path}. Use --display_mask_resize only "
                    "when the mask is aligned with the full source image."
                )
            m = np.asarray(
                Image.fromarray(m.astype(np.uint8)).resize(
                    (W, H), Image.Resampling.NEAREST
                )
            ).astype(bool)

        keep[i] &= m

        records.append({
            "frame_stem": stem,
            "file": str(path),
            "sha256": file_sha256(path),
            "source_shape_hw": source_shape,
            "processed_shape_hw": [H, W],
            "mask_valid_pixels": int(m.sum()),
        })

    write_json(out / "display_mask_manifest.json", {
        "purpose": "display_only",
        "model_predictions_modified": False,
        "mask_semantics": "positive values are valid",
        "records": records,
    })

    return keep.reshape(-1)


def background_valid(valid, colors, args):
    valid = valid.copy()
    if args.mask_black_bg:
        valid &= colors.astype(np.int32).sum(-1) >= 16
    if args.mask_white_bg:
        valid &= ~(colors > 240).all(-1)
    return valid


def export_cloud(pred, args, out):
    points, colors, confidence, valid, _ = make_cloud(
        pred, args.use_point_map
    )
    valid = background_valid(valid, colors, args)
    valid = apply_display_file_masks(valid, pred, args, out)
    ids = np.flatnonzero(valid)
    if len(ids) == 0:
        raise ValueError("No valid cloud points")
    threshold = np.percentile(confidence[ids], args.conf_percentile)
    ids = ids[confidence[ids] >= threshold]
    eligible = len(ids)
    if args.max_points > 0 and len(ids) > args.max_points:
        ids = np.sort(
            np.random.default_rng(args.seed).choice(
                ids, args.max_points, replace=False
            )
        )
    if args.save_ply:
        write_ply(out / "cloud_vis.ply", points[ids], colors[ids])
    if args.save_glb:
        import trimesh
        trimesh.Scene(
            trimesh.PointCloud(points[ids], colors=colors[ids])
        ).export(str(out / "cloud_vis.glb"))
    write_json(out / "cloud_display.json", {
        "source": args.view_source,
        "geometry": "point_head" if args.use_point_map else "depth_unprojection",
        "eligible_after_filters": eligible,
        "exported_points": len(ids),
        "max_points": args.max_points,
        "confidence_drop_percentile": args.conf_percentile,
        "seed": args.seed,
        "note": "Visualization only; numerical prediction archives are unchanged.",
    })


def pixel_point(pred, triplet, use_point_map):
    i, u, v = map(int, triplet)
    S, _, H, W = pred["images"].shape
    if not (0 <= i < S and 0 <= u < W and 0 <= v < H):
        raise ValueError(f"Pixel outside [S,H,W]={S,H,W}: {triplet}")
    if use_point_map:
        if "world_points" not in pred:
            raise KeyError("This prediction has no point-head output")
        point = np.asarray(pred["world_points"][i, v, u], dtype=np.float64)
    else:
        depth = float(pred["depth"][i, v, u, 0])
        if not np.isfinite(depth) or depth <= 0:
            raise ValueError(f"Invalid depth at {triplet}")
        K = np.asarray(pred["intrinsic"][i], dtype=np.float64)
        if not np.allclose(K[2], [0, 0, 1], atol=1e-5):
            raise ValueError("Expected conventional pinhole intrinsics")
        ray = np.linalg.solve(K, np.asarray([u, v, 1.0]))
        C = c2w_from_predictions(pred)[i]
        point = C[:3, :3] @ (depth * ray) + C[:3, 3]
    if not np.isfinite(point).all():
        raise ValueError("Non-finite measured point")
    return point


def make_measurement(pred, pixels, args):
    pixels = list(map(int, pixels))
    if len(pixels) != 6:
        raise ValueError("Use: frameA uA vA frameB uB vB")
    A = pixel_point(pred, pixels[:3], args.use_point_map)
    B = pixel_point(pred, pixels[3:], args.use_point_map)
    distance = float(np.linalg.norm(A - B))
    metric = is_metric(pred)
    factor = {"m": 1.0, "cm": 100.0, "mm": 1000.0}
    unit = args.distance_unit if metric else "a.u."
    displayed = distance * factor[args.distance_unit] if metric else distance
    prefix = "GT" if args.view_source == "gt" else "Estimated"
    return {
        "pixels_frame_u_v": [pixels[:3], pixels[3:]],
        "frame_stems": [
            str(pred["frame_stems"][pixels[0]]),
            str(pred["frame_stems"][pixels[3]]),
        ],
        "world_points_native": [A.tolist(), B.tolist()],
        "distance_native": distance,
        "distance_m": distance if metric else None,
        "display_unit": unit,
        "display_value": displayed,
        "label": f"{prefix}: {displayed:.4f} {unit}",
        "geometry": "point_head" if args.use_point_map else "depth_unprojection",
        "source": args.view_source,
        "alignment": "none",
        "note": "Euclidean chord distance; no additional metric scaling applied.",
    }


def attach_measurements(server, pred, args, out, center, records):
    import viser.transforms as vtf

    labels = []
    S, _, H, W = pred["images"].shape

    def draw_record(record, index):
        points = np.asarray(record["world_points_native"]) - center
        kwargs = (
            {"thickness": 2.5, "thickness_units": "screen"}
            if "thickness" in inspect.signature(
                server.scene.add_line_segments
            ).parameters else {"line_width": 2.5}
        )
        server.scene.add_line_segments(
            f"/measure/{index}/line",
            points=points[None].astype(np.float32),
            colors=np.full((1, 2, 3), [255, 80, 40], dtype=np.uint8),
            **kwargs,
        )
        labels.append(server.scene.add_label(
            f"/measure/{index}/label",
            text=f"M{index + 1} {record['label']}",
            position=points.mean(0),
        ))

    def persist():
        write_json(out / "measurements.json", records)

    for i, record in enumerate(records):
        draw_record(record, i)

    with server.gui.add_folder("Distance: exact source pixels"):
        gui_a = server.gui.add_text(
            "A: frame,u,v", initial_value=f"0,{W // 3},{H // 2}"
        )
        gui_b = server.gui.add_text(
            "B: frame,u,v", initial_value=f"0,{2 * W // 3},{H // 2}"
        )
        add = server.gui.add_button("Add distance annotation")
        status = server.gui.add_markdown(
            "Coordinates refer to the processed RGB grid, not browser pixels."
        )
        blank = np.zeros((H, W, 3), dtype=np.uint8)
        image_a = server.gui.add_image(blank, label="Pixel A")
        image_b = server.gui.add_image(blank, label="Pixel B")

    def parse(text):
        values = list(map(int, text.replace(",", " ").split()))
        if len(values) != 3:
            raise ValueError("Expected three integers: frame,u,v")
        i, u, v = values
        if not (0 <= i < S and 0 <= u < W and 0 <= v < H):
            raise ValueError(f"Out of bounds: {values}")
        return values

    def marked(triplet, text):
        i, u, v = triplet
        rgb = np.rint(
            np.clip(pred["images"][i].transpose(1, 2, 0), 0, 1) * 255
        ).astype(np.uint8)
        image = Image.fromarray(rgb)
        draw = ImageDraw.Draw(image)
        draw.line((u - 7, v, u + 7, v), fill=(255, 40, 40), width=2)
        draw.line((u, v - 7, u, v + 7), fill=(255, 40, 40), width=2)
        draw.text((u + 8, v + 3), text, fill=(255, 40, 40))
        return np.asarray(image)

    def refresh(_=None):
        try:
            image_a.image = marked(parse(gui_a.value), "A")
            image_b.image = marked(parse(gui_b.value), "B")
        except ValueError as error:
            status.content = str(error)

    gui_a.on_update(refresh)
    gui_b.on_update(refresh)
    refresh()

    @add.on_click
    def add_distance(_):
        try:
            record = make_measurement(
                pred, parse(gui_a.value) + parse(gui_b.value), args
            )
            records.append(record)
            draw_record(record, len(records) - 1)
            persist()
            status.content = record["label"]
        except (ValueError, KeyError, np.linalg.LinAlgError) as error:
            status.content = f"Cannot measure: {error}"

    def stamp(image, client):
        # Explicit PNG annotation; independent of browser label rendering.
        canvas = Image.fromarray(image)
        draw = ImageDraw.Draw(canvas)
        try:
            font = ImageFont.truetype("DejaVuSans.ttf", 20)
        except OSError:
            font = ImageFont.load_default()
        R = vtf.SO3(np.asarray(client.camera.wxyz)).as_matrix()
        camera = np.asarray(client.camera.position)
        h, w = image.shape[:2]
        focal = h / (2 * np.tan(float(client.camera.fov) / 2))
        for i, record in enumerate(records):
            midpoint = (
                np.asarray(record["world_points_native"]).mean(0) - center
            )
            local = R.T @ (midpoint - camera)
            text = f"M{i + 1} {record['label']}"
            xy = (12, 12 + 28 * i)
            if local[2] > 0:
                u = w / 2 + focal * local[0] / local[2]
                v = h / 2 + focal * local[1] / local[2]
                if 0 <= u < w and 0 <= v < h:
                    xy = (int(u) + 5, int(v) + 5)
            draw.text(
                xy, text, font=font, fill="white",
                stroke_width=2, stroke_fill="black"
            )
        return np.asarray(canvas)

    return labels, stamp


def make_parser():
    p = argparse.ArgumentParser(
        description="Unified VPGGT/OmniVGGT inference, replay and visualization",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    mode = p.add_mutually_exclusive_group()
    mode.add_argument("--saved_run", help="Replay a complete saved run; no inference")
    mode.add_argument("--view_npz", help="Replay one standardized prediction NPZ")
    mode.add_argument("--inspect", action="store_true", help="Inspect scene files only")

    g = p.add_argument_group("New inference / inspection")
    p.forward_flags = set()

    def new(name, **kwargs):
        option = "--" + name
        p.forward_flags.add(option)
        g.add_argument(option, **kwargs)

    for name, help_text in [
        ("scene_dir", "One processed scene directory, not a whole dataset root"),
        ("checkpoint", "Checkpoint path; required for new inference"),
        ("out_dir", "New output directory; must be empty or nonexistent"),
        ("omni_root", "Official OmniVGGT repository root"),
        ("camera_prior_npz", "Frozen external priors: stems and c2w_m"),
    ]:
        new(name, help=help_text)

    new("model", choices=["vpggt", "omnivggt"], default="vpggt",
        help="Model implementation")
    new("prc", choices=["on", "off"], default="on", help="VPGGT PRC setting")
    new("scale", choices=["auto", "on", "off"], default="auto",
        help="VPGGT scale branch; must match checkpoint keys")
    new("amp", choices=["off", "bf16"], default="off", help="Inference autocast")
    new("pose_convention", choices=["c2w", "w2c"], default="c2w",
        help="Convention stored in camera NPZ files")
    new("dataset", choices=sorted(DATASET_PRESETS),
        help="Apply the evaluator's per-dataset depth settings (paper Table 7)")

    for name, kind, default, help_text in [
        ("num_iterations", int, 4, "VPGGT refinement iterations"),
        ("start", int, 0, "First source-list position, inclusive"),
        ("end", int, None, "Last source-list boundary, exclusive; None=scene end"),
        ("stride", int, 3, "Source-list sampling interval"),
        ("max_frames", int, 10, "Frame cap after striding; 0=unlimited"),
        ("target_width", int, 518, "Resized width; must be divisible by 14"),
        ("camera_ratio", float, 0, "Percentage of selected views with K+pose"),
        ("depth_ratio", float, 0, "Percentage of selected views with depth"),
        ("pose_to_m", float, 1, "Multiplier converting stored translations to meters"),
        ("depth_to_m", float, 1, "Multiplier after reading depth / PNG divisor"),
        ("depth_png_scale", float, None, "Required divisor when reading PNG depth"),
        ("z_far", float, None, "Input/diagnostic depth upper limit in meters"),
    ]:
        new(name, type=kind, default=default, help=help_text)

    new("frames", type=int, nargs="+",
        help="Exact source-list positions; overrides start/end/stride/max_frames")
    new("camera_indices", type=int, nargs="*",
        help="Exact selected-window prior indices; overrides camera_ratio")
    new("depth_indices", type=int, nargs="*",
        help="Exact selected-window prior indices; overrides depth_ratio")
    new("pose_is_metric", action="store_true",
        help="Declare supplied pose evidence metric; does not create a prior")
    new("depth_is_metric", action="store_true",
        help="Declare supplied depth evidence metric; does not create a prior")

    for name, default, help_text in [
        ("rgb_glob", "*_rgb.png", "RGB glob relative to scene_dir"),
        ("rgb_suffix", "_rgb.png", "Suffix removed to obtain frame stem"),
        ("camera_template", "{stem}_cam.npz", "Camera filename template"),
        ("depth_template", "{stem}_depth.npy", "Depth filename template"),
        ("mask_template", "{stem}_mask.npy", "Optional validity-mask template"),
        ("pose_key", "camera_pose", "Pose array key in camera NPZ"),
        ("intrinsics_key", "camera_intrinsics", "Intrinsics array key in camera NPZ"),
    ]:
        new(name, default=default, help=help_text)

    v = p.add_argument_group("Export / replay / viewer")
    v.add_argument("--pred_space", choices=["auto", "raw", "metric"], default="auto",
                   help="Saved prediction to select; auto prefers metric")
    v.add_argument("--assets_dir", help="Asset output directory override")
    v.add_argument("--no_gt", action="store_true",
                   help="Do not load/export GT; use for images-only datasets")
    v.add_argument("--no_export", action="store_true",
                   help="Skip depth/RGB/trajectory assets; keep numerical outputs")
    v.add_argument("--view_source", choices=["pred", "gt"], default="pred",
                   help="Geometry used by viewer, measurement and PLY/GLB")
    v.add_argument("--use_point_map", action="store_true",
                   help="Use point head instead of depth unprojection")
    v.add_argument(
        "--display_mask_dir",
        help=(
            "Directory containing per-frame display masks. "
            "Every selected frame must have a mask."
        ),
    )
    v.add_argument(
        "--display_mask_template",
        default="{stem}_mask.npy",
        help="Display-mask filename template; positive values are valid",
    )
    v.add_argument(
        "--display_mask_resize",
        action="store_true",
        help=(
            "Allow nearest-neighbor resizing of full-image-aligned "
            "display masks to the processed RGB grid"
        ),
    )
    for name, kind, default, help_text in [
        ("max_points", int, 0, "Display/export point cap; 0=unlimited"),
        ("conf_percentile", float, 0, "Drop this lowest confidence percentile"),
        ("seed", int, 4242, "Display subsampling seed; does not generate pose noise"),
        ("depth_vmin", float, None, "Fixed depth visualization minimum"),
        ("depth_vmax", float, None, "Fixed depth visualization maximum"),
        ("point_size_ratio", float, 0.0005, "Point size divided by display radius"),
        ("camera_size_ratio", float, 0.02, "Frustum size divided by display radius"),
        ("port", int, 8080, "Viser port"),
        ("capture_width", int, 1600, "Screenshot width"),
        ("capture_height", int, 900, "Screenshot height"),
    ]:
        v.add_argument("--" + name, type=kind, default=default, help=help_text)
    for name, help_text in [
        ("mask_black_bg", "Display-only black-background filtering"),
        ("mask_white_bg", "Display-only white-background filtering"),
        ("save_ply", "Export displayed-source cloud as PLY"),
        ("save_glb", "Export displayed-source point cloud as GLB"),
        ("serve", "Start the web viewer after export"),
    ]:
        v.add_argument("--" + name, action="store_true", help=help_text)
    v.add_argument("--host", default="127.0.0.1", help="Viser listening address")
    v.add_argument("--viewpoint_json", help="Restore screenshot camera pose")
    v.add_argument("--measure", type=int, nargs=6, action="append", default=[],
                   metavar=("FA", "UA", "VA", "FB", "UB", "VB"),
                   help="Annotate a pixel pair; repeat to add more pairs")
    v.add_argument("--distance_unit", choices=["m", "cm", "mm"], default="m",
                   help="Distance display unit for already-metric geometry")
    return p


def main():
    parser = make_parser()
    args = parser.parse_args()
    explicit = {x.split("=", 1)[0] for x in sys.argv[1:] if x.startswith("--")}
    if args.dataset:
        for key, value in DATASET_PRESETS[args.dataset].items():
            if f"--{key}" not in explicit:
                setattr(args, key, value)
    replay = bool(args.saved_run or args.view_npz)
    if replay and explicit & parser.forward_flags:
        parser.error(
            "Replay cannot change inference inputs/options: "
            + ", ".join(sorted(explicit & parser.forward_flags))
            + ". Start a new run without --saved_run/--view_npz."
        )
    if not 0 <= args.conf_percentile < 100 or args.max_points < 0:
        parser.error("Require 0<=conf_percentile<100 and max_points>=0")
    if not 0.00005 <= args.point_size_ratio <= 0.005:
        parser.error("point_size_ratio must be in [0.00005,0.005]")
    if not 0.002 <= args.camera_size_ratio <= 0.15:
        parser.error("camera_size_ratio must be in [0.002,0.15]")
    if not all(
        np.isfinite(x) and 0 <= x <= 100
        for x in (args.camera_ratio, args.depth_ratio)
    ):
        parser.error("Prior ratios must be finite percentages in [0,100]")

    for name in ("pose_to_m", "depth_to_m"):
        value = getattr(args, name)
        if not np.isfinite(value) or value <= 0:
            parser.error(f"{name} must be finite and positive")

    if args.z_far is not None:
        if not np.isfinite(args.z_far) or args.z_far <= 0:
            parser.error("z_far must be finite and positive")

    if args.depth_png_scale is not None:
        if (
            not np.isfinite(args.depth_png_scale)
            or args.depth_png_scale <= 0
        ):
            parser.error("depth_png_scale must be finite and positive")

    if (
        args.num_iterations < 1
        or args.capture_width < 1
        or args.capture_height < 1
    ):
        parser.error("Iteration count and capture dimensions must be positive")
    if args.no_gt and args.view_source == "gt":
        parser.error("--view_source gt is incompatible with --no_gt")

    if args.inspect:
        if not args.scene_dir:
            parser.error("--inspect requires --scene_dir")
        inspect_scene(args)
        return

    supplied = target = None
    meta = {}
    if args.view_npz:
        if args.pred_space != "auto":
            parser.error("--view_npz already selects a file; omit --pred_space")
        prediction_path = Path(args.view_npz).resolve()
        run = prediction_path.parent
    else:
        if args.saved_run:
            run = Path(args.saved_run).resolve()
        else:
            if not all((args.scene_dir, args.checkpoint, args.out_dir)):
                parser.error("New inference needs scene_dir/checkpoint/out_dir")
            requests_depth_prior = (
                bool(args.depth_indices)
                if args.depth_indices is not None
                else args.depth_ratio > 0
            )
            reads_depth = requests_depth_prior or not args.no_gt
            if args.z_far is None and reads_depth:
                parser.error(
                    "--z_far is required whenever depth is read (prior or GT), matching "
                    "the evaluator's per-dataset limit (paper Table 7): TartanAir-V2 500, "
                    "VKITTI2 655, TUM 10, C3VD 0.15. Image-only scenes without any depth "
                    "files: --no_gt --depth_ratio 0."
                )
            if not torch.cuda.is_available():
                raise RuntimeError("CUDA is required for new inference")
            if args.model == "omnivggt":
                if not args.omni_root:
                    parser.error("--model omnivggt requires --omni_root")
                unused = explicit & {"--prc", "--scale", "--num_iterations"}
                if unused:
                    parser.error(f"VPGGT-only options given to OmniVGGT: {unused}")
                args.omni_root = str(Path(args.omni_root).resolve())
            args.scene_dir = str(Path(args.scene_dir).resolve())
            args.checkpoint = str(Path(args.checkpoint).resolve())
            if args.camera_prior_npz:
                args.camera_prior_npz = str(Path(args.camera_prior_npz).resolve())
            run = Path(args.out_dir).resolve()
            if run.exists() and any(run.iterdir()):
                raise RuntimeError(f"Refusing to overwrite nonempty run: {run}")
            run.mkdir(parents=True, exist_ok=True)
            write_json(run / "run.json", {
                "arguments": vars(args), "status": "running"
            })
            try:
                if args.model == "vpggt":
                    run_inference(args, run)
                else:
                    infer_omni(args, run)
            except Exception as error:
                failed = json.loads((run / "run.json").read_text())
                failed.update(status="failed", failure_reason=repr(error))
                write_json(run / "run.json", failed)
                raise
            meta = json.loads((run / "run.json").read_text())
            meta.update({
                "entrypoint_sha256": file_sha256(__file__),
                "torch_version": torch.__version__,
                "torch_cuda_version": torch.version.cuda,
                "model": args.model,
                "status": "inference_complete",
            })
            write_json(run / "run.json", meta)

        meta = json.loads((run / "run.json").read_text())
        supplied = read_npz(run / "inputs.npz")
        expected_hash = meta.get("input_sha256")
        if expected_hash and arrays_sha256(supplied) != expected_hash:
            raise RuntimeError("Saved input snapshot hash mismatch")
        prediction_path = choose_prediction_file(run, args.pred_space)

    pred = prepare_prediction(read_npz(prediction_path))
    if supplied is not None:
        np.testing.assert_array_equal(
            supplied["frame_stems"], pred["frame_stems"]
        )
        np.testing.assert_allclose(
            supplied["images"], pred["images"], rtol=0, atol=1e-7
        )
        if not args.no_gt:
            target = load_frozen_targets(run, meta, supplied, pred, parser)

    if args.view_source == "gt" and target is None:
        raise ValueError(
            "GT reconstruction needs --saved_run with targets, not a lone NPZ."
        )
    if args.view_source == "gt" and args.use_point_map:
        raise ValueError("GT reconstruction uses GT depth unprojection")

    print("MODE:", "REPLAY: no model loaded" if replay else "NEW INFERENCE")
    print("Prediction file:", prediction_path)
    print("Frames:", len(pred["images"]))
    print("Frame stems:", pred["frame_stems"].tolist())
    if supplied is not None:
        print("Source positions:", supplied["source_positions"].tolist())
        print("Camera prior indices:", supplied["camera_prior_index"].tolist())
        print("Depth prior indices:", supplied["depth_prior_index"].tolist())
    print("Units / already metric:",
          pred["units"].item(), pred["metric_applied"].item())
    print("Point budget:", "unlimited" if args.max_points == 0 else args.max_points)

    assets = (
        Path(args.assets_dir).resolve() if args.assets_dir
        else run / "assets" / prediction_path.stem
    )
    assets.mkdir(parents=True, exist_ok=True)
    if not args.no_export:
        export_assets(pred, supplied, target, args, assets)
    write_json(assets / "export_settings.json", {
        "prediction_file": str(prediction_path),
        "arguments": vars(args),
        "numerical_predictions_modified": False,
        "note": "Demo diagnostics are not the established benchmark evaluator.",
    })

    shown = pred
    if args.view_source == "gt":
        shown = make_gt_prediction(target)
        shown["frame_stems"] = target["frame_stems"]
    if args.use_point_map and "world_points" not in shown:
        raise ValueError("Point-head output is unavailable")

    if args.serve or args.measure or args.save_ply or args.save_glb:
        session = assets / f"{args.view_source}_view_{time.time_ns()}"
        session.mkdir()
        measurements = [
            make_measurement(shown, pair, args) for pair in args.measure
        ]
        write_json(session / "measurements.json", measurements)
        write_json(session / "view_settings.json", vars(args))
        if args.save_ply or args.save_glb:
            export_cloud(shown, args, session)
        print("View/measurement output:", session)
        if args.serve:
            viewer(shown, args, session, measurements)

    print("Assets:", assets)


if __name__ == "__main__":
    main()
