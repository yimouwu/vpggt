#!/usr/bin/env python3
import argparse
import gc
import hashlib
import json
import re
import time
from pathlib import Path

import numpy as np
import torch
from PIL import Image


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
        d = np.load(depth_path, allow_pickle=False)
        good = np.isfinite(d) & (d > 0)
        print("Depth file:", depth_path)
        print("Depth shape/dtype:", d.shape, d.dtype)
        if good.any():
            print("Positive-depth percentiles:",
                  np.percentile(d[good], [1, 50, 99]))
    print("This inspection does NOT infer units or pose convention.")


def load_scene(args):
    paths = list_images(args)
    end = len(paths) if args.end is None else args.end
    if not 0 <= args.start < end <= len(paths):
        raise ValueError("--start/--end must define a valid half-open range")
    if args.stride < 1 or args.max_frames < 1:
        raise ValueError("stride and max_frames must be positive")

    positions = list(range(args.start, end, args.stride))
    positions = positions[:args.max_frames]
    selected = [paths[i] for i in positions]
    stems = [stem_of(p, args) for p in selected]
    S = len(selected)

    n_cam = int(round(S * args.camera_ratio / 100.0))
    n_dep = int(round(S * args.depth_ratio / 100.0))
    camera_indices = list(range(n_cam))
    depth_indices = list(range(n_dep))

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

    for j, (path, stem) in enumerate(zip(selected, stems)):
        with Image.open(path) as image:
            image = image.convert("RGB")
            if image.size != (W0, H0):
                raise ValueError("Mixed source resolutions need an explicit loader")
            resized = image.resize((W, H), Image.Resampling.BICUBIC)
            rgb_list.append(
                np.asarray(resized, dtype=np.float32).transpose(2, 0, 1) / 255.0
            )

        if j < n_cam:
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

        if j < n_dep:
            depth_path = related_path(args, args.depth_template, stem)
            d = np.asarray(
                np.load(depth_path, allow_pickle=False), dtype=np.float32
            ).squeeze()
            if d.shape != (H0, W0):
                raise ValueError(f"Depth/RGB shape mismatch: {depth_path}")
            d = d * args.depth_to_m
            valid = np.isfinite(d) & (d > 0)
            mask_path = related_path(args, args.mask_template, stem)
            if mask_path.exists():
                m = np.load(mask_path, allow_pickle=False).squeeze()
                if m.shape != d.shape:
                    raise ValueError(f"Mask/depth shape mismatch: {mask_path}")
                valid &= m > 0
            if args.z_far is not None:
                valid &= d < args.z_far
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
            packed[key] = value.cpu().numpy()[0]

    packed["extrinsic"] = E.detach().float().cpu().numpy()[0]
    packed["intrinsic"] = K.detach().float().cpu().numpy()[0]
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
                num_iterations=4,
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
            converted = model.to_metric(original)  # exactly once
            final = pack_predictions(converted, True, meta["frame_stems"])
            np.savez_compressed(out / "predictions_metric.npz", **final)
            s = float(factor.reshape(-1)[0])
            np.testing.assert_allclose(
                final["depth"], raw["depth"] * s, rtol=2e-5, atol=1e-7
            )
            meta["metric_scaling_factor"] = s
            meta["scale_prior_valid"] = (
                original["scale_prior_valid"].detach().cpu().tolist()
            )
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


def visual_selection(pred, args):
    points, colors, confidence, valid, frame_ids = make_cloud(
        pred, args.use_point_map
    )
    if args.mask_black_bg:
        valid &= colors.astype(np.int32).sum(-1) >= 16
    if args.mask_white_bg:
        valid &= ~(colors > 240).all(-1)
    candidates = np.flatnonzero(valid)
    if not len(candidates):
        raise RuntimeError("No valid points for visualization")
    all_conf = confidence[candidates].copy()
    if len(candidates) > args.max_points:
        rng = np.random.default_rng(args.seed)
        candidates = np.sort(
            rng.choice(candidates, args.max_points, replace=False)
        )
    return (
        points[candidates], colors[candidates], confidence[candidates],
        frame_ids[candidates], all_conf,
    )


def save_assets(pred, args, out):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.colors import Normalize

    plt.rcParams.update({"pdf.fonttype": 42, "font.size": 10})
    for name in ("rgb", "depth_float", "depth_png", "depth_pdf", "cameras"):
        (out / name).mkdir(parents=True, exist_ok=True)

    depths = pred["depth"][..., 0]
    finite = np.isfinite(depths) & (depths > 0)
    if not finite.any():
        raise RuntimeError("No finite positive depth")
    automatic = np.percentile(depths[finite], [1, 99])
    lo = float(automatic[0] if args.depth_vmin is None else args.depth_vmin)
    hi = float(automatic[1] if args.depth_vmax is None else args.depth_vmax)
    if hi <= lo:
        raise ValueError("depth_vmax must exceed depth_vmin")

    norm = Normalize(lo, hi, clip=True)
    cmap = plt.get_cmap("viridis")
    units = str(np.asarray(pred["units"]).item())
    names = pred.get(
        "frame_stems",
        np.asarray([f"frame-{i:06d}" for i in range(len(depths))]),
    )
    C = c2w_from_predictions(pred)

    for i, name in enumerate(names):
        name = str(name)
        rgb = np.rint(
            np.clip(pred["images"][i].transpose(1, 2, 0), 0, 1) * 255
        ).astype(np.uint8)
        Image.fromarray(rgb).save(out / "rgb" / f"{name}.png")

        d = depths[i].astype(np.float32)
        np.save(out / "depth_float" / f"{name}.npy", d)
        color = np.rint(cmap(norm(np.nan_to_num(d, nan=lo)))[..., :3] * 255)
        color = color.astype(np.uint8)
        color[~finite[i]] = 0
        Image.fromarray(color).save(out / "depth_png" / f"{name}.png")

        fig, ax = plt.subplots(figsize=(5.1, 3.5))
        im = ax.imshow(np.ma.masked_where(~finite[i], d), cmap=cmap, norm=norm)
        ax.set_axis_off()
        fig.colorbar(im, ax=ax, fraction=0.045, pad=0.02,
                     label=f"Depth ({units})")
        fig.savefig(out / "depth_pdf" / f"{name}.pdf",
                    bbox_inches="tight", dpi=300)
        plt.close(fig)

        np.savetxt(out / "cameras" / f"{name}_c2w.txt", C[i], fmt="%.9g")
        np.savetxt(out / "cameras" / f"{name}_K.txt",
                   pred["intrinsic"][i], fmt="%.9g")

    write_json(out / "depth_display.json", {
        "vmin": lo, "vmax": hi, "units": units,
        "colormap": "viridis",
        "note": "Display clipping only; numerical predictions are unchanged.",
    })

    fig = plt.figure(figsize=(5, 4))
    ax = fig.add_subplot(111, projection="3d")
    centers = C[:, :3, 3]
    ax.plot(*centers.T, "-o", markersize=3)
    center = centers.mean(0)
    radius = max(float(np.ptp(centers, axis=0).max()) / 2, 1e-4)
    ax.set_xlim(center[0] - radius, center[0] + radius)
    ax.set_ylim(center[1] - radius, center[1] + radius)
    ax.set_zlim(center[2] - radius, center[2] + radius)
    ax.set_box_aspect((1, 1, 1))
    ax.set_xlabel(f"X ({units})")
    ax.set_ylabel(f"Y ({units})")
    ax.set_zlabel(f"Z ({units})")
    fig.savefig(out / "trajectory_pred.pdf", bbox_inches="tight")
    fig.savefig(out / "trajectory_pred.png", dpi=300, bbox_inches="tight")
    plt.close(fig)

    xyz, rgb, conf, _, all_conf = visual_selection(pred, args)
    keep = conf >= np.percentile(all_conf, args.conf_percentile)
    write_ply(out / "cloud_vis.ply", xyz[keep], rgb[keep])
    if args.save_glb:
        import trimesh
        scene = trimesh.Scene(trimesh.PointCloud(xyz[keep], colors=rgb[keep]))
        scene.export(str(out / "cloud_vis.glb"))

    write_json(out / "cloud_display.json", {
        "geometry": "point_head" if args.use_point_map else "depth_unprojection",
        "confidence_drop_percentile": args.conf_percentile,
        "max_points": args.max_points,
        "seed": args.seed,
        "mask_black_bg": args.mask_black_bg,
        "mask_white_bg": args.mask_white_bg,
        "exported_points": int(keep.sum()),
        "note": "These filters are for visualization, not quantitative scoring.",
    })


def serve(pred, args, out):
    import viser
    import viser.transforms as vtf

    xyz, rgb, confidence, frame_ids, all_conf = visual_selection(pred, args)
    center = np.median(xyz, axis=0)
    xyz = xyz - center
    radius = max(float(np.percentile(np.linalg.norm(xyz, axis=1), 90)), 1e-4)
    C = c2w_from_predictions(pred).copy()
    C[:, :3, 3] -= center
    S, _, H, W = pred["images"].shape

    server = viser.ViserServer(host=args.host, port=args.port)
    drop = server.gui.add_slider(
        "Drop low confidence (%)", min=0, max=99.9,
        step=0.1, initial_value=args.conf_percentile,
    )
    frame_selector = server.gui.add_dropdown(
        "Frames", options=["All"] + [str(i) for i in range(S)],
        initial_value="All",
    )
    cameras_visible = server.gui.add_checkbox("Show cameras", initial_value=True)
    save_button = server.gui.add_button("Save screenshot PNG")
    reset_button = server.gui.add_button("Reset viewpoint")

    initial = confidence >= np.percentile(all_conf, drop.value)
    cloud = server.scene.add_point_cloud(
        "/prediction",
        points=xyz[initial], colors=rgb[initial],
        point_size=radius / 700, point_shape="circle",
    )

    frustums = []
    for i in range(S):
        transform = vtf.SE3.from_matrix(C[i])
        K = pred["intrinsic"][i]
        fov = float(2 * np.arctan(H / (2 * K[1, 1])))
        aspect = float(W * K[1, 1] / (H * K[0, 0]))
        image = np.rint(
            np.clip(pred["images"][i].transpose(1, 2, 0), 0, 1) * 255
        ).astype(np.uint8)
        frustum = server.scene.add_camera_frustum(
            f"/cameras/{i}", fov=fov, aspect=aspect,
            scale=radius * 0.055, image=image,
            wxyz=transform.rotation().wxyz,
            position=transform.translation(),
        )
        frustums.append(frustum)

    def reset_client(client):
        client.camera.up_direction = (0.0, -1.0, 0.0)
        client.camera.position = (radius, -0.7 * radius, -2.0 * radius)
        client.camera.look_at = (0.0, 0.0, 0.0)

    @server.on_client_connect
    def on_connect(client):
        reset_client(client)

    @reset_button.on_click
    def on_reset(event):
        if event.client is not None:
            reset_client(event.client)

    def update_cloud():
        keep = confidence >= np.percentile(all_conf, drop.value)
        if frame_selector.value != "All":
            keep &= frame_ids == int(frame_selector.value)
        cloud.points = xyz[keep]
        cloud.colors = rgb[keep]

    @drop.on_update
    def on_drop(_):
        update_cloud()

    @frame_selector.on_update
    def on_frame(_):
        update_cloud()

    @cameras_visible.on_update
    def on_cameras(_):
        for frustum in frustums:
            frustum.visible = cameras_visible.value

    @save_button.on_click
    def on_save(event):
        client = event.client
        if client is None:
            return
        render = getattr(client, "get_render", None)
        if render is None:
            render = client.camera.get_render
        image = render(
            height=args.capture_height,
            width=args.capture_width,
            transport_format="png",
        )
        folder = out / "screenshots"
        folder.mkdir(exist_ok=True)
        stem = f"view_{time.time_ns()}"
        Image.fromarray(image).save(folder / f"{stem}.png")
        write_json(folder / f"{stem}.json", {
            "camera_position": np.asarray(client.camera.position).tolist(),
            "camera_wxyz": np.asarray(client.camera.wxyz).tolist(),
            "fov": float(client.camera.fov),
            "display_center_subtracted": center.tolist(),
            "confidence_drop_percentile": drop.value,
            "frames": frame_selector.value,
            "cameras_visible": cameras_visible.value,
            "render_size": [args.capture_width, args.capture_height],
        })
        print("Saved:", folder / f"{stem}.png", flush=True)

    print(f"Viewer: http://127.0.0.1:{args.port}", flush=True)
    print("Model GPU memory has been released. Ctrl+C stops the viewer.", flush=True)
    try:
        while True:
            time.sleep(0.5)
    except KeyboardInterrupt:
        pass


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--scene_dir")
    p.add_argument("--checkpoint")
    p.add_argument("--out_dir")
    p.add_argument("--inspect", action="store_true")
    p.add_argument("--view_npz")
    p.add_argument("--prc", choices=["on", "off"])
    p.add_argument("--scale", choices=["auto", "on", "off"], default="auto")
    p.add_argument("--amp", choices=["off", "bf16"], default="off")

    p.add_argument("--start", type=int, default=0)
    p.add_argument("--end", type=int)
    p.add_argument("--stride", type=int, default=3)
    p.add_argument("--max_frames", type=int, default=10)
    p.add_argument("--target_width", type=int, default=518)
    p.add_argument("--camera_ratio", type=float, default=0)
    p.add_argument("--depth_ratio", type=float, default=0)

    p.add_argument("--rgb_glob", default="*_rgb.png")
    p.add_argument("--rgb_suffix", default="_rgb.png")
    p.add_argument("--camera_template", default="{stem}_cam.npz")
    p.add_argument("--depth_template", default="{stem}_depth.npy")
    p.add_argument("--mask_template", default="{stem}_mask.npy")
    p.add_argument("--pose_key", default="camera_pose")
    p.add_argument("--intrinsics_key", default="camera_intrinsics")
    p.add_argument("--pose_convention", choices=["c2w", "w2c"], default="c2w")
    p.add_argument("--pose_to_m", type=float, default=1.0)
    p.add_argument("--depth_to_m", type=float, default=1.0)
    p.add_argument("--pose_is_metric", action="store_true")
    p.add_argument("--depth_is_metric", action="store_true")
    p.add_argument("--camera_prior_npz")
    p.add_argument("--z_far", type=float)

    p.add_argument("--depth_vmin", type=float)
    p.add_argument("--depth_vmax", type=float)
    p.add_argument("--conf_percentile", type=float, default=20.0)
    p.add_argument("--max_points", type=int, default=300000)
    p.add_argument("--seed", type=int, default=4242)
    p.add_argument("--use_point_map", action="store_true")
    p.add_argument("--mask_black_bg", action="store_true")
    p.add_argument("--mask_white_bg", action="store_true")
    p.add_argument("--save_glb", action="store_true")
    p.add_argument("--serve", action="store_true")
    p.add_argument("--host", default="127.0.0.1")
    p.add_argument("--port", type=int, default=8080)
    p.add_argument("--capture_width", type=int, default=1280)
    p.add_argument("--capture_height", type=int, default=720)
    return p.parse_args()


def main():
    args = parse_args()
    if not 0 <= args.camera_ratio <= 100 or not 0 <= args.depth_ratio <= 100:
        raise ValueError("Ratios are percentages in [0,100], not fractions")
    if not 0 <= args.conf_percentile < 100 or args.max_points < 1:
        raise ValueError("Invalid visualization settings")
    if args.pose_to_m <= 0 or args.depth_to_m <= 0:
        raise ValueError("Unit multipliers must be positive")

    if args.inspect:
        if not args.scene_dir:
            raise ValueError("--inspect requires --scene_dir")
        inspect_scene(args)
        return

    if args.view_npz:
        with np.load(args.view_npz, allow_pickle=False) as z:
            predictions = {key: z[key] for key in z.files}
        out = Path(args.out_dir) if args.out_dir else Path(args.view_npz).parent
        out.mkdir(parents=True, exist_ok=True)
        save_assets(predictions, args, out)
        if args.serve:
            serve(predictions, args, out)
        return

    if not all((args.scene_dir, args.checkpoint, args.out_dir, args.prc)):
        raise ValueError(
            "Inference requires --scene_dir, --checkpoint, --out_dir and --prc"
        )
    if not torch.cuda.is_available():
        raise RuntimeError("This inference entry point requires CUDA")

    out = Path(args.out_dir)
    if out.exists() and any(out.iterdir()):
        raise RuntimeError(f"Use a new output directory; refusing to overwrite {out}")
    out.mkdir(parents=True, exist_ok=True)

    predictions = run_inference(args, out)
    save_assets(predictions, args, out)
    print("Saved numerical predictions and paper assets to:", out, flush=True)
    if args.serve:
        serve(predictions, args, out)


if __name__ == "__main__":
    main()