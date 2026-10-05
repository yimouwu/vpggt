#!/usr/bin/env python3
import argparse
import copy
import gc
import inspect
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
from PIL import Image

# Reuse the processed-scene loader that already runs successfully.
import inference_paper as base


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
            result[key] = value.cpu().numpy()[0]

    result["extrinsic"] = E.detach().float().cpu().numpy()[0]
    result["intrinsic"] = K.detach().float().cpu().numpy()[0]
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

    tensors, inputs, meta = base.load_scene(args)
    np.savez_compressed(out / "inputs.npz", **inputs)

    model = OmniVGGT()
    state = base.load_state_dict(args.checkpoint)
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
        "checkpoint_sha256": base.file_sha256(args.checkpoint),
        "inference_seconds": elapsed,
        "metric_applied": False,
    })
    base.write_json(out / "run.json", meta)

    del model, prediction, images, E, K, D, M
    gc.collect()
    torch.cuda.empty_cache()
    return packed


def load_targets(loader_args, supplied, prediction):
    # Separate, post-inference target load. Never sent to the model.
    target_args = copy.copy(loader_args)
    target_args.camera_ratio = 100.0
    target_args.depth_ratio = 100.0
    target_args.camera_prior_npz = None

    _, target, _ = base.load_scene(target_args)

    np.testing.assert_array_equal(
        target["frame_stems"], supplied["frame_stems"]
    )
    np.testing.assert_allclose(
        target["images"], supplied["images"], rtol=0, atol=0
    )
    np.testing.assert_allclose(
        target["images"], prediction["images"], rtol=0, atol=1e-7
    )
    return target


def equal_axes(ax, arrays):
    points = np.concatenate(arrays, axis=0)
    center = (points.max(0) + points.min(0)) / 2
    radius = max(float(np.ptp(points, axis=0).max()) / 2, 1e-5)
    ax.set_xlim(center[0] - radius, center[0] + radius)
    ax.set_ylim(center[1] - radius, center[1] + radius)
    ax.set_zlim(center[2] - radius, center[2] + radius)
    ax.set_box_aspect((1, 1, 1))


def plot_trajectories(curves, title, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig = plt.figure(figsize=(7.0, 5.5))
    ax = fig.add_subplot(111, projection="3d")
    for label, points, color in curves:
        ax.plot(*points.T, "-o", color=color, markersize=3, label=label)
    equal_axes(ax, [x[1] for x in curves])
    ax.set_xlabel("X (m)")
    ax.set_ylabel("Y (m)")
    ax.set_zlabel("Z (m)")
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


def export_diagnostics(pred, supplied, target, out):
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

    G = base.c2w_from_predictions({
        "extrinsic": target["prior_extrinsic_w2c"]
    })
    P = base.c2w_from_predictions(pred)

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
        Q = base.c2w_from_predictions({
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
    base.write_json(out / "diagnostic.json", report)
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


def viewer(pred, args, out):
    import viser
    import viser.transforms as vtf

    xyz, rgb, confidence, valid, frame_ids = base.make_cloud(
        pred, args.use_point_map
    )
    ids = np.flatnonzero(valid)
    if ids.size == 0:
        raise RuntimeError("No valid points to display")

    # Deterministic priority used only when a display point cap is active.
    priority = np.random.default_rng(args.seed).permutation(ids)
    valid_confidence = confidence[ids]

    center = np.median(xyz[ids], axis=0)
    xyz = xyz - center
    radius = max(
        float(np.percentile(np.linalg.norm(xyz[ids], axis=1), 80)), 1e-4
    )
    C = base.c2w_from_predictions(pred)
    C[:, :3, 3] -= center
    S, _, H, W = pred["images"].shape

    server = viser.ViserServer(host=args.host, port=args.port)
    server.gui.add_markdown(
        f"**Source:** {args.view_source}\n\n"
        f"**Dense grid:** {len(xyz):,} points\n\n"
        f"**Valid:** {len(ids):,}\n\n"
        "**Display only. No masks or subsampling are used for metrics.**"
    )
    status = server.gui.add_markdown("")
    drop = server.gui.add_slider(
        "Drop lowest confidence (%)",
        min=0, max=99, step=1, initial_value=args.conf_percentile,
    )
    select = server.gui.add_dropdown(
        "Point frames", options=["All"] + [str(i) for i in range(S)],
        initial_value="All",
    )
    cap = server.gui.add_checkbox(
        f"Limit display to {args.max_points:,} points",
        initial_value=args.max_points > 0,
    )
    size = server.gui.add_slider(
        "Point size / scene radius",
        min=0.00005, max=0.005, step=0.00005, initial_value=0.0005,
    )
    frustum_size = server.gui.add_slider(
        "Camera size / scene radius",
        min=0.002, max=0.15, step=0.002, initial_value=0.02,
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

    options = {}
    if "precision" in inspect.signature(server.scene.add_point_cloud).parameters:
        options["precision"] = "float32"
    cloud = server.scene.add_point_cloud(
        "/cloud",
        points=xyz[ids[:1]], colors=rgb[ids[:1]],
        point_size=radius * size.value, point_shape="circle", **options,
    )

    def update():
        threshold = np.percentile(valid_confidence, drop.value)
        keep = confidence[priority] >= threshold
        if select.value != "All":
            keep &= frame_ids[priority] == int(select.value)
        picked = priority[keep]
        eligible = len(picked)
        if cap.value and args.max_points > 0:
            picked = picked[:args.max_points]
        cloud.points = xyz[picked]
        cloud.colors = rgb[picked]
        status.content = (
            f"After confidence/frame filter: **{eligible:,}**\n\n"
            f"Actually displayed: **{len(picked):,}**"
        )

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
        image = render(height=900, width=1600, transport_format="png")
        folder = out / "screenshots"
        folder.mkdir(exist_ok=True)
        name = str(time.time_ns())
        Image.fromarray(image).save(folder / f"{name}.png")
        base.write_json(folder / f"{name}.json", {
            "source": args.view_source,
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

    update()
    print(f"Viewer: http://127.0.0.1:{args.port}", flush=True)
    try:
        while True:
            time.sleep(0.5)
    except KeyboardInterrupt:
        pass


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--saved_run")
    p.add_argument("--model", choices=["vpggt", "omnivggt"], default="vpggt")
    p.add_argument("--omni_root")
    p.add_argument("--scene_dir")
    p.add_argument("--checkpoint")
    p.add_argument("--out_dir")
    p.add_argument("--prc", choices=["on", "off"], default="on")
    p.add_argument("--scale", choices=["auto", "on", "off"], default="auto")
    p.add_argument("--amp", choices=["off", "bf16"], default="off")

    p.add_argument("--start", type=int, default=0)
    p.add_argument("--end", type=int)
    p.add_argument("--stride", type=int, default=3)
    p.add_argument("--max_frames", type=int, default=10)
    p.add_argument("--target_width", type=int, default=518)
    p.add_argument("--camera_ratio", type=float, default=0)
    p.add_argument("--depth_ratio", type=float, default=0)
    p.add_argument("--pose_is_metric", action="store_true")
    p.add_argument("--depth_is_metric", action="store_true")
    p.add_argument("--pose_to_m", type=float, default=1)
    p.add_argument("--depth_to_m", type=float, default=1)
    p.add_argument("--z_far", type=float)
    p.add_argument("--camera_prior_npz")

    p.add_argument("--rgb_glob", default="*_rgb.png")
    p.add_argument("--rgb_suffix", default="_rgb.png")
    p.add_argument("--camera_template", default="{stem}_cam.npz")
    p.add_argument("--depth_template", default="{stem}_depth.npy")
    p.add_argument("--mask_template", default="{stem}_mask.npy")
    p.add_argument("--pose_key", default="camera_pose")
    p.add_argument("--intrinsics_key", default="camera_intrinsics")
    p.add_argument("--pose_convention", choices=["c2w", "w2c"], default="c2w")

    p.add_argument("--serve", action="store_true")
    p.add_argument("--view_source", choices=["pred", "gt"], default="pred")
    p.add_argument("--use_point_map", action="store_true")
    p.add_argument("--max_points", type=int, default=2000000)
    p.add_argument("--conf_percentile", type=float, default=0)
    p.add_argument("--seed", type=int, default=4242)
    p.add_argument("--port", type=int, default=8080)
    p.add_argument("--host", default="127.0.0.1")
    return p.parse_args()


def main():
    args = parse_args()
    if not 0 <= args.conf_percentile <= 99 or args.max_points < 0:
        raise ValueError("Invalid display settings")
    if not 0 <= args.camera_ratio <= 100 or not 0 <= args.depth_ratio <= 100:
        raise ValueError("Ratios must be percentages in [0,100]")

    if args.saved_run:
        run = Path(args.saved_run)
        metadata = json.loads((run / "run.json").read_text())
        loader_args = argparse.Namespace(**metadata["arguments"])
        supplied = read_npz(run / "inputs.npz")
        metric_path = run / "predictions_metric.npz"
        pred = read_npz(
            metric_path if metric_path.exists() else run / "predictions_raw.npz"
        )
    else:
        if not args.scene_dir or not args.checkpoint or not args.out_dir:
            raise ValueError("New inference requires scene_dir/checkpoint/out_dir")
        if not torch.cuda.is_available():
            raise RuntimeError("CUDA required for inference")
        run = Path(args.out_dir)
        if run.exists() and any(run.iterdir()):
            raise RuntimeError("Use a new output directory")
        run.mkdir(parents=True, exist_ok=True)
        loader_args = args

        if args.model == "vpggt":
            pred = base.run_inference(args, run)
        else:
            if not args.omni_root:
                raise ValueError("--model omnivggt requires --omni_root")
            pred = infer_omni(args, run)
        supplied = read_npz(run / "inputs.npz")

    target = load_targets(loader_args, supplied, pred)
    diagnostic_dir = run / "diagnostics"
    export_diagnostics(pred, supplied, target, diagnostic_dir)

    if args.serve:
        shown = pred if args.view_source == "pred" else make_gt_prediction(target)
        if args.view_source == "gt" and args.use_point_map:
            raise ValueError("GT viewer supports depth unprojection, not point head")
        viewer(shown, args, diagnostic_dir)


if __name__ == "__main__":
    main()