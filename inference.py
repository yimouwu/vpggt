#!/usr/bin/env python3
"""
Unified VPGGT inference, numerical export and replay.

Input layouts
-------------
1. Processed:
   *_rgb.png, *_cam.npz, *_depth.npy, optional explicit *_mask.npy

2. Folder example:
   images/<stem>.png
   cameras/<stem>.txt or .npz
   depths/<stem>.npy or .png
   masks/<stem>.npy or .png

External masks are NEVER searched unless --mask_dir is supplied.
Masks use positive=valid and must match the original RGB grid.

--mask_dir defines validity for depth inputs and downstream products.
--mask_rgb_input additionally zeroes invalid RGB before model inference.
During replay a supplied --mask_dir only adds an output validity mask.

PyTorch, Matplotlib and Viser are imported only by the paths that need them.
"""
import argparse
import gc
import hashlib
import inspect
import json
import re
import sys
import threading
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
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

IMAGE_SUFFIXES = {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff", ".webp"}


# ----------------------------------------------------------------------
# General utilities
# ----------------------------------------------------------------------

def write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(value, indent=2, ensure_ascii=False, default=str),
        encoding="utf-8",
    )


def read_npz(path):
    with np.load(path, allow_pickle=False) as z:
        return {key: z[key] for key in z.files}


def write_npz(path, **arrays):
    path = Path(path)
    temporary = path.with_name(f".{path.name}.{time.time_ns()}.tmp")
    try:
        with temporary.open("xb") as stream:
            np.savez_compressed(stream, **arrays)
        temporary.replace(path)
    finally:
        if temporary.exists():
            temporary.unlink()


def file_sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def arrays_sha256(arrays):
    digest = hashlib.sha256()
    for name in sorted(arrays):
        array = np.ascontiguousarray(arrays[name])
        digest.update(name.encode())
        digest.update(str(array.dtype).encode())
        digest.update(str(array.shape).encode())
        digest.update(array.tobytes())
    return digest.hexdigest()


def natural_key(value):
    return [
        int(part) if part.isdigit() else part.lower()
        for part in re.split(r"(\d+)", str(value))
    ]


def safe_stem(value):
    value = str(value)
    if (
        not value
        or value in {".", ".."}
        or Path(value).name != value
        or "\\" in value
    ):
        raise ValueError(f"Unsafe frame stem: {value!r}")
    return value


def homogeneous(matrix):
    matrix = np.asarray(matrix, dtype=np.float64).copy()
    if matrix.shape == (3, 4):
        matrix = np.vstack((matrix, [0.0, 0.0, 0.0, 1.0]))
    if matrix.shape != (4, 4) or not np.isfinite(matrix).all():
        raise ValueError("Expected a finite 3x4 or 4x4 pose")
    if not np.allclose(matrix[3], [0, 0, 0, 1], atol=1e-5):
        raise ValueError("Invalid homogeneous pose row")
    rotation = matrix[:3, :3]
    if (
        not np.allclose(rotation.T @ rotation, np.eye(3), atol=2e-3)
        or not np.isclose(np.linalg.det(rotation), 1.0, atol=2e-3)
    ):
        raise ValueError("Pose rotation is not SO(3)")
    return matrix


def identity_cameras(count):
    extrinsic = np.tile(np.eye(4, dtype=np.float32)[:3], (count, 1, 1))
    intrinsic = np.tile(np.eye(3, dtype=np.float32), (count, 1, 1))
    return extrinsic, intrinsic


# ----------------------------------------------------------------------
# CLI
# ----------------------------------------------------------------------

def make_parser():
    parser = argparse.ArgumentParser(
        description="VPGGT inference, export and replay",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
        allow_abbrev=False,
    )
    parser.forward_flags = set()

    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--saved_run")
    mode.add_argument("--view_npz")
    mode.add_argument("--inspect", action="store_true")

    group = parser.add_argument_group("New inference / inspection")

    def new(name, *aliases, **kwargs):
        options = ("--" + name,) + aliases
        parser.forward_flags.update(options)
        group.add_argument(*options, dest=name, **kwargs)

    new("scene_dir", help="Processed scene directory")
    new("image_folder", help="Ordinary RGB image directory")
    new("camera_folder", help="Optional per-frame camera TXT/NPZ directory")
    new("depth_folder", help="Optional per-frame depth NPY/PNG directory")
    new("gt_camera_folder", help="Separate clean diagnostic camera directory")
    new("gt_depth_folder", help="Separate diagnostic depth directory")
    new("camera_prior_npz", help="Optional external poses: stems + c2w_m")
    new("checkpoint", default="checkpoints/VPGGT.safetensors")
    new("out_dir", help="Empty/nonexistent run directory; otherwise auto-named")
    new("model", choices=["vpggt", "omnivggt"], default="vpggt")
    new("omni_root")
    new("prc", choices=["on", "off"], default="on")
    new("scale", choices=["auto", "on", "off"], default="auto")
    new("amp", choices=["off", "bf16"], default="off")
    new("dataset", choices=sorted(DATASET_PRESETS))
    new("pose_convention", choices=["c2w", "w2c"], default="c2w")
    new("pose_key", default="camera_pose")
    new("intrinsics_key", default="camera_intrinsics")

    for name, kind, default in [
        ("num_iterations", int, 4),
        ("start", int, 0),
        ("end", int, None),
        ("stride", int, None),
        ("max_frames", int, None),
        ("camera_ratio", float, None),
        ("depth_ratio", float, None),
        ("pose_to_m", float, 1.0),
        ("depth_to_m", float, 1.0),
        ("depth_png_scale", float, None),
        ("z_far", float, None),
    ]:
        new(name, type=kind, default=default)

    new("target_width", "--target_size", type=int, default=518)
    new("frames", type=int, nargs="+")
    new("camera_indices", type=int, nargs="*")
    new("depth_indices", type=int, nargs="*")
    new("pose_is_metric", action="store_true")
    new("depth_is_metric", action="store_true")
    new(
        "mask_rgb_input",
        action="store_true",
        help="Also zero invalid RGB before inference; changes model input",
    )

    for name in (
        "rgb_glob", "rgb_suffix", "camera_template", "depth_template"
    ):
        new(name)

    view = parser.add_argument_group("Diagnostics / export / replay / viewer")
    compare = view.add_mutually_exclusive_group()
    compare.add_argument(
        "--gt_compare",
        choices=["auto", "none", "pose", "depth", "both"],
        default="auto",
        help="auto loads available targets; explicit modes require all views",
    )
    compare.add_argument(
        "--no_gt",
        dest="gt_compare",
        action="store_const",
        const="none",
        help="Compatibility alias for --gt_compare none",
    )

    view.add_argument(
        "--mask_dir",
        help="Explicit mask directory; all selected RGB views require masks",
    )
    view.add_argument(
        "--mask_template",
        help="Optional filename template; otherwise detect standard names",
    )
    view.add_argument("--pred_space", choices=["auto", "raw", "metric"],
                      default="auto")
    view.add_argument("--assets_dir")
    view.add_argument("--no_export", action="store_true")
    view.add_argument("--view_source", choices=["pred", "gt"], default="pred")
    view.add_argument("--use_point_map", action="store_true")

    for name, kind, default in [
        ("max_points", int, 0),
        ("conf_percentile", float, 0.0),
        ("seed", int, 4242),
        ("depth_vmin", float, None),
        ("depth_vmax", float, None),
        ("point_size_ratio", float, 0.0005),
        ("camera_size_ratio", float, 0.02),
        ("port", int, 8080),
        ("capture_width", int, 1600),
        ("capture_height", int, 900),
    ]:
        view.add_argument("--" + name, type=kind, default=default)

    for name in ("save_ply", "save_glb", "serve"):
        view.add_argument("--" + name, action="store_true")

    view.add_argument("--host", default="127.0.0.1")
    view.add_argument("--viewpoint_json")
    view.add_argument("--distance_unit", choices=["m", "cm", "mm"], default="m")
    view.add_argument(
        "--measure", type=int, nargs=6, action="append", default=[],
        metavar=("FA", "UA", "VA", "FB", "UB", "VB"),
    )
    return parser


def validate_args(parser, args, explicit):
    replay = bool(args.saved_run or args.view_npz)
    forbidden = explicit & parser.forward_flags
    if replay and forbidden:
        parser.error(
            "Replay cannot change model inputs: "
            + ", ".join(sorted(forbidden))
        )

    if args.scene_dir and args.image_folder:
        parser.error("Choose --scene_dir OR --image_folder")

    if not replay and args.dataset:
        for name, value in DATASET_PRESETS[args.dataset].items():
            if "--" + name in explicit:
                continue
            if name == "depth_template" and args.image_folder:
                continue
            setattr(args, name, value)

    for name in ("camera_ratio", "depth_ratio"):
        value = getattr(args, name)
        if value is not None and (
            not np.isfinite(value) or not 0 <= value <= 100
        ):
            parser.error(f"{name} must be a finite percentage in [0,100]")

    for name in ("pose_to_m", "depth_to_m", "depth_png_scale", "z_far"):
        value = getattr(args, name)
        if value is not None and (not np.isfinite(value) or value <= 0):
            parser.error(f"{name} must be finite and positive")

    if args.target_width <= 0 or args.target_width % 14:
        parser.error("target_width must be positive and divisible by 14")
    if args.num_iterations < 1:
        parser.error("num_iterations must be positive")
    if args.max_points < 0 or args.seed < 0:
        parser.error("max_points and seed must be nonnegative")
    if not np.isfinite(args.conf_percentile) or not 0 <= args.conf_percentile <= 99.9:
        parser.error("conf_percentile must be in [0,99.9]")
    if not 0.00005 <= args.point_size_ratio <= 0.005:
        parser.error("point_size_ratio must be in [0.00005,0.005]")
    if not 0.002 <= args.camera_size_ratio <= 0.15:
        parser.error("camera_size_ratio must be in [0.002,0.15]")
    if not 1 <= args.port <= 65535:
        parser.error("Invalid port")
    if min(args.capture_width, args.capture_height) < 1:
        parser.error("Capture dimensions must be positive")

    for name in ("depth_vmin", "depth_vmax"):
        value = getattr(args, name)
        if value is not None and not np.isfinite(value):
            parser.error(f"{name} must be finite")
    if (
        args.depth_vmin is not None
        and args.depth_vmax is not None
        and args.depth_vmax <= args.depth_vmin
    ):
        parser.error("depth_vmax must exceed depth_vmin")

    if args.mask_rgb_input and not args.mask_dir:
        parser.error("--mask_rgb_input requires --mask_dir")
    if args.mask_template and not args.mask_dir:
        parser.error("--mask_template requires --mask_dir")
    if args.view_source == "gt" and args.gt_compare in {"none", "pose", "depth"}:
        parser.error("GT reconstruction needs --gt_compare auto or both")
    if args.view_source == "gt" and args.use_point_map:
        parser.error("GT reconstruction uses depth unprojection")

    if not replay and args.model == "omnivggt":
        if not args.omni_root:
            parser.error("--model omnivggt requires --omni_root")
        unused = explicit & {"--prc", "--scale", "--num_iterations"}
        if unused:
            parser.error(f"VPGGT-only options: {sorted(unused)}")


# ----------------------------------------------------------------------
# Input files and geometry contracts
# ----------------------------------------------------------------------

def choose_positions(args, count):
    processed = bool(args.scene_dir)
    if args.frames is not None:
        positions = list(args.frames)
    else:
        stride = args.stride if args.stride is not None else (3 if processed else 1)
        maximum = args.max_frames if args.max_frames is not None else (10 if processed else 0)
        end = count if args.end is None else args.end
        if stride < 1 or maximum < 0 or not 0 <= args.start < end <= count:
            raise ValueError("Invalid source range, stride or max_frames")
        positions = list(range(args.start, end, stride))
        if maximum:
            positions = positions[:maximum]

    if (
        not positions
        or len(set(positions)) != len(positions)
        or any(i < 0 or i >= count for i in positions)
    ):
        raise ValueError("Selected source positions must be unique and in range")
    return positions


def list_rgb(args):
    root_value = args.scene_dir or args.image_folder
    if not root_value:
        raise ValueError("Provide --scene_dir or --image_folder")
    root = Path(root_value).expanduser().resolve()
    if not root.is_dir():
        raise FileNotFoundError(root)

    pattern = args.rgb_glob or ("*_rgb.png" if args.scene_dir else "*")
    paths = sorted(
        (
            path for path in root.glob(pattern)
            if path.is_file() and path.suffix.lower() in IMAGE_SUFFIXES
        ),
        key=natural_key,
    )
    if not paths:
        raise FileNotFoundError(f"No RGB images match {pattern!r} in {root}")

    positions = choose_positions(args, len(paths))
    selected = [paths[i] for i in positions]
    suffix = args.rgb_suffix
    if suffix is None and args.scene_dir:
        suffix = "_rgb.png"
    if suffix == "":
        raise ValueError("rgb_suffix cannot be empty")

    stems = []
    for path in selected:
        if suffix is None:
            stem = path.stem
        else:
            if not path.name.endswith(suffix):
                raise ValueError(f"{path.name} does not end with {suffix!r}")
            stem = path.name[:-len(suffix)]
        stems.append(safe_stem(stem))

    if len(set(stems)) != len(stems):
        raise ValueError("Duplicate selected frame stems")
    return root, selected, stems, positions


def companion(root, stem, kind, template=None, processed=False):
    if root is None:
        return None
    root = Path(root).expanduser().resolve()
    stem = safe_stem(stem)

    if template is not None:
        names = [template.format(stem=stem)]
    else:
        suffixes = {
            "camera": ["_cam.npz", ".npz", ".txt"],
            "depth": ["_depth.npy", "_depth.png", ".npy", ".png"],
            "mask": ["_mask.npy", "_mask.png", ".npy", ".png"],
        }[kind]
        if not processed:
            suffixes = sorted(suffixes, key=lambda value: value.startswith("_"))
        names = [stem + suffix for suffix in suffixes]

    candidates = []
    for name in names:
        path = root / name
        if Path(name).is_absolute() or ".." in Path(name).parts:
            raise ValueError(f"Unsafe companion template: {name}")
        candidates.append(path)

    found = [path for path in candidates if path.is_file()]
    if len(found) > 1:
        raise ValueError(
            f"Ambiguous {kind} files for {stem}: {found}. "
            "Specify a filename template."
        )
    return found[0] if found else candidates[0]


def source_records(args, stems, rgb_paths=None):
    processed = bool(args.scene_dir)
    scene = args.scene_dir if processed else None
    camera_root = args.camera_folder or scene
    depth_root = args.depth_folder or scene
    gt_camera_root = args.gt_camera_folder or scene
    gt_depth_root = args.gt_depth_folder or scene

    records = []
    for i, stem in enumerate(stems):
        record = {"stem": stem}
        if rgb_paths is not None:
            record["rgb"] = str(Path(rgb_paths[i]).resolve())
        specifications = [
            ("camera", camera_root, "camera", args.camera_template),
            ("depth", depth_root, "depth", args.depth_template),
            (
                "gt_camera", gt_camera_root, "camera",
                args.camera_template if gt_camera_root == camera_root else None,
            ),
            (
                "gt_depth", gt_depth_root, "depth",
                args.depth_template if gt_depth_root == depth_root else None,
            ),
        ]
        for key, root, kind, template in specifications:
            path = companion(root, stem, kind, template, processed)
            record[key] = str(path) if path is not None else None
        records.append(record)
    return records


def read_camera(path, args, original_wh, processed_wh):
    path = Path(path)
    if path.suffix.lower() == ".npz":
        with np.load(path, allow_pickle=False) as camera:
            pose = camera[args.pose_key]
            intrinsic = camera[args.intrinsics_key]
    elif path.suffix.lower() == ".txt":
        rows = []
        for line in path.read_text(encoding="utf-8").splitlines():
            line = line.split("#", 1)[0].strip()
            if line:
                rows.append([float(value) for value in line.split()])
        if len(rows) == 6 and [len(row) for row in rows] == [4, 4, 4, 3, 3, 3]:
            pose, intrinsic = np.asarray(rows[:3]), np.asarray(rows[3:])
        elif len(rows) == 7 and [len(row) for row in rows] == [4, 4, 4, 4, 3, 3, 3]:
            pose, intrinsic = np.asarray(rows[:4]), np.asarray(rows[4:])
        else:
            raise ValueError(
                f"{path}: expected 3x4 or 4x4 pose followed by 3x3 K"
            )
    else:
        raise ValueError(f"Unsupported camera format: {path}")

    pose = homogeneous(pose)
    pose[:3, 3] *= args.pose_to_m
    extrinsic = np.linalg.inv(pose) if args.pose_convention == "c2w" else pose

    intrinsic = np.asarray(intrinsic, dtype=np.float64).copy()
    if (
        intrinsic.shape != (3, 3)
        or not np.isfinite(intrinsic).all()
        or intrinsic[0, 0] <= 0
        or intrinsic[1, 1] <= 0
        or not np.allclose(intrinsic[2], [0, 0, 1], atol=1e-5)
        or abs(np.linalg.det(intrinsic)) < 1e-12
    ):
        raise ValueError(f"Invalid pinhole intrinsics: {path}")

    w0, h0 = original_wh
    width, height = processed_wh
    intrinsic[0] *= width / w0
    intrinsic[1] *= height / h0
    return extrinsic[:3].astype(np.float32), intrinsic.astype(np.float32)


def read_depth_file(path, png_scale):
    path = Path(path)
    if path.suffix.lower() == ".npy":
        array = np.load(path, allow_pickle=False)
    elif path.suffix.lower() == ".png":
        if png_scale is None or not np.isfinite(png_scale) or png_scale <= 0:
            raise ValueError(f"PNG depth needs --depth_png_scale: {path}")
        with Image.open(path) as image:
            array = np.asarray(image, dtype=np.float32) / png_scale
    else:
        raise ValueError(f"Unsupported depth format: {path}")
    array = np.asarray(array)
    if array.ndim == 3 and array.shape[-1] == 1:
        array = array[..., 0]
    if array.ndim != 2:
        raise ValueError(f"Expected 2D depth, got {array.shape}: {path}")
    return array


def read_mask_file(path):
    path = Path(path)
    if path.suffix.lower() == ".npy":
        array = np.load(path, allow_pickle=False)
    else:
        with Image.open(path) as image:
            array = np.asarray(image)
    array = np.asarray(array)
    if array.ndim == 3 and array.shape[-1] == 1:
        array = array[..., 0]
    if array.ndim != 2 or array.dtype.kind not in "buif":
        raise ValueError(f"Expected a numeric 2D mask: {path}, {array.shape}")
    if not np.isfinite(array).all():
        raise ValueError(f"Non-finite mask values: {path}")
    return array > 0


def load_masks(stems, directory, template, original_wh, processed_wh,
               processed=False, keep_original=False):
    width, height = processed_wh
    masks = np.ones((len(stems), height, width), dtype=bool)
    originals = []
    records = []
    if directory is None:
        return masks, records, originals

    root = Path(directory).expanduser().resolve()
    if not root.is_dir():
        raise FileNotFoundError(f"Mask directory missing: {root}")

    w0, h0 = original_wh
    for i, stem in enumerate(stems):
        path = companion(root, stem, "mask", template, processed)
        if not path.is_file():
            raise FileNotFoundError(f"Required mask missing: {path}")
        mask = read_mask_file(path)
        if mask.shape != (h0, w0):
            raise ValueError(
                f"Mask must match original RGB {(h0, w0)}, "
                f"got {mask.shape}: {path}"
            )
        if keep_original:
            originals.append(mask)
        resized = np.asarray(
            Image.fromarray(mask.astype(np.uint8)).resize(
                (width, height), Image.Resampling.NEAREST
            )
        ).astype(bool)
        masks[i] = resized
        records.append({
            "frame_stem": str(stem),
            "file": str(path),
            "sha256": file_sha256(path),
            "original_shape_hw": [h0, w0],
            "processed_shape_hw": [height, width],
            "valid_pixels": int(resized.sum()),
        })
    return masks, records, originals


def processed_depth(path, args, original_wh, processed_wh, support):
    if args.z_far is None:
        raise ValueError(
            f"Reading depth requires --dataset or explicit --z_far: {path}"
        )

    depth = read_depth_file(path, args.depth_png_scale).astype(np.float32)
    w0, h0 = original_wh
    if depth.shape != (h0, w0):
        raise ValueError(f"Depth/RGB shape mismatch: {path}")
    depth = depth * args.depth_to_m

    positive = np.isfinite(depth) & (depth > 0)
    values = depth[positive]
    statistics = {
        "file": str(path),
        "z_far_m": args.z_far,
        "raw_positive_percentiles": (
            np.percentile(values, [1, 50, 99, 100]).tolist()
            if values.size else []
        ),
        "raw_fraction_at_or_above_z_far": (
            float((values >= args.z_far).mean()) if values.size else None
        ),
    }

    valid = positive & (depth < args.z_far)
    depth = np.where(valid, depth, 0).astype(np.float32)
    width, height = processed_wh
    depth = np.asarray(
        Image.fromarray(depth).resize(
            (width, height), Image.Resampling.NEAREST
        )
    )
    valid = np.asarray(
        Image.fromarray(valid.astype(np.uint8)).resize(
            (width, height), Image.Resampling.NEAREST
        )
    ).astype(bool)
    valid &= support
    depth = np.where(valid, depth, 0).astype(np.float32)

    fed = depth[valid]
    statistics.update({
        "processed_valid_pixels": int(valid.sum()),
        "processed_valid_fraction": float(valid.mean()),
        "processed_valid_mean": float(fed.mean(dtype=np.float64)) if fed.size else None,
        "processed_valid_max": float(fed.max()) if fed.size else None,
    })
    return depth, valid, statistics


def choose_priors(explicit, ratio, count, available, automatic, require_first):
    if explicit is not None:
        indices = list(explicit)
    elif ratio is not None:
        indices = list(range(round(count * ratio / 100.0)))
    elif automatic:
        indices = [i for i, exists in enumerate(available) if exists]
    else:
        indices = []

    if len(set(indices)) != len(indices) or any(
        i < 0 or i >= count for i in indices
    ):
        raise ValueError("Invalid supplied-view indices")
    indices = sorted(indices)
    if require_first and indices and indices[0] != 0:
        raise ValueError("Camera observations must include selected view 0")
    return indices


def load_inputs(args):
    root, selected, stems, positions = list_rgb(args)
    with Image.open(selected[0]) as image:
        original_wh = image.size
    w0, h0 = original_wh
    width = args.target_width
    height = max(14, int(round(h0 * width / w0 / 14.0)) * 14)
    processed_wh = (width, height)
    count = len(stems)

    masks, mask_records, original_masks = load_masks(
        stems, args.mask_dir, args.mask_template,
        original_wh, processed_wh,
        processed=bool(args.scene_dir),
        keep_original=args.mask_rgb_input,
    )

    images = []
    unmasked_images = []
    for i, path in enumerate(selected):
        with Image.open(path) as image:
            image = image.convert("RGB")
            if image.size != original_wh:
                raise ValueError(
                    "Mixed original image sizes are not supported by this "
                    "full-image resize loader. Preprocess them explicitly."
                )
            source = np.asarray(image).copy()

        if args.mask_rgb_input:
            original_resized = np.asarray(
                Image.fromarray(source).resize(
                    processed_wh, Image.Resampling.BICUBIC
                ),
                dtype=np.float32,
            ).transpose(2, 0, 1) / 255.0
            unmasked_images.append(original_resized)
            source[~original_masks[i]] = 0

        resized = np.asarray(
            Image.fromarray(source).resize(
                processed_wh, Image.Resampling.BICUBIC
            )
        ).copy()
        if args.mask_rgb_input:
            resized[~masks[i]] = 0
        images.append(resized.transpose(2, 0, 1).astype(np.float32) / 255.0)

    records = source_records(args, stems, selected)
    override = None
    if args.camera_prior_npz:
        prior = read_npz(args.camera_prior_npz)
        names = np.asarray(prior["stems"]).astype(str)
        poses = np.asarray(prior["c2w_m"], dtype=np.float64)
        if (
            names.ndim != 1
            or len(set(names.tolist())) != len(names)
            or poses.shape != (len(names), 4, 4)
        ):
            raise ValueError("External prior requires unique stems and [N,4,4] c2w_m")
        override = {
            safe_stem(stem): homogeneous(pose)
            for stem, pose in zip(names.tolist(), poses)
        }

    camera_available = [
        record["camera"] is not None
        and Path(record["camera"]).is_file()
        and (override is None or stems[i] in override)
        for i, record in enumerate(records)
    ]
    depth_available = [
        record["depth"] is not None and Path(record["depth"]).is_file()
        for record in records
    ]
    camera_indices = choose_priors(
        args.camera_indices, args.camera_ratio, count,
        camera_available, bool(args.camera_folder or override is not None), True,
    )
    depth_indices = choose_priors(
        args.depth_indices, args.depth_ratio, count,
        depth_available, bool(args.depth_folder), False,
    )
    if (
        args.depth_folder
        and args.depth_indices is None
        and args.depth_ratio is None
        and not depth_indices
    ):
        depth_root = Path(args.depth_folder).expanduser().resolve()

        if not depth_root.is_dir():
            reason = "the directory does not exist or is not a directory"
        else:
            reason = (
                "no depth files match the selected RGB stems "
                "and the configured filename template"
            )

        print(
            f"[warning] --depth_folder={depth_root}: {reason}. "
            f"Automatic discovery selected 0/{count} depth views; "
            "continuing with D=0. "
            "Use --depth_ratio 100 to require depth for every selected view.",
            file=sys.stderr,
            flush=True,
        )
    if override is not None and not camera_indices:
        raise ValueError("External camera prior supplied but camera coverage is zero")

    extrinsic, intrinsic = identity_cameras(count)
    depth = np.zeros((count, height, width, 1), dtype=np.float32)
    depth_mask = np.zeros((count, height, width), dtype=bool)
    depth_statistics = []

    for i in camera_indices:
        path = records[i]["camera"]
        if path is None or not Path(path).is_file():
            raise FileNotFoundError(f"Missing selected camera: {stems[i]} / {path}")
        E, K = read_camera(path, args, original_wh, processed_wh)
        if override is not None:
            if stems[i] not in override:
                raise KeyError(f"Missing external camera pose for {stems[i]}")
            E = np.linalg.inv(override[stems[i]])[:3].astype(np.float32)
        extrinsic[i], intrinsic[i] = E, K

    for i in depth_indices:
        path = records[i]["depth"]
        if path is None or not Path(path).is_file():
            raise FileNotFoundError(f"Missing selected depth: {stems[i]} / {path}")
        d, valid, statistics = processed_depth(
            path, args, original_wh, processed_wh, masks[i]
        )
        depth[i, ..., 0], depth_mask[i] = d, valid
        statistics["stem"] = stems[i]
        depth_statistics.append(statistics)

    arrays = {
        "images": np.stack(images),
        "frame_stems": np.asarray(stems),
        "source_positions": np.asarray(positions, dtype=np.int64),
        "camera_prior_index": np.asarray(camera_indices, dtype=np.int64),
        "depth_prior_index": np.asarray(depth_indices, dtype=np.int64),
        "pose_is_metric": np.asarray(args.pose_is_metric),
        "depth_is_metric": np.asarray(args.depth_is_metric),
        "pixel_valid_mask": masks,
        "original_size_wh": np.asarray(original_wh, dtype=np.int64),
        "mask_rgb_input": np.asarray(args.mask_rgb_input),
    }
    if unmasked_images:
        arrays["images_unmasked"] = np.stack(unmasked_images)
    if camera_indices:
        arrays["prior_extrinsic_w2c"] = extrinsic
        arrays["prior_intrinsic"] = intrinsic
    if depth_indices:
        arrays["prior_depth"] = depth
        arrays["prior_depth_mask"] = depth_mask

    metadata = {
        "schema_version": 2,
        "layout": "processed" if args.scene_dir else "folders",
        "scene": str(root),
        "source_positions": positions,
        "frame_stems": stems,
        "source_rgb_files": [str(path.resolve()) for path in selected],
        "source_records": records,
        "original_size_wh": list(original_wh),
        "processed_size_wh": list(processed_wh),
        "camera_prior_index": camera_indices,
        "depth_prior_index": depth_indices,
        "pose_source": (
            "none" if not camera_indices
            else "external_archive" if override is not None
            else "camera_files"
        ),
        "external_prior_sha256": (
            file_sha256(args.camera_prior_npz) if override is not None else None
        ),
        "mask_records": mask_records,
        "mask_rgb_input": args.mask_rgb_input,
        "supplied_depth_stats": depth_statistics,
        "z_far": args.z_far,
        "preprocessing": "Full RGB resize: bicubic; depth/mask: nearest; row-scaled K",
        "input_sha256": arrays_sha256(arrays),
    }
    return arrays, metadata


def inspect_scene(args):
    arrays, metadata = load_inputs(args)
    print(json.dumps({
        "scene": metadata["scene"],
        "layout": metadata["layout"],
        "frame_stems": metadata["frame_stems"],
        "source_positions": metadata["source_positions"],
        "original_size_wh": metadata["original_size_wh"],
        "processed_size_wh": metadata["processed_size_wh"],
        "camera_prior_index": metadata["camera_prior_index"],
        "depth_prior_index": metadata["depth_prior_index"],
        "mask_files": len(metadata["mask_records"]),
        "first_sources": metadata["source_records"][0],
        "supplied_depth_stats": metadata["supplied_depth_stats"],
    }, indent=2))
    first = metadata["source_records"][0]
    path = first["gt_depth"] or first["depth"]
    if path is not None and Path(path).is_file():
        d = read_depth_file(path, args.depth_png_scale).astype(np.float64)
        d *= args.depth_to_m
        valid = np.isfinite(d) & (d > 0)
        print("First depth shape:", d.shape)
        print("First positive depth percentiles:", (
            np.percentile(d[valid], [1, 50, 99, 100]).tolist()
            if valid.any() else []
        ))
    print("Inspection does not establish physical units, split membership or pose convention.")


# ----------------------------------------------------------------------
# Separate diagnostic GT
# ----------------------------------------------------------------------

def load_targets(run, metadata, supplied, parser, compare):
    if compare == "none" or supplied is None:
        return None

    config = vars(parser.parse_args([]))
    config.update(metadata.get("arguments", {}))
    if metadata.get("layout", "processed") == "processed":
        config["scene_dir"] = metadata.get("scene", config.get("scene_dir"))
        config["image_folder"] = None
    args = argparse.Namespace(**config)

    stems = supplied["frame_stems"].astype(str).tolist()
    count, _, height, width = supplied["images"].shape
    size_wh = metadata.get("original_size_wh")
    if size_wh is None:
        size_wh = supplied.get("original_size_wh", [width, height])
    original_wh = tuple(np.asarray(size_wh, dtype=np.int64).tolist())
    processed_wh = (width, height)
    records = metadata.get("source_records")
    if records is None:
        records = source_records(args, stems)

    path = run / "targets.npz"
    if path.is_file():
        target = read_npz(path)
        np.testing.assert_array_equal(target["frame_stems"], supplied["frame_stems"])
        if "images" in target:
            np.testing.assert_allclose(
                target["images"], supplied["images"], rtol=0, atol=1e-7
            )
    else:
        target = {}

    E, K = identity_cameras(count)
    target.setdefault("images", supplied["images"])
    target.setdefault("frame_stems", supplied["frame_stems"])
    target.setdefault("prior_extrinsic_w2c", E)
    target.setdefault("prior_intrinsic", K)
    target.setdefault("prior_depth", np.zeros((count, height, width, 1), np.float32))
    target.setdefault("prior_depth_mask", np.zeros((count, height, width), bool))
    target.setdefault("camera_prior_index", np.asarray([], dtype=np.int64))
    target.setdefault("depth_prior_index", np.asarray([], dtype=np.int64))

    camera_ids = set(target["camera_prior_index"].astype(int).tolist())
    depth_ids = set(target["depth_prior_index"].astype(int).tolist())
    support = np.asarray(
        supplied.get("pixel_valid_mask", np.ones((count, height, width), bool)),
        dtype=bool,
    )
    want_camera = compare in {"auto", "pose", "both"}
    want_depth = compare in {"auto", "depth", "both"}
    changes = []

    print("Loading diagnostic GT separately; it is not sent to the model.")
    for i, record in enumerate(records):
        for kind, wanted, present in (
            ("camera", want_camera, camera_ids),
            ("depth", want_depth, depth_ids),
        ):
            if not wanted or i in present:
                continue
            source = record.get("gt_" + kind)
            if source is None or not Path(source).is_file():
                if compare != "auto":
                    raise FileNotFoundError(
                        f"Required GT {kind} missing for {stems[i]}: {source}"
                    )
                continue

            if kind == "camera":
                e, k = read_camera(source, args, original_wh, processed_wh)
                target["prior_extrinsic_w2c"][i] = e
                target["prior_intrinsic"][i] = k
            else:
                d, valid, _ = processed_depth(
                    source, args, original_wh, processed_wh, support[i]
                )
                target["prior_depth"][i, ..., 0] = d
                target["prior_depth_mask"][i] = valid

            present.add(i)
            changes.append({
                "frame_stem": stems[i],
                "kind": kind,
                "file": source,
                "sha256": file_sha256(source),
            })

    target["camera_prior_index"] = np.asarray(sorted(camera_ids), np.int64)
    target["depth_prior_index"] = np.asarray(sorted(depth_ids), np.int64)

    if compare in {"pose", "both"} and len(camera_ids) != count:
        raise ValueError("Complete GT cameras are required by this comparison mode")
    if compare in {"depth", "both"} and len(depth_ids) != count:
        raise ValueError("Complete GT depths are required by this comparison mode")

    if changes:
        # Existing frozen values are preserved; only missing target entries
        # are added. Numerical model inputs/predictions are never rewritten.
        write_npz(path, **target)
        manifest_path = run / "targets_manifest.json"
        manifest = (
            json.loads(manifest_path.read_text(encoding="utf-8"))
            if manifest_path.is_file() else {"records": []}
        )
        manifest["records"].extend(changes)
        manifest["target_array_sha256"] = arrays_sha256(target)
        write_json(manifest_path, manifest)

    print(f"GT available: cameras={len(camera_ids)}/{count}, depth={len(depth_ids)}/{count}")
    if not camera_ids and not depth_ids:
        return None

    result = dict(target)
    if not want_camera:
        result["camera_prior_index"] = np.asarray([], np.int64)
    if not want_depth:
        result["depth_prior_index"] = np.asarray([], np.int64)
        result["prior_depth_mask"] = np.zeros((count, height, width), bool)
    return result


# ----------------------------------------------------------------------
# Model execution; imported only for NEW inference
# ----------------------------------------------------------------------

def load_state_dict(path):
    import torch

    if str(path).endswith(".safetensors"):
        from safetensors.torch import load_file
        state = load_file(str(path), device="cpu")
    else:
        state = torch.load(path, map_location="cpu", weights_only=True)
        for name in ("state_dict", "model"):
            if isinstance(state, dict) and isinstance(state.get(name), dict):
                state = state[name]
                break
    if not state or not all(isinstance(value, torch.Tensor) for value in state.values()):
        raise ValueError("Expected a tensor state_dict")
    while True:
        prefix = next(
            (
                value for value in ("module.", "_orig_mod.")
                if all(key.startswith(value) for key in state)
            ),
            None,
        )
        if prefix is None:
            break
        state = {key[len(prefix):]: value for key, value in state.items()}
    return state


def pack_predictions(prediction, decoder, supplied, metric):
    import torch

    E, K = decoder(prediction["pose_enc"].float(), prediction["images"].shape[-2:])
    packed = {}
    for key, value in prediction.items():
        if isinstance(value, torch.Tensor):
            value = value.detach()
            if value.is_floating_point():
                value = value.float()
            array = value.cpu().numpy()
            packed[key] = (array[0] if array.ndim else array).copy()

    packed["extrinsic"] = E.detach().float().cpu().numpy()[0].copy()
    packed["intrinsic"] = K.detach().float().cpu().numpy()[0].copy()
    for key in ("frame_stems", "pixel_valid_mask", "original_size_wh"):
        packed[key] = supplied[key].copy()
    packed["units"] = np.asarray("m" if metric else "arbitrary")
    packed["metric_applied"] = np.asarray(metric)

    for key in ("pose_enc", "depth", "world_points", "extrinsic", "intrinsic"):
        if key in packed and not np.isfinite(packed[key]).all():
            raise RuntimeError(f"Non-finite model output: {key}")
    if np.any(packed["depth"] <= 0):
        raise RuntimeError("Non-positive predicted depth")
    return packed


def verify_scale_conversion(raw, metric, scale):
    if not np.isfinite(scale) or scale <= 0:
        raise ValueError("Invalid metric scaling factor")
    for name in ("depth", "world_points"):
        if name in raw:
            np.testing.assert_allclose(
                metric[name], raw[name] * scale, rtol=2e-5, atol=1e-7
            )
    np.testing.assert_allclose(
        metric["extrinsic"][..., 3],
        raw["extrinsic"][..., 3] * scale, rtol=2e-5, atol=1e-7,
    )
    np.testing.assert_allclose(
        metric["extrinsic"][..., :3],
        raw["extrinsic"][..., :3], rtol=2e-5, atol=1e-7,
    )
    for name in ("intrinsic", "depth_conf", "world_points_conf"):
        if name in raw:
            np.testing.assert_allclose(
                metric[name], raw[name], rtol=2e-5, atol=1e-7
            )


def run_model(args, run, supplied, metadata):
    import torch

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required for new inference")

    state = load_state_dict(args.checkpoint)
    ignored = []
    enable_scale = False

    if args.model == "vpggt":
        from vpggt.models.vpggt import VPGGT
        from vpggt.utils.pose_enc import pose_encoding_to_extri_intri

        encoder = any(key.startswith("aggregator.scale_encoder.") for key in state)
        head = any(key.startswith("scale_head.") for key in state)
        if encoder != head:
            raise RuntimeError("Incomplete scale branch in checkpoint")
        enable_scale = head if args.scale == "auto" else args.scale == "on"
        if enable_scale != head:
            raise RuntimeError("Requested scale mode disagrees with checkpoint")
        ignored = [key for key in state if key.startswith("track_head.")]
        for key in ignored:
            del state[key]
        model = VPGGT(
            use_prior_init=args.prc == "on",
            enable_scale=enable_scale,
            enable_checkpoint=False,
        )
    else:
        root = Path(args.omni_root).expanduser().resolve()
        if not (root / "omnivggt").is_dir():
            raise FileNotFoundError(f"No omnivggt package under {root}")
        sys.path.insert(0, str(root))
        from omnivggt.models.omnivggt import OmniVGGT
        from omnivggt.utils.pose_enc import pose_encoding_to_extri_intri
        model = OmniVGGT()

    model.load_state_dict(state, strict=True)
    del state
    model.cuda().eval()

    def tensor(name):
        value = supplied.get(name)
        return None if value is None else torch.from_numpy(value).cuda()

    inputs = {
        "images": tensor("images"),
        "extrinsics": tensor("prior_extrinsic_w2c"),
        "intrinsics": tensor("prior_intrinsic"),
        "depth": tensor("prior_depth"),
        "mask": tensor("prior_depth_mask"),
    }
    ci = supplied["camera_prior_index"].astype(int).tolist()
    di = supplied["depth_prior_index"].astype(int).tolist()

    if args.model == "vpggt":
        options = {
            "camera_prior_index": ci,
            "depth_prior_index": di,
            "num_iterations": args.num_iterations,
            "pose_is_metric": args.pose_is_metric,
            "depth_is_metric": args.depth_is_metric,
        }
    else:
        inputs = {
            key: None if value is None else value[None]
            for key, value in inputs.items()
        }
        batch, count, _, height, width = inputs["images"].shape
        if inputs["depth"] is None:
            inputs["depth"] = torch.zeros(batch, count, height, width, 1, device="cuda")
            inputs["mask"] = torch.zeros(batch, count, height, width, device="cuda")
        options = {"camera_gt_index": ci, "depth_gt_index": di}

    def clone(value):
        if isinstance(value, torch.Tensor):
            return value.clone()
        if isinstance(value, dict):
            return {key: clone(item) for key, item in value.items()}
        if isinstance(value, list):
            return [clone(item) for item in value]
        if isinstance(value, tuple):
            return tuple(clone(item) for item in value)
        return value

    torch.cuda.reset_peak_memory_stats()
    torch.cuda.synchronize()
    started = time.perf_counter()

    with torch.inference_mode():
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=args.amp == "bf16"):
            prediction = model.inference(**inputs, **options)
        torch.cuda.synchronize()
        elapsed = time.perf_counter() - started
        prediction.setdefault(
            "images",
            inputs["images"][None] if inputs["images"].ndim == 4 else inputs["images"],
        )

        raw = pack_predictions(
            prediction, pose_encoding_to_extri_intri, supplied, metric=False
        )
        write_npz(run / "predictions_raw.npz", **raw)

        if enable_scale:
            factor = prediction["metric_scaling_factor"]
            if factor.numel() != 1 or not torch.isfinite(factor).all() or not (factor > 0).all():
                raise RuntimeError("Expected one finite positive metric scale")
            scale = float(factor.reshape(-1)[0])
            converted = model.to_metric(clone(prediction))
            metric = pack_predictions(
                converted, pose_encoding_to_extri_intri, supplied, metric=True
            )
            verify_scale_conversion(raw, metric, scale)
            write_npz(run / "predictions_metric.npz", **metric)
            metadata["metric_scaling_factor"] = scale

            if "scale_prior_valid" in prediction:
                metadata["scale_prior_valid"] = (
                    prediction["scale_prior_valid"].detach().cpu().tolist()
                )
            names = ("scale_prior_factors", "scale_prior_coverage", "scale_prior_valid")
            if all(name in prediction for name in names):
                factors = prediction[names[0]].detach().float().cpu().numpy()[0]
                coverage = prediction[names[1]].detach().float().cpu().numpy()[0]
                valid = prediction[names[2]].detach().bool().cpu().numpy()[0]

                def safe_log(value):
                    value = float(value)
                    return float(np.log(value)) if np.isfinite(value) and value > 0 else None

                metadata["scale_token_inputs"] = {
                    "normalization_factors_C_D": factors.tolist(),
                    "log_a_C": safe_log(factors[0]),
                    "log_a_D": safe_log(factors[1]),
                    "coverage_C_D": coverage.tolist(),
                    "valid_C_D": valid.tolist(),
                    "note": (
                        "Recorded factors need not equal 1 for invalid modalities. "
                        "Invalid metric conditioning uses the model placeholder."
                    ),
                }
            del converted, metric

    metadata.update({
        "checkpoint": str(Path(args.checkpoint).resolve()),
        "checkpoint_sha256": file_sha256(args.checkpoint),
        "model": args.model,
        "prc": args.prc if args.model == "vpggt" else None,
        "enable_scale": enable_scale,
        "metric_applied": enable_scale,
        "inference_seconds": elapsed,
        "peak_gpu_allocated_bytes": torch.cuda.max_memory_allocated(),
        "ignored_checkpoint_keys": ignored,
        "torch_version": str(torch.__version__),
        "torch_cuda_version": torch.version.cuda,
        "entrypoint_sha256": file_sha256(__file__),
        "status": "inference_complete",
    })
    write_json(run / "run.json", metadata)
    del model, prediction, inputs, raw
    gc.collect()
    torch.cuda.empty_cache()


# ----------------------------------------------------------------------
# Standardized prediction geometry
# ----------------------------------------------------------------------

def is_metric(pred):
    return (
        bool(np.asarray(pred["metric_applied"]).item())
        and str(np.asarray(pred["units"]).item()) == "m"
    )


def prepare_prediction(pred):
    for key in ("images", "depth", "extrinsic", "intrinsic"):
        if key not in pred:
            raise KeyError(f"Prediction archive missing {key}")
    if pred["images"].ndim != 4 or pred["images"].shape[1] != 3:
        raise ValueError("Expected images [S,3,H,W]")
    count, _, height, width = pred["images"].shape
    if min(count, height, width) < 1:
        raise ValueError("Empty prediction archive")
    if pred["depth"].shape not in (
        (count, height, width), (count, height, width, 1)
    ):
        raise ValueError("Depth/image grid mismatch")
    pred["depth"] = pred["depth"].reshape(count, height, width, 1)
    if pred["extrinsic"].shape != (count, 3, 4):
        raise ValueError("Expected W2C extrinsic [S,3,4]")
    if pred["intrinsic"].shape != (count, 3, 3):
        raise ValueError("Expected intrinsic [S,3,3]")
    for name in ("images", "extrinsic", "intrinsic"):
        if not np.isfinite(pred[name]).all():
            raise ValueError(f"Non-finite archive array: {name}")

    pred.setdefault("depth_conf", np.ones((count, height, width), np.float32))
    pred.setdefault("frame_stems", np.asarray([f"{i:06d}" for i in range(count)]))
    pred.setdefault("units", np.asarray("arbitrary"))
    pred.setdefault("metric_applied", np.asarray(False))
    if len(pred["frame_stems"]) != count:
        raise ValueError("Frame-stem count mismatch")
    for stem in pred["frame_stems"]:
        safe_stem(stem)
    if bool(np.asarray(pred["metric_applied"]).item()) and not is_metric(pred):
        raise ValueError("Metric flag and unit declaration disagree")
    return pred


def pixel_support(pred):
    count, _, height, width = pred["images"].shape
    mask = np.asarray(
        pred.get("pixel_valid_mask", np.ones((count, height, width), bool)),
        dtype=bool,
    )
    if mask.shape != (count, height, width):
        raise ValueError("pixel_valid_mask shape mismatch")
    return mask


def c2w_from_extrinsic(extrinsic):
    extrinsic = np.asarray(extrinsic)
    matrices = np.tile(np.eye(4, dtype=np.float64), (len(extrinsic), 1, 1))
    matrices[:, :3] = extrinsic
    return np.linalg.inv(matrices)


def c2w_from_predictions(pred):
    return c2w_from_extrinsic(pred["extrinsic"])


def rgb_image(pred, index, masked=True):
    image = np.rint(
        np.clip(pred["images"][index].transpose(1, 2, 0), 0, 1) * 255
    ).astype(np.uint8)
    if masked:
        image[~pixel_support(pred)[index]] = 0
    return image


def make_cloud(pred, use_point_map):
    count, _, height, width = pred["images"].shape
    colors = np.rint(
        np.clip(pred["images"].transpose(0, 2, 3, 1), 0, 1) * 255
    ).astype(np.uint8)

    if use_point_map:
        if "world_points" not in pred or "world_points_conf" not in pred:
            raise KeyError("Point-head geometry/confidence is unavailable")
        points = np.asarray(pred["world_points"])
        if points.shape != (count, height, width, 3):
            raise ValueError("Invalid pointmap shape")
        confidence = pred["world_points_conf"].reshape(count, height, width)
        valid = np.isfinite(points).all(-1)
    else:
        depth = pred["depth"][..., 0]
        yy, xx = np.mgrid[:height, :width]
        pixels = np.stack((xx, yy, np.ones_like(xx)), axis=-1)
        rays = np.einsum("sij,hwj->shwi", np.linalg.inv(pred["intrinsic"]), pixels)
        camera_points = rays * depth[..., None]
        C = c2w_from_predictions(pred)
        points = (
            np.einsum("sij,shwj->shwi", C[:, :3, :3], camera_points)
            + C[:, None, None, :3, 3]
        )
        confidence = pred["depth_conf"].reshape(count, height, width)
        valid = np.isfinite(depth) & (depth > 0) & np.isfinite(points).all(-1)

    points = points.astype(np.float32)
    valid &= np.isfinite(points).all(-1)
    valid &= np.isfinite(confidence) & (confidence > 0)
    valid &= pixel_support(pred)
    return (
        points.reshape(-1, 3),
        colors.reshape(-1, 3),
        confidence.reshape(-1),
        valid.reshape(-1),
        np.repeat(np.arange(count), height * width),
    )


def make_gt_prediction(target, pred):
    count = len(pred["images"])
    if (
        target is None
        or len(target["camera_prior_index"]) != count
        or len(target["depth_prior_index"]) != count
    ):
        raise ValueError("GT reconstruction requires cameras and depth for every view")
    return {
        "images": pred["images"],
        "frame_stems": pred["frame_stems"],
        "pixel_valid_mask": pixel_support(pred),
        "depth": target["prior_depth"],
        "depth_conf": target["prior_depth_mask"].astype(np.float32),
        "extrinsic": target["prior_extrinsic_w2c"],
        "intrinsic": target["prior_intrinsic"],
        "units": np.asarray("m"),
        "metric_applied": np.asarray(True),
    }


# ----------------------------------------------------------------------
# Measurement and independent PNG annotations
# ----------------------------------------------------------------------

def pixel_point(pred, triplet, use_point_map):
    index, u, v = map(int, triplet)
    count, _, height, width = pred["images"].shape
    if not (0 <= index < count and 0 <= u < width and 0 <= v < height):
        raise ValueError(f"Endpoint outside processed image grid: {triplet}")
    if not pixel_support(pred)[index, v, u]:
        raise ValueError(f"Endpoint outside explicit valid image/FOV support: {triplet}")

    if use_point_map:
        if "world_points" not in pred:
            raise KeyError("Point-head output unavailable")
        point = np.asarray(pred["world_points"][index, v, u], dtype=np.float64)
        confidence = float(pred["world_points_conf"].reshape(count, height, width)[index, v, u])
    else:
        depth = float(pred["depth"][index, v, u, 0])
        confidence = float(pred["depth_conf"].reshape(count, height, width)[index, v, u])
        if not np.isfinite(depth) or depth <= 0:
            raise ValueError(f"Invalid depth at endpoint: {triplet}")
        K = np.asarray(pred["intrinsic"][index], dtype=np.float64)
        if not np.allclose(K[2], [0, 0, 1], atol=1e-5):
            raise ValueError("Expected conventional pinhole K")
        ray = np.linalg.solve(K, [u, v, 1.0])
        C = c2w_from_predictions(pred)[index]
        point = C[:3, :3] @ (depth * ray) + C[:3, 3]

    if not np.isfinite(point).all() or not np.isfinite(confidence) or confidence <= 0:
        raise ValueError(f"Invalid point/confidence at endpoint: {triplet}")
    return point


def make_measurement(pred, pixels, args):
    values = list(map(int, pixels))
    if len(values) != 6:
        raise ValueError("Expected frameA uA vA frameB uB vB")
    A = pixel_point(pred, values[:3], args.use_point_map)
    B = pixel_point(pred, values[3:], args.use_point_map)
    distance = float(np.linalg.norm(A - B))
    metric = is_metric(pred)
    unit = args.distance_unit if metric else "a.u."
    multiplier = {"m": 1.0, "cm": 100.0, "mm": 1000.0}
    displayed = distance * multiplier[unit] if metric else distance
    prefix = "GT" if args.view_source == "gt" else "Estimated"
    return {
        "pixels_frame_u_v": [values[:3], values[3:]],
        "frame_stems": [
            str(pred["frame_stems"][values[0]]),
            str(pred["frame_stems"][values[3]]),
        ],
        "world_points_native": [A.tolist(), B.tolist()],
        "distance_native": distance,
        "distance_m": distance if metric else None,
        "display_unit": unit,
        "display_value": displayed,
        "label": f"{prefix}: {displayed:.6g} {unit}",
        "source": args.view_source,
        "geometry": "point_head" if args.use_point_map else "depth_unprojection",
        "note": "Euclidean chord; no additional scale fit or metric conversion.",
    }


def marked_image(pred, triplets, label=""):
    index = triplets[0][0][0]
    canvas = Image.fromarray(rgb_image(pred, index))
    draw = ImageDraw.Draw(canvas)
    for (frame, u, v), name in triplets:
        if frame != index:
            raise ValueError("A marked image must refer to one frame")
        draw.line((u - 7, v, u + 7, v), fill=(255, 50, 30), width=2)
        draw.line((u, v - 7, u, v + 7), fill=(255, 50, 30), width=2)
        draw.text((u + 8, v + 3), name, fill=(255, 50, 30))
    if len(triplets) == 2:
        a, b = triplets[0][0], triplets[1][0]
        draw.line((a[1], a[2], b[1], b[2]), fill=(255, 100, 20), width=2)
    if label:
        draw.text((8, 8), label, fill="white", stroke_width=1, stroke_fill="black")
    return np.asarray(canvas)


def save_measurements(pred, records, out):
    write_json(out / "measurements.json", records)
    folder = out / "measurement_images"
    if not records:
        return
    folder.mkdir(exist_ok=True)
    for i, record in enumerate(records):
        a, b = record["pixels_frame_u_v"]
        if a[0] == b[0]:
            image = marked_image(pred, [(a, "A"), (b, "B")], record["label"])
        else:
            left = marked_image(pred, [(a, "A")], record["label"])
            right = marked_image(pred, [(b, "B")], record["label"])
            image = np.concatenate((left, right), axis=1)
        Image.fromarray(image).save(folder / f"{i:03d}.png")


# ----------------------------------------------------------------------
# Diagnostic exports; NOT the formal evaluator
# ----------------------------------------------------------------------

def depth_limits(depth, valid, low=None, high=None):
    if not valid.any():
        raise ValueError("No valid depth values for this color range")
    a, b = np.percentile(depth[valid], [1, 99]).astype(float)
    a = a if low is None else float(low)
    b = b if high is None else float(high)
    if b <= a:
        if low is not None or high is not None:
            raise ValueError("depth_vmax must exceed depth_vmin")
        b = a + max(abs(a) * 0.01, 1e-4)
    return a, b


def fit_similarity(source, target, *, anchor_first=False):
    # Diagnostic only. Never interpret a GT-fitted scale as native
    # metric accuracy.
    if anchor_first:
        mx, my = source[0], target[0]
    else:
        mx, my = source.mean(0), target.mean(0)

    X, Y = source - mx, target - my
    if np.linalg.matrix_rank(X) < 2 or np.linalg.matrix_rank(Y) < 2:
        return None

    variance = float(np.sum(X * X))
    if variance < 1e-12:
        return None

    U, singular, Vt = np.linalg.svd(X.T @ Y)
    sign = np.ones(3)
    sign[-1] = np.linalg.det(Vt.T @ U.T)
    rotation = Vt.T @ np.diag(sign) @ U.T
    scale = float(np.dot(singular, sign) / variance)

    if not np.isfinite(scale) or scale <= 0:
        return None

    translation = my - scale * (rotation @ mx)
    return scale, rotation, translation


def plot_trajectories(curves, title, path, units):
    import matplotlib.pyplot as plt

    curves = [curve for curve in curves if len(curve[1])]
    if not curves:
        return
    fig = plt.figure(figsize=(7, 5.5))
    axis = fig.add_subplot(111, projection="3d")
    for name, points, color, style in curves:
        axis.plot(*points.T, style, color=color, markersize=3, label=name)
    points = np.concatenate([curve[1] for curve in curves])
    center = (points.min(0) + points.max(0)) / 2
    radius = max(float(np.ptp(points, axis=0).max()) / 2, 1e-5)
    axis.set_xlim(center[0] - radius, center[0] + radius)
    axis.set_ylim(center[1] - radius, center[1] + radius)
    axis.set_zlim(center[2] - radius, center[2] + radius)
    axis.set_box_aspect((1, 1, 1))
    axis.set_xlabel(f"X ({units})")
    axis.set_ylabel(f"Y ({units})")
    axis.set_zlabel(f"Z ({units})")
    axis.set_title(title, fontsize=9)
    axis.legend(fontsize=8)
    fig.savefig(path, dpi=200, bbox_inches="tight")
    plt.close(fig)


def export_cameras(pred, supplied, target, out):
    import matplotlib.pyplot as plt

    count = len(pred["images"])
    P = c2w_from_predictions(pred)
    empty = np.asarray([], dtype=np.int64)
    ci = (
        supplied["camera_prior_index"].astype(int)
        if supplied is not None else empty
    )
    gi = (
        target["camera_prior_index"].astype(int)
        if target is not None else empty
    )
    Q = (
        c2w_from_extrinsic(supplied["prior_extrinsic_w2c"][ci])
        if len(ci) else np.empty((0, 4, 4))
    )
    G = (
        c2w_from_extrinsic(target["prior_extrinsic_w2c"][gi])
        if len(gi) else np.empty((0, 4, 4))
    )

    arrays = {
        "frame_stems": pred["frame_stems"],
        "pred_c2w_native": P,
        "pred_K": pred["intrinsic"],
        "pred_units": pred["units"],
        "camera_prior_index": ci,
        "supplied_c2w_m": Q,
        "gt_camera_index": gi,
        "gt_c2w_m": G,
    }
    if len(ci):
        arrays["supplied_K"] = supplied["prior_intrinsic"][ci]
    if len(gi):
        arrays["gt_K"] = target["prior_intrinsic"][gi]
    write_npz(out / "cameras.npz", **arrays)

    records = []
    ci_set, gi_set = set(ci.tolist()), set(gi.tolist())
    for i in range(count):
        record = {
            "frame_index": i,
            "frame_stem": str(pred["frame_stems"][i]),
            "pred_c2w_native": P[i].tolist(),
            "pred_K_processed_pixels": pred["intrinsic"][i].tolist(),
        }
        if i in ci_set:
            j = int(np.flatnonzero(ci == i)[0])
            record["supplied_c2w_m"] = Q[j].tolist()
            record["supplied_K_processed_pixels"] = supplied["prior_intrinsic"][i].tolist()
        if i in gi_set:
            j = int(np.flatnonzero(gi == i)[0])
            record["gt_c2w_m"] = G[j].tolist()
            record["gt_K_processed_pixels"] = target["prior_intrinsic"][i].tolist()
        records.append(record)
    write_json(out / "cameras.json", {
        "prediction_units": str(pred["units"].item()),
        "pose_convention": "OpenCV_C2W",
        "records": records,
    })

    plot_trajectories(
        [("Prediction", P[:, :3, 3], "tab:blue", "-o")],
        "Native predicted trajectory; no GT alignment",
        out / "trajectory_pred_native.png", str(pred["units"].item()),
    )

    alignment = {}
    if len(gi) or len(ci):
        reference = int(gi[0]) if len(gi) else int(ci[0])
        base = G[0] if len(gi) else Q[0]
        world_to_reference = np.linalg.inv(base)
        curves = []
        gt_centers = None
        if len(gi):
            gt_centers = (world_to_reference[None] @ G)[:, :3, 3]
            curves.append(("GT", gt_centers, "black", "-o"))
        if len(ci):
            prior_centers = (world_to_reference[None] @ Q)[:, :3, 3]
            curves.append(("Supplied prior", prior_centers, "tab:orange", "--x"))

        plot_trajectories(
            curves,
            "GT and supplied prior; one common reference transform",
            out / "trajectory_prior_vs_gt.png", "m",
        )

        if is_metric(pred):
            predicted_local = (np.linalg.inv(P[reference])[None] @ P)[:, :3, 3]
            plot_trajectories(
                curves + [("Prediction", predicted_local, "tab:blue", "-s")],
                "First-camera pose alignment of prediction; NO scale fit",
                out / "trajectory_gt_prior_pred_no_scale_fit.png", "m",
            )
            alignment["metric_prediction"] = {
                "method": "first_camera_pose_only",
                "reference_frame_index": reference,
                "scale_fit": False,
            }

        if len(gi):
            fitted = fit_similarity(
                P[gi, :3, 3],
                gt_centers,
                anchor_first=True,
            )

            if fitted is not None:
                scale, rotation, translation = fitted
                anchor = int(gi[0])

                # Apply the fitted similarity around the reference center.
                # The subtraction form also avoids cancellation at the anchor.
                fitted_centers = (
                    scale
                    * (
                        (P[:, :3, 3] - P[anchor, :3, 3])
                        @ rotation.T
                    )
                    + gt_centers[0]
                )

                np.testing.assert_allclose(
                    fitted_centers[anchor],
                    gt_centers[0],
                    rtol=0,
                    atol=1e-10,
                )

                plot_trajectories(
                    curves + [
                        (
                            "Prediction: anchored GT-fit Sim(3)",
                            fitted_centers,
                            "tab:blue",
                            "-s",
                        )
                    ],
                    (
                        "Shape diagnostic: GT-fitted Sim(3), "
                        "first camera center fixed"
                    ),
                    out / "trajectory_gt_prior_pred_sim3_DIAGNOSTIC.png",
                    "m",
                )

                alignment["sim3_DIAGNOSTIC"] = {
                    "method": "first_center_constrained_sim3",
                    "reference_frame_index": anchor,
                    "first_center_fixed": True,
                    "scale": scale,
                    "rotation": rotation.tolist(),
                    "translation": translation.tolist(),
                    "note": (
                        "Uses GT to fit rotation and scale. "
                        "This is a shape diagnostic, not native metric accuracy. "
                        "The first camera center, not its orientation, is constrained."
                    ),
                }
            else:
                alignment["sim3_DIAGNOSTIC"] = (
                    "Skipped: insufficient non-collinear support."
                )

    fig, axes = plt.subplots(2, 2, figsize=(10, 6), constrained_layout=True)
    for axis, (row, col, name) in zip(
        axes.flat, [(0, 0, "fx"), (1, 1, "fy"), (0, 2, "cx"), (1, 2, "cy")]
    ):
        axis.plot(np.arange(count), pred["intrinsic"][:, row, col], "-s",
                  label="Prediction", color="tab:blue")
        if len(ci):
            axis.plot(ci, supplied["prior_intrinsic"][ci, row, col], "--x",
                      label="Supplied", color="tab:orange")
        if len(gi):
            axis.plot(gi, target["prior_intrinsic"][gi, row, col], "-o",
                      label="GT", color="black")
        axis.set_title(name)
        axis.set_xlabel("Selected frame index")
        axis.set_ylabel("Processed-image pixels")
        axis.legend(fontsize=8)
    fig.savefig(out / "intrinsics_gt_prior_pred.png", dpi=180)
    plt.close(fig)
    write_json(out / "trajectory_alignment.json", alignment)


def export_assets(pred, supplied, target, args, out):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.colors import Normalize

    for folder in (
        "rgb", "depth_pred_native", "depth_float", "valid_mask",
        "depth_input", "depth_gt", "depth_pred", "depth_compare",
    ):
        (out / folder).mkdir(parents=True, exist_ok=True)

    depth = pred["depth"][..., 0]
    support = pixel_support(pred)
    valid = np.isfinite(depth) & (depth > 0) & support
    gt = None
    gt_valid = None
    common_range = None

    if target is not None and len(target["depth_prior_index"]):
        gt = target["prior_depth"][..., 0]
        gt_valid = target["prior_depth_mask"].astype(bool) & support
        if gt_valid.any():
            common_range = depth_limits(
                gt, gt_valid, args.depth_vmin, args.depth_vmax
            )

    native_range = (
        common_range if is_metric(pred) and common_range is not None
        else depth_limits(
            depth, valid,
            args.depth_vmin if gt is None else None,
            args.depth_vmax if gt is None else None,
        )
    )
    cmap = plt.get_cmap("viridis")

    def colorize(values, mask, limits):
        finite_values = np.where(np.isfinite(values), values, limits[0])
        rgb = np.rint(
            cmap(Normalize(*limits, clip=True)(finite_values))[..., :3] * 255
        ).astype(np.uint8)
        rgb[~mask] = 0
        return rgb

    di = (
        set(supplied["depth_prior_index"].astype(int).tolist())
        if supplied is not None else set()
    )
    input_range = None
    if di:
        input_valid = supplied["prior_depth_mask"].astype(bool) & support
        if input_valid.any():
            input_range = common_range or depth_limits(
                supplied["prior_depth"][..., 0], input_valid
            )

    report = {
        "diagnostic_only": True,
        "not_formal_evaluator": True,
        "metric_applied": is_metric(pred),
        "native_units": str(pred["units"].item()),
        "native_display_range": list(native_range),
        "gt_display_range_m": list(common_range) if common_range else None,
        "explicit_valid_pixels": int(support.sum()),
        "per_frame": [],
    }

    for i, stem_value in enumerate(pred["frame_stems"]):
        stem = safe_stem(stem_value)
        rgb = rgb_image(pred, i)
        Image.fromarray(rgb).save(out / "rgb" / f"{stem}.png")
        Image.fromarray(colorize(depth[i], valid[i], native_range)).save(
            out / "depth_pred_native" / f"{stem}.png"
        )
        # Keep numerical depths untouched; save the support separately.
        np.save(out / "depth_float" / f"{stem}.npy", depth[i])
        np.save(out / "valid_mask" / f"{stem}.npy", valid[i])

        if i in di and input_range is not None:
            input_mask = supplied["prior_depth_mask"][i].astype(bool) & support[i]
            Image.fromarray(colorize(
                supplied["prior_depth"][i, ..., 0], input_mask, input_range
            )).save(out / "depth_input" / f"{stem}.png")

        record = {"frame_stem": stem}
        if gt is not None and common_range is not None:
            mask = gt_valid[i]
            record["gt_valid_pixels"] = int(mask.sum())
            aligned = depth[i].copy()
            if mask.any():
                if not np.isfinite(depth[i][mask]).all() or np.any(depth[i][mask] <= 0):
                    raise RuntimeError(f"Invalid prediction on GT-valid support: {stem}")
                scale = float(np.median(gt[i][mask]) / np.median(depth[i][mask]))
                aligned *= scale
                record["median_alignment_factor_DIAGNOSTIC"] = scale
                record["median_aligned_absrel_DIAGNOSTIC"] = float(np.mean(
                    np.abs(aligned[mask] - gt[i][mask]) / gt[i][mask]
                ))
                if is_metric(pred):
                    record["native_metric_absrel_DIAGNOSTIC"] = float(np.mean(
                        np.abs(depth[i][mask] - gt[i][mask]) / gt[i][mask]
                    ))

            shown_depth = depth[i] if is_metric(pred) else aligned
            mode = "metric" if is_metric(pred) else "median_aligned"
            gt_png = colorize(gt[i], mask, common_range)
            pred_png = colorize(shown_depth, mask, common_range)
            Image.fromarray(gt_png).save(out / "depth_gt" / f"{stem}.png")
            Image.fromarray(pred_png).save(
                out / "depth_pred" / f"{stem}_{mode}.png"
            )

            fig, axes = plt.subplots(1, 3, figsize=(12, 3.5), constrained_layout=True)
            title = "Prediction: native metric" if is_metric(pred) else "Prediction: median aligned"
            for axis, image, name in zip(
                axes, (rgb, gt_png, pred_png), ("RGB", "GT depth", title)
            ):
                axis.imshow(image)
                axis.set_title(name, fontsize=9)
                axis.set_axis_off()
            scalar = plt.cm.ScalarMappable(
                norm=Normalize(*common_range, clip=True), cmap=cmap
            )
            fig.colorbar(scalar, ax=list(axes[1:]), label="Depth (m)", shrink=0.85)
            fig.savefig(out / "depth_compare" / f"{stem}.png", dpi=180)
            plt.close(fig)
        report["per_frame"].append(record)

    export_cameras(pred, supplied, target, out)
    write_json(out / "diagnostic.json", report)
    write_json(out / "native_depth_display.json", {
        "range": list(native_range),
        "units": str(pred["units"].item()),
        "alignment": "none",
        "support": "finite positive predicted depth intersected with explicit pixel validity",
        "numerical_depth_modified": False,
        "input_depth_indices": sorted(di),
    })


# ----------------------------------------------------------------------
# Point-cloud export
# ----------------------------------------------------------------------

def point_priority(valid, args):
    ids = np.flatnonzero(valid)
    return (
        np.random.default_rng(args.seed).permutation(ids)
        if args.max_points > 0 else ids
    )


def write_ply(path, points, colors):
    vertices = np.empty(len(points), dtype=[
        ("x", "<f4"), ("y", "<f4"), ("z", "<f4"),
        ("red", "u1"), ("green", "u1"), ("blue", "u1"),
    ])
    for i, name in enumerate(("x", "y", "z")):
        vertices[name] = points[:, i]
    for i, name in enumerate(("red", "green", "blue")):
        vertices[name] = colors[:, i]
    header = (
        "ply\nformat binary_little_endian 1.0\n"
        f"element vertex {len(points)}\n"
        "property float x\nproperty float y\nproperty float z\n"
        "property uchar red\nproperty uchar green\nproperty uchar blue\n"
        "end_header\n"
    )
    with Path(path).open("wb") as stream:
        stream.write(header.encode("ascii"))
        vertices.tofile(stream)


def export_cloud(pred, args, out):
    points, colors, confidence, valid, _ = make_cloud(pred, args.use_point_map)
    ids = point_priority(valid, args)
    if not len(ids):
        raise ValueError("No valid cloud points")
    threshold = float(np.percentile(confidence[ids], args.conf_percentile))
    ids = ids[confidence[ids] >= threshold]
    eligible = len(ids)
    if args.max_points > 0:
        ids = ids[:args.max_points]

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
        "confidence_threshold": threshold,
        "max_points": args.max_points,
        "seed": args.seed,
        "numerical_predictions_modified": False,
    })


# ----------------------------------------------------------------------
# Optional Viser UI
# ----------------------------------------------------------------------

def viewer(pred, args, out, measurements):
    import viser
    import viser.transforms as vtf

    xyz, rgb, confidence, valid, frame_ids = make_cloud(pred, args.use_point_map)
    ids = np.flatnonzero(valid)
    if not len(ids):
        raise ValueError("No valid points to display")
    priority = point_priority(valid, args)
    valid_confidence = confidence[ids]

    center = np.median(xyz[ids], axis=0)
    xyz = xyz - center
    radius = max(float(np.percentile(np.linalg.norm(xyz[ids], axis=1), 80)), 1e-4)
    C = c2w_from_predictions(pred)
    C[:, :3, 3] -= center
    count, _, height, width = pred["images"].shape

    server = viser.ViserServer(host=args.host, port=args.port)
    server.gui.add_markdown(
        f"**Source:** {args.view_source}\n\n"
        f"**Units:** {pred['units'].item()}\n\n"
        f"**Metric:** {is_metric(pred)}\n\n"
        f"**Valid points:** {len(ids):,}\n\n"
        "Point caps/confidence sliders are display-only. "
        "Explicit pixel masks also validate measurement endpoints."
    )
    status = server.gui.add_markdown("")
    drop = server.gui.add_slider(
        "Drop lowest confidence (%)", min=0, max=99.9, step=0.1,
        initial_value=args.conf_percentile,
    )
    frames = server.gui.add_dropdown(
        "Point frames", options=["All"] + [str(i) for i in range(count)],
        initial_value="All",
    )
    cap = server.gui.add_checkbox(
        f"Point budget: {args.max_points:,} (0 = unlimited)",
        initial_value=args.max_points > 0,
    )
    cap.disabled = args.max_points == 0
    size = server.gui.add_slider(
        "Point size / scene radius", min=0.00005, max=0.005, step=0.00005,
        initial_value=args.point_size_ratio,
    )
    camera_size = server.gui.add_slider(
        "Camera size / scene radius", min=0.002, max=0.15, step=0.002,
        initial_value=args.camera_size_ratio,
    )
    show_cameras = server.gui.add_checkbox("Show cameras", initial_value=True)
    camera_id = server.gui.add_dropdown(
        "Camera", options=[str(i) for i in range(count)], initial_value="0"
    )
    jump = server.gui.add_button("Go to selected camera")
    reset = server.gui.add_button("Reset overview")
    capture = server.gui.add_button("Save screenshot")
    preview = server.gui.add_image(rgb_image(pred, 0), label="Selected camera RGB")

    def selected_ids():
        threshold = float(np.percentile(valid_confidence, drop.value))
        keep = confidence[priority] >= threshold
        if frames.value != "All":
            keep &= frame_ids[priority] == int(frames.value)
        picked = priority[keep]
        eligible = len(picked)
        if cap.value and args.max_points > 0:
            picked = picked[:args.max_points]
        return picked, eligible, threshold

    picked, eligible, threshold = selected_ids()
    cloud_options = {}
    if "precision" in inspect.signature(server.scene.add_point_cloud).parameters:
        cloud_options["precision"] = "float32"
    cloud = server.scene.add_point_cloud(
        "/cloud",
        points=np.ascontiguousarray(xyz[picked], dtype=np.float32),
        colors=np.ascontiguousarray(rgb[picked], dtype=np.uint8),
        point_size=radius * size.value,
        point_shape="circle",
        **cloud_options,
    )

    def refresh_status(picked, eligible, threshold):
        status.content = (
            f"Eligible: **{eligible:,}**\n\n"
            f"Queued display points: **{len(picked):,}**\n\n"
            f"Confidence threshold: **{threshold:.6g}**"
        )
        print(
            f"[viewer] queued_points={len(picked):,}, eligible={eligible:,}, "
            f"xyz+rgb_bytes={len(picked) * 15:,}",
            flush=True,
        )

    refresh_status(picked, eligible, threshold)
    update_lock = threading.RLock()

    def update(_=None):
        with update_lock:
            chosen, eligible, threshold = selected_ids()
            with server.atomic():
                cloud.points = np.ascontiguousarray(xyz[chosen], dtype=np.float32)
                cloud.colors = np.ascontiguousarray(rgb[chosen], dtype=np.uint8)
            refresh_status(chosen, eligible, threshold)

    drop.on_update(update)
    frames.on_update(update)
    cap.on_update(update)

    @size.on_update
    def change_size(_):
        cloud.point_size = radius * size.value

    def go_to(client, index):
        if client is None:
            return
        T = vtf.SE3.from_matrix(C[index])
        with client.atomic():
            client.camera.position = T.translation()
            client.camera.wxyz = T.rotation().wxyz
            client.camera.fov = float(
                2 * np.arctan(height / (2 * pred["intrinsic"][index, 1, 1]))
            )

    frustums = []

    def attach_frustum(frustum, index):
        @frustum.on_click
        def clicked(event):
            camera_id.value = str(index)
            go_to(event.client, index)

    for i in range(count):
        T = vtf.SE3.from_matrix(C[i])
        K = pred["intrinsic"][i]
        frustum = server.scene.add_camera_frustum(
            f"/cameras/{i}",
            fov=float(2 * np.arctan(height / (2 * K[1, 1]))),
            aspect=float(width * K[1, 1] / (height * K[0, 0])),
            scale=radius * camera_size.value,
            image=rgb_image(pred, i),
            wxyz=T.rotation().wxyz,
            position=T.translation(),
        )
        attach_frustum(frustum, i)
        frustums.append(frustum)

    @camera_size.on_update
    def change_camera_size(_):
        for frustum in frustums:
            frustum.scale = radius * camera_size.value

    @show_cameras.on_update
    def change_camera_visibility(_):
        for frustum in frustums:
            frustum.visible = show_cameras.value

    @camera_id.on_update
    def change_preview(_):
        preview.image = rgb_image(pred, int(camera_id.value))

    @jump.on_click
    def jump_camera(event):
        go_to(event.client, int(camera_id.value))

    def overview(client):
        if hasattr(client.camera, "near"):
            client.camera.near = max(radius * 1e-5, 1e-7)
        if args.viewpoint_json:
            view = json.loads(Path(args.viewpoint_json).read_text(encoding="utf-8"))
            old_center = np.asarray(view.get(
                "center_subtracted", view.get("display_center_subtracted", [0, 0, 0])
            ))
            position = view.get("position", view.get("camera_position"))
            quaternion = view.get("wxyz", view.get("camera_wxyz"))
            client.camera.position = np.asarray(position) + old_center - center
            client.camera.wxyz = np.asarray(quaternion)
            client.camera.fov = float(view["fov"])
        else:
            client.camera.up_direction = (0, -1, 0)
            client.camera.position = (radius, -0.6 * radius, -2 * radius)
            client.camera.look_at = (0, 0, 0)

    server.on_client_connect(overview)

    @reset.on_click
    def reset_view(event):
        if event.client is not None:
            overview(event.client)

    measurement_labels = []

    def draw_record(record, index):
        points = np.asarray(record["world_points_native"]) - center
        signature = inspect.signature(server.scene.add_line_segments).parameters
        options = (
            {"thickness": 2.5, "thickness_units": "screen"}
            if "thickness" in signature else {"line_width": 2.5}
        )
        server.scene.add_line_segments(
            f"/measure/{index}/line",
            points=points[None].astype(np.float32),
            colors=np.full((1, 2, 3), [255, 80, 40], np.uint8),
            **options,
        )
        measurement_labels.append(server.scene.add_label(
            f"/measure/{index}/label",
            text=f"M{index + 1} {record['label']}",
            position=points.mean(0),
        ))

    for i, record in enumerate(measurements):
        draw_record(record, i)

    with server.gui.add_folder("Distance: processed-image pixels"):
        text_a = server.gui.add_text(
            "A: frame,u,v", initial_value=f"0,{width // 3},{height // 2}"
        )
        text_b = server.gui.add_text(
            "B: frame,u,v", initial_value=f"0,{2 * width // 3},{height // 2}"
        )
        add = server.gui.add_button("Add distance annotation")
        message = server.gui.add_markdown("A/B are processed-image pixel coordinates.")
        preview_a = server.gui.add_image(rgb_image(pred, 0), label="Endpoint A")
        preview_b = server.gui.add_image(rgb_image(pred, 0), label="Endpoint B")

    def parse_endpoint(text):
        values = list(map(int, text.replace(",", " ").split()))
        if len(values) != 3:
            raise ValueError("Expected frame,u,v")
        i, u, v = values
        if not (0 <= i < count and 0 <= u < width and 0 <= v < height):
            raise ValueError("Endpoint outside processed grid")
        return values

    def update_endpoint_preview(_=None):
        try:
            a, b = parse_endpoint(text_a.value), parse_endpoint(text_b.value)
            preview_a.image = marked_image(pred, [(a, "A")])
            preview_b.image = marked_image(pred, [(b, "B")])
        except ValueError as error:
            message.content = str(error)

    text_a.on_update(update_endpoint_preview)
    text_b.on_update(update_endpoint_preview)
    update_endpoint_preview()

    @add.on_click
    def add_measurement(_):
        try:
            record = make_measurement(
                pred, parse_endpoint(text_a.value) + parse_endpoint(text_b.value), args
            )
            measurements.append(record)
            draw_record(record, len(measurements) - 1)
            save_measurements(pred, measurements, out)
            message.content = record["label"]
        except (ValueError, KeyError, np.linalg.LinAlgError) as error:
            message.content = f"Cannot measure: {error}"

    @capture.on_click
    def save_capture(event):
        if event.client is None:
            return
        client = event.client
        render = getattr(client, "get_render", None)
        if render is None:
            render = client.camera.get_render
        with server.atomic():
            for label in measurement_labels:
                label.visible = False
        try:
            image = render(
                height=args.capture_height,
                width=args.capture_width,
                transport_format="png",
            )
        finally:
            with server.atomic():
                for label in measurement_labels:
                    label.visible = True

        canvas = Image.fromarray(image)
        draw = ImageDraw.Draw(canvas)
        try:
            font = ImageFont.truetype("DejaVuSans.ttf", 20)
        except OSError:
            font = ImageFont.load_default()

        rotation = vtf.SO3(np.asarray(client.camera.wxyz)).as_matrix()
        position = np.asarray(client.camera.position)
        h, w = image.shape[:2]
        focal = h / (2 * np.tan(float(client.camera.fov) / 2))
        for i, record in enumerate(measurements):
            midpoint = np.asarray(record["world_points_native"]).mean(0) - center
            local = rotation.T @ (midpoint - position)
            xy = (12, 12 + 28 * i)
            if local[2] > 0:
                u = w / 2 + focal * local[0] / local[2]
                v = h / 2 + focal * local[1] / local[2]
                if 0 <= u < w and 0 <= v < h:
                    xy = (int(u) + 5, int(v) + 5)
            draw.text(
                xy, f"M{i + 1} {record['label']}", font=font,
                fill="white", stroke_width=2, stroke_fill="black",
            )

        folder = out / "screenshots"
        folder.mkdir(exist_ok=True)
        name = str(time.time_ns())
        canvas.save(folder / f"{name}.png")
        write_json(folder / f"{name}.json", {
            "source": args.view_source,
            "position": np.asarray(client.camera.position).tolist(),
            "wxyz": np.asarray(client.camera.wxyz).tolist(),
            "fov": float(client.camera.fov),
            "center_subtracted": center.tolist(),
            "point_size_ratio": size.value,
            "camera_size_ratio": camera_size.value,
            "confidence_drop_percentile": drop.value,
            "point_cap_active": cap.value,
            "max_points": args.max_points,
            "frame": frames.value,
            "cameras_visible": show_cameras.value,
            "measurements": measurements,
        })

    port = server.get_port()
    print(f"Viewer: http://127.0.0.1:{port}", flush=True)
    try:
        while True:
            time.sleep(0.5)
    except KeyboardInterrupt:
        pass
    finally:
        server.stop()


# ----------------------------------------------------------------------
# Entrypoint
# ----------------------------------------------------------------------

def choose_prediction_file(run, space):
    raw = run / "predictions_raw.npz"
    metric = run / "predictions_metric.npz"
    if space == "auto":
        selected = metric if metric.is_file() else raw
    else:
        selected = metric if space == "metric" else raw
    if not selected.is_file():
        raise FileNotFoundError(selected)
    return selected


def main():
    parser = make_parser()
    args = parser.parse_args()
    explicit = {item.split("=", 1)[0] for item in sys.argv[1:] if item.startswith("--")}
    validate_args(parser, args, explicit)

    if args.inspect:
        inspect_scene(args)
        return

    replay = bool(args.saved_run or args.view_npz)
    metadata = {}
    supplied = None

    if args.view_npz:
        if args.pred_space != "auto":
            parser.error("--view_npz already chooses the archive; omit --pred_space")
        prediction_path = Path(args.view_npz).expanduser().resolve()
        run = prediction_path.parent
        if args.gt_compare in {"pose", "depth", "both"}:
            parser.error("A lone prediction NPZ does not provide diagnostic GT")
    else:
        if args.saved_run:
            run = Path(args.saved_run).expanduser().resolve()
        else:
            if not (args.scene_dir or args.image_folder):
                parser.error("New inference needs --scene_dir or --image_folder")
            checkpoint = Path(args.checkpoint).expanduser().resolve()
            if not checkpoint.is_file():
                raise FileNotFoundError(
                    f"Checkpoint missing: {checkpoint}. "
                    "Provide --checkpoint; no automatic weight download is performed."
                )
            args.checkpoint = str(checkpoint)
            for name in (
                "scene_dir", "image_folder", "camera_folder", "depth_folder",
                "gt_camera_folder", "gt_depth_folder", "camera_prior_npz",
                "omni_root", "mask_dir",
            ):
                value = getattr(args, name)
                if value is not None:
                    setattr(args, name, str(Path(value).expanduser().resolve()))

            if args.out_dir is None:
                stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S_%fZ")
                args.out_dir = f"outputs/inference/{stamp}"
            run = Path(args.out_dir).expanduser().resolve()
            if run.exists() and (not run.is_dir() or any(run.iterdir())):
                raise RuntimeError(f"Refusing nonempty/non-directory output: {run}")
            run.mkdir(parents=True, exist_ok=True)
            write_json(run / "run.json", {"arguments": vars(args), "status": "running"})
            try:
                supplied, metadata = load_inputs(args)
                metadata["arguments"] = vars(args).copy()
                metadata["status"] = "inputs_ready"
                write_npz(run / "inputs.npz", **supplied)
                write_json(run / "run.json", metadata)
                run_model(args, run, supplied, metadata)
            except Exception as error:
                failed = json.loads((run / "run.json").read_text(encoding="utf-8"))
                failed.update(status="failed", failure_reason=repr(error))
                write_json(run / "run.json", failed)
                raise

        metadata = json.loads((run / "run.json").read_text(encoding="utf-8"))
        supplied = read_npz(run / "inputs.npz")
        expected_hash = metadata.get("input_sha256")
        if expected_hash and arrays_sha256(supplied) != expected_hash:
            raise RuntimeError("Saved input snapshot hash mismatch")
        prediction_path = choose_prediction_file(run, args.pred_space)

    pred = prepare_prediction(read_npz(prediction_path))
    if supplied is not None:
        np.testing.assert_array_equal(supplied["frame_stems"], pred["frame_stems"])
        np.testing.assert_allclose(supplied["images"], pred["images"], rtol=0, atol=1e-7)
        if "pixel_valid_mask" not in pred and "pixel_valid_mask" in supplied:
            pred["pixel_valid_mask"] = supplied["pixel_valid_mask"]

    # Saved support is retained. Replay overrides only add output restrictions.
    mask_records = metadata.get("mask_records", [])
    if replay and args.mask_dir:
        count, _, height, width = pred["images"].shape
        original_wh = metadata.get("original_size_wh")
        if original_wh is None and "original_size_wh" in pred:
            original_wh = pred["original_size_wh"].astype(int).tolist()
        if original_wh is None:
            raise ValueError(
                "Original RGB size is unavailable for mask validation. "
                "Use a complete --saved_run, or a new archive containing original_size_wh."
            )
        masks, mask_records, _ = load_masks(
            pred["frame_stems"].astype(str).tolist(),
            args.mask_dir, args.mask_template,
            original_wh, (width, height),
            processed=metadata.get("layout", "processed") == "processed",
        )
        pred = dict(pred)
        pred["pixel_valid_mask"] = pixel_support(pred) & masks
        print("Replay mask: output support only; historical model input is unchanged.")

    target = load_targets(run, metadata, supplied, parser, args.gt_compare)

    shown = pred
    if args.view_source == "gt":
        shown = make_gt_prediction(target, pred)
    if args.use_point_map and "world_points" not in shown:
        raise ValueError("Point-head output is unavailable")

    print("MODE:", "REPLAY: no model loaded" if replay else "NEW INFERENCE")
    print("Prediction file:", prediction_path)
    print("Frames:", len(pred["images"]))
    print("Frame stems:", pred["frame_stems"].tolist())
    if supplied is not None:
        print("Source positions:", supplied["source_positions"].tolist())
        print("Camera prior indices:", supplied["camera_prior_index"].tolist())
        print("Depth prior indices:", supplied["depth_prior_index"].tolist())
    print("Units / already metric:", pred["units"].item(), pred["metric_applied"].item())
    print("Point budget:", "unlimited" if args.max_points == 0 else args.max_points)

    base = (
        Path(args.assets_dir).expanduser().resolve()
        if args.assets_dir else run / "assets" / prediction_path.stem
    )
    # Each invocation gets a separate asset directory. No old PNGs/settings
    # are silently mixed with a different mask, unit, GT mode or prediction.
    assets = base / f"export_{time.time_ns()}"
    assets.mkdir(parents=True, exist_ok=False)
    write_npz(
        assets / "pixel_support.npz",
        frame_stems=pred["frame_stems"],
        valid=pixel_support(pred),
    )
    write_json(assets / "export_settings.json", {
        "prediction_file": str(prediction_path),
        "arguments": vars(args),
        "mask_records": mask_records,
        "mask_override_scope": "output_only" if replay and args.mask_dir else None,
        "numerical_predictions_modified": False,
        "note": "Demo diagnostics are not the fixed-protocol evaluator.",
    })

    if not args.no_export:
        export_assets(pred, supplied, target, args, assets)

    session = assets / f"{args.view_source}_view"
    if args.serve or args.measure or args.save_ply or args.save_glb:
        session.mkdir()
        if args.measure and not is_metric(shown) and args.distance_unit != "m":
            print(
                "Raw geometry has arbitrary units. --distance_unit does not "
                "supply a metric scale; measurements remain a.u."
            )
        measurements = [
            make_measurement(shown, pair, args) for pair in args.measure
        ]
        save_measurements(shown, measurements, session)
        write_json(session / "view_settings.json", vars(args))
        for record in measurements:
            print(record["label"])
        if args.save_ply or args.save_glb:
            export_cloud(shown, args, session)
        print("View/measurement output:", session)
        if args.serve:
            viewer(shown, args, session, measurements)

    print("Assets:", assets)


if __name__ == "__main__":
    main()