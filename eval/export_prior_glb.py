#!/usr/bin/env python3
"""Export prior-vs-no-prior reconstructions of ONE scene to GLB for comparison.

Runs the SAME frames twice through the model:
  - none : camera_prior_index = []            (pure vision)
  - gt   : camera_prior_index = all frames    (full GT pose prior, ratio=1.0)

Usage (from repo root):
    python eval/export_prior_glb.py \
        --scene datasets/processed/c3vd/cecum_t4_b \
        --out   outputs/glb/c3vd_cecum_t4_b \
        --num_frames 10
"""
import argparse
import os
import sys

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from eval.eval_prior_pose import load_scene, prepare_frame          # reuse loaders
from vpggt.models.vpggt import VPGGT
from vpggt.utils.geometry import closed_form_inverse_se3
from vpggt.utils.pose_enc import pose_encoding_to_extri_intri
from vpggt.utils.misc import select_first_batch
from visual_util import get_world_points_from_depth, predictions_to_glb
from vpggt.utils.geometry import closed_form_inverse_se3, unproject_depth_map_to_point_map        # [v3.4~]
from visual_util import predictions_to_glb                                                          # [v3.4] no get_world_points_from_depth (reads pose_enc)
from eval.eval_prior_pose import (BASE, load_scene, prep_images, read_depth, pairwise_errors, summarize, scene_key,
                                  SENSOR_PROFILES, corrupt_trajectory, window_dead_reckoning, load_axis_map)

GLB_CONF_THRES = 0.0            # keep all points; matches inference.py default


def build_inputs(scene_dir: str, num_frames: int, target: int, device: str):
    """Sample evenly-spaced frames and pack them into model-ready tensors."""
    frames, c2w_gt, K_all = load_scene(scene_dir)
    if len(frames) < num_frames:
        raise ValueError(f"{scene_dir}: only {len(frames)} frames < {num_frames}")

    idx = np.linspace(0, len(frames) - 1, num_frames).round().astype(int)
    imgs, Ks = [], []
    for k in idx:
        img_t, K2, _ = prepare_frame(frames[k][0], frames[k][1], K_all[k],
                                     target=target, want_depth=False)
        imgs.append(img_t)
        Ks.append(K2)

    images = torch.stack(imgs)[None].to(device)                     # (1,S,3,H,W)
    S, H, W = images.shape[1], images.shape[-2], images.shape[-1]

    w2c = closed_form_inverse_se3(c2w_gt[idx])[:, :3].astype(np.float32)
    extr = torch.from_numpy(w2c)[None].to(device)                   # (1,S,3,4)
    intr = torch.from_numpy(np.stack(Ks))[None].to(device)          # (1,S,3,3)
    return images, extr, intr, S, H, W


def run_and_export(model, images, extr, intr, dims, prior_index,
                   out_path: str, target_dir: str, device: str) -> None:
    """One forward pass with a given prior set → write a GLB file."""
    S, H, W = dims
    zdep = torch.zeros(1, S, H, W, 1, device=device)
    zmask = torch.zeros(1, S, H, W, device=device)

    with torch.no_grad():
        pred = model.inference(images=images, extrinsics=extr, intrinsics=intr,
                               depth=zdep, mask=zmask,
                               depth_prior_index=[],
                               camera_prior_index=prior_index)

    extrinsic, intrinsic = pose_encoding_to_extri_intri(pred["pose_enc"], (H, W))
    pred["extrinsic"] = extrinsic
    pred["intrinsic"] = intrinsic
    pred["images"] = images                                         # GLB needs colors

    pred0 = select_first_batch(pred)                               # drop batch dim
    get_world_points_from_depth(pred0)                            # fills world_points
    glb = predictions_to_glb(
        pred0,
        conf_thres=GLB_CONF_THRES,
        filter_by_frames="All",
        mask_white_bg=False,
        show_cam=True,
        mask_sky=False,
        target_dir=target_dir,
        prediction_mode="Predicted Depth",
    )
    os.makedirs(os.path.dirname(os.path.abspath(out_path)), exist_ok=True)
    glb.export(file_obj=out_path)
    print(f"  ✅ {out_path}")


def to_glb(images, depth, depth_conf, extr_w2c, intr, path, target_dir):
    """All numpy, batch dim removed. depth [S,H,W,1], extr [S,3,4], intr [S,3,3], images [S,3,H,W]."""
    pts = unproject_depth_map_to_point_map(depth, extr_w2c, intr)                                   # [v3.4] explicit E/K, no pose_enc re-decoding
    pred = {"images": images, "world_points_from_depth": pts, "depth_conf": depth_conf, "extrinsic": extr_w2c, "intrinsic": intr}
    glb = predictions_to_glb(pred, conf_thres=0.0, filter_by_frames="All", mask_white_bg=False, show_cam=True, mask_sky=False,
                             target_dir=target_dir, prediction_mode="Predicted Depth")
    glb.export(file_obj=path); print("  ->", path)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--scene", required=True, help="ONE leaf scene dir (has *_cam.npz)")
    ap.add_argument("--out", required=True, help="output path prefix (no extension)")
    ap.add_argument("--checkpoint", default="checkpoints/OmniVGGT.safetensors")
    ap.add_argument("--num_frames", type=int, default=10)
    ap.add_argument("--target_size", type=int, default=518)
    ap.add_argument("--modes", nargs="+", default=["none", "gt"],
                    choices=["none", "gt"], help="which priors to export")
    args = ap.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = VPGGT()
    if args.checkpoint.endswith(".safetensors"):
        from safetensors.torch import load_file
        sd = load_file(args.checkpoint)
    else:
        sd = torch.load(args.checkpoint, map_location="cpu")
    model.load_state_dict(sd, strict=False)
    model.to(device).eval()

    images, extr, intr, S, H, W = build_inputs(
        args.scene, args.num_frames, args.target_size, device)
    dims = (S, H, W)
    target_dir = os.path.dirname(os.path.abspath(args.out))

    # prior index sets: none = [], gt = all frames (ratio 1.0)
    index_sets = {"none": [], "gt": list(range(S))}
    for mode in args.modes:
        print(f"[export] prior={mode}")
        run_and_export(model, images, extr, intr, dims,
                       index_sets[mode], f"{args.out}_{mode}.glb",
                       target_dir, device)


if __name__ == "__main__":
    main()