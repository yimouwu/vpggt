"""Export a processed c3vd scene into OmniVGGT/VPGGT `example/` demo layout.

Stage A of viz: sample frames (stride OR evenly-spaced), optionally bake the
endoscope validity mask into RGB (invalid -> black) so downstream
`--mask_black_bg` filters them. c3vd stores GT priors only
(camera_pose = c2w 4x4, camera_intrinsics = 3x3), depth/mask as .npy.
"""
from __future__ import annotations

import argparse
import logging
import shutil
from pathlib import Path

import numpy as np
from PIL import Image

logging.basicConfig(level=logging.INFO, format="%(levelname)s | %(message)s")
logger = logging.getLogger(__name__)

# --- Verified keys from inspect_c3vd_data.py --------------------------------
CAM_POSE_KEY = "camera_pose"           # (4,4) camera-to-world, OpenCV
CAM_INTR_KEY = "camera_intrinsics"     # (3,3)
FRAME_STEM = "frame-{idx:06d}"         # shared stem across subdirs


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--scene_dir", type=Path, required=True)
    p.add_argument("--out_dir", type=Path, required=True)
    # --- sampling: num_frames (evenly across WHOLE seq) overrides stride ---
    p.add_argument("--num_frames", type=int, default=None,
                   help="evenly sample N frames across the FULL sequence "
                        "(best for whole-organ reconstruction)")
    p.add_argument("--stride", type=int, default=5,
                   help="fallback: keep every Nth frame (may not span all)")
    p.add_argument("--max_frames", type=int, default=60,
                   help="cap for stride mode only")
    # --- endoscope mask ---
    p.add_argument("--apply_mask", action="store_true",
                   help="bake mask.npy into RGB (invalid pixels -> black); "
                        "pair with inference --mask_black_bg")
    p.add_argument("--write_depth", action="store_true",
                   help="also dump GT depth (.npy); omit for camera-only priors")
    return p.parse_args()


def list_frame_stems(scene_dir: Path) -> list[str]:
    """Return sorted per-frame stems, e.g. ['000000', '000001', ...]."""
    stems = sorted(p.name[:-len("_rgb.png")]
                   for p in scene_dir.glob("*_rgb.png"))
    assert stems, f"no *_rgb.png found in {scene_dir.resolve()}"
    return stems


def select_indices(n_total: int, args: argparse.Namespace) -> list[int]:
    """Even coverage (num_frames) vs. fixed-gap truncated (stride)."""
    if args.num_frames is not None:
        idx = np.linspace(0, n_total - 1, args.num_frames).round().astype(int)
        return sorted(set(idx.tolist()))
    return list(range(0, n_total, args.stride))[:args.max_frames]


def bake_mask(rgb_path: Path, mask: np.ndarray) -> np.ndarray:
    """Load RGB and zero-out pixels where mask is False (H,W,3 uint8)."""
    img = np.asarray(Image.open(rgb_path).convert("RGB"))
    assert img.shape[:2] == mask.shape, \
        f"rgb {img.shape[:2]} vs mask {mask.shape} mismatch"
    out = img.copy()
    out[~mask] = 0
    return out


def write_camera_txt(path: Path, pose_c2w: np.ndarray, intr: np.ndarray) -> None:
    """Dump extrinsic(3x4) then intrinsic(3x3), matching example/meadow format.

    Official parser expects 3-row extrinsic (drop the homogeneous [0,0,0,1] row)
    followed immediately by the 3x3 intrinsic. Writing the 4th row shifts the
    intrinsic offset and makes the parser reject the camera.
    """
    with path.open("w") as f:
        np.savetxt(f, pose_c2w[:3], fmt="%.8f")   # (3,4), NOT (4,4)
        np.savetxt(f, intr, fmt="%.8f")


def export(args: argparse.Namespace) -> None:
    stems = list_frame_stems(args.scene_dir)
    picked = select_indices(len(stems), args)
    mode = f"num_frames={args.num_frames}" if args.num_frames else \
           f"stride={args.stride}, cap={args.max_frames}"
    logger.info("Sampling %d / %d frames (%s), span=[%d..%d]",
                len(picked), len(stems), mode, picked[0], picked[-1])

    subdirs = ["images", "cameras"] + (["depths"] if args.write_depth else [])
    for sub in subdirs:
        (args.out_dir / sub).mkdir(parents=True, exist_ok=True)

    for out_i, src_i in enumerate(picked):
        src_stem, dst_stem = stems[src_i], FRAME_STEM.format(idx=out_i)
        rgb_src = args.scene_dir / f"{src_stem}_rgb.png"
        rgb_dst = args.out_dir / "images" / f"{dst_stem}.png"

        if args.apply_mask:
            mask = np.load(args.scene_dir / f"{src_stem}_mask.npy").astype(bool)
            Image.fromarray(bake_mask(rgb_src, mask)).save(rgb_dst)
        else:
            shutil.copy(rgb_src, rgb_dst)

        cam = np.load(args.scene_dir / f"{src_stem}_cam.npz")
        write_camera_txt(args.out_dir / "cameras" / f"{dst_stem}.txt",
                         cam[CAM_POSE_KEY], cam[CAM_INTR_KEY])

        if args.write_depth:
            dep = np.load(args.scene_dir / f"{src_stem}_depth.npy")
            np.save(args.out_dir / "depths" / f"{dst_stem}.npy",
                    dep.astype(np.float32))

    logger.info("Done. Exported %d frames to %s", len(picked), args.out_dir)


if __name__ == "__main__":
    export(parse_args())