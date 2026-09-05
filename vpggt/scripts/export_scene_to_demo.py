"""Export a processed c3vd scene into OmniVGGT/VPGGT `example/` demo layout.

Stage A of viz: stride-sample frames, write images/cameras/depths so that
`load_images_and_cameras` can consume them. c3vd stores GT priors only
(camera_pose = c2w 4x4, camera_intrinsics = 3x3), depth/mask as .npy.
"""
from __future__ import annotations

import argparse
import logging
import shutil
from pathlib import Path

import numpy as np

logging.basicConfig(level=logging.INFO, format="%(levelname)s | %(message)s")
logger = logging.getLogger(__name__)

# --- Verified keys from inspect_c3vd_data.py --------------------------------
CAM_POSE_KEY = "camera_pose"           # (4,4) camera-to-world, OpenCV
CAM_INTR_KEY = "camera_intrinsics"     # (3,3)
FRAME_STEM = "frame-{idx:06d}"         # shared stem across the 3 subdirs


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--scene_dir", type=Path, required=True)
    p.add_argument("--out_dir", type=Path, required=True)
    p.add_argument("--stride", type=int, default=5, help="sample every N frames")
    p.add_argument("--max_frames", type=int, default=60,
                   help="cap total sampled frames (viser slows on many frames)")
    p.add_argument("--write_depth", action="store_true",
                   help="also dump GT depth (.npy); omit for camera-only priors")
    return p.parse_args()


def list_frame_stems(scene_dir: Path) -> list[str]:
    """Return sorted per-frame stems, e.g. ['000000', '000001', ...]."""
    stems = sorted(p.name[:-len("_rgb.png")]
                   for p in scene_dir.glob("*_rgb.png"))
    assert stems, f"no *_rgb.png found in {scene_dir}"
    return stems


def sample_indices(n_total: int, stride: int, cap: int) -> list[int]:
    """Stride-subsample then cap total count."""
    idx = list(range(0, n_total, stride))
    return idx[:cap]


def write_camera_txt(path: Path, pose_c2w: np.ndarray, intr: np.ndarray) -> None:
    """Dump extrinsic(4x4) then intrinsic(3x3) as plain text.

    NOTE: confirm ordering against example/office/cameras/frame-000002.txt
    (run: `cat example/office/cameras/frame-000002.txt`). Adjust if needed.
    """
    with path.open("w") as f:
        np.savetxt(f, pose_c2w, fmt="%.8f")
        np.savetxt(f, intr, fmt="%.8f")


def export(args: argparse.Namespace) -> None:
    stems = list_frame_stems(args.scene_dir)
    picked = sample_indices(len(stems), args.stride, args.max_frames)
    logger.info("Sampling %d / %d frames (stride=%d, cap=%d)",
                len(picked), len(stems), args.stride, args.max_frames)

    subdirs = ["images", "cameras"] + (["depths"] if args.write_depth else [])
    for sub in subdirs:
        (args.out_dir / sub).mkdir(parents=True, exist_ok=True)

    for out_i, src_i in enumerate(picked):
        src_stem = stems[src_i]
        dst_stem = FRAME_STEM.format(idx=out_i)

        shutil.copy(args.scene_dir / f"{src_stem}_rgb.png",
                    args.out_dir / "images" / f"{dst_stem}.png")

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