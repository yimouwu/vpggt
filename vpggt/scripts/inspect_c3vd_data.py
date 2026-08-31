"""Inspect processed c3vd files and the noisy-prior annotation cache.

Answers two questions:
  1. What keys/shapes/dtypes live in *_cam.npz / *_depth.npy / *_mask.npy?
  2. Where are noisy extrinsics, and how do they index back to this scene?
"""
from __future__ import annotations

import argparse
import logging
from pathlib import Path

import numpy as np

logging.basicConfig(level=logging.INFO, format="%(message)s")
logger = logging.getLogger(__name__)


def _describe(name: str, arr: np.ndarray) -> None:
    logger.info("  %-14s shape=%-18s dtype=%-10s range=[%.4g, %.4g]",
                name, str(arr.shape), str(arr.dtype),
                float(np.nanmin(arr)), float(np.nanmax(arr)))


def inspect_frame(scene_dir: Path, stem: str) -> None:
    """Dump every array inside one frame's cam/depth/mask files."""
    logger.info("=== Frame %s in %s ===", stem, scene_dir)

    cam_path = scene_dir / f"{stem}_cam.npz"
    if cam_path.exists():
        cam = np.load(cam_path, allow_pickle=True)
        logger.info("[cam.npz] keys = %s", list(cam.files))
        for k in cam.files:
            v = cam[k]
            if isinstance(v, np.ndarray) and v.dtype != object:
                _describe(k, v)
            else:
                logger.info("  %-14s (object) value=%s", k, v)
            # Print small matrices in full — pose/intrinsics are worth seeing.
            if isinstance(v, np.ndarray) and v.dtype != object and v.size <= 16:
                logger.info("    %s", np.array2string(v, precision=4))

    for tag in ("depth", "mask"):
        path = scene_dir / f"{stem}_{tag}.npy"
        if path.exists():
            arr = np.load(path)
            logger.info("[%s.npy]", tag)
            _describe(tag, arr)


def inspect_scene_counts(scene_dir: Path) -> None:
    """Count per-modality files to confirm they're 1:1 per frame."""
    for tag in ("rgb", "cam", "depth", "mask"):
        ext = "png" if tag == "rgb" else ("npz" if tag == "cam" else "npy")
        n = len(list(scene_dir.glob(f"*_{tag}.{ext}")))
        logger.info("scene has %4d  *_%s.%s files", n, tag, ext)


def inspect_annotation_cache(anno_dir: Path) -> None:
    """Show GT extrinsics list, seq_ranges, and any noisy_extrinsics_v*.joblib."""
    import joblib

    logger.info("\n=== Annotation cache %s ===", anno_dir)
    if not anno_dir.exists():
        logger.info("(cache dir does not exist)")
        return

    extr_path = anno_dir / "extrinsics.joblib"
    if extr_path.exists():
        extr = joblib.load(extr_path)
        logger.info("extrinsics.joblib: list len=%d, elem shape=%s",
                    len(extr), np.asarray(extr[0]).shape)

    sr_path = anno_dir / "seq_ranges.joblib"
    if sr_path.exists():
        seq_ranges = joblib.load(sr_path)
        logger.info("seq_ranges.joblib: %d sequences", len(seq_ranges))
        for i, (s, e) in enumerate(seq_ranges[:10]):
            logger.info("  seq[%d] = (%d, %d)  -> %d frames", i, s, e, e - s)

    for f in sorted(anno_dir.glob("noisy_extrinsics_v*.joblib")):
        noisy = joblib.load(f)
        logger.info("%s: list len=%d, elem shape=%s",
                    f.name, len(noisy), np.asarray(noisy[0]).shape)


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--scene_dir", type=Path,
                   default=Path("vpggt/datasets/processed/c3vd/trans_t4_b"))
    p.add_argument("--stem", type=str, default="000000")
    p.add_argument("--anno_dir", type=Path,
                   default=Path("datasets/annotations/c3vd_train"))
    return p.parse_args()


if __name__ == "__main__":
    args = parse_args()
    inspect_scene_counts(args.scene_dir)
    inspect_frame(args.scene_dir, args.stem)
    inspect_annotation_cache(args.anno_dir)