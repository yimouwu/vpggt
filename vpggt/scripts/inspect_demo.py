"""Read-only inspector for a demo dataset folder.

Prints directory topology, per-extension counts, and format details for
image / pose / depth files so another agent can design a reformat script.
"""

import argparse
import logging
from collections import defaultdict
from pathlib import Path

logging.basicConfig(level=logging.INFO, format="%(message)s")
logger = logging.getLogger("inspect_demo")

IMAGE_EXTS = {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff"}
POSE_EXTS = {".txt", ".json"}
ARRAY_EXTS = {".npy", ".npz"}

PREVIEW_CHARS = 600  # how many chars of a text pose file to echo


def walk_tree(root: Path) -> dict[str, list[Path]]:
    """Group every file under root by its lowercase extension."""
    by_ext: dict[str, list[Path]] = defaultdict(list)
    for path in sorted(root.rglob("*")):
        if path.is_file():
            by_ext[path.suffix.lower()].append(path)
    return by_ext


def print_topology(root: Path, by_ext: dict[str, list[Path]]) -> None:
    """Print subdirectories and per-extension file counts."""
    logger.info("=" * 70)
    logger.info("ROOT: %s", root.resolve())
    logger.info("=" * 70)

    subdirs = sorted(p for p in root.rglob("*") if p.is_dir())
    logger.info("\n[Subdirectories] (%d)", len(subdirs))
    for d in subdirs:
        logger.info("  %s", d.relative_to(root))

    logger.info("\n[File counts by extension]")
    for ext, files in sorted(by_ext.items()):
        logger.info("  %-8s : %d", ext or "<none>", len(files))


def inspect_image(path: Path) -> None:
    """Report size, mode, and dtype of a single image."""
    try:
        from PIL import Image
        import numpy as np

        with Image.open(path) as img:
            arr = np.asarray(img)
        logger.info(
            "  %s | size(WxH)=%s | mode=%s | np.shape=%s | dtype=%s",
            path.name, img.size, img.mode, arr.shape, arr.dtype,
        )
    except Exception as exc:  # noqa: BLE001 - diagnostic tool, report and continue
        logger.warning("  %s | FAILED to read: %s", path.name, exc)


def inspect_text_pose(path: Path) -> None:
    """Echo the raw head of a text/json pose file."""
    text = path.read_text(errors="replace")
    logger.info("  --- %s (first %d chars) ---", path.name, PREVIEW_CHARS)
    logger.info("%s", text[:PREVIEW_CHARS])
    logger.info("  --- end ---")


def inspect_array(path: Path) -> None:
    """Report shape/dtype of .npy or every key inside .npz."""
    import numpy as np

    if path.suffix.lower() == ".npy":
        arr = np.load(path, allow_pickle=True)
        logger.info("  %s | shape=%s | dtype=%s", path.name, arr.shape, arr.dtype)
        _echo_small_matrix(arr)
        return

    with np.load(path, allow_pickle=True) as data:
        logger.info("  %s | keys=%s", path.name, list(data.keys()))
        for key in data.keys():
            arr = data[key]
            logger.info("     [%s] shape=%s dtype=%s", key, arr.shape, arr.dtype)
            _echo_small_matrix(arr)


def _echo_small_matrix(arr) -> None:
    """Print values when the array is pose-sized (<=16 elements)."""
    if hasattr(arr, "size") and arr.size <= 16:
        logger.info("        values=\n%s", arr)


def inspect_samples(by_ext: dict[str, list[Path]], n: int) -> None:
    """Dump format details for the first n files of each relevant type."""
    logger.info("\n" + "=" * 70)
    logger.info("IMAGE SAMPLES")
    logger.info("=" * 70)
    for ext in IMAGE_EXTS & by_ext.keys():
        for path in by_ext[ext][:n]:
            inspect_image(path)

    logger.info("\n" + "=" * 70)
    logger.info("POSE / TEXT SAMPLES")
    logger.info("=" * 70)
    for ext in POSE_EXTS & by_ext.keys():
        for path in by_ext[ext][:n]:
            inspect_text_pose(path)

    logger.info("\n" + "=" * 70)
    logger.info("ARRAY SAMPLES (.npy/.npz)")
    logger.info("=" * 70)
    for ext in ARRAY_EXTS & by_ext.keys():
        for path in by_ext[ext][:n]:
            inspect_array(path)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", required=True, help="Demo folder to inspect")
    parser.add_argument("--samples", type=int, default=2,
                        help="How many sample files per type to detail")
    args = parser.parse_args()

    root = Path(args.root)
    assert root.is_dir(), f"Not a directory: {root}"

    by_ext = walk_tree(root)
    print_topology(root, by_ext)
    inspect_samples(by_ext, args.samples)


if __name__ == "__main__":
    main()