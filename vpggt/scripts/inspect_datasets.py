"""
Inspect processed dataset structure without listing every file.
Outputs a compact summary for AI-assisted dataset loader writing.

Usage (from repo root):
    python eval/inspect_datasets.py \
        --root datasets/processed \
        --output outputs/dataset_structure.txt
"""
import os
import sys
import argparse
import re
from collections import defaultdict

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

OUTPUT_LINES: list[str] = []

def emit(s: str = "") -> None:
    print(s)
    OUTPUT_LINES.append(s)


def file_pattern(names: list[str]) -> str:
    """Collapse e.g. ['000000_rgb.png','000001_rgb.png',...] → '{:06d}_rgb.png ×N'."""
    if not names:
        return "(empty)"
    # Replace leading zero-padded numbers with placeholder
    collapsed: dict[str, int] = defaultdict(int)
    for n in names:
        key = re.sub(r"^\d+", "{:0Nd}", n)
        collapsed[key] += 1
    parts = []
    for pat, cnt in sorted(collapsed.items()):
        parts.append(f"{pat} ×{cnt}" if cnt > 1 else pat)
    return "  |  ".join(parts)


def sample_npz_keys(path: str) -> str:
    """Return the keys inside a .npz file."""
    try:
        import numpy as np
        d = np.load(path, allow_pickle=False)
        return "{" + ", ".join(sorted(d.files)) + "}"
    except Exception as e:
        return f"(load error: {e})"


def inspect_leaf(leaf_dir: str, indent: str) -> None:
    """Show file-pattern summary + one sample per unique extension."""
    try:
        all_files = sorted(os.listdir(leaf_dir))
    except PermissionError:
        emit(f"{indent}  [permission denied]")
        return

    if not all_files:
        emit(f"{indent}  (empty)")
        return

    emit(f"{indent}  files: {file_pattern(all_files)}")

    # Sample one file per unique suffix → show npz keys
    seen_ext: set[str] = set()
    for fn in all_files:
        ext = os.path.splitext(fn)[1]
        if ext in seen_ext:
            continue
        seen_ext.add(ext)
        if ext == ".npz":
            fpath = os.path.join(leaf_dir, fn)
            emit(f"{indent}  sample {fn}: {sample_npz_keys(fpath)}")


def inspect_dataset(ds_root: str, max_depth: int = 4, _depth: int = 0,
                    _indent: str = "") -> None:
    """
    Recursively walk the dataset tree.
    - At leaf directories (contain files, not sub-dirs): show file pattern.
    - At branch directories: show first 3 children + count of the rest.
    - Stop descending beyond max_depth.
    """
    try:
        entries = sorted(os.listdir(ds_root))
    except PermissionError:
        emit(f"{_indent}  [permission denied]")
        return

    dirs  = [e for e in entries if os.path.isdir(os.path.join(ds_root, e))]
    files = [e for e in entries if os.path.isfile(os.path.join(ds_root, e))]

    # Leaf: no sub-directories
    if not dirs:
        inspect_leaf(ds_root, _indent)
        return

    # Branch: show sub-dirs, collapse if many similar ones
    if _depth >= max_depth:
        emit(f"{_indent}  ... (depth limit, {len(dirs)} sub-dirs, {len(files)} files)")
        return

    # Heuristic: if >3 dirs and they look homogeneous (all match same pattern), collapse
    SHOW_N = 3
    for i, d in enumerate(dirs):
        child_path = os.path.join(ds_root, d)
        if i < SHOW_N:
            emit(f"{_indent}  [{d}]/")
            inspect_dataset(child_path, max_depth, _depth + 1, _indent + "    ")
        elif i == SHOW_N:
            emit(f"{_indent}  ... (+{len(dirs) - SHOW_N} more dirs: "
                 f"{', '.join(dirs[SHOW_N:SHOW_N+4])}"
                 f"{'...' if len(dirs) > SHOW_N+4 else ''})")
            break

    if files:
        emit(f"{_indent}  loose files: {file_pattern(files)}")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--root",   default="datasets/processed")
    ap.add_argument("--output", default="outputs/dataset_structure.txt")
    ap.add_argument("--depth",  type=int, default=5,
                    help="Max recursion depth (default 5)")
    args = ap.parse_args()

    emit("=" * 70)
    emit(f"PROCESSED DATASET STRUCTURE SUMMARY")
    emit(f"root: {os.path.abspath(args.root)}")
    emit("=" * 70)

    try:
        top_entries = sorted(os.listdir(args.root))
    except FileNotFoundError:
        emit(f"ERROR: {args.root} not found"); return

    datasets = [e for e in top_entries
                if os.path.isdir(os.path.join(args.root, e))
                and e != "mast3r_data"]

    for ds in datasets:
        ds_path = os.path.join(args.root, ds)
        emit()
        emit("─" * 70)
        emit(f"DATASET: {ds}/")
        emit("─" * 70)
        inspect_dataset(ds_path, max_depth=args.depth, _depth=0, _indent="")

    emit()
    emit("=" * 70)
    emit("END OF SUMMARY")
    emit("=" * 70)

    os.makedirs(os.path.dirname(os.path.abspath(args.output)), exist_ok=True)
    with open(args.output, "w") as f:
        f.write("\n".join(OUTPUT_LINES) + "\n")
    print(f"\n✅ Saved to: {args.output}")


if __name__ == "__main__":
    main()