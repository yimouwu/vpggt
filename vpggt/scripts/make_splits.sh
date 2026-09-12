#!/usr/bin/env bash
# Stage-1 filesystem splits.
#
# Usage:
#   bash vpggt/scripts/make_splits.sh --check
#   bash vpggt/scripts/make_splits.sh --check --deep
#   bash vpggt/scripts/make_splits.sh --apply
#   bash vpggt/scripts/make_splits.sh --verify
#
# --apply moves old split views and annotation caches to a backup directory.
# It never deletes datasets/processed.

set -euo pipefail
cd "$(dirname "$0")/../.."

python -u - "$@" <<'PY'
import argparse
import hashlib
import json
import os
import re
import subprocess
import time
from pathlib import Path

ap = argparse.ArgumentParser()
mode = ap.add_mutually_exclusive_group()
mode.add_argument("--check", action="store_true")
mode.add_argument("--apply", action="store_true")
mode.add_argument("--verify", action="store_true")
ap.add_argument("--deep", action="store_true",
                help="Decode every RGB/depth file and inspect camera arrays.")
args = ap.parse_args()

ROOTS = {
    "tartanair_v1": Path("datasets/processed/tartanair"),
    "vkitti2": Path("datasets/processed/processed_vkitti"),
    "tum": Path("datasets/processed/tum"),
    "c3vd": Path("datasets/processed/c3vd"),
}

TUM_TEST = {
    "rgbd_dataset_freiburg3_sitting_halfsphere",
    "rgbd_dataset_freiburg3_walking_halfsphere",
}
TUM_TRAIN = {
    "rgbd_dataset_freiburg3_sitting_xyz",
    "rgbd_dataset_freiburg3_walking_xyz",
}
C3_TEST = {
    "cecum_t4_a",
    "cecum_t4_b",
    "desc_t4_a",
    "trans_t4_a",
    "trans_t4_b",
}

# Frozen against the inventory reviewed for this experimental round.
# train sequences, train frames, test sequences, test frames
EXPECTED = {
    "tartanair_v1": (70, 69171, 0, 0),
    "vkitti2": (28, 12509, 7, 2373),
    "tum": (2, 2042, 2, 2087),
    "c3vd": (17, 7998, 5, 2017),
}

CHECKS = Path("outputs/checks")
CHECKS.mkdir(parents=True, exist_ok=True)

def discover(root):
    if not root.is_dir():
        raise FileNotFoundError(root)

    result = {}
    seen = set()

    for directory, dirs, files in os.walk(root, followlinks=True):
        physical = Path(directory).resolve()
        if physical in seen:
            raise RuntimeError(f"Repeated directory/symlink cycle: {directory}")
        seen.add(physical)

        cams = sorted(f for f in files if f.endswith("_cam.npz"))
        if not cams:
            continue

        dirs[:] = []
        rel = Path(directory).relative_to(root).as_posix()
        result[rel] = {
            "path": Path(directory),
            "physical": physical,
            "cams": cams,
        }

    return dict(sorted(result.items()))

def is_test(name, rel):
    leaf = Path(rel).name

    if name == "tartanair_v1":
        return False

    if name == "vkitti2":
        scene = Path(rel).parts[0]
        if scene not in {"Scene01", "Scene02", "Scene06", "Scene18", "Scene20"}:
            raise RuntimeError(f"Unreviewed VKITTI scene: {rel}")
        return scene == "Scene18"

    if name == "tum":
        if leaf not in TUM_TRAIN | TUM_TEST:
            raise RuntimeError(f"Unreviewed TUM sequence: {rel}")
        return leaf in TUM_TEST

    if leaf in C3_TEST:
        return True
    if not re.fullmatch(r"(cecum|sigmoid|trans)_t[123]_[a-z]", leaf):
        raise RuntimeError(f"Unreviewed C3VD sequence: {rel}")
    return False

def associated_files(directory, camera_name):
    stem = camera_name[:-len("_cam.npz")]

    rgb_candidates = [
        directory / f"{stem}_rgb.png",
        directory / f"{stem}_rgb.jpg",
    ]
    depth_candidates = [
        directory / f"{stem}_depth.npy",
        directory / f"{stem}_depth.png",
    ]

    rgb = next((p for p in rgb_candidates if p.is_file()), None)
    dep = next((p for p in depth_candidates if p.is_file()), None)

    if rgb is None or dep is None:
        raise FileNotFoundError(
            f"Incomplete frame: {directory / stem}; RGB={rgb}, depth={dep}"
        )
    return rgb, dep

def deep_check(name, camera, rgb, depth):
    import cv2
    import numpy as np
    from PIL import Image

    with np.load(camera, allow_pickle=False) as z:
        T = np.asarray(z["camera_pose"], dtype=np.float64)
        K = np.asarray(z["camera_intrinsics"], dtype=np.float64)

    if T.shape != (4, 4) or K.shape != (3, 3):
        raise ValueError(f"Bad camera shapes: {camera}, {T.shape}, {K.shape}")
    if not np.isfinite(T).all() or not np.isfinite(K).all():
        raise ValueError(f"Non-finite camera arrays: {camera}")
    if not np.allclose(T[3], [0, 0, 0, 1], atol=1e-6):
        raise ValueError(f"Bad homogeneous row: {camera}")

    R = T[:3, :3]
    if (not np.allclose(R.T @ R, np.eye(3), atol=2e-3)
            or not np.isclose(np.linalg.det(R), 1.0, atol=2e-3)):
        raise ValueError(f"Invalid rotation: {camera}")
    if K[0, 0] <= 0 or K[1, 1] <= 0:
        raise ValueError(f"Invalid focal length: {camera}")

    with Image.open(rgb) as im:
        im.load()
        W, H = im.size

    if depth.suffix == ".npy":
        d = np.load(depth, allow_pickle=False)
    else:
        # Only the reviewed VKITTI processed PNG contract is supported here.
        if name != "vkitti2":
            raise ValueError(
                f"PNG depth units have not been declared for {name}: {depth}"
            )
        d = cv2.imread(str(depth), cv2.IMREAD_UNCHANGED)
        if d is None:
            raise ValueError(f"Unreadable depth: {depth}")
        d = d.astype(np.float32) / 100.0

    if d.ndim == 3 and d.shape[-1] == 1:
        d = d[..., 0]
    if d.shape != (H, W):
        raise ValueError(f"RGB/depth shape mismatch: {rgb}, {depth}, {d.shape}")

    # Invalid GT depth pixels may legitimately exist. Do not silently
    # reinterpret their units or require every pixel to be valid.
    if not np.any(np.isfinite(d) & (d > 0)):
        print(f"[warn] no positive finite depth pixels: {depth}")

catalogs = {}
plan = {}
all_physical = set()

# Validate ALL domains before changing any split.
for name, root in ROOTS.items():
    print(f"[scan] {name}: {root}; deep={args.deep}", flush=True)
    checked_frames = 0
    catalog = discover(root)
    catalogs[name] = catalog
    train, test = [], []

    for rel, item in catalog.items():
        if item["physical"] in all_physical:
            raise RuntimeError(f"Repeated physical sequence: {item['physical']}")
        all_physical.add(item["physical"])

        for camera_name in item["cams"]:
            rgb, dep = associated_files(item["path"], camera_name)
            if args.deep:
                deep_check(name, item["path"] / camera_name, rgb, dep)
            checked_frames += 1
            if args.deep and checked_frames % 500 == 0:
                print(
                    f"[deep] {name}: checked {checked_frames} frames",
                    flush=True,
                )

        row = {
            "sequence": rel,
            "frames": len(item["cams"]),
            "camera_names_sha256": hashlib.sha256(
                "\n".join(item["cams"]).encode()
            ).hexdigest(),
        }
        (test if is_test(name, rel) else train).append(row)

    got = (
        len(train), sum(x["frames"] for x in train),
        len(test), sum(x["frames"] for x in test),
    )
    if got != EXPECTED[name]:
        raise RuntimeError(
            f"{name}: expected {EXPECTED[name]}, found {got}. "
            "The input inventory changed; review it before proceeding."
        )

    plan[name] = {"root": str(root), "train": train, "test": test}
    print(
        f"{name}: train={got[0]} ({got[1]} frames), "
        f"test={got[2]} ({got[3]} frames), "
        f"min_train_sequence={min(x['frames'] for x in train)}"
    )

blob = json.dumps(plan, sort_keys=True, indent=2)
plan_sha = hashlib.sha256(blob.encode()).hexdigest()
(CHECKS / "split_plan.json").write_text(blob, encoding="utf-8")
print("split_plan_sha256:", plan_sha)

def verify_views():
    for name, domain in plan.items():
        physical_sets = {}
        for side in ("train", "test"):
            root = Path(f"datasets/splits/{name}_{side}")
            actual = discover(root)
            expected = {x["sequence"]: x for x in domain[side]}

            if set(actual) != set(expected):
                raise RuntimeError(
                    f"{name}/{side}: split members do not match the plan"
                )

            for rel, item in actual.items():
                original = catalogs[name][rel]
                if item["physical"] != original["physical"]:
                    raise RuntimeError(f"Wrong symlink target: {root / rel}")
                if item["cams"] != original["cams"]:
                    raise RuntimeError(f"Frame membership mismatch: {root / rel}")

            physical_sets[side] = {
                x["physical"] for x in actual.values()
            }

        if physical_sets["train"] & physical_sets["test"]:
            raise RuntimeError(f"Physical train/test overlap: {name}")

    print("[verify] actual split views match the reviewed plan")

if args.verify:
    verify_views()
    marker = Path("datasets/annotations/stage1_build_complete.json")
    if not marker.is_file():
        raise RuntimeError("Missing cache-build marker")
    state = json.loads(marker.read_text())
    if state["split_plan_sha256"] != plan_sha:
        raise RuntimeError("Cache-build marker belongs to a different split")
    for name in ROOTS:
        for version in range(1, 6):
            p = Path(
                f"datasets/annotations/{name}_train/"
                f"noisy_extrinsics_v{version}.joblib"
            )
            if not p.is_file() or p.stat().st_size == 0:
                raise RuntimeError(f"Missing/empty noisy version: {p}")
    print("[verify] build marker and five noisy-version files are present")
    raise SystemExit(0)

if not args.apply:
    print("[check] no split or annotation cache was modified")
    raise SystemExit(0)

stamp = time.strftime("%Y%m%d_%H%M%S") + f"_{os.getpid()}"
backup = Path("outputs/data_prepare_backups") / stamp
staging = Path("datasets/splits") / f".stage1_staging_{stamp}"
backup.mkdir(parents=True, exist_ok=False)
staging.mkdir(parents=True, exist_ok=False)

# Build all new symlink views before replacing the old views.
for name, domain in plan.items():
    for side in ("train", "test"):
        target = staging / f"{name}_{side}"
        target.mkdir()
        for row in domain[side]:
            rel = row["sequence"]
            dst = target / rel
            dst.parent.mkdir(parents=True, exist_ok=True)
            dst.symlink_to(catalogs[name][rel]["physical"], target_is_directory=True)

for name in ROOTS:
    for side in ("train", "test"):
        old = Path(f"datasets/splits/{name}_{side}")
        if old.exists() or old.is_symlink():
            old.rename(backup / old.name)
        (staging / old.name).rename(old)

    # Explicitly isolate old annotations, rather than trusting use_cache=True.
    ann = Path(f"datasets/annotations/{name}_train")
    if ann.exists() or ann.is_symlink():
        ann.rename(backup / f"{name}_annotations")

staging.rmdir()

marker = Path("datasets/annotations/stage1_build_complete.json")
if marker.exists():
    marker.rename(backup / marker.name)

verify_views()

commands = [
    ["python", "vpggt/datasets/tartanair_v1.py", "--build"],
    ["python", "vpggt/datasets/vkitti2.py", "--build"],
    ["python", "vpggt/datasets/tum_rgbd.py", "--build"],
    ["python", "vpggt/datasets/c3vd.py", "--build"],
    [
        "python", "vpggt/scripts/generate_noisy_priors.py",
        "--n_versions", "5", "--overwrite",
    ],
]
for command in commands:
    print("[run]", " ".join(command), flush=True)
    subprocess.run(command, check=True)

marker.parent.mkdir(parents=True, exist_ok=True)
marker.write_text(
    json.dumps(
        {
            "split_plan_sha256": plan_sha,
            "backup": str(backup),
            "status": "built; content validation is a separate step",
        },
        indent=2,
    ),
    encoding="utf-8",
)
print("[done] split views and training caches rebuilt")
print("[backup]", backup)
PY