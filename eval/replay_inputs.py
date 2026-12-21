#!/usr/bin/env python3
"""Rebuild v3.5 ten-view inputs and verify each against the archived predictions.

Run at the project root. The output contains private images and reference
geometry. It must never be published. This caches observations, not inference
results. A cached scene still has to match the pinned input and prior errors.
"""

import argparse
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
from contextlib import ExitStack
import hashlib
from itertools import combinations
import json
from pathlib import Path
import re

from audit_prior_pairs import (BASE_DEFAULT, PAIRS, PROFILES, STUDY, identify,
                               paired_rows, sources)


def fixed_count_masks(n, k):
    """Every camera mask with k known poses, using view zero as reference."""
    if not 0 <= k <= n or n < 1:
        raise ValueError("Invalid mask size")
    if k == 0:
        return [()]
    return [(0, *extra) for extra in combinations(range(1, n), k - 1)]


def group_for_pair(mask, i, j):
    if i == j:
        raise ValueError("Need two distinct views")
    return "".join("A" if x in mask else "U" for x in (i, j))


def balanced_masks():
    """Matched swaps for views 5 and 6 (zero-based 4 and 5).

    Three common anchors (including view zero) and two donor positions form
    a block. Flipping either treatment swaps exactly one camera with its donor.
    Different blocks can reuse masks and are not independent observations.
    """
    rest = (1, 2, 3, 6, 7, 8, 9)
    for common in combinations(rest, 2):
        for a, b in combinations([x for x in rest if x not in common], 2):
            block = {}
            for i in (4, a):
                for j in (5, b):
                    mask = tuple(sorted((0, *common, i, j)))
                    block[group_for_pair(mask, 4, 5)] = mask
            yield block


def scene_path(root, sid):
    root = root.resolve()
    path = (root / sid).resolve()
    if not sid or Path(sid).is_absolute() or path == root or not path.is_relative_to(root):
        raise ValueError("Invalid scene path")
    return path


def validate_records(rows):
    seen = set()
    for row in rows:
        start = row["start"]
        wid = row["window_id"]
        if (wid in seen or wid != f"{row['scene_id']}|start={start}|f=10|s=3"
                or start < 0 or row["idx"] != list(range(start, start + 30, 3))
                or len(row["frame_files"]) != 10 or not row["eval_depth"]
                or not re.fullmatch("[0-9a-f]{64}", row["input_sha256"])):
            raise ValueError(f"Invalid or duplicate window: {wid}")
        seen.add(wid)


def plan(base):
    result = []
    for data, paths in sources(base).items():
        count = 0
        with ExitStack() as stack:
            streams = {k: map(json.loads, stack.enter_context(p.open()))
                       for k, p in paths.items() if k[2] == 0}
            for batch in paired_rows(streams):
                if any(identify(w) != (data, k) for k, w in batch.items()):
                    raise ValueError("Changed worker or condition")
                sample = batch["C2", "none", 0]
                row = {k: sample[k] for k in (
                    "data", "scene_id", "window_id", "input_sha256", "start",
                    "idx", "frame_ids", "frame_files", "fps", "z_far", "eval_depth", "key"
                )}
                row["prior"] = batch["C2", "noisy", 0]["rows"]["prior@1.00"]
                row["file"] = f"{len(result):04d}.npz"
                result.append(row)
                count += 1
        if count != STUDY[data][2]:
            raise ValueError(f"Wrong window count for {data}")
    validate_records(result)
    return result


def check_payload(evaluator, record, payload):
    import numpy as np
    ims = payload["images"].astype(np.float32) / 255.0
    sha = hashlib.sha256()
    for value in (ims, payload["C"], payload["K"], payload["depth"]):
        sha.update(value.tobytes())
    if sha.hexdigest() != record["input_sha256"]:
        raise ValueError("Different input content: " + record["window_id"])
    r, t, pairs = evaluator.pairwise_errors(payload["C"], payload["noisy"])
    reference = record["prior"]
    if reference["cam_idx"] != list(range(10)) or list(map(tuple, pairs)) != PAIRS:
        raise ValueError("Incomplete prior support")
    np.testing.assert_array_equal(reference["pairs"], pairs)
    for label, errors in (("rot", r), ("tra", t)):
        np.testing.assert_allclose(reference[label], errors, atol=1e-5, rtol=0,
                                   equal_nan=False, err_msg=record["window_id"])


def prepare_scene(evaluator, rows, out):
    import cv2
    import numpy as np
    first = rows[0]
    sid = first["scene_id"]
    scene = scene_path(Path("datasets/processed"), sid)
    cache = None
    results = []
    for row in rows:
        if (row["scene_id"] != sid or row["key"] != evaluator.scene_key(scene)
                or row["fps"] != first["fps"] or row["data"] != first["data"]):
            raise ValueError("Inconsistent scene metadata")
        target = out / row["file"]
        if not target.exists():
            if cache is None:
                frames, trajectory, intrinsics, ids = evaluator.load_scene(str(scene))
                profile = evaluator.scale_noise_profile(
                    evaluator.SENSOR_PROFILES[PROFILES[row["data"]]], 1.0)
                noisy = evaluator.corrupt_trajectory(
                    trajectory.copy(), profile, default_dt=1.0 / row["fps"],
                    rng=np.random.default_rng([4242, row["key"], 1]), sample_grade=False)
                cache = frames, trajectory, intrinsics, ids, np.asarray(noisy)
            frames, trajectory, intrinsics, ids, noisy = cache
            idx = row["idx"]
            files = [frames[i][0] for i in idx]
            if ids[idx].tolist() != row["frame_ids"] or [Path(x).name for x in files] != row["frame_files"]:
                raise ValueError("Different input frames")
            images, scales = evaluator.prep_images(files)
            K = intrinsics[idx].copy()
            for j, (sx, sy) in enumerate(scales):
                K[j, 0] *= sx
                K[j, 1] *= sy
            size = (images.shape[-1], images.shape[-2])
            divisor = 100 if row["data"] == "vkitti-eval" else None
            depths = np.stack([
                cv2.resize(evaluator.read_depth(frames[i][1], divisor), size,
                           interpolation=cv2.INTER_NEAREST) for i in idx
            ])
            payload = dict(images=np.rint(images.numpy() * 255).astype(np.uint8),
                           C=trajectory[idx], K=K, depth=depths, noisy=noisy[idx])
            check_payload(evaluator, row, payload)
            temporary = target.with_suffix(".tmp.npz")
            np.savez(temporary, **payload)
            temporary.replace(target)
        with np.load(target, allow_pickle=False) as data:
            check_payload(evaluator, row, data)
        record = {k: v for k, v in row.items() if k != "prior"}
        record["sha256"] = hashlib.sha256(target.read_bytes()).hexdigest()
        results.append(record)
    return results


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--base", type=Path, default=Path(BASE_DEFAULT))
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--workers", type=int, default=1)
    p.add_argument("--smoke", action="store_true")
    args = p.parse_args()
    import eval_prior_pose as evaluator
    evaluator.cv2.setNumThreads(1)
    evaluator.torch.set_num_threads(1)
    rows = plan(args.base)
    args.out.mkdir(exist_ok=True, parents=True, mode=0o700)
    scenes = defaultdict(list)
    used = set()
    for row in rows:
        if args.smoke and row["data"] in used:
            continue
        used.add(row["data"])
        scenes[row["scene_id"]].append(row)
    print("Planned", len(scenes), "scenes", sum(map(len, scenes.values())), "windows", flush=True)
    records = []
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        tasks = [pool.submit(prepare_scene, evaluator, items, args.out) for items in scenes.values()]
        for task in as_completed(tasks):
            part = task.result()
            records.extend(part)
            print(len(records), "verified", part[0]["scene_id"], flush=True)
    if len(records) != (len(STUDY) if args.smoke else len(rows)):
        raise ValueError("Missing outputs")
    manifest = args.out / ("smoke.jsonl" if args.smoke else "windows.jsonl")
    text = "".join(json.dumps(r, sort_keys=True) + "\n" for r in sorted(records, key=lambda r: r["file"]))
    if manifest.exists() and manifest.read_text() != text:
        raise ValueError("Refusing to replace a different manifest")
    manifest.write_text(text)
    print("PASS", len(records), hashlib.sha256(text.encode()).hexdigest())


if __name__ == "__main__":
    main()
