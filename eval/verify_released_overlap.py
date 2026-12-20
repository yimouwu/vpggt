#!/usr/bin/env python3
"""Verify overlap between pinned released-weight results from two evaluators.

The two workers serialize input hashes differently. Compute both hashes on
the same bytes and compare the recorded errors, including the original
position-only stitch. No model is instantiated or run. Images remain local.
"""

import argparse
import csv
import hashlib
import json
from pathlib import Path

import cv2
import numpy as np

from cache_pose_subset import DATA, E, F, PINS, check_errors, pins, read, require, windows
from build_paper_panels import write_csv


def released(base, data):
    with (base / "paper_evidence/released/all_rows.csv").open() as f:
        rows = list(csv.DictReader(f))
    result = {}
    for row in rows:
        if (row["arch"] not in ("omnivggt", "A1") or row["data"] != data + "-eval"
                or row["row"] != "final" or float(row["depth_ratio"]) != 0
                or float(row["camera_ratio"]) not in (0, 1)):
            continue
        q = {"none": "rgb", "gt": "ce", "noisy": "cn"}[row["condition"].split(":")[0]]
        key = row["arch"], q
        require(key not in result, "Duplicate reference")
        name = f"{key[0]}__{data}-eval__f10s3__{row['eval_id']}.windows.jsonl"
        path = base / "bench_stage1_v35_r2/problem" / name
        with path.open() as f:
            records = [json.loads(line) for line in f]
        by_id = {r["window_id"]: r for r in records}
        require(len(records) == len(by_id) == DATA[data][0], "Incomplete support")
        result[key] = by_id
    require(len(result) == 6, "Expected six streams per domain")
    return result


def input_hashes(scene, idx, gt, noisy):
    frames = [scene[i] for i in idx]
    ims, scales = E.prep_images([f[0] for f in frames])
    _, _, height, width = ims.shape
    intrinsics, depths = [], []
    for (rgb, depth), (sx, sy) in zip(frames, scales, strict=True):
        camera = str(rgb).rsplit("_rgb.", 1)[0] + "_cam.npz"
        with np.load(camera, allow_pickle=False) as z:
            K = np.array(z["camera_intrinsics"], dtype=np.float64)
        K[0] *= sx
        K[1] *= sy
        intrinsics.append(K)
        depths.append(cv2.resize(E.read_depth(depth, None), (width, height), interpolation=cv2.INTER_NEAREST))
    K = np.stack(intrinsics)
    payload = ims.numpy(), gt, K, np.stack(depths)
    raw = hashlib.sha256()
    for x in payload:
        raw.update(x.tobytes())
    supplied = {c: F.arrays_sha(payload[0], pose, K if pose is not None else None, None, None)
                for c, pose in (("rgb", None), ("ce", gt), ("cn", noisy))}
    return raw.hexdigest(), F.arrays_sha(*payload), supplied


def verify(base, data):
    final = base / "final_tasks_20260926T154200" / ("omni_" + data)
    plan = pins(final, "omni", data)
    old = released(base, data)
    prev = None
    for wid, idx, files, gt, noisy in windows(plan, data):
        sid = wid.split("|")[0]
        if sid != prev:
            frames = E.load_scene(str(Path("datasets/processed") / sid))[0]
            prev = sid
        raw, typed, supplied = input_hashes(frames, idx, gt, noisy)
        key = hashlib.sha256(wid.encode()).hexdigest()[:20]
        new = {q: read(final / q / (key + ".json")) for q in supplied}
        with np.load(final / "rgb" / (key + ".npz"), allow_pickle=False) as z:
            rgb = z["C"]
        for (a, q), records in old.items():
            r, other = records[wid], new[q]
            c = r["condition"]
            require((r["protocol"], r["arch"], r["ckpt_sha8"]) == ("v3.5", a, PINS["omni"][:8])
                    and r["idx"] == idx == other["source_indices"]
                    and r["frame_files"] == files == other["frame_files"]
                    and other["window_id"] == wid and not r["depth_idx"] and c["depth_ratio"] == 0,
                    "Different settings")
            require(c["prior"] == dict(rgb="none", ce="gt", cn="noisy")[q]
                    and (q != "cn" or (c["profile"], c["level"]) == (DATA[data][2], 1.0)),
                    "Different noise condition")
            require(raw == r["input_sha256"] and typed == other["content_sha256"]
                    and supplied[q] == other["supplied_sha256"], f"Different pixels or poses: {wid}")
            rows = r["rows"]
            last = rows["final@0.00" if q == "rgb" else "final@1.00"]
            require(last["pairs"] == other["pairs"], "Different pairs")
            if q == "rgb" or a == "omnivggt":
                for field in ("rot", "tra"):
                    np.testing.assert_allclose(last[field], other[field], rtol=0, atol=1e-5)
            if q != "rgb":
                prior = gt if q == "ce" else noisy
                check_errors(gt, prior, rows["prior@1.00"])
                for k in (3, 5, 7):
                    tag = f"@{k/10:.2f}"
                    require(rows["final" + tag]["cam_idx"] == list(range(k)), "Different mask")
                    check_errors(gt, E.copy_on_anchors(rgb, prior, list(range(k))), rows["copy" + tag])
            yield dict(data=data, arch=a, condition=q, window=wid, identity="matched")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base", type=Path, default=Path("outputs"))
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    rows = []
    for data in DATA:
        rows.extend(verify(args.base, data))
        print(data, "verified", DATA[data][0], "windows", flush=True)
    write_csv(args.out, rows)


if __name__ == "__main__":
    main()
