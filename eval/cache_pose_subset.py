#!/usr/bin/env python3
"""Verify a pinned final-task archive and extract only poses for CPU controls.

Run from the project root. The seven camera sequences are required to replay
the original full-trajectory corruption. The exporter never reads RGB or depth
from the datasets. It verifies each complete prediction file before loading C.
The output belongs with the private experiment files.
"""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

import eval_final as F
from eval_final import E, require


PINS = {
    "omni": "c9c3772b9bbfc648fa95ebffb3d9ff856f21e9b9712685eb0f98add53897969d",
    "vpggt": "04de9c7894444af60315191c9f8d458385343079c74ba4f5962dff553dad1bcc",
}
DATA = {"tum": (20, 2, "inertial_handheld"), "c3vd": (45, 5, "em_tracker")}
CONDITIONS = ("rgb", "ce", "cn")
METRICS = ("AUC30", "AUC30_dir", "RTA5")


def read(p):
    return json.loads(p.read_text())


def check_errors(gt, estimate, row, prefix=""):
    rr, tt, pairs = E.pairwise_errors(gt, estimate)
    require(len(rr) == len(tt) == 45 and np.isfinite(tt).all(), "Expected all 45 pairs")
    np.testing.assert_array_equal(pairs, row["pairs"])
    for values, label in [(rr, "rot"), (tt, "tra")]:
        np.testing.assert_allclose(values, row[prefix + label], atol=1e-5, rtol=0)
    return rr, tt


def pins(folder, arch, domain):
    pin, cov = read(folder / "run.json"), read(folder / "coverage.json")
    nw, ns, profile = DATA[domain]
    require(pin["protocol"] == F.PROTOCOL and pin["method"] == arch, "Wrong worker")
    require(pin["checkpoint_sha256"] == PINS[arch], "Wrong checkpoint")
    require(pin["worker_sha256"] == F.sha(F.__file__)
            and pin["legacy_evaluator_sha256"] == F.sha(E.__file__), "Evaluator changed")
    require((pin["seed"], pin["stride"], pin["frames"]) == (4242, 3, 10), "Wrong sampling")
    require(pin["domain"]["name"] == domain + "-eval" and pin["domain"]["profile"] == profile
            and pin["domain"]["fps"] == 30 and len(pin["plan"]) == ns, "Wrong domain")
    require(cov["status"] == "complete" and not cov["smoke"] and not pin["smoke"]
            and set(cov["conditions"]) == set(CONDITIONS)
            and cov["planned_windows_per_condition"] == nw, "Incomplete archive")
    return pin["plan"]


def windows(plan, domain):
    for item in plan:
        sid = item["scene_id"]
        root = Path("datasets/processed").resolve()
        scene = (root / sid).resolve()
        require(scene.parent == root / domain and E.scene_identity(scene) == sid, "Unexpected scene")
        frames, camera, _, _ = E.load_scene(str(scene))
        require(len(frames) == item["n_frames"], "Different sequence length")
        starts = E.window_starts(len(frames), 10, 3, 10)
        require(starts == item["starts"], "Different sampling plan")
        noise = E.scale_noise_profile(E.SENSOR_PROFILES[DATA[domain][2]], 1.0)
        rng = np.random.default_rng([4242, E.scene_key(scene), 1])
        perturbed = E.corrupt_trajectory(camera.copy(), noise, default_dt=1/30, rng=rng, sample_grade=False)
        for start in starts:
            idx = start + np.arange(10) * 3
            wid = f"{sid}|start={start}|f=10|s=3"
            files = [Path(frames[i][0]).name for i in idx]
            yield wid, idx.tolist(), files, camera[idx], np.asarray(perturbed)[idx]


def one_domain(base, domain):
    folders = {a: base / f"{a}_{domain}" for a in PINS}
    plans = [pins(folder, a, domain) for a, folder in folders.items()]
    require(plans[0] == plans[1], "Mismatched plans")
    archive = {}
    reference = {}
    for a, folder in folders.items():
        summaries = {r["condition"]: r for r in read(folder / "summary.json")}
        for c in CONDITIONS:
            summary = summaries[c]
            require(summary["n_windows"] == DATA[domain][0] and summary["n_pairs_T"] == 45 * DATA[domain][0],
                    "Incomplete reference")
            reference[a, c] = summary
            archive[a, c] = []
    output = []
    for wid, idx, files, gt, noisy in windows(plans[0], domain):
        key = hashlib.sha256(wid.encode()).hexdigest()[:20]
        inputs, supplied = set(), {}
        record = {"gt": gt, "noisy": noisy}
        for (a, c), rows in archive.items():
            folder = folders[a] / c
            row = read(folder / (key + ".json"))
            require(row["window_id"] == wid and row["source_indices"] == idx
                    and row["frame_files"] == files and row["condition"] == c, "Input mismatch")
            inputs.add(row["content_sha256"])
            require(supplied.setdefault(c, row["supplied_sha256"]) == row["supplied_sha256"],
                    "Different supplied inputs")
            path = folder / (key + ".npz")
            require(row["prediction_file"] == path.name and F.sha(path) == row["prediction_sha256"],
                    f"Prediction changed: {path}")
            with np.load(path, allow_pickle=False) as data:
                estimate = data["C"].copy()
            require(estimate.shape == (10, 4, 4), "Unexpected pose shape")
            check_errors(gt, estimate, row)
            if c != "rgb":
                check_errors(gt, gt if c == "ce" else noisy, row, "prior_")
            record[a + "_" + c] = estimate
            rows.append(row)
        require(len(inputs) == 1 and all(inputs), "Different images or supervision")
        output.append((wid, record))
        if len(output) % 5 == 0:
            print(domain, len(output), "windows verified", flush=True)
    require(len(output) == len(set(wid for wid, _ in output)) == DATA[domain][0], "Invalid window set")
    refs = {}
    for (a, c), rows in archive.items():
        ref = reference[a, c]
        for field in ("content", "supplied"):
            digest = F.object_sha([(r["window_id"], r[field + "_sha256"]) for r in rows])
            require(digest == ref["window_digest" if field == "content" else "supplied_digest"],
                    "Different reference digest")
        refs[a + "_" + c] = {m: ref[m] for m in METRICS}
    return dict(ids=[wid for wid, _ in output], reference=refs), output


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base", type=Path, default=Path("outputs/final_tasks_20260926T154200"))
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    packed = {data: one_domain(args.base, data) for data in DATA}
    args.out.mkdir(parents=True, exist_ok=False)
    for domain, (meta, rows) in packed.items():
        arrays = {k: np.stack([r[k] for _, r in rows]) for k in rows[0][1]}
        dest = args.out / (domain + ".npz")
        np.savez(dest, **arrays)
        meta["sha256"] = F.sha(dest)
        (args.out / (domain + ".json")).write_text(json.dumps(meta, allow_nan=False, indent=2) + "\n")
        print(domain, len(rows), "windows,", 6 * len(rows), "verified predictions,", meta["sha256"])


if __name__ == "__main__":
    main()
