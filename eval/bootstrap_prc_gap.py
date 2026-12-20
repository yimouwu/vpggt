#!/usr/bin/env python3
"""Replay paired, scene-clustered C2 minus C1 intervals on the frozen main run.

Only full camera coverage with no depth is eligible. Both depth conditions
reuse the same physical window IDs. Checking for duplicate IDs without first
selecting the experimental condition can silently change the estimand.

The interval describes resampling of the observed scenes only. It cannot
represent training variance. With two scenes there are just three possible
cluster compositions, regardless of how many bootstrap replicates are drawn.
"""
import argparse
from collections import defaultdict
import csv
import json
import math
from pathlib import Path
import random

from prior_evidence import CHECKPOINTS, PROFILES


BASE_DEFAULT = "outputs/bench_stage1_C1C2_e2_main_evalg4_20260919T051859/results"
METRICS = ("AUC30", "AUC15", "RTA5", "RTA2", "RRA5", "ATE")
# Dataset name, number of distinct sequence IDs, physical windows, camera-only
# AUC30 reference deltas (exact, noisy) in percentage points.
STUDY = {
    "v2": ("TartanAir-V2", 66, 660, 1.185, 0.846),
    "vkitti-eval": ("Virtual KITTI 2", 7, 70, 0.214, 0.194),
    "tum-eval": ("TUM RGB-D", 2, 20, 9.419, 5.481),
    "c3vd-eval": ("C3VD", 5, 45, 19.057, 5.083),
}


def quality(cond, data):
    if float(cond["depth_ratio"]) != 0 or cond["prior"] == "none":
        return None
    if cond["prior"] == "gt" and not cond["profile"] and cond["level"] == 0:
        return "exact"
    if cond["prior"] == "noisy":
        if cond["level"] != 1.0:
            return None
        if cond["profile"] == PROFILES[data]:
            return "noisy"
    raise RuntimeError(f"Unexpected prior condition for {data}: {cond}")


def load_windows(base):
    store = defaultdict(dict)
    for path in sorted(Path(base).glob("job-*/*.windows.jsonl")):
        with path.open() as handle:
            for line in handle:
                d = json.loads(line)
                data, arch = d["data"], d["arch"]
                if data not in STUDY:
                    continue
                q = quality(d["condition"], data)
                if not q:
                    continue
                if (arch not in ("C1", "C2") or d["ckpt_sha8"] != CHECKPOINTS[arch]
                        or not path.parent.name.endswith("-" + arch)
                        or d["protocol"] != "v3.5" or d["status"] != "ok"
                        or d["split_role"] != "dev" or d["amp"] is not False
                        or (d["frames"], d["stride"], d["K"], d["seed"]) != (10, 3, 4, 4242)
                        or d["condition"].get("spec")):
                    raise RuntimeError(f"Run does not match the pinned study: {path}")
                row = d["rows"]["final@1.00"]
                if row["cam_idx"] != list(range(10)):
                    raise RuntimeError("Invalid full coverage mask")
                metrics = row["metrics"]
                if not all(math.isfinite(metrics[m]) for m in METRICS):
                    raise RuntimeError(f"Non-finite metric in {path}")
                cell = store[arch, data, q]
                wid = d["window_id"]
                if wid in cell:
                    raise RuntimeError(f"duplicate window in {arch}/{data}/{q}: {wid}")
                identity = (d["scene"], d["input_sha256"], metrics["support_sha256"])
                if not all(identity):
                    raise RuntimeError("Missing pairing metadata")
                cell[wid] = (identity, metrics)
    return store


def paired(store, data, quality, metric):
    a = store.get(("C1", data, quality), {})
    b = store.get(("C2", data, quality), {})
    if not a or a.keys() != b.keys():
        raise RuntimeError(f"Unpaired windows for {data}/{quality}")
    out = []
    for wid, (identity, first) in a.items():
        other, second = b[wid]
        if identity != other:
            raise RuntimeError(f"Unmatched input or support for {wid}")
        out.append((identity[0], first[metric], second[metric]))
    return out


def scene_cluster_bootstrap(samples, n_boot=10000, seed=0):
    """Weight windows equally, drawing whole sequences with replacement."""
    by_scene = defaultdict(list)
    for scene, a, b in samples:
        by_scene[scene].append(b - a)
    scenes = list(by_scene)
    if not scenes or n_boot < 1:
        raise ValueError("Supply paired scenes and a positive number of draws")
    point = sum(sum(vals) for vals in by_scene.values()) / len(samples)
    rng = random.Random(seed)
    boots = []
    n = len(scenes)
    for _ in range(n_boot):
        chosen = [scenes[rng.randrange(n)] for _ in range(n)]
        ds = [d for s in chosen for d in by_scene[s]]
        boots.append(sum(ds) / len(ds))
    boots.sort()
    return point, boots[int(0.025 * n_boot)], boots[int(0.975 * n_boot)], n


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base", default=BASE_DEFAULT)
    parser.add_argument("--out", default="outputs/paper_evidence/prc_bootstrap_ci")
    parser.add_argument("--n_boot", type=int, default=10000)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()
    store = load_windows(args.base)
    rows = []
    lines = [
        f"C2 minus C1, full camera only. Scene draws: {args.n_boot}, seed: {args.seed}.",
        "ATE is lower-better. Intervals are descriptive, conditional on observed scenes.",
    ]
    for data, (name, ns, nw, exact, noisy) in STUDY.items():
        for q, target in [("exact", exact), ("noisy", noisy)]:
            for metric in METRICS:
                samples = paired(store, data, q, metric)
                if len(samples) != nw or len({s for s, _, _ in samples}) != ns:
                    raise RuntimeError(f"Incomplete support for {name}/{q}")
                point, lo, hi, n = scene_cluster_bootstrap(samples, args.n_boot, args.seed)
                if metric == "AUC30" and abs(point - target) > 0.01:
                    raise RuntimeError(f"Camera-only AUC30 mismatch: {name}/{q}: {point} vs {target}")
                rows.append(dict(dataset=name, quality=q, metric=metric, n_windows=nw,
                                 n_scenes=n, C2_minus_C1=point, ci_lo=lo, ci_hi=hi))
                lines.append(f"{name} {q} {metric} {point:.6g} [{lo:.6g}, {hi:.6g}] ({n} scenes)")
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    with (out / "prc_bootstrap_ci.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    summary = "\n".join(lines) + "\n"
    (out / "summary.txt").write_text(summary, encoding="utf-8")
    print(summary)


if __name__ == "__main__":
    main()
