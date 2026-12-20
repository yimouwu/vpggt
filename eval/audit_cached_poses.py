#!/usr/bin/env python3
"""Fixed geometric controls on previously exported camera trajectories.

Use cache_pose_subset.py first. Full coverage uses two prediction sources:
RGB-only and already conditioned. The latter reuses the same prior, so this
blend is correlated and is not a Kalman update. At partial coverage the only
prediction used is RGB-only. The fit sees the supplied prefix and no GT.
"""

import argparse
from collections import defaultdict
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation

from build_paper_panels import write_csv
from cache_pose_subset import DATA, E, F, METRICS, PINS, read, require


def orientation_fit(visual, supplied):
    a, b = visual[:len(supplied)], supplied
    i, j = np.triu_indices(len(b), 1)
    av = np.linalg.norm(a[i, :3, 3] - a[j, :3, 3], axis=1)
    bv = np.linalg.norm(b[i, :3, 3] - b[j, :3, 3], axis=1)
    ok = bv >= E.EPS_T
    if not ok.any() or (av[ok] <= 0).any():
        raise ValueError("Unobservable scale")
    scale = np.exp(np.median(np.log(bv[ok]) - np.log(av[ok])))
    # Orientations constrain roll even on a line of camera centers.
    offsets = Rotation.from_matrix(b[:, :3, :3]) * Rotation.from_matrix(a[:, :3, :3]).inv()
    R = offsets.mean().as_matrix()
    return scale, R


def crossed_stitch(visual, supplied, use_orientation, use_median):
    """Swap the rotation and scale separately, always recentering translations."""
    xyz = visual[:len(supplied), :3, 3]
    target = supplied[:, :3, 3]
    pos_s, pos_R, _ = E.kabsch(xyz, target)
    length_s, ori_R = orientation_fit(visual, supplied)
    R = ori_R if use_orientation else pos_R
    scale = length_s if use_median else pos_s
    t = np.mean(target - scale * (R @ xyz.T).T, axis=0)
    out = E.sim3_apply(visual, scale, R, t)
    out[:len(supplied)] = supplied
    return out


def orient_stitch(visual, supplied, weight):
    """Fit global similarity using rotations and lengths, then edit anchors."""
    if supplied is None or len(supplied) == 0:
        return visual.copy()
    k = len(supplied)
    if not 2 <= k <= len(visual) or not 0 <= weight <= 1:
        raise ValueError("Expected at least two anchors and a convex weight")
    if not np.isfinite(supplied).all() or not np.isfinite(visual).all():
        raise ValueError("Nonfinite input")
    a, b = visual[:k], supplied
    scale, R = orientation_fit(visual, supplied)
    t = np.mean(b[:, :3, 3] - scale * (R @ a[:, :3, 3].T).T, axis=0)
    out = E.sim3_apply(visual, scale, R, t)
    if weight == 0:
        return out
    if weight == 1:
        out[:k] = supplied
        return out
    base = Rotation.from_matrix(out[:k, :3, :3])
    delta = base.inv() * Rotation.from_matrix(supplied[:, :3, :3])
    out[:k, :3, :3] = (base * Rotation.from_rotvec(weight * delta.as_rotvec())).as_matrix()
    out[:k, :3, 3] = (1 - weight) * out[:k, :3, 3] + weight * supplied[:, :3, 3]
    return out


def measurements(gt, pred, k):
    r, t, pairs = E.pairwise_errors(gt, pred)
    require(len(r) == 45 and np.isfinite(t).all(), "Incomplete pair support")
    groups = {"all": np.ones(len(r), dtype=bool)}
    if k < 10:
        groups.update(E.pair_masks(pairs, list(range(k)), len(gt)))
    return {g: E.summarize(r[m], t[m]) for g, m in groups.items()}


def candidates(rgb, conditioned, supplied, k):
    yield "rgb", rgb
    if k == 10:
        yield "conditioned", conditioned
        yield "supplied", supplied
        for source, poses in [("rgb", rgb), ("conditioned", conditioned)]:
            for w in (0., .25, .5, .75, 1.):
                yield f"{source}_w{w:.2f}", orient_stitch(poses, supplied, w)
    else:
        pos = E.copy_on_anchors(rgb, supplied, list(range(k)))
        require(pos is not None, "Position fit degenerate; cannot silently drop a window")
        yield "centers", pos
        yield "orientations", orient_stitch(rgb, supplied, 1.)
        yield "centers_median_scale", crossed_stitch(rgb, supplied, False, True)
        yield "orientations_center_scale", crossed_stitch(rgb, supplied, True, False)


def process(base, data):
    path = base / (data + ".npz")
    meta = read(path.with_suffix(".json"))
    require(F.sha(path) == meta["sha256"], "Subset changed")
    ids = meta["ids"]
    require(len(ids) == len(set(ids)) == DATA[data][0], "Wrong number of windows")
    with np.load(path, allow_pickle=False) as z:
        arrays = {name: z[name] for name in z.files}
    for value in arrays.values():
        require(value.shape == (len(ids), 10, 4, 4), "Unexpected input")
    rows = []
    for i, wid in enumerate(ids):
        gt = arrays["gt"][i]
        for arch in PINS:
            rgb = arrays[arch + "_rgb"][i]
            for q in ("ce", "cn"):
                prior = gt if q == "ce" else arrays["noisy"][i]
                for k in (3, 5, 7, 10):
                    conditioned = arrays[arch + "_" + q][i] if k == 10 else None
                    supplied = prior[:k].copy()
                    for method, pred in candidates(rgb, conditioned, supplied, k):
                        for group, metric in measurements(gt, pred, k).items():
                            row = dict(data=data, arch=arch, condition=q, cameras=k,
                                       method=method, group=group, window=wid)
                            rows.append(dict(**row, **{m: metric[m] for m in METRICS}))
    return rows, meta["reference"]


def aggregate(rows, scope):
    grouped = defaultdict(list)
    for row in rows:
        key = tuple(row[k] for k in ("data", "arch", "condition", "cameras", "method", "group"))
        if scope == "sequence":
            key += (row["window"].split("|")[0],)
        grouped[key].append(row)
    output = []
    for key, items in sorted(grouped.items()):
        summary = {k: v for k, v in items[0].items() if k not in (*METRICS, "window")}
        if scope == "sequence":
            summary["sequence"] = key[-1]
        summary["n"] = len(items)
        # The same mask, ten frames, and no invalid pairs make each group size constant.
        for metric in METRICS:
            summary[metric] = float(np.mean([r[metric] for r in items]))
        output.append(summary)
    return output


def validate(rows, refs):
    table = {(r["data"], r["arch"], r["condition"], r["method"]): r for r in rows if r["cameras"] == 10}
    errors = []
    for d in DATA:
        for a in PINS:
            for q in ("ce", "cn"):
                block = {m: r for (dom, arch, cond, m), r in table.items() if (dom, arch, cond) == (d, a, q)}
                for metric in METRICS:
                    for method, tag in [("conditioned", q), ("rgb", "rgb")]:
                        target = refs[d][a + "_" + tag][metric]
                        errors.append(abs(block[method][metric] - target))
                        errors.append(abs(block[method + "_w0.00"][metric] - target))
                        errors.append(abs(block[method + "_w1.00"][metric] - block["supplied"][metric]))
    require(np.isfinite(errors).all() and max(errors) < 1e-8, f"Changed endpoints: {max(errors)}")
    print(f"{len(errors)} endpoint checks, maximum error {max(errors):.3g} pp")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    args = parser.parse_args()
    records, refs = [], {}
    for d in DATA:
        rows, refs[d] = process(args.base, d)
        records.extend(rows)
        print(d, len(rows), "window scores", flush=True)
    summary = aggregate(records, "domain")
    validate(summary, refs)
    args.out.mkdir(parents=True, exist_ok=False)
    for name, rows in (("scores", summary), ("sequences", aggregate(records, "sequence")), ("windows", records)):
        write_csv(args.out / (name + ".csv"), rows)


if __name__ == "__main__":
    main()
