#!/usr/bin/env python3
"""Paired post-processing for the complete stage-1 v3.5 ten-view sweep.

Separate changing pair membership from changes on identical pairs. This is a
descriptive audit of already recorded predictions. The two models are different
checkpoints. Subtracting the RGB-only gap does not isolate a training effect.
"""

import argparse
from collections import defaultdict
from contextlib import ExitStack
from functools import lru_cache
from itertools import combinations, product, zip_longest
import json
import math
from pathlib import Path
from statistics import fmean

from bootstrap_prc_gap import BASE_DEFAULT, STUDY
from build_paper_panels import get, load, write_csv
from prior_evidence import CHECKPOINTS, PROFILES


PAIRS = list(combinations(range(10), 2))
GROUPS = ("AA", "AU", "UU")
ARCHES = ("C1", "C2")
METRICS = ("AUC30", "AUC30_dir")
TOL = 1e-8
CONDITIONS = [("none", k) for k in (0, 3, 5, 7, 10)] + list(product(("gt", "noisy"), (0, 10)))


def strict_gap(value, reference, key):
    if not math.isfinite(value) or not math.isclose(value, reference, rel_tol=0, abs_tol=TOL):
        raise ValueError(f"Mismatch {key}: {value} vs {reference}")
    return abs(value - reference)


def points(rot, tra, directed):
    """Single-pair contribution to the sum of the 30 cumulative bin counts."""
    if not (0 <= rot <= 180 and 0 <= tra <= 180):
        raise ValueError("Expected two finite angles and full pair support")
    e = max(rot, tra if directed else min(tra, 180 - tra))
    return 0 if e > 30 else 30 - min(29, int(e))


@lru_cache(None)
def masks(k):
    groups = {"all": list(range(len(PAIRS)))}
    if k in (3, 5, 7):
        for i, (a, b) in enumerate(PAIRS):
            name = "AA" if b < k else "AU" if a < k else "UU"
            groups.setdefault(name, []).append(i)
            if (a < 3 or a >= 7) and (b < 3 or b >= 7):
                groups.setdefault("fixed_" + name, []).append(i)
    return groups


def split_change(start_counts, end_counts, start_gaps, end_gaps):
    """Symmetric decomposition. Group means may themselves reflect membership."""
    mix = within = 0.0
    for n, m, a, b in zip(start_counts, end_counts, start_gaps, end_gaps, strict=True):
        w, v = n / sum(start_counts), m / sum(end_counts)
        mix += (v - w) * (a + b) / 2
        within += (w + v) * (b - a) / 2
    return mix, within


def paired_rows(streams):
    """Require the same ordered windows on every stream, including the last."""
    seen = set()
    for batch in zip_longest(*streams.values()):
        if any(w is None for w in batch):
            raise ValueError("Unequal stream lengths")
        for key in ("window_id", "input_sha256", "scene", "frame_ids"):
            if not batch[0][key] or any(w[key] != batch[0][key] for w in batch):
                raise ValueError(f"Unpaired {key}")
        wid = batch[0]["window_id"]
        if wid in seen:
            raise ValueError(f"Duplicate window {wid}")
        seen.add(wid)
        yield dict(zip(streams, batch))


def identify(w):
    data, arch, c = w["data"], w["arch"], w["condition"]
    q, depth = c["prior"], len(w["depth_idx"])
    noisy = q == "noisy"
    if (data not in STUDY or arch not in ARCHES or w["ckpt_sha8"] != CHECKPOINTS[arch]
            or w["status"] != "ok" or w["protocol"] != "v3.5" or w["split_role"] != "dev"
            or (w["frames"], w["stride"], w["K"], w["seed"]) != (10, 3, 4, 4242)
            or w["amp"] is not False or w["flags"]["use_prior_init"] != (arch == "C2")
            or (q, depth) not in CONDITIONS or w["depth_idx"] != list(range(depth))
            or c["depth_ratio"] != depth / 10 or c["spec"] or c["level"] != int(noisy)
            or c["profile"] != (PROFILES[data] if noisy else "")):
        raise ValueError(f"Unexpected study row {w['window_id']}")
    return data, (arch, q, depth)


def sources(base):
    paths = defaultdict(dict)
    for p in sorted(Path(base).glob("job-*/*.windows.jsonl")):
        with p.open() as f:
            data, key = identify(json.loads(next(f)))
        if key in paths[data] or not p.parent.name.endswith("-" + key[0]):
            raise ValueError(f"Ambiguous job {p}")
        paths[data][key] = p
    for data in STUDY:
        if set(paths[data]) != {(a, q, z) for a in ARCHES for q, z in CONDITIONS}:
            raise ValueError(f"Incomplete sweep for {data}")
    return paths


def scores(row, k, support):
    if (row["cam_idx"] != list(range(k)) or list(map(tuple, row["pairs"])) != PAIRS
            or not support or row["metrics"]["support_sha256"] != support):
        raise ValueError("Expected identical pair support and a prefix mask")
    for metric in METRICS:
        values = [points(r, t, metric.endswith("_dir"))
                  for r, t in zip(row["rot"], row["tra"], strict=True)]
        if len(values) != len(PAIRS):
            raise ValueError("Incomplete pair errors")
        strict_gap(100 * fmean(values) / 30, row["metrics"][metric], metric)
        yield values


def accumulate(data, batch, stats):
    """Keep per-window scores for reporting paired wins and losses."""
    prior = {}
    support = batch["C1", "none", 0]["rows"]["final@0.00"]["metrics"]["support_sha256"]
    for key, w in batch.items():
        if identify(w) != (data, key):
            raise ValueError("Job identity changed")
        a, q, depth = key
        rows = w["rows"]
        ks = [0] if q == "none" else [10] if depth else [3, 5, 7, 10]
        if q != "none":
            p = rows["prior@1.00"]
            raw = p["pairs"], p["rot"], p["tra"]
            if prior.setdefault(q, raw) != raw:
                raise ValueError("The supplied camera errors differ")
        for k in ks:
            stages = ["final"]
            if k:
                stages.append("prior" if k == 10 else "copy")
                r = rows[f"prior@{k/10:.2f}"]
                ids = [i for i, (u, v) in enumerate(PAIRS) if v < k]
                for field, src in zip(("pairs", "rot", "tra"), prior[q]):
                    if r[field] != [src[i] for i in ids]:
                        raise ValueError("Different prior on the shared prefix")
            for stage in stages:
                r = rows[f"{stage}@{k/10:.2f}"]
                for metric, vals in zip(METRICS, scores(r, k, support), strict=True):
                    # Also score the same RGB-only prediction on every subgroup.
                    for target in ((0, 3, 5, 7) if k == depth == 0 else (k,)):
                        for g, ix in masks(target).items():
                            if target != k and g == "all":
                                continue
                            score = 100 * sum(vals[i] for i in ix) / (30 * len(ix))
                            stats[a, q, depth, k, stage, metric, target, g].append(score)


def compare(data, stats, reference, scenes):
    rows, sequences, errors = [], [], []
    for (a, q, z, k, stage, metric, target, g), vector in stats.items():
        if not g.startswith("fixed_") and target == k:
            label = stage if g == "all" else f"{stage}:{g}"
            ref = get(reference, a, data, q, label, k / 10, z / 10)
            if (ref["ckpt_sha8"] != CHECKPOINTS[a]
                    or int(ref["n_pairs_T"]) != len(vector) * len(masks(k)[g])
                    or int(ref["n_windows"]) != len(scenes)
                    or (q == "noisy" and ref["condition"].split("@")[0] != "noisy:" + PROFILES[data])):
                raise ValueError(f"Reference support mismatch: {ref['eval_id']}")
            errors.append(strict_gap(fmean(vector), float(ref[metric]), (a, data, q, z, k, label, metric)))
        if a != "C1" or stage != "final" or not k:
            continue
        def values(arch, method):
            return stats[arch, q, z, k, method, metric, k, g]

        def visual(arch):
            return stats[arch, "none", 0, 0, "final", metric, 0 if g == "all" else k, g]

        baseline = "prior" if k == 10 else "copy"
        c1, c2 = vector, values("C2", "final")
        ref1, ref2 = values("C1", baseline), values("C2", baseline)
        rgb1, rgb2 = visual("C1"), visual("C2")
        s, t, b1, b2, v, w = map(fmean, (c1, c2, ref1, ref2, rgb1, rgb2))
        key = dict(data=data, quality=q, depth=z, cameras=k, metric=metric, group=g)
        row = dict(**key, n_windows=len(scenes), pairs_per_window=len(masks(k)[g]),
                   C1=s, C2=t, gap=t-s, rgb1=v, rgb2=w, rgb_gap=w-v,
                   change_C1=s-v, change_C2=t-w, change_gap=(t-w)-(s-v),
                   baseline=baseline, base1=b1, base2=b2, C2_minus_base2=t-b2)
        for name, other in (("C1", c1), ("base2", ref2), ("rgb2", rgb2)):
            ds = [x-y for x, y in zip(c2, other, strict=True)]
            row["wins_vs_" + name] = sum(d > TOL for d in ds)
            row["ties_vs_" + name] = sum(abs(d) <= TOL for d in ds)
            row["losses_vs_" + name] = sum(d < -TOL for d in ds)
        rows.append(row)
        by_scene = defaultdict(list)
        for item in zip(scenes, c1, c2, ref2, rgb1, rgb2, strict=True):
            by_scene[item[0]].append(item[1:])
        for name, samples in by_scene.items():
            x, y, b, u, v = map(fmean, zip(*samples))
            sequences.append(dict(**key, sequence=name, n=len(samples), gap=y-x,
                                  change_C2=y-v, change_gap=(y-v)-(x-u), C2_minus_base2=y-b))
    return rows, sequences, errors


def decomposition(rows):
    for data, q, metric in product(STUDY, ("gt", "noisy"), METRICS):
        table = {(r["cameras"], r["group"]): r for r in rows
                 if (r["data"], r["quality"], r["metric"], r["depth"]) == (data, q, metric, 0)}
        def get_three(k, col):
            return [table[k, g][col] for g in GROUPS]
        mix, within = split_change(*(get_three(k, col) for col in ("pairs_per_window", "gap")
                                     for k in (3, 7)))
        start, end = (table[k, "all"]["gap"] for k in (3, 7))
        err = strict_gap(mix + within, end - start, (data, q, metric))
        yield dict(data=data, quality=q, metric=metric, start=start, end=end,
                   delta=end-start, composition=mix, within=within, abs_error=err)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base", default=BASE_DEFAULT)
    parser.add_argument("--trained", default="outputs/paper_evidence/trained/all_rows.csv")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    reference = load(args.trained)
    paths = sources(args.base)
    results, sequences, errs = [], [], []
    for data, (_, ns, nw, _, _) in STUDY.items():
        stats, scenes = defaultdict(list), []
        with ExitStack() as stack:
            streams = {key: map(json.loads, stack.enter_context(p.open())) for key, p in paths[data].items()}
            for batch in paired_rows(streams):
                scenes.append(batch["C1", "none", 0]["scene"])
                accumulate(data, batch, stats)
        if len(scenes) != nw or len(set(scenes)) != ns:
            raise ValueError(f"Incomplete {data}")
        r, s, e = compare(data, stats, reference, scenes)
        results.extend(r)
        sequences.extend(s)
        errs.extend(e)
        print(data, len(scenes), "windows,", len(set(scenes)), "sequences")
    changes = list(decomposition(results))
    args.out.mkdir(parents=True, exist_ok=True)
    for name, table in (("paired_scores", results), ("by_sequence", sequences), ("composition", changes)):
        write_csv(args.out / f"{name}.csv", table)
        print(name, len(table))
    print(f"Checked {len(errs)} reference scores, maximum error {max(errs):.3g} pp")


if __name__ == "__main__":
    main()
