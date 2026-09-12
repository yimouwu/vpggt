#!/usr/bin/env python3
"""Read-only analysis of the completed v3.5 main experiment."""

import argparse
import csv
import json
import math
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from eval.make_tables import load_records, CONTEXT_FIELDS


ARCHES = ("omnivggt", "A1")
DOMAINS = ("v2", "vkitti-eval", "tum-eval", "c3vd-eval")
POSE_KEYS = ("RRA5", "RTA5", "AUC30", "RTA5_dir", "AUC30_dir")


def canonical(x):
    return json.dumps(x, sort_keys=True, separators=(",", ":"))


def finite(x):
    return isinstance(x, (int, float)) and math.isfinite(x)


def difference(a, b):
    return float(a - b) if finite(a) and finite(b) else None


def write_csv(path, rows):
    if not rows:
        return
    header = list(dict.fromkeys(k for row in rows for k in row))
    with Path(path).open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=header)
        w.writeheader()
        w.writerows(rows)


def score(entries, group="ALL"):
    """entries: [(window_pose_row, optional_anchor_override), ...]."""
    rr, tt = [], []

    for row, override in entries:
        pairs = np.asarray(row["pairs"], dtype=np.int64).reshape(-1, 2)
        r = np.asarray(row["rot"], dtype=float)
        t = np.asarray(row["tra"], dtype=float)

        if len(pairs) != len(r) or len(r) != len(t):
            raise ValueError("Pair/error length mismatch")
        if not np.isfinite(r).all() or np.isinf(t).any():
            raise ValueError("Invalid raw pose errors")
        if np.any((t[np.isfinite(t)] < 0) | (t[np.isfinite(t)] > 180)):
            raise ValueError("Expected directed translation errors in [0,180]")

        anchors = row["cam_idx"] if override is None else override
        left = np.isin(pairs[:, 0], anchors)
        right = np.isin(pairs[:, 1], anchors)

        selected = {
            "ALL": np.ones(len(pairs), dtype=bool),
            "AA": left & right,
            "AU": left ^ right,
            "UU": ~left & ~right,
        }[group]

        rr.append(r[selected])
        tt.append(t[selected])

    r = np.concatenate(rr) if rr else np.empty(0)
    t = np.concatenate(tt) if tt else np.empty(0)
    valid = np.isfinite(t)

    out = {
        "n_pairs_R": int(len(r)),
        "n_pairs_T": int(valid.sum()),
        "RRA5": float(100 * np.mean(r < 5)) if len(r) else None,
    }

    for suffix, errors in (
        ("", np.minimum(t[valid], 180.0 - t[valid])),
        ("_dir", t[valid]),
    ):
        out["RTA5" + suffix] = (
            float(100 * np.mean(errors < 5)) if len(errors) else None
        )
        if len(errors):
            joint = np.maximum(r[valid], errors)
            hist, _ = np.histogram(joint, bins=np.arange(31))
            out["AUC30" + suffix] = float(
                100 * np.cumsum(hist / len(joint)).mean()
            )
        else:
            out["AUC30" + suffix] = None

    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--bench", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--pin", default="c9c3772b")
    ap.add_argument("--seed", type=int, default=4242)
    ap.add_argument("--plots", action="store_true")
    args = ap.parse_args()

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    loaded, duplicate_count, skipped = load_records(args.bench, "v3.5")

    records = []
    for r in loaded:
        d, p = r["data"], r["prior"]
        if (
            r["arch"] not in ARCHES
            or d["name"] not in DOMAINS
            or r["ckpt_sha8"] != args.pin
            or d["role"] != "dev"
            or d["frames"] != 10
            or d["stride"] != 3
            or d["seed"] != args.seed
            or r["K"] != 4
        ):
            continue
        if p["kind"] not in {"none", "gt", "noisy"}:
            continue
        if p["kind"] == "noisy" and p["level"] != 1.0:
            continue
        records.append(r)

    if not records:
        raise RuntimeError("No matching main records")

    contexts, lookup = {}, {}
    for r in records:
        d, p = r["data"], r["prior"]
        context = canonical({k: d[k] for k in CONTEXT_FIELDS})
        name = d["name"]
        if name in contexts and contexts[name] != context:
            raise RuntimeError(f"Incompatible contexts: {name}")
        contexts[name] = context

        key = (
            r["arch"], name, p["kind"],
            float(p["ratio"]), float(p["depth_ratio"]), r["row"],
        )
        if key in lookup:
            raise RuntimeError(f"Ambiguous record: {key}")
        lookup[key] = r

    expected = {("none", 0.0, x) for x in (0, .3, .5, .7, 1)}
    for kind in ("gt", "noisy"):
        expected |= {(kind, x, 0.0) for x in (.3, .5, .7, 1)}
        expected.add((kind, 1.0, 1.0))

    for arch in ARCHES:
        for name in DOMAINS:
            found = {
                (k[2], k[3], k[4])
                for k in lookup if k[:2] == (arch, name) and k[5] == "final"
            }
            if found != expected:
                raise RuntimeError(
                    f"Incomplete main matrix: {arch}/{name}\n"
                    f"missing={expected-found}, extra={found-expected}"
                )

    runs = {}
    for r in records:
        eid = r["eval_id"]
        if eid not in runs:
            runs[eid] = {"record": r, "windows": {}}
        elif canonical(r["data"]) != canonical(runs[eid]["record"]["data"]):
            raise RuntimeError(f"Inconsistent data metadata within {eid}")

    for path in sorted(Path(args.bench).rglob("*.windows.jsonl")):
        with path.open(encoding="utf-8") as f:
            for line_number, line in enumerate(f, 1):
                if not line.strip():
                    continue
                w = json.loads(line)
                if w["eval_id"] not in runs:
                    continue

                idx = np.asarray(w["idx"], dtype=int)
                expected_idx = int(w["start"]) + np.arange(10) * 3
                if not np.array_equal(idx, expected_idx):
                    raise RuntimeError(f"Wrong window indices: {path}:{line_number}")
                if len(w["frame_files"]) != 10 or len(set(w["frame_files"])) != 10:
                    raise RuntimeError(f"Duplicate/missing window frames: {w['window_id']}")

                store = runs[w["eval_id"]]["windows"]
                wid = w["window_id"]
                if wid in store and canonical(store[wid]) != canonical(w):
                    raise RuntimeError(f"Conflicting window record: {wid}")
                store[wid] = w

    supports = {}
    for eid, run in runs.items():
        d = run["record"]["data"]
        wins = run["windows"]
        if len(wins) != d["n_windows"]:
            raise RuntimeError(f"Missing window JSONL entries: {eid}")

        support = sorted(
            (wid, w["input_sha256"]) for wid, w in wins.items()
        )
        if d["name"] in supports and supports[d["name"]] != support:
            raise RuntimeError(f"Unpaired window content: {d['name']}")
        supports[d["name"]] = support

    def entries(record):
        stage, _, group = record["row"].partition(":")
        raw_key = f"{stage}@{record['prior']['ratio']:.2f}"
        result = []

        for w in runs[record["eval_id"]]["windows"].values():
            if raw_key not in w["rows"]:
                if stage == "copy":
                    continue
                raise RuntimeError(f"Missing {raw_key}: {w['window_id']}")
            result.append((w["rows"][raw_key], None))
        return result, group or "ALL"

    # Recompute principal pose metrics from the saved pair errors.
    for r in records:
        raw, group = entries(r)
        measured = score(raw, group)
        for k in POSE_KEYS + ("n_pairs_R", "n_pairs_T"):
            a, b = measured[k], r["metrics"].get(k)
            if not finite(a) and not finite(b):
                continue
            if not finite(a) or not finite(b) or abs(a - b) > 1e-5:
                raise RuntimeError(
                    f"Aggregate/raw mismatch: {r['eval_id']} {r['row']} "
                    f"{k}: recomputed={a}, stored={b}"
                )

    final_rows, deltas, support_rows, prior_rows, curves = [], [], [], [], []

    for key, r in sorted(lookup.items()):
        arch, name, kind, cr, dr, row_name = key
        if row_name != "final":
            continue

        m = r["metrics"]
        base = dict(
            arch=arch, data=name, prior=kind,
            camera_ratio=cr, depth_ratio=dr, eval_id=r["eval_id"],
        )
        final_rows.append({
            **base,
            **{k: m.get(k) for k in (
                *POSE_KEYS, "ATE", "AbsRel", "d125",
                "AbsRel_unprovided", "d125_unprovided",
                "n_windows", "n_scenes",
                "n_depth_frames", "n_depth_unprovided",
            )},
        })

        if arch == "A1":
            other = lookup[("omnivggt", name, kind, cr, dr, "final")]
            deltas.append({
                **base,
                **{
                    "A1_minus_Omni_" + k:
                    difference(m.get(k), other["metrics"].get(k))
                    for k in (*POSE_KEYS, "ATE", "AbsRel", "d125")
                },
            })

        if cr == 0:
            continue

        no_camera = lookup[(arch, name, "none", 0.0, dr, "final")]
        no_windows = runs[no_camera["eval_id"]]["windows"]
        cond_windows = runs[r["eval_id"]]["windows"]
        raw_key = f"final@{cr:.2f}"

        conditioned = []
        matched_none = []
        priors = []
        anchors = []

        for wid, w in cond_windows.items():
            target = w["rows"][raw_key]
            no_row = no_windows[wid]["rows"]["final@0.00"]
            if target["pairs"] != no_row["pairs"]:
                raise RuntimeError(f"Pair ordering mismatch: {wid}")

            conditioned.append((target, None))
            matched_none.append((no_row, target["cam_idx"]))
            priors.append((w["rows"][f"prior@{cr:.2f}"], None))

            anchor_key = f"anchor@{cr:.2f}"
            if anchor_key in w["rows"]:
                anchors.append((w["rows"][anchor_key], None))

        for group in ("ALL", "AA", "AU", "UU"):
            a = score(conditioned, group)
            b = score(matched_none, group)
            if a["n_pairs_R"] == 0:
                continue
            if (a["n_pairs_R"], a["n_pairs_T"]) != (
                b["n_pairs_R"], b["n_pairs_T"]
            ):
                raise RuntimeError("Different GT eligibility in paired comparison")

            support_rows.append({
                **base, "group": group,
                "n_pairs_R": a["n_pairs_R"],
                "n_pairs_T": a["n_pairs_T"],
                **{"conditioned_" + k: a[k] for k in POSE_KEYS},
                **{"matched_none_" + k: b[k] for k in POSE_KEYS},
                **{"delta_" + k: difference(a[k], b[k]) for k in POSE_KEYS},
            })

        # Input-only prior rows contain AA pairs at partial coverage.
        group = "ALL" if cr == 1 else "AA"
        input_score = score(priors)
        for estimate, values in (("final", conditioned), ("anchor", anchors)):
            if not values:
                continue
            s = score(values, group)
            if (s["n_pairs_R"], s["n_pairs_T"]) != (
                input_score["n_pairs_R"], input_score["n_pairs_T"]
            ):
                raise RuntimeError("Prior comparison has unequal support")
            prior_rows.append({
                **base, "estimate": estimate, "group": group,
                **{"prior_" + k: input_score[k] for k in POSE_KEYS},
                **{"output_" + k: s[k] for k in POSE_KEYS},
                **{
                    "output_minus_prior_" + k: difference(s[k], input_score[k])
                    for k in POSE_KEYS
                },
            })

    for key, r in sorted(lookup.items()):
        arch, name, kind, cr, dr, stage = key
        if cr == 1 and kind in {"gt", "noisy"} and stage in {
            "IT0", "anchor", "IT1", "IT2", "IT3", "prior"
        }:
            curves.append({
                "arch": arch, "data": name, "prior": kind,
                "depth_ratio": dr, "stage": stage,
                **{k: r["metrics"].get(k) for k in POSE_KEYS},
            })

    write_csv(out / "main.csv", final_rows)
    write_csv(out / "A1_minus_Omni.csv", deltas)
    write_csv(out / "same_support_vs_none.csv", support_rows)
    write_csv(out / "prior_retention.csv", prior_rows)
    write_csv(out / "iterations.csv", curves)

    metadata = {
        "protocol": "v3.5",
        "checkpoint": args.pin,
        "seed": args.seed,
        "identical_duplicates_removed": duplicate_count,
        "other_protocol_records_skipped": skipped,
        "contexts": {k: json.loads(v) for k, v in contexts.items()},
        "note": (
            "Read-only recomputation. Index checks do not certify actual "
            "timestamps, optical overlap, or upstream-model equivalence."
        ),
    }
    (out / "analysis_manifest.json").write_text(
        json.dumps(metadata, indent=2), encoding="utf-8"
    )

    if args.plots:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        positions = {"IT0": 0, "anchor": 1, "IT1": 2, "IT2": 3, "IT3": 4}

        for kind in ("gt", "noisy"):
            fig, axes = plt.subplots(2, 2, figsize=(10, 6), constrained_layout=True)
            for ax, name in zip(axes.flat, DOMAINS):
                for arch in ARCHES:
                    data = [
                        c for c in curves
                        if c["arch"] == arch and c["data"] == name
                        and c["prior"] == kind and c["depth_ratio"] == 0
                        and c["stage"] in positions
                    ]
                    data.sort(key=lambda c: positions[c["stage"]])
                    ax.plot(
                        [positions[c["stage"]] for c in data],
                        [c["AUC30"] for c in data],
                        marker="o", label=arch,
                    )

                p = next(
                    c for c in curves
                    if c["arch"] == "omnivggt" and c["data"] == name
                    and c["prior"] == kind and c["depth_ratio"] == 0
                    and c["stage"] == "prior"
                )
                ax.axhline(p["AUC30"], color="black", linestyle="--",
                           linewidth=1, label="input prior")
                ax.set_xticks(range(5), ["IT0", "anchor", "IT1", "IT2", "IT3"])
                ax.set_title(name)
                ax.set_ylabel("AUC-sf@30 (%)")
                ax.grid(alpha=.25)
                ax.legend(fontsize=8)

            fig.savefig(out / f"iterations_{kind}.pdf")
            plt.close(fig)

    print("[PASS] main matrix, contexts, window indices, and raw metrics checked")
    print("[OUT]", out)
    print("[NEXT] use same_support_vs_none.csv for AA/AU/UU conclusions")


if __name__ == "__main__":
    main()