#!/usr/bin/env python3
"""Tables for the explicitly defined Stage-1 benchmark protocol."""

import argparse
import csv
import glob
import json
import math
import os
from pathlib import Path

PROTOCOL = "v3.5"

METRICS = [
    "AbsRel", "d125", "RRA2", "RRA5", "RRA15",
    "RTA2", "RTA5", "RTA15", "AUC15", "AUC30",
    "RTA2_dir", "RTA5_dir", "RTA15_dir",
    "AUC15_dir", "AUC30_dir",
    "ATE", "AbsRel_unprovided", "d125_unprovided",
    "n_pairs_R", "n_pairs_T",
    "n_windows", "n_scenes",
    "n_depth_frames", "n_depth_unprovided",
]

CONTEXT_FIELDS = [
    "role", "frames", "stride", "seed", "fps", "time_source",
    "z_far", "png_depth_divisor", "windows_per_scene",
    "window_digest", "amp", "preprocessing",
    "camera_selection", "depth_selection", "depth_alignment",
    "pose_metrics", "eval_source_sha8",
]


def canonical(value):
    return json.dumps(value, sort_keys=True, separators=(",", ":"))


def finite(value):
    return isinstance(value, (int, float)) and math.isfinite(value)


def identity(record):
    return canonical({
        "protocol": record["protocol"],
        "arch": record["arch"],
        "ckpt_sha8": record["ckpt_sha8"],
        "base_sha8": record["base_sha8"],
        "flags": record["flags"],
        "data": record["data"],
        "K": record["K"],
        "prior": record["prior"],
        "row": record["row"],
    })


def condition(record):
    p = record["prior"]
    if p["kind"] == "noisy":
        return f"noisy:{p['profile']}@{p['level']:g}"
    if p["kind"] == "imu":
        return f"imu:{p['spec']}"
    return p["kind"]


def load_records(root, protocol):
    unique = {}
    duplicates = 0
    skipped = 0

    for path in sorted(glob.glob(str(Path(root) / "**/*.jsonl"),
                                 recursive=True)):
        if path.endswith(".windows.jsonl"):
            continue

        with open(path, encoding="utf-8") as handle:
            for line_number, line in enumerate(handle, 1):
                if not line.strip():
                    continue
                try:
                    record = json.loads(line)
                except json.JSONDecodeError as exc:
                    raise RuntimeError(
                        f"Malformed JSON: {path}:{line_number}"
                    ) from exc

                if record.get("protocol") != protocol:
                    skipped += 1
                    continue

                for field in CONTEXT_FIELDS:
                    if field not in record["data"]:
                        raise RuntimeError(
                            f"Missing protocol field {field}: {path}"
                        )

                key = identity(record)
                if key in unique:
                    if canonical(unique[key]["metrics"]) != canonical(
                        record["metrics"]
                    ):
                        raise RuntimeError(
                            f"Conflicting repeated evaluation: "
                            f"{record['arch']} {record['data']['name']} "
                            f"{condition(record)} {record['row']}"
                        )
                    duplicates += 1
                    continue

                unique[key] = record

    return list(unique.values()), duplicates, skipped


def write_csv(path, header, rows):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(header)
        writer.writerows(rows)


def flat_row(record):
    d, p = record["data"], record["prior"]
    return [
        record["arch"], record["ckpt_sha8"],
        d["name"], d["role"], d["frames"], d["stride"],
        d["seed"], record["K"], d["amp"],
        condition(record), p["ratio"], p["depth_ratio"],
        record["row"], record["eval_id"],
        d["window_digest"],
        record["metrics"].get("support_sha256", ""),
    ] + [record["metrics"].get(k) for k in METRICS]


FLAT_HEADER = [
    "arch", "ckpt_sha8", "data", "role", "frames", "stride",
    "seed", "K", "amp", "condition", "camera_ratio", "depth_ratio",
    "row", "eval_id", "window_digest", "row_support_sha256",
] + METRICS


def main_condition(record):
    if record["row"] != "final":
        return False

    p = record["prior"]
    kind, cr, dr = p["kind"], p["ratio"], p["depth_ratio"]
    coverage = {0.3, 0.5, 0.7, 1.0}

    if kind == "none":
        return cr == 0 and dr in ({0.0} | coverage)

    if kind not in {"gt", "noisy"}:
        return False
    if kind == "noisy" and p["level"] != 1.0:
        return False

    return (dr == 0 and cr in coverage) or (dr == 1 and cr == 1)


def row_order(record):
    p = record["prior"]
    kind, cr, dr = p["kind"], p["ratio"], p["depth_ratio"]
    if kind == "none":
        block = 0 if dr == 0 else 1
    elif dr == 0:
        block = 2 if kind == "gt" else 3
    else:
        block = 4 if kind == "gt" else 5
    return record["arch"], block, dr, cr


def escape_tex(value):
    value = str(value)
    for old, new in (
        ("\\", r"\textbackslash{}"),
        ("_", r"\_"),
        ("%", r"\%"),
        ("&", r"\&"),
        ("#", r"\#"),
    ):
        value = value.replace(old, new)
    return value


def write_table1(output, dataset, records, pins):
    records = sorted(records, key=row_order)
    none = {}

    for record in records:
        p = record["prior"]
        if p["kind"] == "none" and p["depth_ratio"] == 0:
            none[record["arch"]] = record

    primary = ["AbsRel", "d125", "RRA5", "RTA5", "AUC30"]

    for record in records:
        if record["arch"] not in none:
            raise RuntimeError(
                f"No matched none row for {dataset}/{record['arch']}"
            )

    # Enforce the requested matrix for methods present in this table.
    for arch in sorted({r["arch"] for r in records}):
        rows = [r for r in records if r["arch"] == arch]
        expected = 1 if arch.lower() == "vggt" else 15
        if len(rows) != expected:
            raise RuntimeError(
                f"Incomplete/ambiguous Table 1: {dataset}/{arch}: "
                f"{len(rows)} rows, expected {expected}"
            )

    header = [
        "arch", "ckpt_sha8", "depth_percent", "camera_percent",
        "pose_source", "noise_profile",
    ] + primary + [f"improvement_{m}" for m in primary] + [
        "RTA5_dir", "AUC30_dir",
        "AbsRel_unprovided", "d125_unprovided",
        "n_windows", "n_scenes", "n_pairs_R", "n_pairs_T",
    ]

    csv_rows = []
    tex_rows = []

    for record in records:
        arch = record["arch"]
        p, metrics = record["prior"], record["metrics"]
        baseline = none[arch]["metrics"]

        improvements = {}
        for metric in primary:
            value, reference = metrics.get(metric), baseline.get(metric)
            if finite(value) and finite(reference):
                improvements[metric] = (
                    reference - value if metric == "AbsRel"
                    else value - reference
                )
            else:
                improvements[metric] = float("nan")

        csv_rows.append([
            arch, pins[arch],
            100 * p.get("actual_depth_ratio", p["depth_ratio"]),
            100 * p.get("actual_ratio", p["ratio"]),
            p["kind"], p.get("profile", ""),
        ] + [metrics.get(m) for m in primary]
          + [improvements[m] for m in primary]
          + [metrics.get(m) for m in (
              "RTA5_dir", "AUC30_dir",
              "AbsRel_unprovided", "d125_unprovided",
              "n_windows", "n_scenes", "n_pairs_R", "n_pairs_T",
          )])

        cells = [
            escape_tex(arch),
            f"{100 * p.get('actual_depth_ratio', p['depth_ratio']):g}",
            f"{100 * p.get('actual_ratio', p['ratio']):g}",
            escape_tex(p["kind"]),
        ]

        is_none = p["kind"] == "none" and p["depth_ratio"] == 0
        for metric in primary:
            value = metrics.get(metric)
            digits = 3 if metric == "AbsRel" else 2
            if not finite(value):
                cells.append("--")
                continue

            text = f"{value:.{digits}f}"
            improvement = improvements[metric]
            if not is_none and finite(improvement):
                delta = f"({improvement:+.{digits}f})"
                if improvement > 0:
                    text += r" {\color{teal}" + delta + "}"
                else:
                    text += " " + delta
            cells.append(text)
        tex_rows.append(cells)

    target = Path(output) / dataset
    write_csv(target / "table1.csv", header, csv_rows)

    with (target / "table1.tex").open("w", encoding="utf-8") as handle:
        handle.write(
            "% Requires booktabs and xcolor.\n"
            "% RTA/AUC main columns are sign-free; directed metrics are in CSV.\n"
            "% Positive parenthetical values mean improvement over the same "
            "method's none row.\n"
            "\\begin{tabular}{lrrlrrrrr}\n\\toprule\n"
            "Method & Depth (\\%) & Camera (\\%) & Pose & "
            "AbsRel & $\\delta_1$ & RRA@5 & RTA-sf@5 & AUC-sf@30 "
            "\\\\\n\\midrule\n"
        )
        for row in tex_rows:
            handle.write(" & ".join(row) + " \\\\\n")
        handle.write("\\bottomrule\n\\end{tabular}\n")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--bench", default="outputs/bench")
    ap.add_argument("--out", default="outputs/bench/tables")
    ap.add_argument("--protocol", default=PROTOCOL)
    ap.add_argument("--pin", nargs="*", default=[])
    ap.add_argument("--data", default=None, help="Default: all datasets")
    ap.add_argument("--frames", type=int, default=10)
    ap.add_argument("--stride", type=int, default=3)
    ap.add_argument("--K", type=int, default=4)
    args = ap.parse_args()

    records, duplicates, skipped = load_records(args.bench, args.protocol)
    if not records:
        raise SystemExit(f"No records for protocol={args.protocol}")

    output = Path(args.out)
    output.mkdir(parents=True, exist_ok=True)

    pins = dict(item.split("=", 1) for item in args.pin)
    by_arch = {}
    for record in records:
        by_arch.setdefault(record["arch"], set()).add(record["ckpt_sha8"])

    for arch, shas in by_arch.items():
        if arch in pins:
            if pins[arch] not in shas:
                raise RuntimeError(f"Unknown pin: {arch}={pins[arch]}")
        elif len(shas) == 1:
            pins[arch] = next(iter(shas))
        else:
            raise RuntimeError(
                f"{arch} has multiple checkpoints: {sorted(shas)}. "
                "Select explicitly with --pin."
            )

    records = [
        r for r in records if r["ckpt_sha8"] == pins[r["arch"]]
    ]

    # Within a paired benchmark group, conditions/methods must share
    # the same inputs and evaluation settings.
    contexts = {}
    for record in records:
        d = record["data"]
        group = (
            d["name"], d["role"],
            d["frames"], d["stride"], d["seed"], record["K"],
        )
        context = canonical({k: d[k] for k in CONTEXT_FIELDS})
        if group in contexts and contexts[group] != context:
            raise RuntimeError(
                f"Incompatible evaluation contexts for {group}. "
                "Do not mix precision, window sets, FPS, depth alignment, "
                "preprocessing or evaluator revisions."
            )
        contexts[group] = context

    # Different flags/seeds/profiles must not silently share a display row.
    display_keys = set()
    for record in records:
        d, p = record["data"], record["prior"]
        key = (
            record["arch"], d["name"], d["role"],
            d["frames"], d["stride"], d["seed"], record["K"],
            condition(record), p["ratio"], p["depth_ratio"], record["row"],
        )
        if key in display_keys:
            raise RuntimeError(f"Ambiguous display row: {key}")
        display_keys.add(key)

    (output / "pins.json").write_text(
        json.dumps(pins, indent=2), encoding="utf-8"
    )
    (output / "duplicates.txt").write_text(
        f"Identical duplicates removed: {duplicates}\n"
        f"Other-protocol records skipped: {skipped}\n",
        encoding="utf-8",
    )

    write_csv(output / "rows.csv", FLAT_HEADER,
              [flat_row(r) for r in records])

    selected = [
        r for r in records
        if r["data"]["frames"] == args.frames
        and r["data"]["stride"] == args.stride
        and r["K"] == args.K
        and (args.data is None or r["data"]["name"] == args.data)
        and main_condition(r)
    ]

    # A Table 1 is one fixed-seed, fixed-role comparison.
    for dataset in sorted({r["data"]["name"] for r in selected}):
        subset = [r for r in selected if r["data"]["name"] == dataset]
        settings = {
            (r["data"]["seed"], r["data"]["role"]) for r in subset
        }
        if len(settings) != 1:
            raise RuntimeError(
                f"{dataset}: select one seed/role before building Table 1"
            )
        write_table1(output, dataset, subset, pins)

    exports = {
        "coverage.csv": lambda r: (
            r["row"].startswith(("final", "copy", "anchor", "prior"))
            and r["prior"]["kind"] != "none"
        ),
        "iter.csv": lambda r: r["row"].startswith("IT"),
        "robustness.csv": lambda r: (
            r["row"] in {"final", "prior"}
            and r["prior"]["depth_ratio"] == 0
            and (
                r["prior"]["kind"] == "none"
                or (r["prior"]["ratio"] == 1
                    and r["prior"]["kind"] in {"noisy", "imu"})
            )
        ),
        "stress.csv": lambda r: (
            r["row"] in {"final", "prior"}
            and r["prior"]["depth_ratio"] == 0
            and (r["data"]["frames"], r["data"]["stride"])
                != (args.frames, args.stride)
        ),
    }
    for filename, predicate in exports.items():
        write_csv(
            output / filename,
            FLAT_HEADER,
            [flat_row(r) for r in records if predicate(r)],
        )

    print("Tables written to", output)
    print("Pins:", pins)


if __name__ == "__main__":
    main()