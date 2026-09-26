#!/usr/bin/env python3
import argparse
import csv
import json
import math
from collections import Counter
from pathlib import Path

METRICS = (
    "RRA2", "RRA5", "RRA15",
    "RTA2", "RTA5", "RTA15",
    "AUC15", "AUC30",
    "RTA2_dir", "RTA5_dir", "RTA15_dir",
    "AUC15_dir", "AUC30_dir",
)

ID_FIELDS = (
    "arch", "ckpt_sha8", "data", "role",
    "frames", "stride", "seed", "K", "amp",
    "condition", "camera_ratio", "depth_ratio", "row",
)

SUPPORT_FIELDS = (
    "window_digest",
    "row_support_sha256",
    "n_pairs_R",
    "n_pairs_T",
    "n_windows",
    "n_scenes",
)

DOMAIN_NAMES = {
    "v2": "TartanAir-V2",
    "vkitti-eval": "Virtual KITTI 2",
    "tum-eval": "TUM RGB-D",
    "c3vd-eval": "C3VD",
}

PLOT_LABELS = {
    "RRA2": "RRA@2° (%)",
    "RRA5": "RRA@5° (%)",
    "RTA2": "RTA-sf@2° (%)",
    "RTA5": "RTA-sf@5° (%)",
    "AUC15": "AUC-sf@15° (%)",
    "AUC30": "AUC-sf@30° (%)",
    "RTA5_dir": "RTA-dir@5° (%)",
    "AUC30_dir": "AUC-dir@30° (%)",
}


def number(row, field):
    return float(row[field])


def canonical(row, field):
    value = row[field]
    if field in ("camera_ratio", "depth_ratio"):
        return f"{float(value):.12g}"
    if field == "amp":
        return str(value).lower()
    return str(value)


def key(row):
    return tuple(canonical(row, f) for f in ID_FIELDS)


def write_csv(path, rows, fields):
    with Path(path).open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def check_support(*rows):
    for field in SUPPORT_FIELDS:
        values = [row.get(field, "") for row in rows]
        if any(value == "" for value in values):
            return f"missing support field: {field}"
        if len(set(values)) != 1:
            return f"support mismatch: {field}"
    return None


def changed(row, **updates):
    result = dict(row)
    result.update({k: str(v) for k, v in updates.items()})
    return result


def is_level_one_noisy(condition):
    if not condition.startswith("noisy:"):
        return False
    try:
        return math.isclose(float(condition.rsplit("@", 1)[1]), 1.0)
    except (ValueError, IndexError):
        return False


def make_plots(rows, left, right, out, metrics):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D

    selected = [
        row for row in rows
        if row["arch"] in (left, right)
        and math.isclose(number(row, "camera_ratio"), 1.0)
        and math.isclose(number(row, "depth_ratio"), 0.0)
        and row["row"] in (
            "IT0", "IT1", "IT2", "IT3", "anchor", "prior"
        )
        and (
            row["condition"] == "gt"
            or is_level_one_noisy(row["condition"])
        )
    ]

    domains = [
        d for d in DOMAIN_NAMES
        if any(row["data"] == d for row in selected)
    ]
    if not domains:
        raise RuntimeError("No full-coverage iteration rows for plotting")

    lookup = {}
    for row in selected:
        plot_key = (
            row["arch"], row["data"], row["condition"], row["row"]
        )
        if plot_key in lookup:
            raise RuntimeError(f"Ambiguous plotting row: {plot_key}")
        lookup[plot_key] = row

    for domain in domains:
        conditions = {
            row["condition"] for row in selected
            if row["data"] == domain and row["condition"] != "gt"
        }
        if len(conditions) != 1:
            raise RuntimeError(
                f"{domain}: expected one noisy condition at level 1, "
                f"found {sorted(conditions)}"
            )

    plt.rcParams.update({
        "font.size": 8,
        "axes.titlesize": 9,
        "axes.labelsize": 8,
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
    })

    colors = {left: "#2878B5", right: "#D97722"}
    legends = [
        Line2D([0], [0], color=colors[left], marker="o", label=left),
        Line2D([0], [0], color=colors[right], marker="o", label=right),
        Line2D([0], [0], color="0.25", linestyle="--",
               label="Input prior"),
    ]

    for metric in metrics:
        fig, axes = plt.subplots(
            2, len(domains),
            figsize=(3.0 * len(domains), 4.8),
            squeeze=False,
            sharey=True,
        )

        for column, domain in enumerate(domains):
            noisy_condition = next(
                row["condition"] for row in selected
                if row["data"] == domain
                and row["condition"] != "gt"
            )

            for line, condition in enumerate(("gt", noisy_condition)):
                ax = axes[line, column]

                prior_rows = [
                    lookup[(arch, domain, condition, "prior")]
                    for arch in (left, right)
                ]
                support_error = check_support(*prior_rows)
                if support_error:
                    raise RuntimeError(
                        f"Prior pairing failed: {domain}: {support_error}"
                    )

                prior_values = [
                    number(row, metric) for row in prior_rows
                ]
                if not math.isclose(
                    prior_values[0], prior_values[1],
                    rel_tol=0.0, abs_tol=1e-8,
                ):
                    raise RuntimeError(
                        f"Different input-prior scores: {domain}, {metric}"
                    )

                ax.axhline(
                    prior_values[0],
                    color="0.25",
                    linestyle="--",
                    linewidth=1,
                )
                ax.axvspan(0.8, 1.2, color="0.94", zorder=0)

                for arch in (left, right):
                    def value(stage):
                        return number(
                            lookup[(arch, domain, condition, stage)],
                            metric,
                        )

                    color = colors[arch]
                    anchor_key = (arch, domain, condition, "anchor")

                    if anchor_key in lookup:
                        ax.plot(
                            [0, 1],
                            [value("IT0"), value("anchor")],
                            color=color, linestyle=":", linewidth=1.1,
                        )
                        ax.scatter(
                            [0], [value("IT0")], color=color, s=14
                        )
                        ax.plot(
                            [1, 2, 3, 4],
                            [value(s) for s in (
                                "anchor", "IT1", "IT2", "IT3"
                            )],
                            color=color, marker="o",
                            markersize=3, linewidth=1.3,
                        )
                        ax.scatter(
                            [1], [value("anchor")],
                            color=color, marker="D", s=20, zorder=4,
                        )
                    else:
                        ax.plot(
                            [0, 2, 3, 4],
                            [value(s) for s in (
                                "IT0", "IT1", "IT2", "IT3"
                            )],
                            color=color, marker="o",
                            markersize=3, linewidth=1.3,
                        )

                ax.set_ylim(0, 102)
                ax.set_xticks(
                    range(5), ["IT0", "Reset", "IT1", "IT2", "IT3"]
                )
                ax.set_title(DOMAIN_NAMES.get(domain, domain))
                ax.grid(axis="y", alpha=0.2)
                ax.spines["top"].set_visible(False)
                ax.spines["right"].set_visible(False)

                if column == 0:
                    quality = "Exact" if line == 0 else "Noisy"
                    ax.set_ylabel(
                        quality + "\n" + PLOT_LABELS.get(metric, metric)
                    )

        fig.legend(
            handles=legends,
            loc="lower center",
            ncol=3,
            frameon=False,
        )
        fig.tight_layout(rect=(0, 0.06, 1, 1))
        fig.savefig(out / f"iterations_{metric}.pdf")
        fig.savefig(out / f"iterations_{metric}.png", dpi=300)
        plt.close(fig)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--csv", required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument("--left", required=True)
    parser.add_argument("--right", required=True)
    parser.add_argument("--plots", action="store_true")
    args = parser.parse_args()

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    with Path(args.csv).open(newline="", encoding="utf-8") as handle:
        reader = csv.DictReader(handle)
        fields = reader.fieldnames
        rows = list(reader)

    required = set(ID_FIELDS + SUPPORT_FIELDS + METRICS)
    missing = sorted(required - set(fields or []))
    if missing:
        raise RuntimeError(f"Missing CSV columns: {missing}")

    index = {}
    pins = {}
    for row in rows:
        if row["arch"] not in (args.left, args.right):
            continue
        pins.setdefault(row["arch"], set()).add(row["ckpt_sha8"])
        record_key = key(row)
        if record_key in index:
            raise RuntimeError(
                "Duplicate/ambiguous aggregate row. "
                f"Use a single pinned run: {record_key}"
            )
        index[record_key] = row

    for arch in (args.left, args.right):
        if len(pins.get(arch, set())) != 1:
            raise RuntimeError(
                f"Expected one checkpoint for {arch}: {pins.get(arch)}"
            )

    chosen = list(index.values())
    write_csv(out / "all_rows.csv", chosen, fields)
    write_csv(
        out / "iterations_full.csv",
        [r for r in chosen if r["row"] in (
            "IT0", "IT1", "IT2", "IT3", "anchor", "prior"
        )],
        fields,
    )

    issues = []
    retention = []

    for row in chosen:
        if (
            row["row"] != "final"
            or not math.isclose(number(row, "camera_ratio"), 1.0)
            or row["condition"] == "none"
        ):
            continue

        prior = index.get(key(changed(row, row="prior")))
        baseline = index.get(key(changed(
            row, condition="none", camera_ratio=0.0, row="final"
        )))

        if prior is None or baseline is None:
            issues.append({
                "kind": "missing_reference",
                "key": list(key(row)),
                "prior_found": prior is not None,
                "baseline_found": baseline is not None,
            })
            continue

        support_error = check_support(row, prior, baseline)
        if support_error:
            issues.append({
                "kind": support_error,
                "key": list(key(row)),
            })
            continue

        for metric in METRICS:
            m0 = number(baseline, metric)
            mp = number(prior, metric)
            mo = number(row, metric)

            if not all(math.isfinite(v) for v in (m0, mp, mo)):
                issues.append({
                    "kind": "nonfinite_metric",
                    "key": list(key(row)),
                    "metric": metric,
                })
                continue

            denominator = mp - m0
            closure = (
                100.0 * (mo - m0) / denominator
                if denominator > 0 else ""
            )
            dilution = 100.0 - closure if closure != "" else ""

            retention.append({
                "arch": row["arch"],
                "ckpt_sha8": row["ckpt_sha8"],
                "data": row["data"],
                "condition": row["condition"],
                "depth_ratio": row["depth_ratio"],
                "metric": metric,
                "baseline": m0,
                "prior": mp,
                "output": mo,
                "prior_gap_pp": mp - mo,
                "gain_over_baseline_pp": mo - m0,
                "reference_gap_pp": denominator,
                "closure_pct": closure,
                "normalized_dilution_pct": dilution,
                "small_denominator_warning": (
                    0 < denominator < 1.0
                ),
                "window_digest": row["window_digest"],
                "row_support_sha256": row["row_support_sha256"],
            })

    retention_fields = [
        "arch", "ckpt_sha8", "data", "condition", "depth_ratio",
        "metric", "baseline", "prior", "output", "prior_gap_pp",
        "gain_over_baseline_pp", "reference_gap_pp", "closure_pct",
        "normalized_dilution_pct", "small_denominator_warning",
        "window_digest", "row_support_sha256",
    ]
    write_csv(out / "retention_long.csv", retention, retention_fields)

    right_sha = next(iter(pins[args.right]))
    deltas = []
    for left_row in chosen:
        if left_row["arch"] != args.left or left_row["row"] != "final":
            continue

        right_row = index.get(key(changed(
            left_row,
            arch=args.right,
            ckpt_sha8=right_sha,
        )))
        if right_row is None:
            issues.append({
                "kind": "missing_comparison_row",
                "key": list(key(left_row)),
            })
            continue

        support_error = check_support(left_row, right_row)
        if support_error:
            issues.append({
                "kind": support_error,
                "key": list(key(left_row)),
            })
            continue

        for metric in METRICS:
            a = number(left_row, metric)
            b = number(right_row, metric)
            if math.isfinite(a) and math.isfinite(b):
                deltas.append({
                    "data": left_row["data"],
                    "condition": left_row["condition"],
                    "camera_ratio": left_row["camera_ratio"],
                    "depth_ratio": left_row["depth_ratio"],
                    "metric": metric,
                    "left_arch": args.left,
                    "right_arch": args.right,
                    "left": a,
                    "right": b,
                    "delta_pp": b - a,
                })

    write_csv(
        out / "paired_deltas.csv",
        deltas,
        [
            "data", "condition", "camera_ratio", "depth_ratio",
            "metric", "left_arch", "right_arch",
            "left", "right", "delta_pp",
        ],
    )

    audit = {
        "source": str(Path(args.csv).resolve()),
        "checkpoint_pins": {k: sorted(v) for k, v in pins.items()},
        "row_counts": dict(Counter(r["row"] for r in chosen)),
        "retention_records": len(retention),
        "paired_delta_records": len(deltas),
        "issues": issues,
    }
    (out / "audit.json").write_text(
        json.dumps(audit, indent=2),
        encoding="utf-8",
    )

    if args.plots:
        make_plots(
            chosen,
            args.left,
            args.right,
            out,
            (
                "RRA2", "RRA5", "RTA2", "RTA5",
                "AUC15", "AUC30", "RTA5_dir", "AUC30_dir",
            ),
        )

    print(json.dumps({
        "output": str(out),
        "retention_records": len(retention),
        "issues": len(issues),
    }, indent=2))
    if issues:
        print("Inspect audit.json; unmatched rows were not silently combined.")


if __name__ == "__main__":
    main()