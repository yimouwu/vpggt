#!/usr/bin/env python3
import argparse
import csv
import hashlib
import json
import math
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import MultipleLocator

from build_paper_panels import (
    load, get, val, check_support, check_prior,
)

DATASETS = [
    ("v2", "TartanAir-V2", "^"),
    ("vkitti-eval", "Virtual KITTI 2", "s"),
    ("tum-eval", "TUM RGB-D", "o"),
    ("c3vd-eval", "C3VD", "D"),
]

LABELS = {
    "RRA2": "RRA@2° (%)",
    "RRA5": "RRA@5° (%)",
    "RTA2": "RTA@2° (%)",
    "RTA5": "RTA@5° (%)",
    "AUC15": "AUC@15° (%)",
    "AUC30": "AUC@30° (%)",
}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--csv", required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument("--left", default="omnivggt")
    parser.add_argument("--right", default="A1")
    parser.add_argument(
        "--metric", default="AUC30", choices=list(LABELS)
    )
    parser.add_argument("--ymin", type=float, default=None)
    parser.add_argument(
        "--left-label", default="Original",
        help="Legend label for the --left arch (no-PRC baseline).",
    )
    parser.add_argument(
        "--right-label", default="+ PRC",
        help="Legend label for the --right arch (PRC variant).",
    )
    args = parser.parse_args()

    rows = load(args.csv)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    curves = {}
    exported = []
    anchor_checks = []

    for quality in ("gt", "noisy"):
        for data, name, marker in DATASETS:
            prior_left = get(
                rows, args.left, data, quality, "prior"
            )
            prior_right = get(
                rows, args.right, data, quality, "prior"
            )
            check_prior(prior_left, prior_right)

            prior_value = val(prior_left, args.metric)
            if not math.isfinite(prior_value):
                raise RuntimeError(f"Undefined prior score: {data}")

            item = {
                "name": name,
                "marker": marker,
                "prior": prior_value,
            }

            exported.append({
                "data": data,
                "condition": prior_left["condition"],
                "arch": "input_prior",
                "stage": "prior",
                "metric": args.metric,
                "score": prior_value,
            })

            for arch in (args.left, args.right):
                stages = ["IT0", "IT1", "IT2", "IT3"]
                if arch == args.right:
                    stages.insert(1, "anchor")

                values = {}
                for stage in stages:
                    row = get(rows, arch, data, quality, stage)
                    check_support(prior_left, row)

                    score = val(row, args.metric)
                    if not math.isfinite(score):
                        raise RuntimeError(
                            f"Undefined score: {data}/{arch}/{stage}"
                        )
                    if not -1e-8 <= score <= 100.0 + 1e-8:
                        raise RuntimeError(f"Unexpected score: {score}")

                    values[stage] = score
                    exported.append({
                        "data": data,
                        "condition": row["condition"],
                        "arch": arch,
                        "stage": stage,
                        "metric": args.metric,
                        "score": score,
                    })

                final = get(rows, arch, data, quality, "final")
                check_support(prior_left, final)
                if not math.isclose(
                    values["IT3"], val(final, args.metric),
                    rel_tol=0.0, abs_tol=1e-10,
                ):
                    raise RuntimeError(
                        f"IT3/final mismatch: {data}/{arch}"
                    )
                item[arch] = values

            anchor_checks.append({
                "data": data,
                "quality": quality,
                "anchor_minus_prior": (
                    item[args.right]["anchor"] - prior_value
                ),
            })
            curves[(quality, data)] = item

    minimum = min(row["score"] for row in exported)
    automatic_minimum = max(
        0.0, 5.0 * math.floor((minimum - 2.0) / 5.0)
    )
    ymin = (
        automatic_minimum if args.ymin is None else args.ymin
    )
    if ymin > minimum:
        raise RuntimeError(
            f"--ymin={ymin} would hide a recorded point "
            f"(minimum={minimum:.6f})."
        )

    plt.rcParams.update({
        "font.size": 11,
        "axes.titlesize": 12,
        "axes.labelsize": 11,
        "legend.fontsize": 9,
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
    })

    colors = {
        args.left: "#3B77AF",
        args.right: "#D17C2F",
    }

    method_handles = [
        Line2D(
            [0], [0], color=colors[args.left],
            linewidth=1.8, label=args.left_label,
        ),
        Line2D(
            [0], [0], color=colors[args.right],
            linewidth=1.8, label=args.right_label,
        ),
        Line2D(
            [0], [0], color="0.35", linestyle="--",
            linewidth=1.2, label="Input prior",
        ),
    ]
    dataset_handles = [
        Line2D(
            [0], [0], color="0.2", marker=marker,
            linestyle="None", markersize=5, label=name,
        )
        for _, name, marker in DATASETS
    ]

    for suffix, lower in (("", ymin), ("_fullrange", 0.0)):
        fig, axes = plt.subplots(
            1, 2, figsize=(8.0, 3.9), sharey=True
        )

        for ax, quality in zip(axes, ("gt", "noisy")):
            priors = [
                curves[(quality, data)]["prior"]
                for data, _, _ in DATASETS
            ]

            # Exact priors normally share one common reference line.
            if max(priors) - min(priors) < 1e-10:
                ax.axhline(
                    priors[0], color="0.35",
                    linestyle="--", linewidth=1.2, zorder=1,
                )
            else:
                for data, _, marker in DATASETS:
                    p = curves[(quality, data)]["prior"]
                    ax.plot(
                        [-0.12, 4.18], [p, p],
                        color="0.48", linestyle="--",
                        linewidth=0.9, marker=marker,
                        markevery=[1], markersize=4,
                        markerfacecolor="white", zorder=1,
                    )

            ax.axvspan(0.85, 1.15, color="0.94", zorder=0)

            for data, _, marker in DATASETS:
                item = curves[(quality, data)]
                original = item[args.left]
                prc = item[args.right]

                ax.plot(
                    [0, 2, 3, 4],
                    [original[s] for s in (
                        "IT0", "IT1", "IT2", "IT3"
                    )],
                    color=colors[args.left],
                    marker=marker, markersize=4.6,
                    markerfacecolor="white",
                    markeredgewidth=1.1,
                    linewidth=1.35, zorder=3,
                )

                ax.plot(
                    [0, 1], [prc["IT0"], prc["anchor"]],
                    color=colors[args.right],
                    linestyle=":", linewidth=1.35, zorder=2,
                )
                ax.scatter(
                    [0], [prc["IT0"]],
                    marker=marker, color=colors[args.right],
                    s=17, zorder=4,
                )
                ax.plot(
                    [1, 2, 3, 4],
                    [prc[s] for s in (
                        "anchor", "IT1", "IT2", "IT3"
                    )],
                    color=colors[args.right],
                    marker=marker, markersize=4.6,
                    linewidth=1.35, zorder=4,
                )

            ax.set_title(
                "Exact priors" if quality == "gt"
                else "Noisy priors"
            )
            ax.set_xlim(-0.2, 4.32)
            ax.set_ylim(lower, 102)
            ax.set_xticks([0, 1, 2, 3, 4])
            ax.set_xticklabels(
                ["IT0", "Reset", "IT1", "IT2", "IT3"]
            )
            ax.yaxis.set_major_locator(MultipleLocator(10))
            ax.grid(axis="y", alpha=0.2)
            ax.spines["top"].set_visible(False)
            ax.spines["right"].set_visible(False)

        axes[0].set_ylabel(LABELS[args.metric])

        fig.legend(
            handles=method_handles, loc="lower center",
            bbox_to_anchor=(0.5, 0.085), ncol=3,
            frameon=False,
        )
        fig.legend(
            handles=dataset_handles, loc="lower center",
            bbox_to_anchor=(0.5, 0.005), ncol=4,
            frameon=False, columnspacing=1.2,
        )
        fig.subplots_adjust(
            left=0.09, right=0.99,
            top=0.89, bottom=0.29, wspace=0.13,
        )

        stem = out / f"prior_dilution_all_{args.metric}{suffix}"
        fig.savefig(str(stem) + ".pdf", bbox_inches="tight")
        fig.savefig(
            str(stem) + ".png", dpi=300, bbox_inches="tight"
        )
        plt.close(fig)

    with (out / "plotted_scores.csv").open(
        "w", newline="", encoding="utf-8"
    ) as f:
        writer = csv.DictWriter(
            f, fieldnames=list(exported[0])
        )
        writer.writeheader()
        writer.writerows(exported)

    audit = {
        "source": str(Path(args.csv).resolve()),
        "source_sha256": hashlib.sha256(
            Path(args.csv).read_bytes()
        ).hexdigest(),
        "metric": args.metric,
        "minimum_recorded_score": minimum,
        "zoom_ymin": ymin,
        "anchor_checks": anchor_checks,
        "note": (
            "Anchor scores are plotted from saved anchor rows, "
            "not replaced by input-prior scores."
        ),
    }
    (out / "plot_audit.json").write_text(
        json.dumps(audit, indent=2), encoding="utf-8"
    )
    print(json.dumps(audit, indent=2))


if __name__ == "__main__":
    main()
