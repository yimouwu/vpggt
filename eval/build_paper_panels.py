#!/usr/bin/env python3
import argparse
import csv
import hashlib
import json
import math
from pathlib import Path

POSE = [
    "RRA2", "RRA5", "RRA15",
    "RTA2", "RTA5", "RTA15",
    "AUC15", "AUC30",
    "RTA2_dir", "RTA5_dir", "RTA15_dir",
    "AUC15_dir", "AUC30_dir",
]

SUPPORT = [
    "window_digest", "row_support_sha256",
    "n_pairs_R", "n_pairs_T", "n_windows", "n_scenes",
]

NAMES = {
    "v2": "TartanAir-V2",
    "vkitti-eval": "Virtual KITTI 2",
    "tum-eval": "TUM RGB-D",
    "c3vd-eval": "C3VD",
}

ARCH_NAMES = {
    "omnivggt": "OmniVGGT",
    "A0": "OmniVGGT",
    "A1": "Released + PRC",
    "C1": "OmniVGGT-FT",
    "C2": "OmniVGGT-FT + PRC",
}


def val(row, name):
    try:
        return float(row[name])
    except (KeyError, ValueError, TypeError):
        return math.nan


def noisy_one(condition):
    if not condition.startswith("noisy:"):
        return False
    try:
        return math.isclose(
            float(condition.rsplit("@", 1)[1]), 1.0
        )
    except (ValueError, IndexError):
        return False


def load(path):
    with Path(path).open(newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))

    selected = [
        r for r in rows
        if int(r["frames"]) == 10
        and int(r["stride"]) == 3
        and int(r["K"]) == 4
        and int(r["seed"]) == 4242
        and r["role"] == "dev"
        and r["amp"].lower() in {"false", "0"}
        and (
            r["condition"] in {"none", "gt"}
            or noisy_one(r["condition"])
        )
    ]

    seen = set()
    for r in selected:
        key = (
            r["arch"], r["data"], r["condition"],
            val(r, "camera_ratio"), val(r, "depth_ratio"),
            r["row"],
        )
        if key in seen:
            raise RuntimeError(f"Ambiguous CSV rows: {key}")
        seen.add(key)

    for arch in {r["arch"] for r in selected}:
        shas = {
            r["ckpt_sha8"] for r in selected
            if r["arch"] == arch
        }
        if len(shas) != 1:
            raise RuntimeError(
                f"Multiple checkpoints for {arch}: {shas}"
            )
    return selected


def get(rows, arch, data, quality, stage,
        camera=1.0, depth=0.0):
    found = [
        r for r in rows
        if r["arch"] == arch
        and r["data"] == data
        and r["row"] == stage
        and math.isclose(val(r, "camera_ratio"), camera)
        and math.isclose(val(r, "depth_ratio"), depth)
        and (
            r["condition"] == quality
            if quality != "noisy"
            else noisy_one(r["condition"])
        )
    ]
    if len(found) != 1:
        raise RuntimeError(
            f"Expected one row, found {len(found)}: "
            f"{arch}/{data}/{quality}/{stage}/C{camera}/D{depth}"
        )
    return found[0]


def check_support(a, b):
    for field in SUPPORT:
        if not a.get(field) or a[field] != b.get(field):
            raise RuntimeError(f"Support mismatch: {field}")


def check_prior(a, b):
    check_support(a, b)
    if a["condition"] != b["condition"]:
        raise RuntimeError("Different prior conditions")
    for metric in POSE:
        x, y = val(a, metric), val(b, metric)
        if math.isnan(x) and math.isnan(y):
            continue
        if not math.isclose(x, y, rel_tol=0, abs_tol=1e-10):
            raise RuntimeError(
                f"Different input-prior score: {metric}: {x} vs {y}"
            )


def fmt(x, digits=2):
    return f"{x:.{digits}f}" if math.isfinite(x) else "--"


def write_csv(path, rows):
    if not rows:
        raise RuntimeError(f"No rows for {path}")
    with Path(path).open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def main_final(row):
    if row["row"] not in {"final", "prior", "final:AA"}:
        return False
    c, d = val(row, "camera_ratio"), val(row, "depth_ratio")
    if row["condition"] == "none":
        return c == 0 and d in {0, .3, .5, .7, 1}
    return (
        (d == 0 and c in {.3, .5, .7, 1})
        or (d == 1 and c == 1)
    )


def latex_appendices(rows, output, source):
    families = {
        "pose": [
            "RRA2", "RRA5", "RRA15",
            "RTA2", "RTA5", "RTA15", "AUC15", "AUC30",
        ],
        "directed": [
            "RTA2_dir", "RTA5_dir", "RTA15_dir",
            "AUC15_dir", "AUC30_dir",
        ],
        "depth": [
            "AbsRel", "d125",
            "AbsRel_unprovided", "d125_unprovided",
        ],
    }

    labels = {
        "RRA2": r"RRA@$2^\circ\uparrow$",
        "RRA5": r"RRA@$5^\circ\uparrow$",
        "RRA15": r"RRA@$15^\circ\uparrow$",
        "RTA2": r"RTA@$2^\circ\uparrow$",
        "RTA5": r"RTA@$5^\circ\uparrow$",
        "RTA15": r"RTA@$15^\circ\uparrow$",
        "AUC15": r"AUC@$15^\circ\uparrow$",
        "AUC30": r"AUC@$30^\circ\uparrow$",
        "RTA2_dir": r"RTA-dir@$2^\circ\uparrow$",
        "RTA5_dir": r"RTA-dir@$5^\circ\uparrow$",
        "RTA15_dir": r"RTA-dir@$15^\circ\uparrow$",
        "AUC15_dir": r"AUC-dir@$15^\circ\uparrow$",
        "AUC30_dir": r"AUC-dir@$30^\circ\uparrow$",
        "AbsRel": r"AbsRel$\downarrow$",
        "d125": r"$\delta_1\uparrow$",
        "AbsRel_unprovided": r"AbsRel-U$\downarrow$",
        "d125_unprovided": r"$\delta_{1,U}\uparrow$",
    }

    groups = sorted({(r["arch"], r["data"]) for r in rows})
    for arch, data in groups:
        base = [
            r for r in rows
            if r["arch"] == arch and r["data"] == data
            and main_final(r)
        ]
        base.sort(key=lambda r: (
            val(r, "depth_ratio"),
            {"none": 0, "gt": 1}.get(r["condition"], 2),
            val(r, "camera_ratio"),
            r["row"],
        ))

        for family, metrics in families.items():
            chosen = [
                r for r in base
                if family != "depth" or r["row"] == "final"
            ]
            lines = [
                r"\begin{table}[p]",
                r"\centering\scriptsize",
                r"\setlength{\tabcolsep}{2pt}",
                r"\begin{tabular}{@{}rrll"
                + "r" * len(metrics) + r"@{}}",
                r"\toprule",
                "D (\\%) & C (\\%) & Pose & Row & "
                + " & ".join(labels[m] for m in metrics)
                + r" \\",
                r"\midrule",
            ]
            for r in chosen:
                quality = (
                    "E" if r["condition"] == "gt"
                    else "N" if noisy_one(r["condition"])
                    else "--"
                )
                cells = [
                    f"{100 * val(r, 'depth_ratio'):g}",
                    f"{100 * val(r, 'camera_ratio'):g}",
                    quality,
                    r["row"],
                ]
                for metric in metrics:
                    digits = 3 if metric.startswith("AbsRel") else 2
                    cells.append(fmt(val(r, metric), digits))
                lines.append(" & ".join(cells) + r" \\")

            notes = (
                "Depth scores use per-frame median alignment; "
                "U denotes unprovided views."
                if family == "depth"
                else (
                    "Translation errors are direction-sensitive."
                    if family == "directed"
                    else "RTA and AUC use sign-free translation errors."
                )
            )
            lines.extend([
                r"\bottomrule",
                r"\end{tabular}",
                r"\caption{"
                + ARCH_NAMES.get(arch, arch)
                + " on " + NAMES.get(data, data)
                + ". " + notes
                + " Input-prior rows use provided--provided pairs; "
                + "final rows use all eligible pairs.}",
                r"\end{table}",
            ])
            (output / f"{source}_{arch}_{data}_{family}.tex").write_text(
                "\n".join(lines) + "\n", encoding="utf-8"
            )


def plot_iterations(rows, data, left, right, metric, output):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D

    plt.rcParams.update({
        "font.size": 9,
        "axes.titlesize": 10,
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
    })

    fig, axes = plt.subplots(
        1, 2, figsize=(5.8, 2.65), sharey=True
    )
    colors = {left: "#2878B5", right: "#D97824"}

    for ax, quality in zip(axes, ("gt", "noisy")):
        p0 = get(rows, left, data, quality, "prior")
        p1 = get(rows, right, data, quality, "prior")
        check_prior(p0, p1)
        prior_score = val(p0, metric)
        if not math.isfinite(prior_score):
            raise RuntimeError("Undefined prior score")

        ax.axhline(
            prior_score, color="0.3", linestyle="--", linewidth=1
        )
        ax.axvspan(.85, 1.15, color="0.94", zorder=0)

        for arch in (left, right):
            stage_names = ["IT0", "IT1", "IT2", "IT3"]
            stages = [
                get(rows, arch, data, quality, stage)
                for stage in stage_names
            ]
            final = get(rows, arch, data, quality, "final")
            for stage in stages + [final]:
                check_support(stage, p0)

            if not math.isclose(
                val(stages[-1], metric), val(final, metric),
                rel_tol=0, abs_tol=1e-10,
            ):
                raise RuntimeError("IT3 and final do not match")

            y = [val(r, metric) for r in stages]
            if not all(math.isfinite(v) for v in y):
                raise RuntimeError("Non-finite iteration score")

            if arch == right:
                anchor = get(rows, arch, data, quality, "anchor")
                check_support(anchor, p0)
                a = val(anchor, metric)
                ax.plot(
                    [0, 1], [y[0], a],
                    color=colors[arch], linestyle=":", linewidth=1.2
                )
                ax.scatter([0], [y[0]], color=colors[arch], s=13)
                ax.plot(
                    [1, 2, 3, 4], [a, *y[1:]],
                    color=colors[arch], marker="o",
                    markersize=3, linewidth=1.4,
                )
                ax.scatter(
                    [1], [a], color=colors[arch], marker="D", s=20
                )
            else:
                ax.plot(
                    [0, 2, 3, 4], y,
                    color=colors[arch], marker="o",
                    markersize=3, linewidth=1.4,
                )

        ax.set_title("Exact priors" if quality == "gt" else "Noisy priors")
        ax.set_xticks(
            [0, 1, 2, 3, 4],
            ["IT0", "Reset", "IT1", "IT2", "IT3"],
        )
        ax.set_ylim(0, 102)
        ax.grid(axis="y", alpha=.2)
        ax.spines[["top", "right"]].set_visible(False)

    pretty = {
        "RTA2": "RTA-sf@2° (%)",
        "RTA5": "RTA-sf@5° (%)",
        "AUC15": "AUC-sf@15° (%)",
        "AUC30": "AUC-sf@30° (%)",
    }
    axes[0].set_ylabel(pretty.get(metric, metric))

    handles = [
        Line2D([0], [0], color=colors[left], label="Original"),
        Line2D([0], [0], color=colors[right], label="+ PRC"),
        Line2D([0], [0], color="0.3", linestyle="--", label="Input prior"),
    ]
    fig.legend(
        handles=handles, loc="lower center", ncol=3,
        frameon=False, fontsize=8,
    )
    fig.tight_layout(rect=(0, .10, 1, 1))
    fig.savefig(str(output) + ".pdf", bbox_inches="tight")
    fig.savefig(str(output) + ".png", dpi=300, bbox_inches="tight")
    plt.close(fig)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--released", required=True)
    p.add_argument("--trained", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--plot-data", default="c3vd-eval")
    p.add_argument("--metric", default="AUC30",
                   choices=["RTA2", "RTA5", "AUC15", "AUC30"])
    args = p.parse_args()

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    released, trained = load(args.released), load(args.trained)

    released_arches = {r["arch"] for r in released}
    left = "omnivggt" if "omnivggt" in released_arches else "A0"

    macro_lines = []
    prior_export = []
    checks = []

    for data, prefix in (
        ("tum-eval", "PriorTUM"),
        ("c3vd-eval", "PriorCThree"),
    ):
        for quality in ("gt", "noisy"):
            a = get(trained, "C1", data, quality, "prior")
            b = get(trained, "C2", data, quality, "prior")
            check_prior(a, b)

            # Camera-only and joint-input runs must use the same pose prior.
            for arch in ("C1", "C2"):
                joint = get(
                    trained, arch, data, quality, "prior", depth=1.0
                )
                check_prior(a, joint)

            # Check released/trained prior summaries before combining them.
            old = get(released, left, data, quality, "prior")
            check_prior(a, old)

            checks.append({
                "data": data,
                "quality": quality,
                "aggregate_prior_agreement": "passed",
            })
            prior_export.append({
                "data": data,
                "condition": a["condition"],
                "camera_ratio": 1.0,
                "depth_ratio": 0.0,
                **{k: a[k] for k in SUPPORT},
                **{m: val(a, m) for m in POSE},
            })

            if quality == "noisy":
                for suffix, metric in (
                    ("RRA", "RRA5"),
                    ("RTA", "RTA5"),
                    ("AUC", "AUC30"),
                ):
                    macro_lines.append(
                        "\\renewcommand{\\"
                        + prefix + suffix + "}{"
                        + fmt(val(a, metric)) + "}"
                    )

    (out / "prior_scores.tex").write_text(
        "\n".join(macro_lines) + "\n", encoding="utf-8"
    )
    write_csv(out / "input_prior_scores.csv", prior_export)

    latex_appendices(released, out, "released")
    latex_appendices(trained, out, "trained")

    plot_iterations(
        released, args.plot_data, left, "A1",
        args.metric, out / "prior_dilution_c3vd",
    )

    audit = {
        "source_sha256": {
            str(Path(path).resolve()):
                hashlib.sha256(Path(path).read_bytes()).hexdigest()
            for path in (args.released, args.trained)
        },
        "checks": checks,
        "plot_data": args.plot_data,
        "plot_metric": args.metric,
        "limitations": [
            "Aggregate agreement is not a raw per-pair identity check.",
            "The CSV omits some evaluator provenance fields.",
            "Verify raw windows and source configuration before publication.",
        ],
    }
    (out / "audit.json").write_text(
        json.dumps(audit, indent=2), encoding="utf-8"
    )
    print("Written to:", out)


if __name__ == "__main__":
    main()