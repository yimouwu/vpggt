#!/usr/bin/env python3
import argparse
import csv
import hashlib
import json
import re
from decimal import Decimal
from pathlib import Path

DATASETS = [
    ("v2", "TartanAir-V2"),
    ("vkitti-eval", "Virtual KITTI 2"),
    ("tum-eval", "TUM RGB-D"),
    ("c3vd-eval", "C3VD"),
]
METRICS = ("ar", "delta", "r5", "t5", "a30")

CONFIGS = (
    [(0, 0, "none")]
    + [(d, 0, "none") for d in (30, 50, 70, 100)]
    + [(0, c, p) for p in ("gt", "noisy")
       for c in (30, 50, 70, 100)]
    + [(100, 100, p) for p in ("gt", "noisy")]
)

ALIASES = {
    "omnivggt": "A0",
    "A1": "A1",
    "C1": "C1",
    "C2": "C2",
}

NUMBER = re.compile(r"^\s*([+-]?(?:\d+(?:\.\d*)?|\.\d+))")
ROW_END = r" \\"


def require(ok, message):
    if not ok:
        raise RuntimeError(message)


def parse_table(path, allowed):
    records = {}
    for lineno, line in enumerate(path.read_text().splitlines(), 1):
        if "&" not in line:
            continue
        method = line.split("&", 1)[0].strip()
        if method not in ALIASES:
            continue

        model = ALIASES[method]
        require(model in allowed, f"{path}:{lineno}: unexpected {model}")

        fields = [
            x.strip()
            for x in line.split(r"\\", 1)[0].split("&")
        ]
        require(len(fields) == 9,
                f"{path}:{lineno}: expected 9 columns, got {len(fields)}")

        d, c = int(fields[1]), int(fields[2])
        pose = fields[3]
        require((d, c, pose) in CONFIGS,
                f"{path}:{lineno}: unexpected input configuration")

        values = {}
        for metric, field in zip(METRICS, fields[4:]):
            match = NUMBER.match(field)
            require(match is not None,
                    f"{path}:{lineno}: cannot parse {field!r}")
            # Intentionally ignore same-model RGB-relative parentheses.
            values[metric] = Decimal(match.group(1))

        key = (model, d, c, pose)
        require(key not in records, f"{path}: duplicate {key}")
        records[key] = values

    expected = {
        (m, d, c, p)
        for m in allowed
        for d, c, p in CONFIGS
    }
    require(set(records) == expected,
            f"{path}: missing={expected-set(records)}, "
            f"extra={set(records)-expected}")
    return records


def fmt(metric, value):
    digits = 3 if metric == "ar" else 2
    return f"{value:.{digits}f}"


def pose_label(pose):
    return {"none": "--", "gt": "GT", "noisy": "N"}[pose]


def begin_table(caption, label, spec, header, size=r"\footnotesize"):
    return [
        r"\begin{table}[p]",
        r"\centering",
        r"\caption{" + caption + "}",
        r"\label{" + label + "}",
        r"\begingroup",
        size,
        r"\setlength{\tabcolsep}{2pt}",
        r"\renewcommand{\arraystretch}{1.0}",
        r"\begin{tabular*}{\linewidth}"
        r"{@{\extracolsep{\fill}}" + spec + r"@{}}",
        r"\toprule",
        *header,
        r"\midrule",
    ]


def end_table(lines, note):
    lines += [
        r"\bottomrule",
        r"\end{tabular*}",
        r"\par\smallskip",
        r"\begin{minipage}{\linewidth}\raggedright",
        note,
        r"\end{minipage}",
        r"\endgroup",
        r"\end{table}",
    ]
    return "\n".join(lines) + "\n"


def matched_table(all_data, kind):
    is_pose = kind == "pose"
    metrics = ("t5", "a30") if is_pose else ("ar", "delta")
    symbols = (
        (r"$T_5\uparrow$", r"$A_{30}\uparrow$")
        if is_pose else
        (r"AR$\downarrow$", r"$\delta_1\uparrow$")
    )
    title = "Pose" if is_pose else "Depth"

    header = [
        "& & & & "
        + " & ".join(
            r"\multicolumn{2}{c}{" + name + "}"
            for _, name in DATASETS
        ) + ROW_END,
        r"\cmidrule(lr){5-6}\cmidrule(lr){7-8}"
        r"\cmidrule(lr){9-10}\cmidrule(l){11-12}",
        "D & C & Pose & Model & "
        + " & ".join(symbols * 4) + ROW_END,
    ]

    lines = begin_table(
        r"\textbf{" + title + r" under matched training across four datasets.} "
        r"All settings include RGB. C1 is OmniVGGT-trained; "
        r"C2 is VPGGT with PRC only. "
        r"Bold compares C1 and C2 at identical input settings.",
        f"tab:matched_{kind}_four_domains",
        "rrcl" + "rr" * 4,
        header,
    )

    for index, (d, c, p) in enumerate(CONFIGS):
        if index in (1, 5, 9, 13):
            lines.append(r"\midrule")
        for model in ("C1", "C2"):
            cells = [str(d), str(c), pose_label(p), model]
            for dataset, _ in DATASETS:
                rows = all_data[dataset]
                current = rows[(model, d, c, p)]
                other_model = "C2" if model == "C1" else "C1"
                other = rows[(other_model, d, c, p)]

                for metric in metrics:
                    v, ref = current[metric], other[metric]
                    better = v < ref if metric == "ar" else v > ref
                    text = fmt(metric, v)
                    if better:
                        text = r"\textbf{" + text + "}"
                    cells.append(text)
            lines.append(" & ".join(cells) + ROW_END)

    note = (
        r"D/C are provided-view percentages. GT/N describes pose quality; "
        r"supplied intrinsics and depth are uncorrupted. "
        r"Ties at displayed precision are unmarked. "
    )
    note += (
        r"$T_5$ and $A_{30}$ are sign-free RTA@$5^\circ$ and "
        r"AUC@$30^\circ$, in percent, pooled over eligible pairs."
        if is_pose else
        r"AR is per-frame median-aligned AbsRel; $\delta_1$ is in percent. "
        r"These are all-view depth scores, not unprovided-view-only scores."
    )
    return end_table(lines, note)


def stage_table(all_data):
    selected = [
        ("RGB", (0, 0, "none")),
        (r"$C_e$", (0, 100, "gt")),
        (r"$C_n$", (0, 100, "noisy")),
        (r"$C_e,D$", (100, 100, "gt")),
        (r"$C_n,D$", (100, 100, "noisy")),
    ]
    header = [
        r"Dataset & Input & A0 & A1 & C1 & C2"
        r" & $\Delta_{\rm PRC}$" + ROW_END
    ]
    lines = begin_table(
        r"\textbf{Released-weight intervention and matched fine-tuning.} "
        r"Entries are sign-free AUC@$30^\circ$ in percent. "
        r"$\Delta_{\rm PRC}=C2-C1$ is in percentage points. "
        r"This table does not include full VPGGT.",
        "tab:stage1_context",
        "llrrrrr",
        header,
    )
    for ds_index, (dataset, name) in enumerate(DATASETS):
        if ds_index:
            lines.append(r"\midrule")
        rows = all_data[dataset]
        for j, (input_name, config) in enumerate(selected):
            vals = [
                rows[(m, *config)]["a30"]
                for m in ("A0", "A1", "C1", "C2")
            ]
            cells = [name if j == 0 else "", input_name]
            cells += [f"{v:.2f}" for v in vals]
            cells.append(f"{vals[3]-vals[2]:+.2f}")
            lines.append(" & ".join(cells) + ROW_END)

    return end_table(
        lines,
        r"A0: released OmniVGGT. A1: the same released weights with PRC. "
        r"C1/C2: matched two-epoch training without/with PRC. "
        r"All supplied modalities cover every view. "
        r"Only C1/C2 match the fine-tuning budget; A0/A1 are reference conditions."
    )


def released_table(dataset, name, rows):
    header = [
        r"D & C & Pose & Model & AR$\downarrow$ & $\delta_1\uparrow$"
        r" & R@$5^\circ\uparrow$ & T@$5^\circ\uparrow$"
        r" & A@$30^\circ\uparrow$" + ROW_END
    ]
    lines = begin_table(
        r"\textbf{Released-weight PRC intervention on " + name + r".} "
        r"A0 uses released OmniVGGT; A1 uses the same weights with PRC. "
        r"Neither receives additional training.",
        "tab:released_full_" + dataset.replace("-", "_"),
        "rrclrrrrr",
        header,
    )
    for index, (d, c, p) in enumerate(CONFIGS):
        if index in (1, 5, 9, 13):
            lines.append(r"\midrule")
        for model in ("A0", "A1"):
            values = rows[(model, d, c, p)]
            cells = [str(d), str(c), pose_label(p), model]
            cells += [fmt(k, values[k]) for k in METRICS]
            lines.append(" & ".join(cells) + ROW_END)

    return end_table(
        lines,
        r"All settings include RGB. D/C denote view coverage percentages. "
        r"AR is median-aligned AbsRel. Angular scores and $\delta_1$ "
        r"are percentages; T/A use sign-free errors."
    )


def plot_assets(all_data, out):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams.update({
        "font.size": 9,
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
    })
    styles = {
        "A0": ("#777777", "--", "s"),
        "C1": ("#D55E00", "-.", "^"),
        "C2": ("#2463A6", "-", "o"),
    }
    coverage = [0, 30, 50, 70, 100]

    camera_rows = [
        ("gt", "t5", "Exact: RTA@5 (%)"),
        ("gt", "a30", "Exact: AUC@30 (%)"),
        ("noisy", "t5", "Noisy: RTA@5 (%)"),
        ("noisy", "a30", "Noisy: AUC@30 (%)"),
    ]
    fig, axes = plt.subplots(
        4, 4, figsize=(12, 9), sharex=True, squeeze=False
    )
    for col, (dataset, name) in enumerate(DATASETS):
        rows = all_data[dataset]
        for row, (pose, metric, ylabel) in enumerate(camera_rows):
            ax = axes[row, col]
            for model, (color, style, marker) in styles.items():
                ys = [
                    float(rows[
                        (model, 0, c, pose if c else "none")
                    ][metric])
                    for c in coverage
                ]
                ax.plot(
                    coverage, ys, color=color, linestyle=style,
                    marker=marker, markersize=3.5, label=model,
                )
            if row == 0:
                ax.set_title(name)
            if col == 0:
                ax.set_ylabel(ylabel)
            if row == 3:
                ax.set_xlabel("Camera coverage (%)")
            ax.set_xticks(coverage)
            ax.grid(alpha=0.2)
            ax.tick_params(labelsize=8)

    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=3)
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    fig.savefig(out / "camera_coverage_four_domains.pdf")
    plt.close(fig)

    fig, axes = plt.subplots(
        2, 4, figsize=(12, 4.8), sharex=True, squeeze=False
    )
    for col, (dataset, name) in enumerate(DATASETS):
        rows = all_data[dataset]
        for row, metric in enumerate(("ar", "delta")):
            ax = axes[row, col]
            for model, (color, style, marker) in styles.items():
                ys = [
                    float(rows[(model, d, 0, "none")][metric])
                    for d in coverage
                ]
                ax.plot(
                    coverage, ys, color=color, linestyle=style,
                    marker=marker, markersize=3.5, label=model,
                )
            if row == 0:
                ax.set_title(name)
            if col == 0:
                ax.set_ylabel("AbsRel" if metric == "ar" else "delta1 (%)")
            if row == 1:
                ax.set_xlabel("Depth coverage (%)")
            ax.set_xticks(coverage)
            ax.grid(alpha=0.2)

    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=3)
    fig.tight_layout(rect=(0, 0, 1, 0.92))
    fig.savefig(out / "depth_coverage_four_domains.pdf")
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--released-root", type=Path, required=True)
    parser.add_argument("--trained-root", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--plots", action="store_true")
    args = parser.parse_args()

    args.out.mkdir(parents=True, exist_ok=True)
    all_data, audit = {}, []
    for dataset, _ in DATASETS:
        combined = {}
        for root, allowed in (
            (args.released_root, ("A0", "A1")),
            (args.trained_root, ("C1", "C2")),
        ):
            path = root / "tables" / dataset / "table1.tex"
            require(path.is_file(), f"Missing {path}")
            records = parse_table(path, allowed)
            require(not (set(combined) & set(records)), "Duplicate sources")
            combined.update(records)
            audit.append({
                "path": str(path.resolve()),
                "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
                "parsed_rows": len(records),
            })
        all_data[dataset] = combined

    for kind in ("pose", "depth"):
        (args.out / f"matched_{kind}_four_domains.tex").write_text(
            matched_table(all_data, kind), encoding="utf-8"
        )
    (args.out / "stage1_context.tex").write_text(
        stage_table(all_data), encoding="utf-8"
    )
    for dataset, name in DATASETS:
        (args.out / f"released_{dataset}.tex").write_text(
            released_table(dataset, name, all_data[dataset]),
            encoding="utf-8",
        )

    with (args.out / "parsed_scores.csv").open("w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["dataset", "model", "D", "C", "pose", *METRICS])
        for dataset, _ in DATASETS:
            for model in ("A0", "A1", "C1", "C2"):
                for d, c, pose in CONFIGS:
                    values = all_data[dataset][(model, d, c, pose)]
                    writer.writerow([
                        dataset, model, d, c, pose,
                        *[str(values[k]) for k in METRICS],
                    ])

    (args.out / "source_audit.json").write_text(
        json.dumps({
            "sources": audit,
            "precision": "displayed source-table precision",
            "parentheses": "ignored; relative to each model's RGB row",
            "cross_run_protocol_verified": False,
        }, indent=2),
        encoding="utf-8",
    )

    if args.plots:
        plot_assets(all_data, args.out)
    print(f"Generated assets in {args.out}")


if __name__ == "__main__":
    main()