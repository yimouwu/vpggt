#!/usr/bin/env python3
import argparse
import csv
import hashlib
import json
import math
from pathlib import Path

from build_paper_panels import (
    load, get, val, check_support, check_prior, POSE,
)

DATASETS = [
    ("v2", "TartanAir-V2"),
    ("vkitti-eval", "Virtual KITTI 2"),
    ("tum-eval", "TUM RGB-D"),
    ("c3vd-eval", "C3VD"),
]

# Tuple order: depth ratio, camera ratio, pose source.
CONFIGS = (
    [(0.0, 0.0, "none")]
    + [(d, 0.0, "none") for d in (.3, .5, .7, 1.0)]
    + [(0.0, c, q)
       for q in ("gt", "noisy")
       for c in (.3, .5, .7, 1.0)]
    + [(1.0, 1.0, q) for q in ("gt", "noisy")]
)

PRIMARY = ["AbsRel", "d125", "RRA5", "RTA5", "AUC30"]

FAMILIES = {
    "pose": [
        "RRA2", "RRA5", "RRA15",
        "RTA2", "RTA5", "RTA15", "AUC15", "AUC30",
    ],
    "directed": [
        "RTA2_dir", "RTA5_dir", "RTA15_dir",
        "AUC15_dir", "AUC30_dir",
    ],
    "depth": [
        "AbsRel", "d125", "AbsRel_unprovided",
        "d125_unprovided", "ATE",
        "n_depth_frames", "n_depth_unprovided",
    ],
}

HEADERS = {
    "RRA2": r"R@2$\uparrow$",
    "RRA5": r"R@5$\uparrow$",
    "RRA15": r"R@15$\uparrow$",
    "RTA2": r"T@2$\uparrow$",
    "RTA5": r"T@5$\uparrow$",
    "RTA15": r"T@15$\uparrow$",
    "AUC15": r"A@15$\uparrow$",
    "AUC30": r"A@30$\uparrow$",
    "RTA2_dir": r"T-dir@2$\uparrow$",
    "RTA5_dir": r"T-dir@5$\uparrow$",
    "RTA15_dir": r"T-dir@15$\uparrow$",
    "AUC15_dir": r"A-dir@15$\uparrow$",
    "AUC30_dir": r"A-dir@30$\uparrow$",
    "AbsRel": r"AbsRel$\downarrow$",
    "d125": r"$\delta_1\uparrow$",
    "AbsRel_unprovided": r"AbsRel-U$\downarrow$",
    "d125_unprovided": r"$\delta_{1,U}\uparrow$",
    "ATE": r"ATE-Sim(3)$\downarrow$",
    "n_depth_frames": r"$n_D$",
    "n_depth_unprovided": r"$n_U$",
    "n_pairs_R": r"$n_R$",
    "n_pairs_T": r"$n_T$",
}

LOWER = {"AbsRel", "AbsRel_unprovided", "ATE"}
ROW_END = r" \\"


def fetch(rows, arch, data, cfg, stage="final"):
    d, c, q = cfg
    return get(
        rows, arch, data, q, stage,
        camera=c, depth=d,
    )


def fields(cfg):
    d, c, q = cfg
    return [
        f"{100*d:g}", f"{100*c:g}",
        {"none": "--", "gt": "GT", "noisy": "N"}[q],
    ]


def number(x, metric):
    if not math.isfinite(x):
        return "--"
    if metric.startswith("n_"):
        return str(int(round(x)))
    if metric == "ATE":
        return f"{x:.2e}"
    return f"{x:.3f}" if metric.startswith("AbsRel") else f"{x:.2f}"


def gain(x, reference, metric):
    return reference - x if metric in LOWER else x - reference


def matched(a, b):
    check_support(a, b)
    if a["condition"] != b["condition"]:
        raise RuntimeError("Condition mismatch in paired rows")


def score_cell(row, metric, reference=None,
               show_delta=False, color="prcBlue"):
    x = val(row, metric)
    text = number(x, metric)
    if reference is None or metric.startswith("n_"):
        return text

    y = val(reference, metric)
    if not (math.isfinite(x) and math.isfinite(y)):
        return text

    # Do not bold differences that disappear at displayed precision.
    displayed_gain = gain(
        float(number(x, metric)),
        float(number(y, metric)),
        metric,
    )
    if displayed_gain > 0:
        text = r"\textbf{" + text + "}"

    if not show_delta:
        return text

    digits = 3 if metric.startswith("AbsRel") else 2
    delta = float(f"{gain(x, y, metric):.{digits}f}")
    if delta == 0:
        delta = 0.0
        annotation = f"({delta:.{digits}f})"
    else:
        annotation = f"({delta:+.{digits}f})"

    if delta > 0:
        annotation = (
            r"\textcolor{" + color + "}{" + annotation + "}"
        )
    return (
        r"\shortstack[r]{" + text + r"\\"
        + annotation + "}"
    )


def table_file(path, caption, label, metrics, body):
    header = ["D", "C", "Pose", "Model"]
    header += [HEADERS[m] for m in metrics]

    lines = [
        r"\begin{table}[tbp]",
        r"\centering",
        r"\caption{" + caption + "}",
        r"\label{" + label + "}",
        r"\begingroup",
        r"\scriptsize",
        r"\setlength{\tabcolsep}{2pt}",
        r"\begin{tabular}{@{}rrcl"
        + "r" * len(metrics) + r"@{}}",
        r"\toprule",
        " & ".join(header) + ROW_END,
        r"\midrule",
        *body,
        r"\bottomrule",
        r"\end{tabular}",
        r"\endgroup",
        r"\end{table}",
    ]
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def write_main_panel(path, data, released, trained,
                     release_arch, vggt_rows, vggt_arch):
    head = [
        r"\begingroup\scriptsize",
        r"\setlength{\tabcolsep}{0.8pt}",
        r"\renewcommand{\arraystretch}{1.0}",
        r"\begin{tabular*}{\linewidth}"
        r"{@{\extracolsep{\fill}}rrcrrrrr@{}}",
        r"\toprule",
        r"\multicolumn{3}{c}{Priors}"
        r" & \multicolumn{2}{c}{Depth}"
        r" & \multicolumn{3}{c}{Camera} \\",
        r"\cmidrule(lr){1-3}\cmidrule(lr){4-5}\cmidrule(l){6-8}",
        r"D & C & Pose & AbsRel$\downarrow$"
        r" & $\delta_1\uparrow$ & RRA@5$\uparrow$"
        r" & RTA@5$\uparrow$ & AUC@30$\uparrow$ \\",
    ]
    lines = list(head)

    def group(title):
        lines.extend([
            r"\midrule",
            r"\multicolumn{8}{l}{\textbf{"
            + title + "}}" + ROW_END,
        ])

    group("Input camera-prior reference")
    for q in ("gt", "noisy"):
        cfg = (0.0, 1.0, q)
        p = fetch(trained, "C1", data, cfg, "prior")
        check_prior(p, fetch(trained, "C2", data, cfg, "prior"))
        check_prior(
            p, fetch(released, release_arch, data, cfg, "prior")
        )
        lines.append(
            " & ".join(
                fields(cfg) + ["--", "--"]
                + [number(val(p, m), m)
                   for m in ("RRA5", "RTA5", "AUC30")]
            ) + ROW_END
        )

    vg = None
    if vggt_arch and any(
        r["arch"] == vggt_arch and r["data"] == data
        for r in vggt_rows
    ):
        vg = fetch(vggt_rows, vggt_arch, data, CONFIGS[0])

    group("VGGT, released")
    cells = (
        [score_cell(vg, m) for m in PRIMARY]
        if vg else [r"\textcolor{gray}{NR}"] * len(PRIMARY)
    )
    lines.append(" & ".join(fields(CONFIGS[0]) + cells) + ROW_END)

    group("OmniVGGT, released")
    for cfg in [
        (0.0, 0.0, "none"),
        (1.0, 1.0, "gt"),
        (1.0, 1.0, "noisy"),
    ]:
        row = fetch(released, release_arch, data, cfg)
        reference = vg if cfg == CONFIGS[0] else None
        if reference is not None:
            matched(row, reference)
        lines.append(
            " & ".join(fields(cfg) + [
                score_cell(
                    row, m, reference,
                    show_delta=reference is not None,
                    color="baseGreen",
                )
                for m in PRIMARY
            ]) + ROW_END
        )

    group("OmniVGGT-FT")
    baseline_cfgs = [
        (0.0, 0.0, "none"),
        (0.0, 1.0, "gt"),
        (0.0, 1.0, "noisy"),
        (1.0, 1.0, "gt"),
        (1.0, 1.0, "noisy"),
    ]
    for cfg in baseline_cfgs:
        a = fetch(trained, "C1", data, cfg)
        b = fetch(trained, "C2", data, cfg)
        matched(a, b)
        lines.append(
            " & ".join(fields(cfg) + [
                score_cell(a, m, b) for m in PRIMARY
            ]) + ROW_END
        )

    group("VPGGT, PRC only")
    for index, cfg in enumerate(CONFIGS):
        if index in (1, 5, 9, 13):
            lines.append(r"\cmidrule(l){1-8}")
        a = fetch(trained, "C1", data, cfg)
        b = fetch(trained, "C2", data, cfg)
        matched(a, b)
        lines.append(
            " & ".join(fields(cfg) + [
                score_cell(b, m, a, show_delta=True)
                for m in PRIMARY
            ]) + ROW_END
        )

    lines += [
        r"\bottomrule",
        r"\end{tabular*}",
        r"\endgroup",
    ]
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--released", required=True)
    parser.add_argument("--trained", required=True)
    parser.add_argument("--vggt-csv")
    parser.add_argument("--out", required=True)
    parser.add_argument("--tex-prefix", default="tables/generated")
    args = parser.parse_args()

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    released = load(args.released)
    trained = load(args.trained)
    vggt_rows = load(args.vggt_csv) if args.vggt_csv else []

    release_arch = (
        "omnivggt"
        if any(r["arch"] == "omnivggt" for r in released)
        else "A0"
    )
    vg_names = {
        r["arch"] for r in vggt_rows
        if r["arch"].lower() == "vggt"
    }
    if len(vg_names) > 1:
        raise RuntimeError("Ambiguous VGGT architecture labels")
    vggt_arch = next(iter(vg_names), None)

    def include(name):
        return (
            r"\input{" + args.tex_prefix.rstrip("/")
            + "/" + name + "}"
        )

    gaps = []
    inventory = []

    experiments = [
        ("released", released, release_arch, "A1", ("A0", "A1")),
        ("trained", trained, "C1", "C2", ("C1", "C2")),
    ]

    for source, rows, base, prc, ids in experiments:
        master = []
        for data, display_name in DATASETS:
            master += [
                r"\clearpage",
                r"\subsubsection{" + display_name + "}",
            ]

            first = fetch(rows, base, data, CONFIGS[0])
            inventory.append({
                "source": source,
                "data": data,
                "base_sha8": first["ckpt_sha8"],
                "prc_sha8": fetch(
                    rows, prc, data, CONFIGS[0]
                )["ckpt_sha8"],
                "n_scenes": first["n_scenes"],
                "n_windows": first["n_windows"],
                "n_pairs_R": first["n_pairs_R"],
                "n_pairs_T": first["n_pairs_T"],
            })

            for family, metrics in FAMILIES.items():
                body = []
                for cfg in CONFIGS:
                    a = fetch(rows, base, data, cfg)
                    b = fetch(rows, prc, data, cfg)
                    matched(a, b)
                    for row, other, model_id in (
                        (a, b, ids[0]), (b, a, ids[1])
                    ):
                        body.append(
                            " & ".join(
                                fields(cfg) + [model_id]
                                + [score_cell(row, m, other)
                                   for m in metrics]
                            ) + ROW_END
                        )
                    body.append(r"\addlinespace[1pt]")

                if family == "pose":
                    note = (
                        "R, T and A denote RRA, RTA and AUC. "
                        "Angular thresholds are in degrees; "
                        "T and A use sign-free translation errors."
                    )
                elif family == "directed":
                    note = (
                        "T-dir and A-dir use direction-sensitive "
                        "translation errors. Thresholds are in degrees."
                    )
                else:
                    note = (
                        "Depth is median-aligned per frame. "
                        "U denotes unprovided depth views. "
                        "ATE uses Sim(3) alignment and is expressed "
                        "in the processed ground-truth units. "
                        "nD and nU count eligible depth frames."
                    )

                name = f"{source}_{data}_{family}.tex"
                table_file(
                    out / name,
                    display_name + ", "
                    + ("released-weight intervention. "
                       if source == "released"
                       else "matched-training comparison. ")
                    + note
                    + " Bold marks the better displayed score "
                    + "within each matched pair.",
                    f"tab:{source}-{data}-{family}",
                    metrics, body,
                )
                master.append(include(name))

            retention_metrics = [
                "RRA2", "RRA5", "RTA2",
                "RTA5", "AUC15", "AUC30",
                "n_pairs_R", "n_pairs_T",
            ]
            body = []

            for cfg in CONFIGS:
                d, c, q = cfg
                if c == 0:
                    continue

                pa = fetch(rows, base, data, cfg, "prior")
                pb = fetch(rows, prc, data, cfg, "prior")
                check_prior(pa, pb)

                stage = "final" if c == 1 else "final:AA"
                a = fetch(rows, base, data, cfg, stage)
                b = fetch(rows, prc, data, cfg, stage)
                matched(a, b)
                check_support(pa, a)
                check_support(pa, b)

                for row, model_id in (
                    (pa, "Prior"), (a, ids[0]), (b, ids[1])
                ):
                    body.append(
                        " & ".join(
                            fields(cfg) + [model_id]
                            + [score_cell(row, m)
                               for m in retention_metrics]
                        ) + ROW_END
                    )
                body.append(r"\addlinespace[1pt]")

                for arch, prediction in ((base, a), (prc, b)):
                    m0 = None
                    if c == 1:
                        m0 = fetch(
                            rows, arch, data, (d, 0.0, "none")
                        )
                        check_support(pa, m0)

                    for metric in POSE:
                        mp = val(pa, metric)
                        mo = val(prediction, metric)
                        if not all(math.isfinite(x) for x in (mp, mo)):
                            continue

                        baseline = val(m0, metric) if m0 else math.nan
                        closure = ""
                        if math.isfinite(baseline) and mp > baseline:
                            closure = 100 * (mo-baseline) / (mp-baseline)

                        gaps.append({
                            "source": source,
                            "arch": arch,
                            "data": data,
                            "condition": prediction["condition"],
                            "depth_ratio": d,
                            "camera_ratio": c,
                            "support": "AA",
                            "metric": metric,
                            "prior": mp,
                            "output": mo,
                            "prior_gap_pp": mp-mo,
                            "baseline": (
                                baseline if math.isfinite(baseline)
                                else ""
                            ),
                            "closure_pct": closure,
                            "row_support_sha256":
                                prediction["row_support_sha256"],
                        })

            name = f"{source}_{data}_retention.tex"
            table_file(
                out / name,
                display_name
                + ", prior retention on provided--provided pairs. "
                + "All three rows within an input condition use "
                + "the same eligible pair support. "
                + "R, T and A denote RRA, sign-free RTA and AUC.",
                f"tab:{source}-{data}-retention",
                retention_metrics, body,
            )
            master.append(include(name))

        (out / f"appendix_{source}_tables.tex").write_text(
            "\n".join(master) + "\n", encoding="utf-8"
        )

    for data in ("tum-eval", "c3vd-eval"):
        write_main_panel(
            out / f"main_{data}.tex",
            data, released, trained, release_arch,
            vggt_rows, vggt_arch,
        )

    main_table = [
        r"\begin{table}[t]",
        r"\centering",
        r"\caption{\textbf{Ablation of auxiliary information guidance.} "
        r"Depth and pose results on held-out TUM RGB-D and C3VD sequences. "
        r"Parentheses show signed gains over matched OmniVGGT-FT inputs "
        r"for PRC-only results, with positive gains in blue. "
        r"Green, when available, compares released OmniVGGT with VGGT "
        r"in the RGB-only setting. Depth is median-aligned per frame; "
        r"RTA and AUC are sign-free.}",
        r"\label{tab:auxiliary_guidance}",
        r"\begin{minipage}[t]{0.49\linewidth}",
        r"\centering",
        r"{\scriptsize\textbf{(a) TUM RGB-D}\par}",
        include("main_tum-eval.tex"),
        r"\end{minipage}\hfill",
        r"\begin{minipage}[t]{0.49\linewidth}",
        r"\centering",
        r"{\scriptsize\textbf{(b) C3VD}\par}",
        include("main_c3vd-eval.tex"),
        r"\end{minipage}",
        r"\par\smallskip",
        r"{\scriptsize D/C: provided-view percentages; "
        r"GT/N: exact/noisy camera poses; FT: matched fine-tuning. "
        r"Bold marks matched-pair wins. All angular thresholds "
        r"are in degrees. NR denotes an unavailable result.\par}",
        r"\end{table}",
    ]
    (out / "main_auxiliary.tex").write_text(
        "\n".join(main_table) + "\n", encoding="utf-8"
    )

    with (out / "retention_gaps.csv").open(
        "w", newline="", encoding="utf-8"
    ) as f:
        writer = csv.DictWriter(f, fieldnames=list(gaps[0]))
        writer.writeheader()
        writer.writerows(gaps)

    source_files = [args.released, args.trained]
    if args.vggt_csv:
        source_files.append(args.vggt_csv)

    audit = {
        "inventory": inventory,
        "source_sha256": {
            str(Path(p).resolve()):
                hashlib.sha256(Path(p).read_bytes()).hexdigest()
            for p in source_files
        },
        "partial_closure": (
            "Not computed: requires no-camera predictions "
            "reaggregated on the same AA pairs."
        ),
        "pairing_scope": (
            "CSV support fields and saved prior scores. "
            "This does not replace raw-window provenance checks."
        ),
    }
    (out / "table_audit.json").write_text(
        json.dumps(audit, indent=2), encoding="utf-8"
    )
    print("Written to", out)


if __name__ == "__main__":
    main()