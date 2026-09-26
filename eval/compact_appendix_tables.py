#!/usr/bin/env python3
import argparse
import re
from pathlib import Path

DATASETS = [
    ("v2", "TartanAir-V2"),
    ("vkitti-eval", "Virtual KITTI 2"),
    ("tum-eval", "TUM RGB-D"),
    ("c3vd-eval", "C3VD"),
]


def extract_tabular(path, keep=None, shorten_directed=False):
    text = Path(path).read_text(encoding="utf-8")
    match = re.search(
        r"\\begin\{tabular\}\{[^\n]*\}\s*\n(.*?)\\end\{tabular\}",
        text,
        flags=re.S,
    )
    if match is None:
        raise RuntimeError(f"Cannot find the expected tabular in {path}")

    output = []
    ncols = None
    for line in match.group(1).splitlines():
        stripped = line.strip()
        if "&" in stripped:
            if not stripped.endswith(r"\\"):
                raise RuntimeError(f"Unsupported multi-line row in {path}")
            cells = [x.strip() for x in stripped[:-2].split("&")]
            selected = cells if keep is None else [cells[i] for i in keep]
            if ncols is None:
                ncols = len(selected)
            elif len(selected) != ncols:
                raise RuntimeError(f"Inconsistent column count in {path}")
            line = " & ".join(selected) + r" \\"
        line = line.replace(r"\addlinespace[1pt]", r"\addlinespace[0.5pt]")
        if shorten_directed:
            line = line.replace("T-dir@", "T@").replace("A-dir@", "A@")
        output.append(line)

    if ncols is None:
        raise RuntimeError(f"No rows found in {path}")
    specification = (
        r"@{\extracolsep{\fill}}rrcl" + "r" * (ncols - 4) + r"@{}"
    )
    return "\n".join([
        r"\begin{tabular*}{\linewidth}{" + specification + "}",
        *output,
        r"\end{tabular*}",
    ])


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--src", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--tex-prefix", default="tables/generated/compact")
    args = p.parse_args()

    source, out = Path(args.src), Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    master = []

    for data, name in DATASETS:
        pose = extract_tabular(source / f"trained_{data}_pose.tex")
        directed = extract_tabular(
            source / f"trained_{data}_directed.tex",
            shorten_directed=True,
        )
        # D,C,Pose,Model + the four depth metrics.
        # ATE and count columns stay in the original generated file.
        depth = extract_tabular(
            source / f"trained_{data}_depth.tex",
            keep=list(range(8)),
        )

        lines = [
            r"\begin{table}[p]",
            r"\centering",
            r"\caption{\textbf{Complete matched-training results on "
            + name + r".} C1: OmniVGGT-trained; C2: VPGGT (PRC only). "
            r"Bold marks the better displayed score within each matched pair. "
            r"Angular thresholds are in degrees; angular scores and "
            r"$\delta_1$ are percentages.}",
            r"\label{tab:trained-" + data + r"-compact}",
            r"\begingroup\scriptsize",
            r"\setlength{\tabcolsep}{1.1pt}",
            r"\renewcommand{\arraystretch}{0.90}",
            r"\textbf{(a) Sign-free pose metrics}\par\smallskip",
            pose,
            r"\par\medskip",
            r"\begin{minipage}[t]{0.49\linewidth}",
            r"\centering",
            r"\textbf{(b) Directed translation and joint pose}\par\smallskip",
            directed,
            r"\end{minipage}\hfill",
            r"\begin{minipage}[t]{0.49\linewidth}",
            r"\centering",
            r"\textbf{(c) Per-frame median-aligned depth}\par\smallskip",
            depth,
            r"\end{minipage}",
            r"\par\smallskip",
            r"R/T/A denote RRA/RTA/AUC; panel (b) uses directed errors. "
            r"U denotes unprovided depth views. D/C are provided-view percentages.",
            r"\endgroup",
            r"\end{table}",
        ]
        filename = f"trained_{data}_compact.tex"
        (out / filename).write_text(
            "\n".join(lines) + "\n", encoding="utf-8"
        )
        master.append(
            r"\input{" + args.tex_prefix.rstrip("/") + "/" + filename + "}"
        )

    (out / "appendix_trained_compact.tex").write_text(
        "\n".join(master) + "\n", encoding="utf-8"
    )


if __name__ == "__main__":
    main()