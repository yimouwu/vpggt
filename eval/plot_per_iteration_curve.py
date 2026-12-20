#!/usr/bin/env python3
"""Per-iteration refinement trajectory for C1 vs C2 (Tier-0, zero GPU).

For each dataset at full camera coverage (no depth) this plots the camera metric
across the camera head's refinement iterations.

Curve conventions:
  * The supplied prior is a HORIZONTAL DOTTED REFERENCE LINE (== 'copy the prior'
    at full coverage). It is NOT a state either network traverses: C1 never
    initialises its camera state from the prior and never resets.
  * IT0 is the first *computed* prediction of each model (camera-conditioned
    features, empty pose token).
  * 'reset' is the PRC intervention and exists ONLY on the C2 curve (a star
    marker); C1 has no point there (its dashed line just bridges IT0 -> IT1).
  * IT1..IT3 are actual refinement predictions.

SIGN CONVENTION (matches the paper): d_M = M_prior - M_out for higher-is-better
metrics, so d_M > 0 means the output is WORSE than the supplied prior (dilution).
PRC's mitigation is d_M(C1) - d_M(C2) = M_C2(IT3) - M_C1(IT3).

Prior DILUTION (endpoint below the prior) and iterative DEGRADATION (the metric
falls from IT0 to IT3) are different observations; the gap CSV reports both.

Reads only the frozen C1/C2 all_rows.csv; no model forward, no GPU.
"""
import argparse
import math
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from build_paper_panels import load, check_prior
from prior_evidence import camera_row, check_matched, finite_score


DATASETS = [
    ("v2", "TartanAir-V2"),
    ("vkitti-eval", "Virtual KITTI 2"),
    ("tum-eval", "TUM RGB-D"),
    ("c3vd-eval", "C3VD"),
]
# 'prior' is a reference line, never an x position. 'anchor' (= PRC reset) is C2-only.
ALL_STAGES = ["prior", "IT0", "anchor", "IT1", "IT2", "IT3"]
C1_STAGES = ["IT0", "IT1", "IT2", "IT3"]
C2_STAGES = ["IT0", "anchor", "IT1", "IT2", "IT3"]
X_POS = {"IT0": 0, "anchor": 1, "IT1": 2, "IT2": 3, "IT3": 4}
XLABELS = ["IT0", "reset", "IT1", "IT2", "IT3"]


def series(rows, arch, data, quality, metric):
    """Check the support before drawing an iteration trace."""
    prior = camera_row(rows, arch, data, quality, "prior")
    if arch == "C2":
        check_prior(camera_row(rows, "C1", data, quality, "prior"), prior)
    ys = {"prior": finite_score(prior, metric)}
    for stage in C1_STAGES if arch == "C1" else C2_STAGES:
        row = camera_row(rows, arch, data, quality, stage)
        check_matched(prior, row)
        ys[stage] = finite_score(row, metric)
    return ys


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--trained", default="outputs/paper_evidence/trained/all_rows.csv")
    ap.add_argument("--metric", default="AUC30",
                    choices=("RRA2", "RRA5", "RTA2", "RTA5", "AUC15", "AUC30"))
    ap.add_argument("--out", default="outputs/paper_evidence/per_iteration")
    args = ap.parse_args()

    rows = load(args.trained)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    for quality in ("exact", "noisy"):
        cache = {d: (series(rows, "C1", d, quality, args.metric),
                     series(rows, "C2", d, quality, args.metric))
                 for d, _ in DATASETS}
        vals = [v for c1, c2 in cache.values() for dct in (c1, c2)
                for v in dct.values() if v is not None]
        higher_better = args.metric.startswith(("AUC", "RTA", "RRA"))
        # ONE shared y-range for all four panels (honest: a dataset at ceiling
        # looks flat instead of being magnified into a fake effect).
        ylo = max(0.0, math.floor(min(vals) / 5.0) * 5.0 - 2.0)
        yhi = 101.0 if higher_better else max(vals) * 1.05
        fig, axes = plt.subplots(1, 4, figsize=(16, 3.7), sharey=True)
        for ax, (data, title) in zip(axes, DATASETS):
            c1, c2 = cache[data]
            prior = c1["prior"]
            ax.axhline(prior, color="#444444", ls=":", lw=1.5,
                       label="Supplied prior (= copy the prior)")
            ax.plot([X_POS[s] for s in C1_STAGES], [c1[s] for s in C1_STAGES],
                    "--s", color="#d1711f", label="OmniVGGT, fine-tuned (no PRC)")
            ax.plot([X_POS[s] for s in C2_STAGES], [c2[s] for s in C2_STAGES],
                    "-o", color="#1f6fd1", label="VPGGT (PRC)")
            # the reset is an intervention on C2 only -> distinct star marker
            ax.plot([X_POS["anchor"]], [c2["anchor"]], ls="none", marker="*",
                    ms=14, color="#1f6fd1", mec="k", label="PRC reset (C2 only)")
            ax.set_title(title)
            ax.set_xticks([X_POS[s] for s in C2_STAGES])
            ax.set_xticklabels(XLABELS, fontsize=9)
            ax.set_ylim(ylo, yhi)
            ax.grid(True, alpha=0.3)
            if data == DATASETS[0][0]:
                ax.set_ylabel("%s (%%)" % args.metric)
        handles, labels = axes[0].get_legend_handles_labels()
        fig.suptitle(
            "Per-iteration camera refinement (full camera coverage, no depth, %s priors)"
            % quality, y=1.02)
        fig.legend(handles, labels, loc="lower center", ncol=4, frameon=False,
                   bbox_to_anchor=(0.5, -0.07))
        fig.tight_layout()
        for ext in ("pdf", "png"):
            fig.savefig(out / ("per_iteration_%s_%s.%s"
                               % (args.metric, quality, ext)),
                        bbox_inches="tight", dpi=150)
        plt.close(fig)

    # CSV for the text. d_M = prior - out (paper sign): d_M > 0 => output worse than
    # the supplied prior (dilution). 'dM_reduction' = d_M(C1) - d_M(C2) is what PRC
    # recovers. The two *_IT3_minus_* columns report iterative degradation
    # separately from endpoint dilution (they are different observations).
    lines = ["dataset,quality,metric,prior,C1_IT0,C1_IT3,C2_IT0,C2_reset,C2_IT3,"
             "C1_dM,C2_dM,dM_reduction,C1_IT3_minus_IT0,C2_IT3_minus_reset"]
    for data, title in DATASETS:
        for quality in ("exact", "noisy"):
            c1 = series(rows, "C1", data, quality, args.metric)
            c2 = series(rows, "C2", data, quality, args.metric)
            prior = c1["prior"]
            c1_dm = prior - c1["IT3"]
            c2_dm = prior - c2["IT3"]
            lines.append("%s,%s,%s,%.2f,%.2f,%.2f,%.2f,%.2f,%.2f,%.2f,%.2f,%.2f,%.2f,%.2f" % (
                title, quality, args.metric, prior,
                c1["IT0"], c1["IT3"], c2["IT0"], c2["anchor"], c2["IT3"],
                c1_dm, c2_dm, c1_dm - c2_dm,
                c1["IT3"] - c1["IT0"], c2["IT3"] - c2["anchor"]))
    (out / ("per_iteration_%s_gap.csv" % args.metric)).write_text(
        "\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))
    print("Wrote plots + gap CSV to", out)


if __name__ == "__main__":
    main()
