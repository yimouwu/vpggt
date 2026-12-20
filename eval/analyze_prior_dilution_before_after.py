#!/usr/bin/env python3
"""Quantify prior dilution BEFORE vs AFTER training.

BEFORE (released weights): A0 = omnivggt, A1 = omnivggt + PRC (no training).
AFTER  (fine-tuned):       C1 = OmniVGGT-FT, C2 = OmniVGGT-FT + PRC (= VPGGT, PRC only).

For each (dataset x {exact, noisy} x metric) we report, at full camera coverage
(camera_ratio=1, depth_ratio=0), the final output score (IT3 == final) and the
input-prior score, and the legacy CSV gap = output - prior = -d_M (negative == diluted,
i.e. the model is worse than the prior it was handed). PRC's job is to shrink this
gap toward 0. We report the gap for the no-PRC and PRC members of each pair, and
the PRC improvement (gap_PRC - gap_noPRC); a positive improvement means PRC
recovered accuracy that plain refinement threw away.

Reads the frozen evidence CSVs; writes a tidy CSV + a readable text summary.
No eval is re-run: numbers come straight from the pinned all_rows.csv files.
"""
import argparse
import csv
from pathlib import Path

from build_paper_panels import load, check_prior
from prior_evidence import camera_row, check_matched, finite_score


METRICS = ("RRA2", "RRA5", "RTA2", "RTA5", "AUC15", "AUC30")

DATASETS = {
    "v2": "TartanAir-V2",
    "vkitti-eval": "Virtual KITTI 2",
    "tum-eval": "TUM RGB-D",
    "c3vd-eval": "C3VD",
}


def analyse(rows, no_prc, prc, phase):
    records = []
    for data in DATASETS:
        for quality in ("gt", "noisy"):
            prior_row = camera_row(rows, no_prc, data, quality, "prior")
            check_prior(prior_row, camera_row(rows, prc, data, quality, "prior"))
            baseline = camera_row(rows, no_prc, data, quality, "IT3")
            treatment = camera_row(rows, prc, data, quality, "IT3")
            check_matched(baseline, treatment)
            check_matched(prior_row, baseline)
            for metric in METRICS:
                prior = finite_score(prior_row, metric)
                out_no = finite_score(baseline, metric)
                out_prc = finite_score(treatment, metric)
                gap_no = out_no - prior
                gap_prc = out_prc - prior
                records.append({
                    "phase": phase,
                    "data": data,
                    "quality": quality,
                    "metric": metric,
                    "prior": round(prior, 4),
                    "out_noPRC": round(out_no, 4),
                    "out_PRC": round(out_prc, 4),
                    "gap_noPRC": round(gap_no, 4),
                    "gap_PRC": round(gap_prc, 4),
                    "prc_improvement_pp": round(gap_prc - gap_no, 4),
                    "diluted_noPRC": gap_no < -1e-9,
                    "diluted_PRC": gap_prc < -1e-9,
                })
    return records


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--released", default="outputs/paper_evidence/released/all_rows.csv")
    p.add_argument("--trained", default="outputs/paper_evidence/trained/all_rows.csv")
    p.add_argument("--out", default="outputs/paper_evidence/prior_dilution_before_after")
    args = p.parse_args()

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    released = load(args.released)
    trained = load(args.trained)

    records = []
    records += analyse(released, "omnivggt", "A1", "before")
    records += analyse(trained, "C1", "C2", "after")

    fields = list(records[0])
    with (out / "prior_dilution_before_after.csv").open(
        "w", newline="", encoding="utf-8"
    ) as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        w.writerows(records)

    # Readable summary focused on the paper's claim.
    lines = []
    for phase, no_prc, prc in (("before", "A0/omnivggt", "A1"), ("after", "C1", "C2")):
        lines.append(f"\n===== {phase.upper()} training  ({no_prc} vs {prc}) =====")
        for metric in METRICS:
            lines.append(f"\n-- metric {metric} : gap = output - input_prior (pp) --")
            lines.append(
                f"{'dataset':<16}{'quality':<10}"
                f"{'prior':>8}{'gap(noPRC)':>12}{'gap(PRC)':>11}{'PRC gain':>10}"
            )
            for rec in records:
                if rec["phase"] != phase or rec["metric"] != metric:
                    continue
                lines.append(
                    f"{DATASETS[rec['data']]:<16}{rec['quality']:<10}"
                    f"{rec['prior']:>8.2f}{rec['gap_noPRC']:>12.2f}"
                    f"{rec['gap_PRC']:>11.2f}{rec['prc_improvement_pp']:>+10.2f}"
                )

    # Aggregate: mean PRC gain and dilution counts, before vs after.
    lines.append("\n\n===== AGGREGATE (mean over 4 datasets x {exact,noisy}) =====")
    lines.append(
        f"{'phase':<8}{'metric':<8}{'mean gap noPRC':>16}{'mean gap PRC':>14}"
        f"{'mean PRC gain':>15}{'#diluted noPRC':>16}{'#diluted PRC':>14}"
    )
    for phase in ("before", "after"):
        for metric in METRICS:
            sub = [r for r in records if r["phase"] == phase and r["metric"] == metric]
            mg_no = sum(r["gap_noPRC"] for r in sub) / len(sub)
            mg_prc = sum(r["gap_PRC"] for r in sub) / len(sub)
            gain = sum(r["prc_improvement_pp"] for r in sub) / len(sub)
            d_no = sum(1 for r in sub if r["diluted_noPRC"])
            d_prc = sum(1 for r in sub if r["diluted_PRC"])
            lines.append(
                f"{phase:<8}{metric:<8}{mg_no:>16.2f}{mg_prc:>14.2f}"
                f"{gain:>+15.2f}{d_no:>16}/{len(sub)}{d_prc:>11}/{len(sub)}"
            )

    (out / "summary.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))
    print(f"\nWrote {out/'prior_dilution_before_after.csv'} and summary.txt")


if __name__ == "__main__":
    main()
