#!/usr/bin/env python3
"""Partial-coverage AA/AU/UU decomposition for PRC (Tier-0, zero GPU).

At partial camera coverage the evaluation pairs split into three groups:
  AA  both views carry a prior (anchored-anchored)
  AU  one view anchored, one unprovided
  UU  neither view carries a prior
The frozen main bench already stores final:AA / final:AU / final:UU (and the
matching copy:/anchor: rows) at camera_ratio in {0.3, 0.5, 0.7}. This script
reads those rows from the pinned C1/C2 all_rows.csv and reports, per dataset and
coverage, how C2 (PRC) compares with C1 on each group.

The group scores are descriptive. They do not establish why any gap occurs.

Reads only frozen evidence; no GPU, no re-eval.
"""
import argparse
import csv
from pathlib import Path

from build_paper_panels import load
from prior_evidence import camera_row, check_matched, finite_score


DATASETS = {
    "v2": "TartanAir-V2",
    "vkitti-eval": "Virtual KITTI 2",
    "tum-eval": "TUM RGB-D",
    "c3vd-eval": "C3VD",
}
METRICS = ("AUC30", "RTA5", "RTA2")
GROUPS = ("AA", "AU", "UU")
COVERAGES = ("0.3", "0.5", "0.7")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--trained", default="outputs/paper_evidence/trained/all_rows.csv")
    ap.add_argument("--out", default="outputs/paper_evidence/partial_coverage_aau")
    args = ap.parse_args()

    rows = load(args.trained)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    records = []
    for data in DATASETS:
        for quality in ("exact", "noisy"):
            for cr in COVERAGES:
                for grp in GROUPS:
                    stage = "final:" + grp
                    c1 = camera_row(rows, "C1", data, quality, stage, cr)
                    c2 = camera_row(rows, "C2", data, quality, stage, cr)
                    copy2 = camera_row(rows, "C2", data, quality, "copy:" + grp, cr)
                    check_matched(c1, c2)
                    check_matched(c2, copy2)
                    for metric in METRICS:
                        v1 = finite_score(c1, metric)
                        v2 = finite_score(c2, metric)
                        vcopy = finite_score(copy2, metric)
                        records.append({
                            "dataset": DATASETS[data],
                            "quality": quality,
                            "coverage": cr,
                            "group": grp,
                            "metric": metric,
                            "C1": round(v1, 3),
                            "C2": round(v2, 3),
                            "C2_minus_C1": round(v2 - v1, 3),
                            "copy_prior": round(vcopy, 3),
                            "n_pairs_T": c2["n_pairs_T"],
                        })

    csv_path = out / "partial_coverage_aau.csv"
    with csv_path.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(records[0]))
        w.writeheader()
        w.writerows(records)

    # Summary: mean C2-C1 per group, averaged over datasets/coverages, per quality.
    lines = []
    lines.append("Partial-coverage AA/AU/UU decomposition of the PRC effect (C2 - C1)")
    lines.append("final:<group> at camera coverage in {0.3,0.5,0.7}, no depth.")
    lines.append("AA = both views anchored, AU = one anchored one not, UU = neither.")
    lines.append("")
    lines.append("MEAN C2-C1 over datasets x coverages (pp; + means PRC helps):")
    lines.append("%-8s %-7s %9s %9s %9s" % ("metric", "quality", "AA", "AU", "UU"))
    lines.append("-" * 46)
    for metric in METRICS:
        for quality in ("exact", "noisy"):
            cell = {}
            for grp in GROUPS:
                diffs = [r["C2_minus_C1"] for r in records
                         if r["metric"] == metric and r["quality"] == quality
                         and r["group"] == grp]
                cell[grp] = sum(diffs) / len(diffs) if diffs else float("nan")
            lines.append("%-8s %-7s %9.2f %9.2f %9.2f"
                         % (metric, quality, cell["AA"], cell["AU"], cell["UU"]))
    lines.append("")
    lines.append("Per-dataset detail (AUC30, exact, coverage=0.5):")
    lines.append("%-16s %6s %6s %8s %10s" % ("dataset", "C1", "C2", "d(C2-C1)", "copy"))
    for r in records:
        if (r["metric"] == "AUC30" and r["quality"] == "exact"
                and r["coverage"] == "0.5"):
            lines.append("%-16s %6.2f %6.2f %8.2f %10.2f [%s]"
                         % (r["dataset"], r["C1"], r["C2"], r["C2_minus_C1"],
                            r["copy_prior"], r["group"]))

    txt = "\n".join(lines) + "\n"
    (out / "summary.txt").write_text(txt, encoding="utf-8")
    print(txt)
    print("Wrote", csv_path)


if __name__ == "__main__":
    main()
