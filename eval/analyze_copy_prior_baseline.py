#!/usr/bin/env python3
"""Does the trivial 'copy the supplied prior' baseline beat C2 at full coverage?

For every (dataset x quality x metric) at camera_ratio=1.0, depth_ratio=0.0 it
compares:
  copy_prior = the 'prior' row (the supplied prior pose scored directly). At full
               coverage every view is anchored, so 'copy' == 'prior'; the frozen
               bench stores this as the 'prior' row at camera_ratio=1.0.
  C2_final   = C2 IT3/final
and reports where C2 beats copy and where it does not. NOTE: for exact priors the
prior row is perfect by construction (100/0-error), so the meaningful comparison
is the NOISY column; the exact column is reported only for completeness.

Reads frozen evidence only; no GPU.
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
# higher-is-better metrics
METRICS = ("AUC30", "AUC15", "RTA5", "RTA2")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--trained", default="outputs/paper_evidence/trained/all_rows.csv")
    ap.add_argument("--out", default="outputs/paper_evidence/copy_prior_baseline")
    args = ap.parse_args()

    rows = load(args.trained)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    records = []
    counts = {"exact": [0, 0], "noisy": [0, 0]}  # [C2_wins, total]
    for data in DATASETS:
        for quality in ("exact", "noisy"):
            copy_row = camera_row(rows, "C2", data, quality, "prior")
            c2_row = camera_row(rows, "C2", data, quality, "IT3")
            check_matched(copy_row, c2_row)
            for metric in METRICS:
                vc = finite_score(copy_row, metric)
                v2 = finite_score(c2_row, metric)
                c2_wins = v2 > vc + 1e-9
                counts[quality][1] += 1
                if c2_wins:
                    counts[quality][0] += 1
                records.append({
                    "dataset": DATASETS[data],
                    "quality": quality,
                    "metric": metric,
                    "copy_prior": round(vc, 3),
                    "C2_final": round(v2, 3),
                    "C2_minus_copy": round(v2 - vc, 3),
                    "C2_wins": c2_wins,
                })

    csv_path = out / "copy_prior_baseline.csv"
    with csv_path.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(records[0]))
        w.writeheader()
        w.writerows(records)

    lines = []
    lines.append("Trivial 'copy the supplied prior' baseline vs C2 (full coverage, no depth)")
    lines.append("C2_minus_copy > 0 means C2's refinement beats just copying the prior.")
    lines.append("")
    lines.append("%-16s %-7s %-7s %11s %10s %13s %s"
                 % ("dataset", "quality", "metric", "copy_prior",
                    "C2_final", "C2-copy", "C2 wins?"))
    lines.append("-" * 78)
    for r in records:
        lines.append("%-16s %-7s %-7s %11.2f %10.2f %13.2f %s"
                     % (r["dataset"], r["quality"], r["metric"],
                        r["copy_prior"], r["C2_final"], r["C2_minus_copy"],
                        "YES" if r["C2_wins"] else "no"))
    lines.append("")
    lines.append("SUMMARY (C2 beats copy-prior):")
    for q in ("exact", "noisy"):
        w, t = counts[q]
        lines.append("  %-6s : C2 wins %d / %d cells" % (q, w, t))

    txt = "\n".join(lines) + "\n"
    (out / "summary.txt").write_text(txt, encoding="utf-8")
    print(txt)
    print("Wrote", csv_path)


if __name__ == "__main__":
    main()
