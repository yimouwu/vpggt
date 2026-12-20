#!/usr/bin/env python3
"""Reconstruct AUC30 gaps from AA, AU and UU at each camera coverage.

This is an accounting identity on matched supports. It does not imply that
within-group scores stay fixed when the provided views change.
"""
import argparse
import math
from pathlib import Path

from build_paper_panels import load
from prior_evidence import camera_row, check_matched, finite_score


DATASETS = {
    "v2": "TartanAir-V2",
    "vkitti-eval": "Virtual KITTI 2",
    "tum-eval": "TUM RGB-D",
    "c3vd-eval": "C3VD",
}
GROUPS = ("AA", "AU", "UU")
COVERAGES = ("0.3", "0.5", "0.7")


def reconstruct(counts, gaps, stored):
    if any(counts[g] <= 0 for g in GROUPS):
        raise ValueError("All three pair groups must be represented")
    result = sum(counts[g] * gaps[g] for g in GROUPS) / sum(counts[g] for g in GROUPS)
    if not math.isfinite(result) or not math.isclose(result, stored, rel_tol=0, abs_tol=1e-8):
        raise ValueError(f"AUC30 reconstruction mismatch: {result} vs {stored}")
    return result


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--trained", default="outputs/paper_evidence/trained/all_rows.csv")
    ap.add_argument("--out", default="outputs/paper_evidence/partial_coverage_aau")
    args = ap.parse_args()
    rows = load(args.trained)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    lines = ["dataset,quality,coverage,"
             "n_AA,n_AU,n_UU,AA_gap,AU_gap,UU_gap,"
             "recon_allpair_gap,stored_allpair_gap,abs_err"]
    maxerr = 0.0
    for data, title in DATASETS.items():
        for quality in ("exact", "noisy"):
            for cr in COVERAGES:
                counts, gaps = {}, {}
                for group in (*GROUPS, "all"):
                    stage = "final" if group == "all" else "final:" + group
                    a = camera_row(rows, "C1", data, quality, stage, cr)
                    b = camera_row(rows, "C2", data, quality, stage, cr)
                    check_matched(a, b)
                    counts[group] = int(b["n_pairs_T"])
                    gaps[group] = finite_score(b, "AUC30") - finite_score(a, "AUC30")
                if sum(counts[g] for g in GROUPS) != counts["all"]:
                    raise ValueError(f"Invalid pair partition: {title}/{quality}/{cr}")
                stored = gaps["all"]
                recon = reconstruct(counts, gaps, stored)
                err = abs(recon - stored)
                maxerr = max(maxerr, err)
                lines.append("%s,%s,%s,%d,%d,%d,%.3f,%.3f,%.3f,%.3f,%.3f,%.3f" % (
                    title, quality, cr,
                    counts["AA"], counts["AU"], counts["UU"],
                    gaps["AA"], gaps["AU"], gaps["UU"], recon, stored, err))

    (out / "allpair_reconstruction.csv").write_text(
        "\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))
    print(f"Max |recon - stored| all-pair AUC30 gap = {maxerr:.3g} pp")


if __name__ == "__main__":
    main()
