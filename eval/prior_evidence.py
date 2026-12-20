"""Shared guards for the four-domain, level-one camera study."""

import math

from build_paper_panels import check_support, get


CHECKPOINTS = {
    "omnivggt": "c9c3772b", "A1": "c9c3772b",
    "C1": "1d14a148", "C2": "431cf18f",
}
PROFILES = {
    "v2": "inertial_consumer",
    "vkitti-eval": "odometric_wheel",
    "tum-eval": "inertial_handheld",
    "c3vd-eval": "em_tracker",
}


def camera_row(rows, arch, data, quality, stage, coverage=1.0):
    """Require exactly one protocol row. Never infer a missing depth condition."""
    if quality not in {"gt", "exact", "noisy"}:
        raise ValueError(f"Unknown prior quality: {quality}")
    condition = "noisy" if quality == "noisy" else "gt"
    row = get(rows, arch, data, condition, stage, camera=float(coverage), depth=0.0)
    if row["ckpt_sha8"] != CHECKPOINTS[arch]:
        raise RuntimeError(f"Unexpected checkpoint for {arch}: {row['ckpt_sha8']}")
    if condition == "noisy" and row["condition"].rsplit("@", 1)[0] != "noisy:" + PROFILES[data]:
        raise RuntimeError(f"Unexpected profile for {data}: {row['condition']}")
    return row


def check_matched(a, b):
    check_support(a, b)
    if a["condition"] != b["condition"]:
        raise RuntimeError("Different prior conditions")


def finite_score(row, metric):
    x = float(row[metric])
    if not math.isfinite(x):
        raise ValueError(f"Non-finite {metric} in {row.get('data', 'unknown dataset')}")
    return x
