"""Small, CPU-only controls for the frozen stage-1 protocol."""

from copy import deepcopy
import json
from pathlib import Path
import sys
import tempfile
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "eval"))
import bootstrap_prc_gap as boot
from prior_evidence import camera_row, check_matched, finite_score
from reconstruct_allpair_from_aau import reconstruct


def record(arch="C1", depth=0.0, value=22.0):
    return {
        "arch": arch, "ckpt_sha8": {"C1": "1d14a148", "C2": "431cf18f"}[arch],
        "data": "v2", "scene": "scene", "window_id": "w", "input_sha256": "ab" * 32,
        "frames": 10, "stride": 3, "K": 4, "seed": 4242, "amp": False,
        "status": "ok", "protocol": "v3.5", "split_role": "dev",
        "condition": {"prior": "gt", "profile": "", "spec": "",
                      "depth_ratio": depth, "level": 0.0},
        "rows": {"final@1.00": {"cam_idx": list(range(10)),
                  "metrics": dict.fromkeys(boot.METRICS, value) |
                             {"support_sha256": "cd" * 32}}},
    }


class FrozenWindowTest(unittest.TestCase):
    def read(self, *rows):
        with tempfile.TemporaryDirectory() as tmp:
            for n, row in enumerate(rows):
                job = Path(tmp) / f"job-{n:03d}-{row['arch']}"
                job.mkdir()
                (job / "x.windows.jsonl").write_text(json.dumps(row) + "\n")
            return boot.load_windows(tmp)

    def test_same_window_under_different_depth_conditions(self):
        for order in ((0, 1), (1, 0)):
            store = self.read(*(record(depth=d, value=22 + 50 * d) for d in order),
                              record("C2", value=29))
            self.assertEqual(boot.paired(store, "v2", "exact", "AUC30"),
                             [("scene", 22, 29)])

    def test_no_assumed_depth_or_silent_overwrite(self):
        row = record()
        del row["condition"]["depth_ratio"]
        with self.assertRaises((RuntimeError, KeyError, ValueError)):
            self.read(row)
        with self.assertRaisesRegex(RuntimeError, "duplicate"):
            self.read(record(), record())

    def test_noise_levels_do_not_alias(self):
        row = record()
        row["condition"].update(prior="noisy", profile="inertial_consumer", level=1.0)
        other = deepcopy(row)
        other["condition"]["level"] = 2.0
        self.assertEqual(len(self.read(row, other)["C1", "v2", "noisy"]), 1)
        other["condition"].update(profile="unmatched", level=1.0)
        with self.assertRaises(RuntimeError):
            self.read(row, other)

    def test_refuse_unpaired_or_corrupted_input(self):
        for field, value in (("window_id", "other"), ("input_sha256", "ef" * 32),
                             ("scene", "other"), ("seed", 99), ("ckpt_sha8", "bad")):
            with self.subTest(field=field), self.assertRaises(RuntimeError):
                b = record("C2")
                b[field] = value
                boot.paired(self.read(record(), b), "v2", "exact", "AUC30")
        with self.assertRaises(RuntimeError):
            b = record("C2")
            b["rows"]["final@1.00"]["metrics"]["AUC30"] = float("nan")
            self.read(b)

    def test_cluster_resampling_uses_windows_within_scene(self):
        result = boot.scene_cluster_bootstrap(
            [("a", 0, 2), ("a", 0, 2), ("b", 0, 8)], n_boot=1000, seed=0)
        self.assertEqual(result[:3], (4.0, 2.0, 8.0))
        self.assertEqual(result[-1], 2)


class PriorCsvTest(unittest.TestCase):
    def test_support_quality_and_duplicates(self):
        r = {"arch": "C1", "ckpt_sha8": "1d14a148", "data": "v2", "row": "final", "camera_ratio": "0.5",
             "depth_ratio": "0", "condition": "noisy:inertial_consumer@1",
             "n_pairs_R": "45", "n_pairs_T": "45", "n_windows": "1",
             "n_scenes": "1", "window_digest": "W", "row_support_sha256": "R"}
        key = ("C1", "v2", "noisy", "final", 0.5)
        self.assertIs(camera_row([r, dict(r, depth_ratio="1")], *key), r)
        for rows in ([], [r, r], [dict(r, ckpt_sha8="bad")],
                     [dict(r, condition="noisy:unmatched@1")]):
            with self.assertRaises(RuntimeError):
                camera_row(rows, *key)
        for field in ("condition", "n_pairs_T", "window_digest", "row_support_sha256"):
            with self.assertRaises(RuntimeError):
                check_matched(r, dict(r, **{field: "bad"}))
        for val in ("NaN", "inf", "-inf"):
            with self.assertRaises(ValueError):
                finite_score({"metric": val}, "metric")

    def test_weighted_identity_has_a_numerical_gate(self):
        weights = {"AA": 10, "AU": 25, "UU": 10}
        gaps = {"AA": 1, "AU": -4, "UU": 0}
        self.assertEqual(reconstruct(weights, gaps, -2.0), -2.0)
        for invalid in (-1.99, float("nan")):
            with self.assertRaises(ValueError):
                reconstruct(weights, gaps, invalid)


if __name__ == "__main__":
    unittest.main()
