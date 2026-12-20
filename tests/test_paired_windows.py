"""Controls for paired post-processing, independent of model libraries."""

from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "eval"))
from audit_prior_pairs import PAIRS, points, masks, split_change, strict_gap, paired_rows, scores, sources


class PairAuditTest(unittest.TestCase):
    def test_histogram_bins_and_translation_direction(self):
        # numpy.histogram includes the rightmost endpoint in the last bin.
        for error, count in [(0, 30), (0.999, 30), (1, 29), (29, 1), (30, 1), (30.01, 0)]:
            self.assertEqual(points(error, 0, False), count)
        self.assertEqual(points(0, 180, False), 30)
        self.assertEqual(points(0, 180, True), 0)
        self.assertEqual(points(4, 3, True), 26)
        for invalid in [float("nan"), float("inf"), -1, 181]:
            with self.assertRaises(ValueError):
                points(2, invalid, True)

    def test_stable_pairs_do_not_change_class(self):
        for k, counts in [(3, [3, 21, 21]), (5, [10, 25, 10]), (7, [21, 21, 3])]:
            groups = masks(k)
            for g, n, stable in zip(("AA", "AU", "UU"), counts, (3, 9, 3)):
                self.assertEqual(len(groups[g]), n)
                self.assertEqual(len(groups["fixed_" + g]), stable)
                self.assertTrue(set(groups["fixed_" + g]) <= set(groups[g]))
        self.assertEqual([PAIRS[i] for i in masks(5)["fixed_AU"]],
                         [(i, j) for i in range(3) for j in range(7, 10)])

    def test_constant_and_varying_group_scores(self):
        a, b = [3, 21, 21], [21, 21, 3]
        mix, within = split_change(a, b, [10, 0, 0], [10, 0, 0])
        self.assertAlmostEqual(mix, 4)
        self.assertAlmostEqual(within, 0)
        mix, within = split_change(a, b, [0, 0, 0], [1, 1, 1])
        self.assertAlmostEqual(mix, 0)
        self.assertAlmostEqual(within, 1)
        with self.assertRaises(ValueError):
            strict_gap(4, 4.0001, "test")

    def test_incomplete_archive_and_wrong_mask(self):
        with self.assertRaises(ValueError):
            sources(Path(__file__).parent / "missing_archive")
        row = dict(cam_idx=[1, 2, 3], pairs=PAIRS, rot=[0] * 45, tra=[0] * 45,
                   metrics=dict(support_sha256="a", AUC30=100, AUC30_dir=100))
        with self.assertRaises(ValueError):
            list(scores(row, 3, "a"))
        row["cam_idx"] = [0, 1, 2]
        self.assertEqual(list(scores(row, 3, "a")), [[30] * 45] * 2)
        with self.assertRaises(ValueError):
            list(scores(row, 3, "b"))

    def test_no_truncation_reordering_or_duplicates(self):
        a = dict(window_id="w", input_sha256="input", scene="s", frame_ids=[1])
        b = dict(a, window_id="v")
        self.assertEqual(len(list(paired_rows({"a": [a], "b": [a]}))), 1)
        for left, right in [([a], []), ([a], [b]), ([a, a], [a, a]),
                            ([a], [dict(a, input_sha256="changed")])]:
            with self.assertRaises(ValueError):
                list(paired_rows({"a": left, "b": right}))


if __name__ == "__main__":
    unittest.main()
