"""Contract checks for the archived input replay and mask interventions."""

from collections import Counter
from pathlib import Path
import sys
import tempfile
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "eval"))
from replay_inputs import (balanced_masks, fixed_count_masks, group_for_pair,
                           scene_path, validate_records)


class MaskTest(unittest.TestCase):
    def test_exhaustive(self):
        masks = fixed_count_masks(10, 5)
        self.assertEqual(len(masks), 126)
        self.assertEqual(len(set(masks)), 126)
        self.assertTrue(all(m[0] == 0 and len(set(m)) == 5 for m in masks))
        self.assertEqual(Counter(group_for_pair(m, 4, 5) for m in masks),
                         {"AA": 21, "AU": 35, "UA": 35, "UU": 35})

    def test_matched_swaps(self):
        for m in balanced_masks():
            self.assertEqual(set(m), {"AA", "AU", "UA", "UU"})
            self.assertEqual(len(set.intersection(*map(set, m.values()))), 3)
            for g, known in m.items():
                self.assertEqual(group_for_pair(known, 4, 5), g)
                self.assertIn(known, fixed_count_masks(10, 5))
            self.assertEqual(set(m["AA"]) ^ set(m["AU"]), set(m["UA"]) ^ set(m["UU"]))
            self.assertEqual(set(m["AA"]) ^ set(m["UA"]), set(m["AU"]) ^ set(m["UU"]))
        self.assertEqual(len(list(balanced_masks())), 210)

    def test_empty_and_errors(self):
        self.assertEqual(fixed_count_masks(10, 0), [()])
        for k in (-1, 11):
            with self.assertRaises(ValueError):
                fixed_count_masks(10, k)
        with self.assertRaises(ValueError):
            group_for_pair((0, 1), 1, 1)


class InputChecks(unittest.TestCase):
    def test_path_guard(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            self.assertEqual(scene_path(root, "x/y"), root.resolve() / "x/y")
            for path in ("/outside", "../x", "x/../../x", ""):
                with self.assertRaises(ValueError):
                    scene_path(root, path)

    def test_duplicate_and_wrong_support(self):
        record = dict(window_id="s|start=0|f=10|s=3", scene_id="s", start=0,
                      idx=list(range(0, 30, 3)), input_sha256="f" * 64,
                      eval_depth=True, frame_files=["f"] * 10)
        validate_records([record])
        for bundle in ([record, record], [dict(record, idx=list(range(10)))],
                       [dict(record, eval_depth=False)], [dict(record, input_sha256="")],
                       [dict(record, window_id="other")]):
            with self.assertRaises(ValueError):
                validate_records(bundle)


if __name__ == "__main__":
    unittest.main()
