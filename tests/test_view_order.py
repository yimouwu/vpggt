"""Check reindexing on physical view IDs, including absent pose information."""

from itertools import product
from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "eval"))
from view_order import pose_reference_order


class ViewOrderTest(unittest.TestCase):
    def test_every_ten_view_mask(self):
        physical = tuple(range(10))
        for available in product((False, True), repeat=10):
            supplied = tuple(i for i, present in enumerate(available) if present)
            order = pose_reference_order(10, supplied)
            self.assertEqual(order.forward[0], min(supplied, default=0))
            self.assertEqual(order.forward[1:], tuple(i for i in physical if i != order.forward[0]))
            self.assertEqual(tuple(order.forward[i] for i in order.inverse), physical)
            self.assertEqual(tuple(order.forward[i] for i in order.remap(supplied)), supplied)
            if supplied:
                self.assertEqual(order.remap(supplied)[0], 0)
            if not supplied or available[0]:
                self.assertEqual(order.forward, physical)

    def test_modalities_and_pair_ids(self):
        order = pose_reference_order(6, [5, 3])
        self.assertEqual(order.forward, (3, 0, 1, 2, 4, 5))
        self.assertEqual(order.remap([5, 3]), (0, 5))
        self.assertEqual(order.remap([0, 2, 4]), (1, 3, 4))
        self.assertEqual(order.remap([]), ())
        # Keep endpoint order for directed edges, even if the first is now last.
        self.assertEqual((order.inverse[2], order.inverse[3]), (3, 0))

    def test_single_known_view(self):
        order = pose_reference_order(3, [2])
        self.assertEqual(order.forward, (2, 0, 1))
        self.assertEqual(order.remap([2]), (0,))

    def test_invalid_ids_are_not_a_validity_mask(self):
        for n, ids in [(0, []), (True, []), (3.0, [0]), (3, [False, True]),
                       (3, [-1]), (3, [3]), (3, [1, 1]), (3, [1.0])]:
            with self.assertRaises(ValueError):
                pose_reference_order(n, ids)
        order = pose_reference_order(3, [0, 1])
        with self.assertRaises(ValueError):
            order.remap([1, 1])


if __name__ == "__main__":
    unittest.main()
