"""CPU-only integration checks in the existing model/evaluation environment."""

from pathlib import Path
import sys
import unittest

import numpy as np
import torch
from scipy.spatial.transform import Rotation

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "eval"))
import eval_prior_pose as E
from audit_cached_poses import orient_stitch, crossed_stitch
from cache_pose_subset import check_errors
from vpggt.heads.camera_head import CameraHead
from vpggt.utils.rotation import quat_to_mat


class StitchTest(unittest.TestCase):
    def setUp(self):
        self.a = np.tile(np.eye(4), (10, 1, 1))
        self.a[:, 0, 3] = np.arange(10)
        self.a[3:, 1, 3] = np.arange(7)
        self.a[:, :3, :3] = Rotation.from_euler("y", np.arange(10), degrees=True).as_matrix()
        self.b = E.sim3_apply(self.a, 1.8, Rotation.from_euler("x", .6).as_matrix(), np.ones(3))

    def test_position_degeneracy_and_orientation_control(self):
        self.assertIsNone(E.copy_on_anchors(self.a, self.b, [0, 1, 2]))
        for w in [0, .5, 1]:
            np.testing.assert_allclose(orient_stitch(self.a, self.b[:3], w), self.b, atol=1e-12)
        flat = self.a[:3].copy()
        flat[:, 0, 3] = 0
        with self.assertRaises(ValueError):
            orient_stitch(self.a, flat, 1)

    def test_nearly_collinear_centers(self):
        a, b = self.a.copy(), self.b.copy()
        a[1, 1, 3] = 1e-6
        b[1, 1, 3] += 1e-6
        pos = E.copy_on_anchors(a, b, [0, 1, 2])
        self.assertIsNotNone(pos)
        ori = orient_stitch(a, b[:3], 1)
        self.assertGreater(np.linalg.norm(pos[-1, :3, 3] - b[-1, :3, 3]), 1)
        self.assertLess(np.linalg.norm(ori[-1, :3, 3] - b[-1, :3, 3]), 1e-4)

    def test_crossed_alignment_controls(self):
        a, b = self.a, self.b.copy()
        b[1, 1, 3] = .3
        p = b[:5]
        np.testing.assert_allclose(crossed_stitch(a, p, False, False),
                                   E.copy_on_anchors(a, b, list(range(5))), atol=1e-12)
        np.testing.assert_allclose(crossed_stitch(a, p, True, True),
                                   orient_stitch(a, p, 1), atol=1e-12)
        for use_rot in (False, True):
            for use_med in (False, True):
                fit = crossed_stitch(a, p, use_rot, use_med)
                np.testing.assert_array_equal(fit[:5], p)
                self.assertTrue(np.isfinite(fit).all())

    def test_no_prior_endpoint_and_error_validation(self):
        a, b = self.a, self.b.copy()
        b[1, 1, 3] += .5
        np.testing.assert_array_equal(orient_stitch(a, None, .5), a)
        np.testing.assert_array_equal(orient_stitch(a, b, 1), b)
        rot, tra, pairs = E.pairwise_errors(a, a)
        row = dict(rot=rot, tra=tra, pairs=pairs)
        check_errors(a, a, row)
        with self.assertRaises(AssertionError):
            check_errors(a, b, row)
        score = E.summarize(*E.pairwise_errors(a, orient_stitch(a, b, 0))[:2])
        self.assertAlmostEqual(score["AUC30"], 100.0)


class CameraHeadTest(unittest.TestCase):
    def test_mask_first_step_and_sign_representation(self):
        torch.manual_seed(4242)
        head = CameraHead(dim_in=32, num_heads=4, trunk_depth=1).eval()
        tokens = [torch.randn(1, 4, 2, 32)]
        prior = torch.zeros(1, 4, 9)
        prior[0, :, 0] = torch.arange(4.)
        prior[..., 6:] = 1
        mask = torch.tensor([[1., 1., 0., 0.]])
        orig = head(tokens)
        head.use_prior_init = True
        empty = head(tokens, 4, prior, torch.zeros_like(mask))
        for x, y in zip(orig, empty):
            torch.testing.assert_close(x, y, atol=0, rtol=0)
        single = head(tokens, 1, prior, mask)
        out = head(tokens, 4, prior, mask)
        for x in (single[0], out[0]):
            torch.testing.assert_close(x, orig[0], atol=0, rtol=0)
        self.assertGreater(float((out[-1] - orig[-1]).abs().max().detach()), 1e-5)
        flipped = prior.clone()
        flipped[..., 3:7] *= -1
        Q = lambda p: quat_to_mat(p[..., 3:7])
        torch.testing.assert_close(Q(prior), Q(flipped), atol=0, rtol=0)
        diff = (Q(out[-1]) - Q(head(tokens, 4, flipped, mask)[-1])).abs().max().detach()
        print(f"Random head, maximum output rotation-matrix element change under q -> -q: {diff.item():.6g}")
        self.assertGreater(diff.item(), 1e-5)


if __name__ == "__main__":
    unittest.main(verbosity=2)
