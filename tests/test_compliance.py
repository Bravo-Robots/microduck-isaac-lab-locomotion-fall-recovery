import unittest

import numpy as np
import torch

from lab.compliance import damp
from lab.continuous import KEYS, choose
from lab.sampling import profiles, slip_cost


class ComplianceTests(unittest.TestCase):
    def test_per_foot_and_no_prelanding_correction(self):
        target = torch.ones((2, 14))
        load = torch.tensor([[1.0, 0.0], [1.0, 1.0]])
        w = torch.ones((2, 8))
        result = damp(
            target,
            torch.zeros_like(target),
            torch.tensor([20, 0]),
            torch.tensor([True, False]),
            load,
            load,
            w,
        )
        torch.testing.assert_close(result[0, :5], torch.full((5,), 0.18))
        torch.testing.assert_close(result[0, 5:], target[0, 5:])
        torch.testing.assert_close(result[1], target[1])

    def test_legacy_and_adaptive_can_coexist(self):
        mixed = profiles([[2.0] * 30, [3.0] * 38])
        np.testing.assert_array_equal(mixed[0, 30:], 0)
        np.testing.assert_array_equal(mixed[1], 3)
        with self.assertRaises(ValueError):
            profiles([[1.0] * 31])

    def test_peak_and_sustained_slip(self):
        t = np.zeros((151, 12))
        t[:, 5] = 1
        t[:, 10] = 0.9
        self.assertEqual(slip_cost(t, 0), 0)
        t[0, 9] = 0.5
        peak = slip_cost(t, 0)
        self.assertGreater(peak, 0)
        t[32:37, 9] = 0.06
        self.assertGreater(slip_cost(t, 0), peak + 1.5)

    def test_extra_passes_cannot_hide_drag_regression(self):
        before = {
            k: dict(passed=120, strict=0, without_five_sample_drag=20) for k in KEYS
        }
        after = {
            k: dict(passed=220, strict=0, without_five_sample_drag=19) for k in KEYS
        }
        self.assertFalse(any(choose(before, after)))

    def test_precontact_is_local_and_decays(self):
        from lab.compliance import anticipate

        cmd = torch.ones((4, 14))
        q = torch.zeros_like(cmd)
        n = torch.tensor([[0.0, 0.0, 1.0]] * 4)
        w = torch.zeros((4, 8))
        w[:, :2] = 0.5
        out = anticipate(
            cmd,
            q,
            n,
            torch.zeros_like(n),
            torch.tensor([[0.0, 0.01], [0.1, 0.1], [0.0, 0.0], [0.0, 0.0]]),
            torch.tensor([0, 0, 0, 12]),
            torch.tensor([False, False, True, True]),
            w,
        )
        torch.testing.assert_close(out[:, 0], torch.tensor([0.5, 1.0, 0.5, 1.0]))
        torch.testing.assert_close(out[:, 5:9], cmd[:, 5:9])
        self.assertEqual(profiles([[0.0] * 30, [0.0] * 38, [0.0] * 46]).shape, (3, 46))

    def test_clean_specialist_cannot_displace_leader(self):
        from lab.sampling import diverse_order

        stats = np.zeros((5, 1, 3))
        stats[:, 0, 0] = [10, 9, 8, 7, 1]
        clean = np.array([[1.0], [1.0], [1.0], [3.0], [1.0]])
        order = diverse_order(stats, clean)
        np.testing.assert_array_equal(order[:, 0], [0, 3, 1, 2, 4])
