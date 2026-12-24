"""Checks independent of the Isaac runtime."""

import unittest

import numpy as np

from native.policy import Memory, Navigator
from rtx.launches import sample
from rtx.stride import Stride


class FreeBase(unittest.TestCase):
    def test_seed(self):
        launches = list(sample(42))
        self.assertEqual(launches, list(sample(42)))
        self.assertNotEqual(launches, list(sample(43)))
        for seed in range(100):
            shots = list(sample(seed))
            self.assertEqual([np.sign(v) for _, _, _, v in shots], [1, -1, 1])
            self.assertTrue(all(0.30 <= abs(v) <= 0.44 for _, _, _, v in shots))
            self.assertTrue(shots[0][1] < shots[1][1] < shots[2][1])

    def test_only_joint_commands(self):
        cycle = np.ones((16, 14))
        left, right = Stride(cycle), Stride(cycle)
        for _ in range(20):
            a = left.step(0.2, 1)
            b = right.step(0.2, -1)
        self.assertEqual(a.shape, (14,))
        np.testing.assert_array_equal(np.flatnonzero(a - b), [0, 9])
        for _ in range(12):
            q = left.step(0, 0)
        np.testing.assert_array_equal(q, 0)
        np.testing.assert_array_equal(cycle, 1)

    def test_partial_detection_then_crossing(self):
        mem = Memory(True)
        for i in range(8):
            hits = [
                (
                    np.array([0.56, -0.44 + 0.02 * i]),
                    [4, 5, 8, 9],
                    "BALON" if i else "OBJETO",
                )
            ]
            tracks = mem.update(i / 20, hits)
        self.assertEqual(tracks[0]["kind"], "BALON")
        self.assertAlmostEqual(tracks[0]["vel"][1], 0.4)
        nav = Navigator(20)
        self.assertEqual(nav.plan(np.zeros(2), 0, tracks)["mode"], "CEDER PASO")
        self.assertEqual(nav.plan(np.zeros(2), 0, [])["mode"], "AVANCE")

    def test_recorded_free_base(self):
        import json
        from pathlib import Path

        from native.free_report import measure

        path = Path(__file__).resolve().parents[1] / "evidence/free.json"
        report = measure(path)
        self.assertEqual(
            report, json.loads(path.with_name("free-metrics.json").read_text())
        )
        self.assertEqual(report["status"], "goal")
        self.assertEqual(report["obstacle_reports"], 0)
        self.assertLess(report["max_tilt_deg"], 20)
        self.assertGreater(min(report["foot_height_ranges_m"]), 0.01)
        self.assertEqual([len(c) for c in report["ball_crossings_s"]], [1, 1, 1])
        self.assertGreater(report["choice_changes"], 0)
        self.assertAlmostEqual(report["seconds"] * report["hz"], report["plans"] - 1)
