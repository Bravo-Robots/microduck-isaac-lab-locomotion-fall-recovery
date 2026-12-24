"""No Isaac runtime is needed to audit the recorded PPO rollouts."""

import unittest

import numpy as np

from lab.report import score


class PlantarMetrics(unittest.TestCase):
    def setUp(self):
        self.trace = np.zeros((200, 12))
        self.trace[:, 0] = np.arange(200) * 0.001
        self.trace[:, 3] = 0.12
        self.trace[:, 4] = 1
        self.trace[:15, 4] = 0.2
        self.trace[:, 11] = 1
        for i in range(200):
            leg = (i // 12) % 2
            self.trace[i, 5 + leg] = 2
            self.trace[i, 8 - leg] = 0.006
            self.trace[i, 9 + leg] = 0.01

    def check(self):
        return score(self.trace, 1, 15)["passed"]

    def test_alternation_required(self):
        self.assertTrue(self.check())
        self.trace[:, 7:9] = 0
        self.assertFalse(self.check())

    def test_slip_under_load(self):
        self.trace[:, 9:11] = 0.1
        self.assertFalse(self.check())

    def test_relapse_after_three_seconds(self):
        self.trace[-1, 4] = 0
        self.assertFalse(self.check())

    def test_initial_fall_required(self):
        self.trace[:, 4] = 1
        self.assertFalse(self.check())

    def test_nonfinite_rejected(self):
        self.trace[1, 2] = np.nan
        with self.assertRaises(ValueError):
            self.check()


class PhysicsRecordings(unittest.TestCase):
    def test_paired_ramps_and_foot_forces(self):
        import json
        from pathlib import Path

        root = Path(__file__).resolve().parents[1] / "evidence/ppo"
        for profile in ("original", "transfer"):
            with (
                np.load(root / f"{profile}-base.npz") as base,
                np.load(root / f"{profile}.npz") as trained,
            ):
                for key in ("spawn", "grades"):
                    np.testing.assert_array_equal(base[key], trained[key])
                np.testing.assert_allclose(abs(trained["grades"]), 15)
                trace = trained["trace"]
                self.assertEqual(trace.shape, (350, 96, 12))
                self.assertTrue((trace[:, :, 5:7].max(axis=(0, 1)) > 1).all())
                episodes = json.loads((root / f"{profile}.json").read_text())[
                    "episodes"
                ]
                for i, row in enumerate(episodes):
                    self.assertEqual(
                        score(trace[:, i], trained["spawn"][i], trained["grades"][i]),
                        row,
                    )
