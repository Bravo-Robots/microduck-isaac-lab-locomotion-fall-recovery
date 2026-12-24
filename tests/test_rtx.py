"""Sensor and safety invariants without importing Kit."""

import unittest

import numpy as np

from rtx.motion import Dynamic, Tracks, detect


class CrossingTests(unittest.TestCase):
    def test_invalid_depth_is_not_a_post(self):
        image = np.zeros((240, 320, 3), dtype="uint8")
        image[..., 0] = 220
        self.assertEqual(
            detect(image, np.full((240, 320), np.inf), np.zeros(3), np.eye(3)), []
        )

    def test_velocity_and_occlusion(self):
        memory = Tracks()
        for t in (0.0, 0.2, 0.4):
            memory.update(t, [(np.array([1.0, 0.16 * t]), [1, 1, 1, 1])])
        track = memory.update(0.8, [])[0]
        np.testing.assert_allclose(track["vel"], [0, 0.16], atol=1e-8)
        np.testing.assert_allclose(track["xy"], [1, 0.128])
        self.assertIsNone(track["box"])
        self.assertEqual(memory.update(5.0, []), [])

    def test_veto_and_stop(self):
        planner = Dynamic(False)
        hit = dict(xy=np.array([0.15, 0]), vel=np.zeros(2), age=0)
        self.assertEqual(planner.plan(np.zeros(2), 0, [hit])[0], -1)

    def test_direction_changes_command(self):
        planner = Dynamic(False)
        choices = []
        for side in (-1, 1):
            track = dict(
                xy=np.array([0.8, -side * 0.62]), vel=np.array([0, side * 0.16]), age=0
            )
            choices.append(planner.plan(np.zeros(2), 0, [track])[0])
        self.assertGreater(choices[0], 3)
        self.assertLess(choices[1], 3)

    def test_recorded_decisions_follow_observations(self):
        import json

        from duckworld.scene import ROOT

        report = json.loads((ROOT / "evidence/rtx.json").read_text())
        self.assertEqual(report["status"], "goal")
        self.assertEqual(report["contacts"], 0)
        self.assertTrue(
            any(
                q["box"] and np.linalg.norm(q["vel"]) > 0.1
                for row in report["decisions"]
                for q in row["tracks"]
            )
        )
        for row in report["decisions"]:
            gaps = np.array(row["gap"])
            costs = np.array(row["cost"])
            safe = gaps >= 0.045
            expected = (
                int(np.argmin(np.where(safe, costs, np.inf))) if safe.any() else -1
            )
            self.assertEqual(row["best"], expected)
