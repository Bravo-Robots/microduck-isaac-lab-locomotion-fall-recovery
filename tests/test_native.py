"""Sensor and recovery regression tests independent of the installed Kit build."""

import unittest

import numpy as np

from native.policy import Memory, Navigator, observe


class NativeTests(unittest.TestCase):
    def test_empty_depth(self):
        self.assertFalse(
            observe(
                np.zeros((240, 320, 3)),
                np.full((240, 320), np.inf),
                np.zeros(3),
                np.eye(3),
            )
        )

    def test_furniture_does_not_drift(self):
        tracker = Memory()
        for i in range(4):
            q = tracker.update(
                i * 0.2, [(np.array([1.0 + 0.01 * i, 0.2]), [1, 2, 3, 4], "CAJA")]
            )[0]
        np.testing.assert_allclose(q["xy"], tracker.update(1.3, [])[0]["xy"])

    def test_yield_recover_resume(self):
        nav = Navigator()
        for x in np.linspace(0, 0.35, 12):
            nav.plan(np.array([x, 0.0]), 0.0, [])
        person = dict(
            xy=np.array([0.88, 0]), vel=np.zeros(2), radius=0.325, kind="PEATON"
        )
        states = [nav.plan(np.array([0.35, 0]), 0, [person])["mode"] for _ in range(14)]
        self.assertEqual(states[:3], ["CEDER PASO"] * 3)
        self.assertEqual(states.count("RETROCESO"), 4)
        self.assertEqual(nav.recoveries, 1)
        self.assertEqual(nav.plan(np.array([0.26, 0]), 0, [])["mode"], "AVANCE")

    def test_no_blind_reverse(self):
        nav = Navigator()
        obstacle = dict(
            xy=np.array([0.25, 0]), vel=np.zeros(2), radius=0.23, kind="CAJA"
        )
        for _ in range(10):
            self.assertEqual(nav.plan(np.zeros(2), 0, [obstacle])["speed"], 0)

    def test_planted_shoes_and_scale(self):
        from duckworld.scene import ROOT

        for i in [0, 1]:
            with np.load(ROOT / f"native/people/athlete{i}.npz") as data:
                frames = data["frames"]
                self.assertTrue(np.isfinite(frames).all())
                np.testing.assert_allclose(frames[:, :, 2].min(1), 0, atol=0.0001)
                self.assertTrue(1.65 < data["still"][:, 2].max() < 1.9)
                for p, q in zip(frames, np.roll(frames, -1, axis=0)):
                    support = (p[:, 2] < 0.022) & (q[:, 2] < 0.022)
                    self.assertTrue(support.any())
                    self.assertGreater(np.median(q[support, 1] - p[support, 1]), 0)

    def test_physx_evidence(self):
        import json

        from duckworld.scene import ROOT
        from native.evaluate import score

        for name in ["physx", "physx-blocked"]:
            path = ROOT / f"evidence/{name}.json"
            report = score(path)
            self.assertEqual(report["status"], "goal")
            self.assertEqual(report["obstacle_reports"], 0)
            self.assertTrue({"PEATON", "CAJA", "BALON"} <= set(report["classes"]))
            self.assertTrue(
                any(
                    e["action"] == "RETROCESO" and e["x1"] < e["x0"] - 0.04
                    for e in report["events"]
                )
            )
            self.assertEqual(report["events"][-1]["action"], "AVANCE")
            for row in json.loads(path.read_text())["decisions"]:
                if row["best"] >= 0:
                    self.assertGreaterEqual(row["gap"][row["best"]], 0.045)
