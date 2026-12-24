"""Policy contract and a regression for the late rolling-ball collision."""

import unittest

import numpy as np

from native.policy import Navigator
from rtx.balance import HIGH, HOME, LOW, load


class BalanceTests(unittest.TestCase):
    def test_pretrained_model_uses_gravity(self):
        net = load()
        self.assertEqual(net.get_inputs()[0].shape, [1, 61])
        self.assertTrue(np.all((LOW < HOME) & (HOME < HIGH)))
        obs = np.zeros((1, 61), dtype=np.float32)
        obs[0, 5] = -1
        upright = net.run(None, {"obs": obs})[0]
        obs[0, 3:6] = [1, 0, 0]
        prone = net.run(None, {"obs": obs})[0]
        self.assertEqual(prone.shape, (1, 14))
        self.assertTrue(np.isfinite(prone).all())
        self.assertGreater(np.linalg.norm(prone - upright), 0.1)

    def test_reserve_space_before_late_crossing(self):
        # Position and transverse speed near 27.5 s of the first seed-73 run.
        pos = np.array([3.24, 0.46])
        track = dict(
            kind="BALON",
            xy=np.array([3.66, -0.94]),
            vel=np.array([0.0, 0.29]),
            radius=0.125,
        )
        nav = Navigator(20, crossing_guard=True)
        self.assertEqual(nav.plan(pos, 0, [track])["mode"], "CEDER PASO")
        track["vel"] *= -1
        nav = Navigator(20, crossing_guard=True)
        self.assertEqual(nav.plan(pos, 0, [track])["mode"], "AVANCE")

    def test_occlusion_does_not_cancel_reservation(self):
        nav = Navigator(10, crossing_guard=True)
        pos = np.zeros(2)
        track = dict(
            kind="BALON",
            xy=np.array([0.50, -0.9]),
            vel=np.array([0.0, 0.3]),
            radius=0.125,
        )
        nav.plan(pos, 0, [track])
        for _ in range(10):
            self.assertEqual(nav.plan(pos, 0, [])["best"], -1)
        for _ in range(50):
            row = nav.plan(pos, 0, [])
        self.assertGreaterEqual(row["best"], 0)

    def test_recovery_and_resumed_perception(self):
        import json
        from pathlib import Path

        from native.balance_report import evaluate

        path = Path(__file__).resolve().parents[1] / "evidence/balance.json"
        report = evaluate(path)
        self.assertEqual(
            report, json.loads(path.with_name("balance-metrics.json").read_text())
        )
        self.assertEqual(report["status"], "goal")
        self.assertEqual(report["falls"], report["upright_returns"])
        self.assertTrue(report["head_or_body_ground_s"])
        self.assertGreater(report["max_tilt_deg"], 80)
        self.assertGreater(report["onnx_calls"], 0)
        self.assertEqual(report["obstacle_reports"], 0)
        self.assertGreater(report["post_return_displacement_m"], 2)
        self.assertGreater(report["post_return_visual_plans"], 100)
        self.assertGreater(len(report["post_return_choices"]), 1)
        for row in json.loads(path.read_text())["decisions"]:
            if row["physical"]["balance"] != "MARCHA":
                self.assertEqual((row["speed"], row["rate"], row["best"]), (0, 0, -1))
                self.assertFalse(row["tracks"])

    def test_backward_run(self):
        from pathlib import Path

        from native.balance_report import evaluate

        report = evaluate(
            Path(__file__).resolve().parents[1] / "evidence/balance-back.json"
        )
        self.assertEqual(report["status"], "goal")
        self.assertGreater(report["max_tilt_deg"], 110)
        self.assertEqual(report["upright_returns"], 1)
        self.assertEqual(report["obstacle_reports"], 0)
        self.assertGreater(report["post_return_displacement_m"], 2)
