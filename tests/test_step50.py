"""Numerical checks and independent replay of the saved contact metrics."""

import json
import unittest
from pathlib import Path

import numpy as np
import torch

from lab.step_audit import compare, feet
from lab.step_ppo import StepPPO, gae, rewards

ROOT = Path(__file__).resolve().parents[1]


class StepTests(unittest.TestCase):
    def test_return_cannot_cross_fall(self):
        r = torch.tensor([[1.0], [2.0], [10.0]])
        adv = gae(r, torch.zeros_like(r), torch.tensor([[True], [False], [True]]))
        torch.testing.assert_close(adv[:, 0], torch.tensor([1.0, 0.0, 10.0]))

    def test_drag_penalty_and_flight_exclusion(self):
        t = torch.zeros(2, 1, 12)
        t[..., 3:6] = 1
        t[..., 11] = 1
        t[1, 0, 9] = 0.06
        r = rewards(t, torch.zeros(2, 1, 8))
        self.assertLess(r[1, 0], r[0, 0])
        metrics = feet(t.numpy())
        self.assertAlmostEqual(metrics["left"]["mean_cm_s"], 3, places=5)
        self.assertIsNone(metrics["right"]["mean_cm_s"])

    def test_frozen_actor(self):
        agent = StepPPO(ROOT / "models/step50", "cpu", True)

        def z(n):
            return torch.zeros(2, n)

        agent.start(z(1).flatten())
        with torch.no_grad():
            cmd = agent.correct(
                z(14),
                z(3),
                z(3),
                z(3),
                z(14),
                z(14),
                z(2),
                z(2),
                z(2),
                torch.zeros(2),
                torch.ones(2),
                z(6),
                torch.tensor([False, True]),
            )
        self.assertEqual(cmd[0].abs().sum(), 0)
        self.assertGreater(cmd[1].abs().sum(), 0)
        self.assertLessEqual(cmd.abs().max(), 0.035)

    def test_trials(self):
        for name in ("", "paired", "refined", "refined/paired", "blind"):
            folder = ROOT / "evidence/step50" / name
            self.assertEqual(
                compare(
                    folder,
                    folder / "reference"
                    if name == "blind"
                    else ROOT
                    / "evidence/landing"
                    / ("paired" if name.endswith("paired") else ""),
                ),
                json.loads((folder / "comparison.json").read_text()),
            )
            log = np.load(folder / "corrections.npz")["radians"]
            ready = np.load(folder / "eval.npz")["trace"][:, :, 11]
            self.assertTrue((log[ready == 0] == 0).all())
            self.assertTrue(np.any(log))
