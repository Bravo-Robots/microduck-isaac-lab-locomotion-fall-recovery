"""Sensor-driven gait tests, independent of Isaac Sim."""

import unittest

import torch

from lab.contact import PlantarClock


class ContactTests(unittest.TestCase):
    def test_support_flight_and_recovery(self):
        clock = PlantarClock(torch.zeros(3))
        p = torch.ones(3, 16)
        p[:, 15] = 0.2
        load = torch.tensor([[0.0, 3.0], [3.0, 0.0], [0.0, 0.0]])
        ready = torch.ones(3, dtype=torch.bool)
        wait = torch.ones(3)
        for i in range(2):
            self.assertTrue((clock.advance(load, p, ready, wait * i, wait) == 0).all())
        phase = clock.advance(load, p, ready, wait * 2, wait)
        torch.testing.assert_close(phase, torch.tensor([1.2, 0.8, 0.0]))
        clock.phase.fill_(10)
        phase = clock.advance(load, p, ready, wait * 3, wait)
        torch.testing.assert_close(phase, torch.tensor([10.8, 11.2, 10.0]))
        self.assertTrue((clock.advance(load, p, ~ready, wait * 0, wait) == 0).all())


class PhysicalRecordTests(unittest.TestCase):
    def test_alignment_and_verdict(self):
        import json
        from pathlib import Path

        import numpy as np

        from lab.report import score

        root = Path(__file__).resolve().parents[1] / "evidence/contact"
        for folder in [root, root / "side", root / "taper"]:
            data = dict(np.load(folder / "eval.npz"))
            log = dict(np.load(folder / "landing.npz"))
            phase, rate, active = log["clock"].transpose(2, 0, 1)
            rows = json.loads((folder / "eval.json").read_text())["episodes"]
            self.assertTrue(np.isfinite(log["state"]).all())
            self.assertEqual(len(rows), data["trace"].shape[1])
            self.assertTrue(active.any())
            # The command at i consumes sensors from the preceding physics step.
            no_support = data["trace"][:-1, :, 5:7].sum(2) <= 0.15
            self.assertTrue((rate[1:][no_support] == 0).all())
            for i, row in enumerate(rows):
                t = data["trace"][:, i]
                self.assertEqual(row, score(t, data["spawn"][i], data["grades"][i]))
                if active[:, i].any():
                    self.assertLess(log["state"][i, -1], 0)
                    self.assertGreater(log["state"][i, 41:43].sum(), 0.55)
                if row["passed"] and row["spawn"]:
                    self.assertTrue(active[:, i].any())
                    self.assertGreater(phase[:, i].max(), 20)
