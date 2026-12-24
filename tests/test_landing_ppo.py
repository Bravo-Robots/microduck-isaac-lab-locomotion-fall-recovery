"""Audit policy bounds and full seven-second held-out rollouts without Kit."""

import json
import unittest
from pathlib import Path

import numpy as np
import torch

from lab.landing_audit import audit
from lab.landing_ppo import Residual, archive

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "evidence/landing"


class LandingTests(unittest.TestCase):
    def test_strata(self):
        for name, n in (("", 128), ("baseline", 128), ("paired", 384), ("focus", 384)):
            folder = DATA / name
            groups = audit(folder)
            self.assertEqual(groups, json.loads((folder / "groups.json").read_text()))
            self.assertEqual(len(groups), {"focus": 1, "paired": 2}.get(name, 4))
            self.assertTrue(all(g["total"] == n for g in groups.values()))

    def test_residual(self):
        x, y = archive()
        self.assertEqual((len(x), int(y.sum())), (924, 5))
        policy = Residual(ROOT / "models/landing", "cpu", True)
        base = torch.tensor(
            json.loads((ROOT / "models/contact/contact.json").read_text())["weights"]
        ).expand(len(x), -1)
        with torch.no_grad():
            action = policy.act(torch.from_numpy(x), base)
            self.assertTrue(torch.isfinite(action).all())
            self.assertGreater(float(action.std(0).max()), 1e-6)
            delta = (action - base).abs()
            self.assertTrue(
                (
                    delta[:, [1, 2, 3, 5, 9, 10, 11, 12, 14, 15]] <= policy.scale + 1e-6
                ).all()
            )
            self.assertEqual(delta[:, [0, 4, 6, 7, 8, 13, 16, 17]].sum().item(), 0.0)

    def test_matched_resets(self):
        a = np.load(DATA / "eval.npz")
        b = np.load(DATA / "baseline/eval.npz")
        for key in ("spawn", "grades"):
            np.testing.assert_array_equal(a[key], b[key])
        np.testing.assert_allclose(a["orientation"][0], b["orientation"][0], atol=1e-4)
