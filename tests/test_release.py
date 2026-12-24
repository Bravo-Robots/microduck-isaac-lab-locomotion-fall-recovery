"""Recompute the headline results and check which trials the replay shows."""

import json
import unittest
from pathlib import Path

import numpy as np

from lab.reliability import assess
from lab.stance_report import analyze


class ReleaseTest(unittest.TestCase):
    def test_round_five(self):
        path = Path(__file__).resolve().parents[1] / "evidence/snapshot"
        report = analyze(path)
        self.assertEqual(
            assess(report), json.loads((path / "reliability.json").read_text())
        )
        self.assertEqual((report["stable"], report["passed"]), (923, 659))
        self.assertFalse(report["no_sample_above_3cm_s"])
        with np.load(path / "examples.npz") as samples:
            for index, key in zip(
                samples["indices"], ("1/+15", "1/-15", "2/+15", "2/-15"), strict=True
            ):
                self.assertIn(index, report["groups"][key]["ids"])
            self.assertEqual(samples["indices"][-1], 295)
