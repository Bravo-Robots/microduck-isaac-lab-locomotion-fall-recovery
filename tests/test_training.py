"""Regression checks for the recorded training run. No Isaac installation needed."""

import json
import unittest
from pathlib import Path

from native.training_report import summarize

DATA = Path(__file__).resolve().parents[1] / "evidence"


class TrainingRun(unittest.TestCase):
    def test_recorded_run(self):
        report = summarize(DATA / "training.json")
        self.assertEqual(
            report, json.loads((DATA / "training-metrics.json").read_text())
        )
        self.assertEqual(report["status"], "goal")
        self.assertEqual(report["obstacle_reports"], 0)
        self.assertTrue({"CONO", "RAMPA", "CAJA", "BALON"} <= set(report["classes"]))
        self.assertGreater(report["choice_changes"], 0)

    def test_each_crossing_has_direct_observations(self):
        rows = json.loads((DATA / "training.json").read_text())["decisions"]
        for x, t, sign in [(1.04, 4.9, 1), (2.34, 16.3, -1), (3.60, 26.8, 1)]:
            observed = [
                row["t"]
                for row in rows
                if abs(row["t"] - t) < 3
                and any(
                    q["kind"] == "BALON"
                    and q["box"]
                    and abs(q["xy"][0] - x) < 0.2
                    and q["vel"][1] * sign > 0.1
                    for q in row["tracks"]
                )
            ]
            self.assertGreaterEqual(len(observed), 3, msg=f"crossing at x={x}")
