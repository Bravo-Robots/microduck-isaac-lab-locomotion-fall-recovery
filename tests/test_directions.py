"""Validate the independent physical sweep, not merely the state labels."""

import json
import unittest
from pathlib import Path


class DirectionTests(unittest.TestCase):
    def test_sweep(self):
        rows = json.loads(
            (
                Path(__file__).resolve().parents[1] / "evidence/directions.json"
            ).read_text()
        )
        self.assertEqual(len(rows), 48)
        self.assertEqual(
            {(r["angle"], r["impulse_ns"]) for r in rows},
            {(angle, force) for angle in range(0, 360, 15) for force in (0.22, 0.36)},
        )
        for r in rows:
            if not r["falls"]:
                self.assertEqual(r["result"], "resisted")
                self.assertEqual(r["rises"], 0)
                continue
            self.assertEqual(r["result"], "recovered", r)
            self.assertGreater(r["after_m"], 0.06)
            self.assertEqual(r["rises"], 1)
            self.assertGreater(r["peak_deg"], 60)
        self.assertEqual(
            {r["angle"] for r in rows if r["result"] == "recovered"},
            set(range(0, 360, 15)),
        )
        self.assertTrue(any(r["retries"] == 2 for r in rows))

    def test_pacing_keeps_time_and_drops_pause(self):
        from rtx.pacing import Pacer

        p = Pacer()
        self.assertEqual(p.advance(0), 0)
        frames = [p.advance(i * 0.083) for i in range(1, 101)]
        self.assertEqual(sum(frames), 830)
        self.assertEqual(p.advance(80), 5)
        self.assertLessEqual(p.advance(80.25), 15)

    def test_diagonal_recovery(self):
        from native.balance_report import evaluate

        path = Path(__file__).resolve().parents[1] / "evidence/diagonal.json"
        report = evaluate(path)
        self.assertEqual(report["status"], "goal")
        self.assertTrue(report["head_or_body_ground_s"])
        self.assertEqual(report["upright_returns"], 1)
        self.assertEqual(report["obstacle_reports"], 0)
        self.assertGreater(report["post_return_displacement_m"], 2.5)
