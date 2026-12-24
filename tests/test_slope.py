"""Regression checks for post-rise walking and independent presentation."""

import json
import tempfile
import unittest
from pathlib import Path

from native.stream_report import measure
from rtx.slope import select


class SlopeTests(unittest.TestCase):
    def test_select_rejects_sliding_and_relapse(self):
        def sample(distance, falls, held, lifts):
            episode = dict(
                result="recovered",
                forward_m=distance,
                falls=falls,
                held_s=held,
                alternating_lifts=lifts,
            )
            return dict(episodes=[episode], weights=[distance])

        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory)
            rows = [
                sample(-0.2, 1, 3, 7),
                sample(0.4, 2, 3, 8),
                sample(0.3, 1, 1.2, 8),
                sample(0.14, 1, 3, 0),
                sample(0.12, 1, 3, 5),
            ]
            (path / "walk15.json").write_text(json.dumps(rows))
            self.assertEqual(select(path), {"walk15": [0.12]})

    def test_skipped_panels_are_not_presentations(self):
        decisions = []
        for i in range(7):
            p = dict(
                arrival_s=i / 60,
                sim_time=i / 60,
                rgb_crc=i,
                falls=0,
                rises=0,
                inferences=0,
            )
            if i % 2 == 0:
                p["present_s"] = i / 60 + 0.04
            decisions.append(dict(physical=p))
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "example.json"
            path.write_text(json.dumps(dict(decisions=decisions)))
            result = measure(path)
            self.assertEqual(result["skipped_presentations"], 3)
            self.assertAlmostEqual(result["presented_fps"], 30)
            self.assertAlmostEqual(result["median_display_delay_ms"], 40)
            self.assertEqual(result["over_50ms"], 0)

    def test_deployed_gait_and_long_hold(self):
        from rtx.slope import deployable

        root = Path(__file__).resolve().parents[1]

        def read(name):
            return json.loads((root / name).read_text())

        self.assertEqual(
            deployable(read("evidence/slope-timing.json")), read("models/slope.json")
        )
        baseline = read("evidence/long-before.json")
        current = read("evidence/slope-audit-long.json")
        self.assertEqual(len(current), 4)
        for old, row in zip(baseline, current, strict=True):
            for k in ("angle", "impulse_ns", "case", "parameter"):
                self.assertEqual(old[k], row[k])
            if row["parameter"] == 10:
                self.assertEqual(row["falls"], 1)
                self.assertEqual(row["rises"], 1)
                self.assertGreaterEqual(row["held_s"], 3)
                self.assertGreaterEqual(row["alternating_lifts"], 3)
                self.assertGreater(row["forward_m"], 0.1)
                self.assertFalse(row["left_surface"])

    def test_paced_recording(self):
        root = Path(__file__).resolve().parents[1] / "evidence"
        report = measure(root / "rtx-paced.json")
        self.assertGreaterEqual(report["presented_fps"], 30)
        self.assertEqual(report["over_50ms"], 0)
        self.assertLess(report["p99_present_ms"], 37)
