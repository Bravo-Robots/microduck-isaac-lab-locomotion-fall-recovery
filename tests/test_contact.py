"""Playback invariants for the terrain evaluation and the live camera handoff."""

import json
import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np

from rtx.adapt import parameters
from rtx.buffers import Frames
from rtx.link import unpack

ROOT = Path(__file__).resolve().parents[1]


class ContactTests(unittest.TestCase):
    def test_isolated_slots(self):
        with (
            tempfile.TemporaryDirectory() as d,
            patch.dict(os.environ, DUCK_SOCKET=d + "/kit.sock", DUCK_HD=""),
        ):
            producer = Frames(True)
            consumer = Frames()
            rgb = np.zeros((240, 320, 3), np.uint8)
            depth = np.full((480, 640), 1.25, np.float32)[1::2, 1::2]
            scene = np.zeros((540, 960, 3), np.uint8)
            try:
                first = producer.write(np.eye(4), rgb, depth, scene)
                scene.fill(72)
                second = producer.write(np.eye(4), rgb, depth, scene)
                self.assertNotEqual(first, second)
                self.assertEqual(unpack(consumer.read(first))[3].max(), 0)
                self.assertEqual(unpack(consumer.read(second))[3].min(), 72)
                self.assertEqual(unpack(consumer.read(first))[2].min(), 1.25)
                with self.assertRaises(ValueError):
                    consumer.read(b"\x02")
            finally:
                producer.data.close()
                consumer.data.close()

    def test_audit_pairs(self):
        def read(name):
            return json.loads((ROOT / "evidence" / f"terrain-{name}.json").read_text())

        baseline, trained = read("base"), read("adapted")
        self.assertEqual(len(trained), 22)
        for before, after in zip(baseline, trained, strict=True):
            for k in ("angle", "impulse_ns", "case", "parameter"):
                self.assertEqual(before[k], after[k])
            if after["case"] == "wall":
                self.assertIn("/Wall", after["contacts_s"])
                self.assertEqual(after["result"], "recovered")
            if before["result"] == "recovered":
                self.assertEqual(after["result"], "recovered")
            if after["result"] == "recovered":
                self.assertGreater(after["after_m"], 0.06)
                self.assertEqual(after["falls"], after["rises"])
                self.assertFalse(after["left_surface"])

    def test_checkpoint_matches_search(self):
        with patch.dict(os.environ, DUCK_BASELINE="1"):
            self.assertFalse(parameters())
        with patch.dict(os.environ, DUCK_BASELINE=""):
            policy = parameters()
        self.assertIn("wall", policy)
        for key, phase in (
            ("wall", "search"),
            ("incline", "brake"),
            ("steep", "refine"),
            ("climb", "climb"),
        ):
            episodes = json.loads((ROOT / f"evidence/contact-{phase}.json").read_text())
            best = max(
                (r for r in episodes if phase != "search" or r["context"] == key),
                key=lambda r: r["reward"],
            )
            self.assertEqual(policy[key], best["weights"])

    def test_presentations_count_changed_frames_only(self):
        from native.stream_report import measure

        frames = [
            dict(
                physical=dict(
                    arrival_s=i / 40,
                    present_s=i / 30,
                    sim_time=i / 40,
                    rgb_crc=crc,
                    falls=0,
                    rises=0,
                    inferences=i,
                )
            )
            for i, crc in enumerate([1, 2, 2, 3])
        ]
        with tempfile.TemporaryDirectory() as d:
            path = Path(d) / "stream.json"
            path.write_text(json.dumps(dict(decisions=frames)))
            report = measure(path)
            self.assertEqual(report["duplicate_rgb"], 1)
            self.assertAlmostEqual(report["presented_fps"], 20)
            for row in frames:
                del row["physical"]["present_s"]
            path.write_text(json.dumps(dict(decisions=frames)))
            self.assertNotIn("presented_fps", measure(path))
