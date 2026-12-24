"""Regression checks for the full-scale court, moving ball and RGB-D transport."""

import json
import unittest

import numpy as np

from duckworld.scene import ROOT
from native.evaluate import score
from native.policy import Memory
from rtx.link import unpack


class CourtTests(unittest.TestCase):
    def test_motion_not_frozen(self):
        memory = Memory(moving=True)
        for t in (0.0, 0.2, 0.4, 0.6):
            row = memory.update(
                t, [(np.array([1.0, -0.8 + t * 0.26]), [1, 2, 3, 4], "BALON")]
            )[0]
        np.testing.assert_allclose(row["vel"], [0.0, 0.26], atol=1e-8)

    def test_camera_packet(self):
        for w, h in ((960, 540), (1440, 810), (1920, 1080)):
            mat, rgb, dep, view = unpack(bytes(537728 + w * h * 3))
            self.assertEqual(view.shape, (h, w, 3))
            self.assertEqual(rgb.shape[:2], dep.shape)
            self.assertEqual(mat.shape, (4, 4))
        with self.assertRaises(ValueError):
            unpack(bytes(128))

    def test_recorded_crossing(self):
        path = ROOT / "evidence/court.json"
        report = score(path)
        self.assertEqual(report["status"], "goal")
        self.assertEqual(report["obstacle_reports"], 0)
        self.assertTrue({"CAJA", "BALON", "RAMPA"} <= set(report["classes"]))
        records = json.loads(path.read_text())["decisions"]
        speeds = [
            q["vel"][1]
            for r in records
            for q in r["tracks"]
            if q["kind"] == "BALON" and q["box"]
        ]
        self.assertGreater(np.median(speeds), 0.18)
        self.assertTrue(any(row["mode"] == "CEDER PASO" for row in records))
