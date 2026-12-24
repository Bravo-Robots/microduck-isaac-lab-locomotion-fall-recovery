import unittest

import numpy as np

from rtx.balance import SupportPlane


class SupportTests(unittest.TestCase):
    def test_slope_and_wall(self):
        support = SupportPlane()
        n = np.array([0.0, -0.1, np.sqrt(0.99)])
        point = np.array([1.0, -0.6, -0.06])
        support.update(point, -n)
        support.update([0, 0, 1], [1, 0, 0])
        self.assertAlmostEqual(support.clearance(point + 0.12 * n), 0.12)
        self.assertAlmostEqual(
            support.clearance(point + 0.12 * n + [0, n[2], 0.1]), 0.12
        )

    def test_physical_contacts_and_outcomes(self):
        import json
        from pathlib import Path

        trials = json.loads(
            (Path(__file__).resolve().parents[1] / "evidence/stress.json").read_text()
        )
        self.assertEqual(len(trials), 19)
        for t in trials:
            contacts = t["contacts_s"]
            if t["case"] == "balls":
                self.assertLess(contacts["/Hit0"], contacts["/Hit1"])
                self.assertEqual(t["impulse_ns"], 0)
            elif t["case"] == "wall":
                self.assertIn("/Wall", contacts)
            else:
                self.assertIn("/Ground", contacts)
            if t["result"] == "recovered":
                self.assertFalse(t["left_surface"])
                self.assertGreater(t["falls"], 0)
                self.assertEqual(t["falls"], t["rises"])
                self.assertGreater(t["after_m"], 0.06)
                self.assertGreater(t["final_clearance_m"], 0.10)

    def test_controller_ticks_between_camera_requests(self):
        import os
        import socket
        import struct
        import tempfile
        import time
        from threading import Thread
        from unittest.mock import patch

        from rtx.stream import connect, produce

        ticks = []

        def advance(step, speed, rate):
            ticks.append((step, speed, rate))

        with (
            tempfile.TemporaryDirectory() as folder,
            patch.dict(os.environ, {"DUCK_DYNAMICS": folder + "/worker"}),
        ):
            thread = Thread(
                target=produce, args=(advance, lambda: len(ticks), set()), daemon=True
            )
            thread.start()
            with (
                connect() as stream,
                socket.socket(socket.AF_UNIX, socket.SOCK_DGRAM) as control,
            ):
                stream.send([0, 0])
                self.assertEqual(stream.recv(), (0, 1))
                control.sendto(struct.pack("!dd", 0.2, -0.4), folder + "/worker.cmd")
                stream.send([0, 0])
                self.assertEqual(stream.recv()[0], 2)
                time.sleep(0.10)
                self.assertGreaterEqual(len(ticks), 4)
                self.assertEqual(ticks[1], (2, 0.2, -0.4))
                stream.send(None)
            thread.join(1)
            self.assertFalse(thread.is_alive())

    def test_recorded_stream(self):
        from pathlib import Path

        from native.stream_report import measure

        report = measure(Path(__file__).resolve().parents[1] / "evidence/stream.json")
        self.assertEqual(report["duplicate_rgb"], 0)
        self.assertEqual(report["changed_frames"], report["plans"] - 1)
        self.assertEqual(report["falls"], 1)
        self.assertEqual(report["rises"], 1)
        self.assertLess(report["p95_floor_error_mm"], 2)
        self.assertAlmostEqual(report["measured_rtf"], 1, delta=0.05)
