"""Cross-check archived curriculum evidence without launching Kit."""

import json
import unittest
from pathlib import Path

import numpy as np

from lab.report import score
from lab.stages import audit

ROOT = Path(__file__).resolve().parents[1] / "evidence/curriculum"


class CurriculumEvidence(unittest.TestCase):
    def test_isolated_stages(self):
        self.assertEqual(audit(ROOT), json.loads((ROOT / "stages.json").read_text()))

    def test_full_rollouts(self):
        report = json.loads((ROOT / "eval.json").read_text())
        data = np.load(ROOT / "eval.npz")
        trace = data["trace"]
        self.assertEqual(trace.shape, (350, 384, 12))
        np.testing.assert_allclose(abs(data["grades"]), 15, atol=0.0001)
        for i, row in enumerate(report["episodes"]):
            self.assertEqual(
                score(trace[:, i], data["spawn"][i], data["grades"][i]), row
            )
        for group, mask in (
            ("lateral", data["spawn"] != 0),
            ("standing", data["spawn"] == 0),
        ):
            rows = [report["episodes"][i] for i in np.flatnonzero(mask)]
            for key in ("stable", "passed"):
                self.assertEqual(
                    sum(r[key] for r in rows), report["summary"][group][key]
                )
        examples = np.load(ROOT / "examples.npz")
        np.testing.assert_allclose(
            examples["bodies"][:, :, 0, :3],
            trace[:, examples["indices"], :3],
            atol=1e-5,
        )
        np.testing.assert_allclose(
            np.linalg.norm(examples["bodies"][:, :, :, 3:], axis=-1), 1, atol=0.0001
        )
