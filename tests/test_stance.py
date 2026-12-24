"""Recalculate the selection and matched validation without a GPU."""

import json
import unittest
from pathlib import Path

import numpy as np

from lab.landing_audit import audit
from lab.stance import quality

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "evidence/stance"


class StanceTests(unittest.TestCase):
    def test_slide_penalty(self):
        x = np.zeros((100, 2, 12))
        x[:, :, 3:7] = 1
        x[:, :, 11] = 1
        x[:, 1, 9] = 0.1
        self.assertGreater(*quality(x))

    def test_selection(self):
        model = ROOT / "models/stance"
        cfg = json.loads((model / "stance.json").read_text())
        self.assertEqual(len(cfg["rounds"]), 3)
        for record in cfg["rounds"]:
            counts = np.array(record["counts"])
            np.testing.assert_array_equal(counts[:, :, 0].sum(0), [180] * 4)
            self.assertTrue((counts[:, :, 1] <= counts[:, :, 2]).all())
        for g, i in enumerate(cfg["rounds"][-1]["selected"][0]):
            name = cfg["names"][i]
            expected = np.zeros(22)
            if name != "origin":
                key, epoch = name.split("-")
                row = json.loads((model / (key + ".json")).read_text())["history"][
                    int(epoch)
                ]["weights"][g]
                expected[: len(row)] = row
            np.testing.assert_allclose(cfg["weights"][g], expected)

    def test_benchmark(self):
        for folder in (DATA, DATA / "baseline"):
            groups = audit(folder)
            self.assertEqual(groups, json.loads((folder / "groups.json").read_text()))
            self.assertEqual(len(groups), 4)
            self.assertTrue(all(g["total"] == 256 for g in groups.values()))
        with np.load(DATA / "eval.npz") as a, np.load(DATA / "baseline/eval.npz") as b:
            for field in ("grades", "spawn"):
                np.testing.assert_array_equal(a[field], b[field])
            np.testing.assert_allclose(
                a["orientation"][0], b["orientation"][0], atol=1e-4
            )

    def test_sustained_profiles(self):
        from lab.assemble_stance import combine
        from lab.stance_report import analyze, longest

        model = ROOT / "models/stance"

        def read(name):
            return json.loads((model / (name + ".json")).read_text())

        self.assertEqual(combine(read("endurance"), read("downhill")), read("final"))
        self.assertEqual(longest([True, True, False, True, True, True]), 3)
        self.assertEqual(longest([False, False]), 0)
        for label in ("final", "polished", "settled"):
            path = DATA / label
            for folder in (path, path / "baseline"):
                result = analyze(folder)
                self.assertEqual(
                    result, json.loads((folder / "support.json").read_text())
                )
                self.assertEqual(len(result["groups"]), 4)
                self.assertTrue(
                    all(g["total"] == 384 for g in result["groups"].values())
                )
            with (
                np.load(path / "eval.npz") as a,
                np.load(path / "baseline/eval.npz") as b,
            ):
                np.testing.assert_allclose(
                    a["orientation"][0], b["orientation"][0], atol=1e-4
                )
                for key in ("spawn", "grades"):
                    np.testing.assert_array_equal(a[key], b[key])

    def test_matched_changes(self):
        from lab.paired_stance import paired

        for name in ("", "final", "polished", "settled"):
            path = DATA / name
            counts = paired(path)
            self.assertEqual(counts, json.loads((path / "paired.json").read_text()))
            for row in counts.values():
                self.assertEqual(
                    row["total"],
                    sum(
                        row[key] for key in ("gained", "lost", "both_fail", "both_pass")
                    ),
                )

    def test_frozen_branches(self):
        model = ROOT / "models/stance"
        weights = [
            json.loads((model / (name + ".json")).read_text())["weights"]
            for name in ("polished", "settled")
        ]
        for i in [1, 2]:
            np.testing.assert_array_equal(weights[0][i], weights[1][i])

    def test_isolated_specialist(self):
        from lab.paired_stance import paired
        from lab.stance_report import analyze

        path = DATA / "specialist"
        result = analyze(path)
        self.assertEqual(list(result["groups"]), ["2/-15"])
        self.assertEqual(result["groups"]["2/-15"]["total"], 384)
        self.assertEqual(result, json.loads((path / "support.json").read_text()))
        self.assertEqual(paired(path), json.loads((path / "paired.json").read_text()))
        profiles = [
            json.loads((ROOT / "models/stance" / (label + ".json")).read_text())[
                "weights"
            ]
            for label in ("settled", "specialist")
        ]
        np.testing.assert_array_equal(profiles[0][:3], profiles[1][:3])

    def test_cadence_pair(self):
        from lab.paired_stance import paired
        from lab.stance_report import analyze

        path = DATA / "cadence"
        self.assertEqual(analyze(path), json.loads((path / "support.json").read_text()))
        self.assertEqual(
            paired(path)["2/-15"],
            dict(total=384, gained=2, lost=1, both_pass=0, both_fail=381),
        )
