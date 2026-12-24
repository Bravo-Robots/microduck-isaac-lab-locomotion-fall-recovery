import unittest

from lab.reliability import assess, lower95


class ReliabilityTest(unittest.TestCase):
    def test_confidence(self):
        self.assertAlmostEqual(lower95(0, 384), 0)
        self.assertLess(lower95(346, 384), 0.9)
        self.assertGreater(lower95(365, 384), 0.9)

    def test_worst_side(self):
        groups = {
            key: dict(total=384, stable=384, ids=list(range(384 * i, 384 * (i + 1))))
            for i, key in enumerate(("1/+15", "1/-15", "2/+15", "2/-15"))
        }
        report = dict(
            groups=groups, no_sample_above_3cm_s=list(range(1152)), details=[]
        )
        self.assertFalse(assess(report)["reliable"])
        report["no_sample_above_3cm_s"] = list(range(1536))
        self.assertTrue(assess(report)["reliable"])
        del groups["2/-15"]
        with self.assertRaises(ValueError):
            assess(report)

    def test_promotion_is_independent_by_grade(self):
        from lab.continuous import KEYS, choose

        old = {
            key: dict(passed=12, strict=0, without_five_sample_drag=1) for key in KEYS
        }
        new = {key: g.copy() for key, g in old.items()}
        new["2/-15"]["passed"] += 1
        new["1/+15"].update(passed=11, without_five_sample_drag=10)
        self.assertEqual(choose(old, new), [False, False, False, True])

    def test_replay_statistics(self):
        import json
        from pathlib import Path

        from lab.paired_stance import paired
        from lab.stance_report import analyze

        path = Path(__file__).resolve().parents[1] / "evidence/population"
        self.assertEqual(
            assess(analyze(path)), json.loads((path / "reliability.json").read_text())
        )
        self.assertEqual(paired(path)["2/-15"]["gained"], 12)
