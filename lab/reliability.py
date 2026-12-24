"""Audit all four conditions independently, including persistent sliding."""

import json
from math import sqrt
from pathlib import Path

from .stance_report import analyze


def lower95(k, n):
    """Lower endpoint of the two-sided Wilson interval."""
    if not 0 <= k <= n or n <= 0:
        raise ValueError("Invalid trial counts")
    if k == 0:
        return 0.0
    z = 1.959963984540054
    p = k / n
    return max(
        0.0,
        (p + z * z / (2 * n) - z * sqrt((p * (1 - p) + z * z / (4 * n)) / n))
        / (1 + z * z / n),
    )


def assess(report):
    expected = {"1/+15", "1/-15", "2/+15", "2/-15"}
    if set(report["groups"]) != expected:
        raise ValueError("Require both sides on both grades")
    strict = set(report["no_sample_above_3cm_s"])
    brief = {d["id"] for d in report["details"] if max(d["max_bout_samples"]) < 5}
    result = {}
    for key, g in report["groups"].items():
        ids = set(g["ids"])
        n = g["total"]
        clean = len(ids & strict)
        result[key] = dict(
            total=n,
            stable=g["stable"],
            passed=len(ids),
            without_five_sample_drag=len(ids & brief),
            strict=clean,
            pass_lower95=lower95(len(ids), n),
            strict_lower95=lower95(clean, n),
        )
    return dict(
        groups=result,
        reliable=all(r["strict_lower95"] >= 0.90 for r in result.values()),
    )


if __name__ == "__main__":
    import sys

    for name in sys.argv[1:]:
        folder = Path(name)
        summary = assess(analyze(folder))
        (folder / "reliability.json").write_text(json.dumps(summary, indent=2) + "\n")
        print(name, summary)
