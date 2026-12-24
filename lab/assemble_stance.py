"""Combine the downhill specialist with the frozen sustained-gait candidates."""

import json
from pathlib import Path


def combine(general, specialist):
    rows = [list(row) for row in general["weights"]]
    if len(rows) != 4 or any(len(row) != 30 for row in rows):
        raise ValueError("Expected 4 sustained policies of width 30")
    downhill = specialist["weights"][1]
    if len(downhill) != 22:
        raise ValueError("Expected a 22-parameter downhill profile")
    # Keep both the specialist's recovery parameters and its constant gait.
    rows[1] = downhill + [0.0] * 8
    return dict(weights=rows, order=["1/+15", "1/-15", "2/+15", "2/-15"])


if __name__ == "__main__":
    import sys

    general, specialist, out = map(Path, sys.argv[1:])
    result = combine(
        json.loads(general.read_text()), json.loads(specialist.read_text())
    )
    out.write_text(json.dumps(result, indent=2) + "\n")
