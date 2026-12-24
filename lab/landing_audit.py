"""Audit each physical rollout and stratify results by initial roll and grade."""

import json
from pathlib import Path

import numpy as np

from .report import score


def audit(folder):
    with np.load(folder / "eval.npz") as data:
        trace, spawn, grade = data["trace"], data["spawn"], data["grades"]
    if trace.shape != (350, len(spawn), 12) or not np.allclose(abs(grade), 15):
        raise ValueError("Expected seven seconds at 50 Hz and 15 degrees")
    rows = json.loads((folder / "eval.json").read_text())["episodes"]
    groups = {}
    for i, (t, k, g, row) in enumerate(
        zip(trace.transpose(1, 0, 2), spawn, grade, rows, strict=True)
    ):
        if score(t, k, g) != row:
            raise ValueError(f"Trace {i} does not match stored metrics")
        group = groups.setdefault(
            f"{k}/{g:+.0f}", dict(total=0, stable=0, passed=0, ids=[])
        )
        group["total"] += 1
        group["stable"] += int(row["stable"])
        if row["passed"]:
            group["passed"] += 1
            group["ids"].append(i)
    return groups


if __name__ == "__main__":
    import sys

    for name in sys.argv[1:]:
        folder = Path(name)
        summary = audit(folder)
        print(name, summary)
        (folder / "groups.json").write_text(json.dumps(summary, indent=2) + "\n")
