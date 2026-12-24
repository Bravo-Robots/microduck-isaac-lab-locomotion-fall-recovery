"""Audit all episodes and quantify slip in loaded samples and sustained bouts."""

import json
from pathlib import Path

import numpy as np

from .landing_audit import audit
from .step_audit import feet


def longest(mask):
    boundaries = np.flatnonzero(np.diff(np.r_[False, mask, False])).reshape(-1, 2)
    return int(np.max(boundaries[:, 1] - boundaries[:, 0], initial=0))


def analyze(folder):
    groups = audit(folder)
    rows = json.loads((folder / "eval.json").read_text())["episodes"]
    with np.load(folder / "eval.npz") as archive:
        trace = archive["trace"]
    strict = []
    details = []
    for i, r in enumerate(rows):
        if not r["passed"]:
            continue
        interval = trace[round(r["start_s"] * 50) :, i]
        speeds = interval[:, 9:11]
        loaded = interval[:, 5:7] > 0.15
        runs = [longest(m) for m in ((speeds > 0.03) & loaded).T]
        p95 = float(np.percentile(speeds[loaded], 95) * 100)
        details.append(
            dict(
                id=i,
                forward_cm=float((interval[-1, 0] - interval[0, 0]) * 100),
                p95_cm_s=p95,
                max_bout_samples=runs,
            )
        )
        if max(runs) == 0:
            strict.append(i)
    return dict(
        groups=groups,
        feet=feet(trace),
        stable=sum(r["stable"] for r in rows),
        passed=len(details),
        no_sample_above_3cm_s=strict,
        details=details,
    )


if __name__ == "__main__":
    import sys

    for name in sys.argv[1:]:
        folder = Path(name)
        result = analyze(folder)
        (folder / "support.json").write_text(
            json.dumps(result, indent=2, allow_nan=False) + "\n"
        )
        print(
            name,
            result["stable"],
            result["passed"],
            len(result["no_sample_above_3cm_s"]),
        )
