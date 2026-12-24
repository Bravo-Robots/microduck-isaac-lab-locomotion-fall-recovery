"""Compare identical initial conditions, including all failed episodes."""

import json
from pathlib import Path

import numpy as np

from .landing_audit import audit


def feet(trace):
    # A speed of zero during flight must never lower stance averages.
    upright = (trace[..., 3] > 0.095) & (trace[..., 4] > 0.90) & (trace[..., 11] > 0.5)
    result = {}
    for k, name in enumerate(("left", "right")):
        loaded = (trace[..., 5 + k] > 0.15) & upright
        speed = trace[..., 9 + k][loaded] * 100
        result[name] = dict(
            samples=int(loaded.sum()),
            mean_cm_s=float(speed.mean()) if speed.size else None,
            p95_cm_s=float(np.percentile(speed, 95)) if speed.size else None,
            over_3cm_s=float(np.mean(speed > 3)) if speed.size else None,
        )
    return result


def compare(folder, baseline):
    report = {}
    with np.load(baseline / "eval.npz") as a, np.load(folder / "eval.npz") as b:
        for key in ("spawn", "grades"):
            np.testing.assert_array_equal(a[key], b[key])
        np.testing.assert_allclose(a["orientation"][0], b["orientation"][0], atol=1e-4)
        for label, path, archive in (
            ("landing", baseline, a),
            ("continuous", folder, b),
        ):
            groups = audit(path)
            trace = archive["trace"]
            report[label] = dict(
                groups=groups,
                passed=sum(g["passed"] for g in groups.values()),
                stable=sum(g["stable"] for g in groups.values()),
                feet=feet(trace),
            )
        delta = np.load(folder / "corrections.npz")["radians"]
        if (
            delta.shape != (*trace.shape[:2], 8)
            or not np.isfinite(delta).all()
            or np.abs(delta).max() > 0.035001
        ):
            raise ValueError("Invalid joint correction log")
        report["max_abs_rad"] = float(np.abs(delta).max())
    return report


if __name__ == "__main__":
    import sys

    folder, baseline = map(Path, sys.argv[1:])
    result = compare(folder, baseline)
    (folder / "comparison.json").write_text(
        json.dumps(result, indent=2, allow_nan=False) + "\n"
    )
    print(result)
