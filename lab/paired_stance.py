"""Count matched improvements and regressions without pooling different seeds."""

import json
from pathlib import Path

import numpy as np


def paired(folder):
    baseline = folder / "baseline"
    with np.load(baseline / "eval.npz") as a, np.load(folder / "eval.npz") as b:
        for key in ("spawn", "grades"):
            np.testing.assert_array_equal(a[key], b[key])
        np.testing.assert_allclose(a["orientation"][0], b["orientation"][0], atol=1e-4)
        spawn, grades = b["spawn"], b["grades"]
    old, new = [
        json.loads((f / "eval.json").read_text())["episodes"]
        for f in (baseline, folder)
    ]
    out = {}
    for k, g in ((1, 1), (1, -1), (2, 1), (2, -1)):
        mask = np.flatnonzero((spawn == k) & (grades * g > 0))
        count = np.zeros((2, 2), dtype=int)
        for i in mask:
            count[int(old[i]["passed"]), int(new[i]["passed"])] += 1
        out[f"{k}/{15 * g:+d}"] = dict(
            total=len(mask),
            both_fail=int(count[0, 0]),
            gained=int(count[0, 1]),
            lost=int(count[1, 0]),
            both_pass=int(count[1, 1]),
        )
    return out


if __name__ == "__main__":
    import sys

    for name in sys.argv[1:]:
        folder = Path(name)
        result = paired(folder)
        print(name, result)
        (folder / "paired.json").write_text(json.dumps(result, indent=2) + "\n")
