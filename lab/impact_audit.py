"""Measure impact and subsequent slip separately, without changing pass criteria."""

import json
from pathlib import Path

import numpy as np

from .landing_audit import audit


def measure(folder):
    groups = audit(folder)
    rows = json.loads((folder / "eval.json").read_text())["episodes"]
    with np.load(folder / "eval.npz") as archive:
        trace = archive["trace"]
    summary = {}
    for key, group in groups.items():
        peaks = []
        for i in group["ids"]:
            window = trace[round(rows[i]["start_s"] * 50) :, i]
            speed = np.where(window[:, 5:7] > 0.15, window[:, 9:11], 0.0)
            peaks.append([float(speed[:15].max()), float(speed[15:].max())])
        summary[key] = dict(
            passed=len(peaks),
            total=group["total"],
            median_first_300ms_peak_m_s=float(np.median(np.array(peaks)[:, 0]))
            if peaks
            else None,
            median_later_peak_m_s=float(np.median(np.array(peaks)[:, 1]))
            if peaks
            else None,
            strict=sum(max(pair) <= 0.03 for pair in peaks),
        )
    return summary


if __name__ == "__main__":
    import sys

    for directory in sys.argv[1:]:
        folder = Path(directory)
        result = measure(folder)
        (folder / "impact.json").write_text(
            json.dumps(result, indent=2, allow_nan=False) + "\n"
        )
        print(folder, result["2/-15"])
