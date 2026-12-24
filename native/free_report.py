"""Offline evaluation only. Body and ball telemetry never enter the visual tracker."""

import json
import sys
from pathlib import Path

import numpy as np

from native.training_report import summarize


def measure(path):
    report = summarize(path)
    rows = json.loads(path.read_text())["decisions"]
    physical = [r["physical"] for r in rows]
    if not all(p.get("free") for p in physical):
        raise ValueError("Expected free-base telemetry")
    balls = np.array([p["balls"] for p in physical])
    feet = np.array([p["feet"] for p in physical])
    times = np.array([r["t"] for r in rows])
    report.update(
        max_tilt_deg=float(
            np.degrees(np.arccos(np.clip(min(p["up"] for p in physical), -1, 1)))
        ),
        min_base_height_m=min(p["pos"][2] for p in physical),
        foot_height_ranges_m=np.ptp(feet[:, :, 2], axis=0).tolist(),
        ball_crossings_s=[
            times[1:][np.diff(np.signbit(y))].tolist() for y in balls[:, :, 1].T
        ],
        ball_ranges_m=np.ptp(balls[:, :, 1], axis=0).tolist(),
        measured_rtf=report["seconds"] / report["wall_s"],
    )
    return report


if __name__ == "__main__":
    path = Path(sys.argv[1])
    path.with_name(path.stem + "-metrics.json").write_text(
        json.dumps(measure(path), indent=2) + "\n"
    )
