"""Count changed observer buffers on the wall clock, independently of physics."""

import json
import sys
from pathlib import Path

import numpy as np


def measure(path):
    data = json.loads(path.read_text())
    rows = data.pop("decisions")
    frames = [r["physical"] for r in rows]
    if len(frames) < 2:
        raise ValueError("At least two frames are required")
    times = np.array([p["arrival_s"] for p in frames])
    ids = np.array([p["rgb_crc"] for p in frames])
    changes = ids[1:] != ids[:-1]
    wall = times[-1] - times[0]
    gaps = np.diff(times[np.r_[True, changes]])
    data.update(
        measured_window_s=wall,
        changed_frames=int(changes.sum()),
        fresh_fps=changes.sum() / wall,
        duplicate_rgb=int((~changes).sum()),
        p95_frame_ms=1000 * np.percentile(gaps, 95) if gaps.size else None,
        measured_rtf=(frames[-1]["sim_time"] - frames[0]["sim_time"]) / wall,
        falls=frames[-1]["falls"],
        rises=frames[-1]["rises"],
        onnx_calls=frames[-1]["inferences"],
    )
    presented = [p for p in frames if "present_s" in p]
    if len(presented) > 1:
        data["skipped_presentations"] = len(frames) - len(presented)
        changes = np.diff([p["rgb_crc"] for p in presented]) != 0
        shown = np.array([p["present_s"] for p in presented])
        data["presented_fps"] = changes.sum() / (shown[-1] - shown[0])
        data["p95_present_ms"] = 1000 * np.percentile(np.diff(shown), 95)
        data["p99_present_ms"] = 1000 * np.percentile(np.diff(shown), 99)
        data["over_50ms"] = int(sum(np.diff(shown) > 0.05))
        data["median_display_delay_ms"] = 1000 * np.median(
            [p["present_s"] - p["arrival_s"] for p in presented]
        )
    errors = [
        p["depth_check"][0]
        for p in frames
        if "depth_check" in p and p["balance"] == "MARCHA"
    ]
    if errors:
        data["median_floor_error_mm"] = 1000 * np.median(errors)
        data["p95_floor_error_mm"] = 1000 * np.percentile(errors, 95)
    return data


if __name__ == "__main__":
    path = Path(sys.argv[1])
    path.with_name(path.stem + "-metrics.json").write_text(
        json.dumps(measure(path), indent=2) + "\n"
    )
