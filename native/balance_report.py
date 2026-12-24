"""Measure ground contact, sustained return to gait and subsequent navigation."""

import json
import sys
from pathlib import Path

import numpy as np

from native.free_report import measure


def evaluate(path):
    report = measure(path)
    rows = json.loads(path.read_text())["decisions"]
    physical = [r["physical"] for r in rows]
    last = physical[-1]
    # A successful rise must be followed by travel, not just a moment upright.
    ground = [
        r["t"]
        for r in rows
        if any(
            "/Ground" in pair and ("/Duck/B10" in pair or "/Duck/B1" in pair)
            for pair in r["physical"]["contacts"]
        )
    ]
    events = []
    for i, (before, after) in enumerate(zip(physical, physical[1:]), 1):
        if after["balance"] != before["balance"]:
            events.append(dict(t=rows[i]["t"], state=after["balance"]))
    resumed = next(
        (i for i, p in enumerate(physical) if p["rises"] and p["balance"] == "MARCHA"),
        len(rows),
    )
    rest = rows[resumed:]
    report.update(
        falls=last["falls"],
        upright_returns=last["rises"],
        onnx_calls=last["inferences"],
        head_or_body_ground_s=ground,
        transitions=events,
        post_return_displacement_m=float(
            np.linalg.norm(np.subtract(rest[-1]["pos"], rest[0]["pos"]))
        )
        if rest
        else 0,
        post_return_visual_plans=sum(
            r["best"] >= 0 and any(q["box"] for q in r["tracks"]) for r in rest
        ),
        post_return_choices=sorted({r["best"] for r in rest if r["best"] >= 0}),
    )
    return report


if __name__ == "__main__":
    path = Path(sys.argv[1])
    path.with_name(path.stem + "-metrics.json").write_text(
        json.dumps(evaluate(path), indent=2, ensure_ascii=False) + "\n"
    )
