"""Summarize measured motion and contacts instead of counting commands as success."""

import json
from itertools import groupby
from pathlib import Path

import numpy as np


def score(path):
    report = json.loads(path.read_text())
    rows = report.pop("decisions")
    events = []
    for mode, group in groupby(rows, lambda r: r["mode"]):
        group = list(group)
        events.append(
            dict(
                action=mode,
                start=group[0]["t"],
                end=group[-1]["t"],
                x0=group[0]["pos"][0],
                x1=group[-1]["pos"][0],
            )
        )
    contacts = [pair for r in rows for pair in r["physical"]["contacts"]]
    return dict(
        **report,
        contact_pairs=sorted(set("/".join(p) for p in contacts)),
        obstacle_reports=sum("/Ground" not in p for p in contacts),
        goal_distance_m=float(np.linalg.norm(np.array(rows[-1]["pos"]) - [3.65, 0.0])),
        classes=sorted({q["kind"] for row in rows for q in row["tracks"] if q["box"]}),
        events=events,
    )


if __name__ == "__main__":
    data = [
        score(Path("evidence") / (name + ".json"))
        for name in ["physx", "physx-blocked"]
    ]
    Path("evidence/physx-metrics.json").write_text(json.dumps(data, indent=2) + "\n")
