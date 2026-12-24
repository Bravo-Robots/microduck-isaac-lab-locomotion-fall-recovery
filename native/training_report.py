"""Summarize camera observations independently of programmed crossing times."""

import json
from pathlib import Path

from native.evaluate import score


def summarize(path):
    report = score(path)
    rows = json.loads(path.read_text())["decisions"]
    tracks = {}
    for row in rows:
        for q in row["tracks"]:
            # Ignore predictions during occlusion and balls at rest.
            if q["kind"] != "BALON" or not q["box"] or abs(q["vel"][1]) <= 0.1:
                continue
            item = tracks.setdefault(str(q["id"]), dict(first_s=row["t"], samples=0))
            item.update(last_s=row["t"], samples=item["samples"] + 1)
    report["moving_ball_tracks"] = tracks
    report["choice_changes"] = sum(
        a["best"] != b["best"] for a, b in zip(rows, rows[1:])
    )
    return report


if __name__ == "__main__":
    path = Path("evidence/training.json")
    path.with_name("training-metrics.json").write_text(
        json.dumps(summarize(path), indent=2) + "\n"
    )
