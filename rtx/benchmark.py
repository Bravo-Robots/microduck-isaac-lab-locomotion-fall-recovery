"""Score paired runs offline. Truth is excluded from detect(), Tracks and plan()."""

import json
from argparse import Namespace
from pathlib import Path

import numpy as np

from .run import run


def score(record):
    errors = []
    for row in record["decisions"]:
        for track in row["tracks"]:
            if track["box"] is not None:
                errors.append(
                    float(
                        np.linalg.norm(
                            np.array(row["truth"]) - track["xy"], axis=1
                        ).min()
                    )
                )
    return dict(
        **{k: v for k, v in record.items() if k != "decisions"},
        plans=len(record["decisions"]),
        observations=len(errors),
        p95_cm=round(float(np.percentile(errors, 95)) * 100, 2) if errors else None,
    )


if __name__ == "__main__":
    rows = []
    for second in (11.7, 14.0):
        for mirror in (1, -1):
            output = f"build/rtx/trial-{second}-{mirror}"
            run(Namespace(test=True, output=output, second=second, mirror=mirror))
            rows.append(score(json.loads(Path(output + ".json").read_text())))
            Path("evidence/rtx-benchmark.json").write_text(
                json.dumps(rows, indent=2) + "\n"
            )
