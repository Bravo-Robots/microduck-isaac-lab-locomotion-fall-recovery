"""Score 50 Hz physical traces independently of training reward."""

import json
from pathlib import Path

import numpy as np


def score(trace, spawn, grade):
    # x,y,z, clearance, upright cosine, left/right forces, sole gaps,
    # loaded contact point speeds, locomotion controller flag.
    if not np.isfinite(trace).all():
        raise ValueError("Non-finite PhysX trace")
    upright = (trace[:, 3] > 0.095) & (trace[:, 4] > 0.90) & (trace[:, 11] > 0.5)
    valid = np.logical_and.accumulate((np.abs(trace[:, :2]) < 2.25).all(1))
    upright &= valid
    duration = 0
    best = 0
    start = None
    for i, ok in enumerate(upright):
        duration = duration + 1 if ok else 0
        best = max(duration, best)
        if duration == 151 and start is None:
            start = i - 150
    was_down = bool((trace[:15, 4] < 0.7).any())
    result = dict(
        spawn=int(spawn),
        grade=float(grade),
        down=was_down,
        max_stable_s=max(0, best - 1) / 50,
        stable=start is not None,
        passed=False,
        peak_force_n=trace[:, 5:7].max(0).tolist(),
    )
    if start is None:
        return result
    window = trace[start : start + 151]
    loaded = window[:, 5:7] > 0.15
    raised = (window[:, 7:9] > 0.002) & ~loaded & loaded[:, ::-1]
    # Require two consecutive samples of exclusive swing to reject chatter.
    ids = np.where((raised[1:] & raised[:-1]))[1]
    changes = int(np.count_nonzero(np.diff(ids)))
    advance = float(window[-1, 0] - window[0, 0])
    speeds = window[:, 9:11][loaded]
    slip = float(np.mean(speeds)) if speeds.size else None
    result.update(
        start_s=start / 50,
        forward_m=advance,
        alternations=changes,
        loaded_slip_m_s=slip,
        peak_gap_mm=(window[:, 7:9].max(0) * 1000).tolist(),
        passed=bool(
            (spawn == 0 or was_down)
            and advance > 0.06
            and changes >= 3
            and slip is not None
            and slip < 0.03
            and upright[start:].all()
        ),
    )
    return result


def summarize(path):
    data = np.load(path)
    rows = [
        score(t, s, g)
        for t, s, g in zip(
            data["trace"].transpose(1, 0, 2), data["spawn"], data["grades"], strict=True
        )
    ]
    groups = {}
    for name, subset in (
        ("lateral", [x for x in rows if x["spawn"]]),
        ("standing", [x for x in rows if not x["spawn"]]),
    ):
        groups[name] = dict(
            total=len(subset),
            stable=sum(x["stable"] for x in subset),
            passed=sum(x["passed"] for x in subset),
            mean_best_s=float(np.mean([x["max_stable_s"] for x in subset]))
            if subset
            else None,
        )
    path.with_suffix(".json").write_text(
        json.dumps(dict(summary=groups, episodes=rows), indent=2, allow_nan=False)
        + "\n"
    )
    return groups


if __name__ == "__main__":
    import sys

    print(summarize(Path(sys.argv[1])))
