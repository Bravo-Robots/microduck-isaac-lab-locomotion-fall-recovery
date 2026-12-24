"""Cross-entropy policy search for sustained post-rise walking on inclines."""

import json
import os
from pathlib import Path

import numpy as np


def train(check):
    from adapt import parameters

    degree = int(os.getenv("DUCK_GRADE", "15"))
    if degree not in (10, 15):
        raise ValueError("DUCK_GRADE must be 10 or 15")
    name = f"walk{degree}"
    rng = np.random.default_rng(591 + degree)
    base = parameters()
    mean = np.array([1.45, 0.0, 0.0, 0.0, 0.0, 0.0])
    sigma = np.array([0.33, 0.034, 0.035, 0.032, 0.025, 0.007])
    focus = os.getenv("DUCK_FOCUS")
    if focus not in (None, "", "fine", "shift", "steps", "lift", "flex", "reverse"):
        raise ValueError("Unknown DUCK_FOCUS")
    if focus:
        previous = json.loads(Path(f"build/rtx/{name}.json").read_text())
        best = max(
            previous,
            key=lambda r: (
                r["episodes"][0]["held_s"] + r["episodes"][0]["forward_m"]
                if degree == 10
                else r["reward"]
            ),
        )
        mean = np.array(best["weights"])
        sigma = np.array([0.13, 0.016, 0.018, 0.018, 0.01, 0.004])
        rng = np.random.default_rng(216 + degree)
    if focus == "steps":
        mean = np.array([1.62, 0.038, 0.02, -0.04, 0.0, 0.003])
        sigma = np.array([0.28, 0.032, 0.03, 0.046, 0.026, 0.008])
    if focus == "lift":
        mean = np.array([1.13, 0.046, 0.015, -0.03, 0.01, 0.002, -0.16, 0.06, -0.07])
        sigma = np.array([0.18, 0.05, 0.04, 0.034, 0.03, 0.008, 0.15, 0.08, 0.08])
    if focus == "shift":
        mean = np.array([0.82, 0.017, 0.047, -0.017, 0.005, 0.004, 0.0, 0.0])
        sigma = np.array([0.14, 0.026, 0.021, 0.022, 0.018, 0.006, 0.42, 0.45])
    if focus in ("flex", "reverse"):
        mean = np.array([0.83, 0.02, 0.042, -0.018, 0.005, 0.004, 0.35])
        sigma = np.array([0.16, 0.024, 0.021, 0.022, 0.018, 0.006, 0.15])
    if focus == "reverse":
        mean[-1] = -0.30
    limits = {
        "lift": ([-0.45, -0.25, -0.25], [0.35, 0.25, 0.25]),
        "shift": ([-1.3, -1.3], [1.3, 1.3]),
        "flex": ([0.05], [0.85]),
        "reverse": ([-0.8], [-0.03]),
    }
    low, high = limits.get(focus, ([], []))
    low = [0.5, -0.14, -0.12, -0.12, -0.1, -0.03] + low
    high = [2.25, 0.14, 0.12, 0.12, 0.1, 0.03] + high
    log = []
    for generation in range(7):
        pool = []
        for j in range(10):
            w = np.clip(mean if not j else rng.normal(mean, sigma), low, high)
            rows = [
                check(a, 0.36, "ramp", degree, {**base, name: w.tolist()})
                for a in ([90] if degree == 15 or focus else [90, 270])
            ]
            reward = min(
                (
                    min(12, r["alternating_lifts"]) * 1.5
                    + min(5, min(r["peak_lift_mm"])) * 0.5
                    if focus in ("shift", "flex", "reverse")
                    else 0
                )
                + 4 * r["held_s"]
                + 8 * min(0.35, r["forward_m"])
                + 3 * (r["result"] == "recovered")
                + (
                    0.4 * min(12, r["alternating_lifts"])
                    if focus in ("steps", "lift")
                    else 0
                )
                for r in rows
            )
            log.append(
                dict(
                    generation=generation,
                    weights=w.tolist(),
                    episodes=rows,
                    reward=reward,
                )
            )
            pool.append((reward, w))
            print(
                name,
                generation,
                j,
                round(reward, 3),
                [(r["held_s"], round(r["forward_m"], 3), r["result"]) for r in rows],
                flush=True,
            )
            Path(f"build/rtx/{name}{focus or ''}.json").write_text(json.dumps(log))
            if all(r["result"] == "recovered" and r["forward_m"] > 0.15 for r in rows):
                return
        elite = np.array([w for _, w in sorted(pool, key=lambda x: -x[0])[:3]])
        mean = elite.mean(0)
        sigma = 0.5 * sigma + 0.5 * elite.std(0)


def select(directory):
    """Rank by verified alternation first, then progress after a full hold."""
    result = {}
    for grade in (10, 15):
        trials = []
        for path in sorted(directory.glob(f"walk{grade}*.json")):
            trials.extend(json.loads(path.read_text()))
        for index, key in enumerate(
            ["walk_climb", "walk10"] if grade == 10 else ["walk15"]
        ):
            eligible = []
            for row in trials:
                if index >= len(row["episodes"]):
                    continue
                episode = row["episodes"][index]
                if (
                    episode["result"] == "recovered"
                    and episode["held_s"] >= 3
                    and episode["falls"] == 1
                    and episode["forward_m"] > 0.06
                ):
                    eligible.append(
                        (
                            episode.get("alternating_lifts", 0) >= 3,
                            episode["forward_m"],
                            row["weights"],
                        )
                    )
            if eligible:
                result[key] = max(eligible)[-1]
    return result


def timing(check):
    """Search the number of unmodified walk ticks before switching gait."""
    from adapt import parameters

    base = parameters()
    weights = json.loads(Path("evidence/slope-seed.json").read_text())
    log = []
    for degree, angle, key in [
        (10, 90, "walk_climb"),
        (10, 270, "walk10"),
        (15, 90, "walk15"),
    ]:
        for delay in [0, 4, 8, 12, 16, 20, 24, 28, 32, 36, 40, 44, 48, 52, 56]:
            candidate = dict(start=delay, weights=weights[key])
            r = check(angle, 0.36, "ramp", degree, {**base, key: candidate})
            log.append(dict(key=key, policy=candidate, episode=r))
            print(
                "TIMING",
                key,
                delay,
                r["result"],
                r["alternating_lifts"],
                round(r["early_m"], 3),
                round(r["forward_m"], 3),
                flush=True,
            )
            Path("build/rtx/timing.json").write_text(json.dumps(log))
            if (
                r["result"] == "recovered"
                and r["early_m"] > 0.06
                and r["forward_m"] > 0.06
                and r["alternating_lifts"] >= 3
            ):
                break


def deployable(log):
    """Prefer a sustained gait that also meets the short benchmark."""
    result = {}
    scores = {}
    for trial in log:
        episode = trial["episode"]
        if (
            episode["result"] != "recovered"
            or episode["held_s"] < 3
            or episode["forward_m"] <= 0.06
        ):
            continue
        key = trial["key"]
        score = (
            episode["alternating_lifts"] >= 3,
            episode["early_m"] > 0.06,
            episode["forward_m"],
        )
        if key not in scores or score > scores[key]:
            scores[key] = score
            result[key] = trial["policy"]
    return result


if __name__ == "__main__":
    directory = Path("build/rtx")
    timing_file = directory / "timing.json"
    print(
        json.dumps(
            deployable(json.loads(timing_file.read_text()))
            if timing_file.exists()
            else select(directory),
            indent=2,
        )
    )
