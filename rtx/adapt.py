"""Episodic policy search on a low-dimensional residual of alpha_stand."""

import json
import os
from pathlib import Path

import numpy as np

MODEL = Path(__file__).resolve().parents[1] / "models/contact.json"


def parameters():
    if os.getenv("DUCK_BASELINE") or not MODEL.exists():
        return {}
    policy = json.loads(MODEL.read_text())
    walking = MODEL.with_name("slope.json")
    if (
        walking.exists()
        and not os.getenv("DUCK_TRAIN")
        and not os.getenv("DUCK_NO_GAIT")
    ):
        policy.update(json.loads(walking.read_text()))
    return policy


def context(support):
    if support is None:
        return None
    if support.normal[2] < 0.99:
        return "steep" if support.normal[2] < 0.976 else "incline"
    return "wall" if support.wall else None


def train(check):
    rest = os.getenv("DUCK_TRAIN") == "rest"
    uphill = os.getenv("DUCK_TRAIN") == "uphill"
    rapid = os.getenv("DUCK_TRAIN") in ("rapid", "uphill", "rest")
    rng = np.random.default_rng(782 if rapid else 763)
    policy = {}
    log = []
    for key, kind, value in [
        ("wall", "wall", 0.21),
        ("incline", "ramp", 10),
        ("steep", "ramp", 15),
    ]:
        if rapid and key == "wall":
            continue
        mean = (
            np.array([0.7, 0.45, 0.65, 0.0, 0.0, 1.0])
            if kind == "ramp"
            else np.array([0.0, 0.0, 1.0, 0.0, 0.0, 1.0])
        )
        std = np.array([0.45, 0.45, 0.19, 0.075, 0.08, 0.23])
        if rapid:
            mean = np.array([0.22, 0.33, 0.52, 0.0, 0.0, 1.25, 2.0])
            std = np.array([0.4, 0.22, 0.11, 0.08, 0.08, 0.36, 5.0])
        if uphill:
            kind = "uphill"
            mean = np.array([0.3, -0.24, 0.64, 0.0, 0.0, 1.15, 10.0])
            std = np.array([0.5, 0.3, 0.16, 0.04, 0.12, 0.33, 6.0])
        if rest:
            kind = "rest"
            mean = np.array([0.85, 0.30, 0.55, 0.0, 0.0, 1.0, 8.0])
            std = np.array([0.45, 0.3, 0.15, 0.09, 0.13, 0.35, 5.0])
        best = -1e9
        for generation in range(4):
            scores = []
            for j in range(8):
                w = mean if j == 0 else rng.normal(mean, std)
                delay = np.clip(w[6], 1, 16) if rapid else None
                w = np.clip(
                    w[:6],
                    [-0.5, -0.5, 0.4, -0.18, -0.2, 0.55],
                    [1.6, 1.4, 1.15, 0.18, 0.2, 1.6],
                )
                if rapid:
                    w = np.append(w, delay)
                episodes = [
                    check(a, 0 if rest else 0.36, kind, value, {key: w.tolist()})
                    for a in (90, 270)
                ]
                reward = sum(
                    10 * (r["result"] == "recovered")
                    + 2 * min(1, r["rises"])
                    - r["falls"]
                    - 0.1 * (r["duration_s"] or 12)
                    - min(2, abs(r["end_y"]))
                    - 4 * r["falls_before_push"]
                    for r in episodes
                )
                scores.append((reward, w))
                if reward > best:
                    best = reward
                    policy[key] = w.tolist()
                log.append(
                    dict(
                        context=key,
                        generation=generation,
                        reward=reward,
                        weights=w.tolist(),
                        episodes=episodes,
                    )
                )
                print(
                    "RL",
                    key,
                    generation,
                    j,
                    round(reward, 2),
                    [r["result"] for r in episodes],
                    flush=True,
                )
                if best > 16:
                    break
            elite = np.array(
                [w for _, w in sorted(scores, key=lambda item: -item[0])[:3]]
            )
            mean = elite.mean(0)
            std = 0.6 * std + 0.4 * elite.std(0)
            Path(
                "build/rtx/rest.json"
                if rest
                else "build/rtx/uphill.json"
                if uphill
                else "build/rtx/rapid.json"
                if rapid
                else "build/rtx/contact.json"
            ).write_text(json.dumps(policy, indent=2))
            Path(
                "build/rtx/rest-log.json"
                if rest
                else "build/rtx/uphill-log.json"
                if uphill
                else "build/rtx/rapid-log.json"
                if rapid
                else "build/rtx/training.json"
            ).write_text(json.dumps(log))
            if best > 16:
                break


def brake(check):
    """Reward sustained load-bearing alignment before a clean gait handoff."""
    refine = os.getenv("DUCK_TRAIN") == "refine"
    rng = np.random.default_rng(661 if refine else 535)
    log = []
    policy = {}
    for key, deg in (("steep", 15), ("incline", 10)):
        mean = np.array([0.25, 0.25, 0.55, 0.0, 0.0, 1.0, 16.0, 0.69])
        std = np.array([0.45, 0.23, 0.09, 0.06, 0.10, 0.27, 7.0, 0.12])
        if refine:
            if key != "steep":
                continue
            mean = np.array(json.loads(Path("build/rtx/brake.json").read_text())[key])
            std = np.array([0.22, 0.19, 0.09, 0.045, 0.055, 0.18, 4.0, 0.08])
        best = -1e9
        for g in range(5 if refine else 4):
            scores = []
            for j in range(7):
                w = np.clip(
                    mean if not j else rng.normal(mean, std),
                    [-0.5, -0.4, 0.4, -0.17, -0.22, 0.22 if refine else 0.55, 1, 0.42],
                    [1.5, 1.3, 1.0, 0.17, 0.22, 1.6, 28, 0.89],
                )
                episodes = [
                    check(a, 0.22 if refine else 0.36, "ramp", deg, {key: w.tolist()})
                    for a in (90, 270)
                ]
                reward = sum(
                    20 * (r["result"] == "recovered")
                    + 4 * min(r["upright_s"], 2)
                    + 2 * min(1, r["rises"])
                    - r["falls"]
                    - 2 * abs(r["end_y"])
                    - 5 * r["falls_before_push"]
                    for r in episodes
                )
                scores.append((reward, w))
                if reward > best:
                    best = reward
                    policy[key] = w.tolist()
                log.append(
                    dict(
                        context=key,
                        generation=g,
                        reward=reward,
                        weights=w.tolist(),
                        episodes=episodes,
                    )
                )
                print(
                    "BRAKE",
                    key,
                    g,
                    j,
                    round(reward, 2),
                    [(r["result"], r["upright_s"]) for r in episodes],
                    flush=True,
                )
                if all(r["result"] == "recovered" for r in episodes):
                    break
            elite = np.array(
                [w for _, w in sorted(scores, key=lambda item: -item[0])[:3]]
            )
            mean = elite.mean(0)
            std = 0.55 * std + 0.45 * elite.std(0)
            Path(
                "build/rtx/refine.json" if refine else "build/rtx/brake.json"
            ).write_text(json.dumps(policy, indent=2))
            Path(
                "build/rtx/refine-log.json" if refine else "build/rtx/brake-log.json"
            ).write_text(json.dumps(log))
            if all(r["result"] == "recovered" for r in episodes):
                break


def climb(check):
    """Specialize the uphill perturbation while preserving the downhill controller."""
    rng = np.random.default_rng(128)
    seed = json.loads(Path("build/rtx/brake.json").read_text())["incline"]
    candidates = json.loads(Path("build/rtx/brake-log.json").read_text())
    mean = np.array(
        max(
            (r for r in candidates if r["context"] == "incline"),
            key=lambda r: r["episodes"][0]["upright_s"],
        )["weights"]
    )
    std = np.array([0.3, 0.22, 0.11, 0.04, 0.06, 0.17, 4.0, 0.1])
    log = []
    for generation in range(5):
        scores = []
        for j in range(8):
            w = np.clip(
                mean if not j else rng.normal(mean, std),
                [-0.5, -0.4, 0.4, -0.17, -0.22, 0.3, 1, 0.42],
                [1.5, 1.3, 1.0, 0.17, 0.22, 1.6, 28, 0.89],
            )
            p = {"incline": seed, "climb": w.tolist()}
            r = check(90, 0.36, "ramp", 10, p)
            reward = (
                20 * (r["result"] == "recovered")
                + 4 * min(r["upright_s"], 2)
                + 2 * r["rises"]
                - r["falls"]
                - 2 * abs(r["end_y"])
            )
            log.append(
                dict(
                    generation=generation, weights=w.tolist(), reward=reward, episode=r
                )
            )
            scores.append((reward, w))
            print("CLIMB", generation, j, r["result"], round(reward, 2), flush=True)
            Path("build/rtx/climb-log.json").write_text(json.dumps(log))
            if r["result"] == "recovered":
                Path("build/rtx/climb.json").write_text(json.dumps(p, indent=2))
                return
        elite = np.array([w for _, w in sorted(scores, key=lambda item: -item[0])[:3]])
        mean = elite.mean(0)
        std = 0.55 * std + 0.45 * elite.std(0)


def resume(check):
    """Preserve the learned rise and search the post-rise stride separately."""
    rng = np.random.default_rng(744)
    prefix = json.loads(Path("build/rtx/refine.json").read_text())
    mean = np.array([0.5, 0.4, 0.45, 0.0, 0.0, 1.0])
    std = np.array([0.5, 0.65, 0.25, 0.08, 0.08, 0.3])
    log = []
    for generation in range(5):
        scores = []
        for j in range(8):
            w = np.clip(
                mean if not j else rng.normal(mean, std),
                [-0.5, -1.2, 0.1, -0.17, -0.22, 0.3],
                [1.5, 1.3, 1.0, 0.17, 0.22, 1.6],
            )
            p = {**prefix, "resume": w.tolist()}
            r = check(90, 0.22, "ramp", 15, p)
            reward = (
                20 * (r["result"] == "recovered")
                + 4 * r["upright_s"]
                - r["falls"]
                - 2 * abs(r["end_y"])
            )
            log.append(
                dict(
                    generation=generation, weights=w.tolist(), reward=reward, episode=r
                )
            )
            scores.append((reward, w))
            print(
                "RESUME",
                generation,
                j,
                r["result"],
                round(reward, 2),
                r["rises"],
                r["falls"],
                flush=True,
            )
            Path("build/rtx/resume-log.json").write_text(json.dumps(log))
            if r["result"] == "recovered":
                Path("build/rtx/resume.json").write_text(json.dumps(p, indent=2))
                return
        elite = np.array([w for _, w in sorted(scores, key=lambda item: -item[0])[:3]])
        mean = elite.mean(0)
        std = 0.55 * std + 0.45 * elite.std(0)


def stance(check):
    """Select bounded residual joint angles after the first validated rise."""
    rng = np.random.default_rng(745)
    prefix = json.loads(Path("build/rtx/refine.json").read_text())
    mean = np.array([0.5, 0.0, 0.0, 0.0, 0.0, 0.0])
    std = np.array([0.22, 0.10, 0.10, 0.09, 0.19, 0.075])
    phase = os.getenv("DUCK_TRAIN", "stance")
    if phase == "follow":
        previous = json.loads(Path("build/rtx/stance-log.json").read_text())
        prefix["stance"] = max(previous, key=lambda x: x["reward"])["weights"]
        mean = np.array(prefix["stance"])
        rng = np.random.default_rng(746)
    log = []
    for generation in range(7):
        scores = []
        for j in range(10):
            w = np.clip(
                mean if not j else rng.normal(mean, std),
                [0.15, -0.18, -0.21, -0.19, -0.29, -0.13],
                [1.0, 0.18, 0.21, 0.19, 0.29, 0.13],
            )
            p = {**prefix, phase: w.tolist()}
            r = check(90, 0.22, "ramp", 15, p)
            reward = (
                20 * (r["result"] == "recovered")
                + 5 * r["held_s"]
                + min(0.1, r["after_m"])
                - abs(r["end_y"] + 1.03)
            )
            log.append(
                dict(
                    generation=generation, weights=w.tolist(), reward=reward, episode=r
                )
            )
            scores.append((reward, w))
            print(
                "STANCE",
                generation,
                j,
                r["result"],
                round(reward, 2),
                r["held_s"],
                r["after_m"],
                flush=True,
            )
            Path(f"build/rtx/{phase}-log.json").write_text(json.dumps(log))
            if r["result"] == "recovered":
                Path(f"build/rtx/{phase}.json").write_text(json.dumps(p, indent=2))
                return
        elite = np.array([w for _, w in sorted(scores, key=lambda item: -item[0])[:3]])
        mean = elite.mean(0)
        std = 0.46 * std + 0.54 * elite.std(0)


def combine(directory):
    """Assemble a candidate without overwriting the validated checkpoint."""

    def read(name):
        return json.loads((directory / f"{name}.json").read_text())

    result = {
        "wall": read("contact")["wall"],
        "incline": read("brake")["incline"],
        "steep": read("refine")["steep"],
        "climb": read("climb")["climb"],
    }
    (directory / "combined.json").write_text(json.dumps(result, indent=2) + "\n")


if __name__ == "__main__":
    combine(Path("build/rtx"))
