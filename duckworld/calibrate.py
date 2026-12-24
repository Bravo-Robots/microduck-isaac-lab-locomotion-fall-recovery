"""Measure constant-command paths from a walking start, in the trunk frame."""

import numpy as np

from .control import command, robot, tick, yaw_of
from .scene import ROOT, SCENE

RATES = np.array([-1.15, -0.75, -0.38, 0.0, 0.38, 0.75, 1.15])
SPEED = 0.24


def sample(rate, warm):
    m, d, b, p = robot(SCENE)
    command(p)
    for _ in range(50):
        tick(m, d, b, p)
    command(p, SPEED)
    for _ in range(warm):
        tick(m, d, b, p)
    origin = d.qpos[:2].copy()
    a = yaw_of(d)
    command(p, SPEED, 0, rate)
    path = []
    for i in range(100):
        tick(m, d, b, p)
        if i % 5 == 4:
            path.append(d.qpos[:2] - origin)
    return np.array(path) @ np.array([[np.cos(a), -np.sin(a)], [np.sin(a), np.cos(a)]])


def main():
    paths = np.array([[sample(r, n) for n in (76, 83, 90, 97, 104)] for r in RATES])
    np.savez(ROOT / "models/gait.npz", paths=paths, rates=RATES, speed=SPEED)
    print(paths.mean(1)[:, -1])


if __name__ == "__main__":
    main()
