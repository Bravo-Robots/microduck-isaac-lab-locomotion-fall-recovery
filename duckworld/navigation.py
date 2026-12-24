"""Receding-horizon route selection from measured command responses."""

import numpy as np

from .arena import GOAL, LIMIT, RADIUS
from .course import guide
from .scene import ROOT


class Planner:
    def __init__(self, guided=True, incremental=False):
        self.incremental = incremental
        self.guided = guided
        self.route = None
        bank = np.load(ROOT / "models/gait.npz")
        self.rates = bank["rates"]
        self.speed = float(bank["speed"])
        self.paths = bank["paths"].mean(1)
        self.last = 3

    def choose(self, pos, yaw, posts):
        c, s = np.cos(yaw), np.sin(yaw)
        paths = self.paths @ np.array([[c, s], [-s, c]]) + pos
        # Reserve a 12 cm body envelope in addition to the foam radius.
        gap = (
            np.linalg.norm(paths[:, :, None] - posts, axis=-1).min(
                axis=(1, 2), initial=np.inf
            )
            - RADIUS
            - 0.12
        )
        gap = np.minimum(gap, LIMIT - 0.12 - abs(paths[:, :, 1]).max(1))
        distance = np.linalg.norm(paths[:, -1] - GOAL, axis=1)
        cost = (
            distance
            + 3 * np.maximum(0.155 - gap, 0)
            + 0.009 * abs(self.rates)
            + 0.012 * abs(self.rates - self.rates[self.last])
        )
        if self.guided and len(posts):
            if self.route is None:
                self.route = guide(posts, pos) if self.incremental else guide(posts)
            if self.route is not None:
                desired = np.interp(paths[:, -1, 0], self.route[:, 0], self.route[:, 1])
                cost += 0.9 * abs(paths[:, -1, 1] - desired)
        feasible = gap >= 0.035
        index = (
            int(np.argmin(np.where(feasible, cost, np.inf))) if feasible.any() else -1
        )
        self.last = index if index >= 0 else 3
        return index, paths, gap, cost
