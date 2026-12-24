"""Estimate cylinder centres from aligned RGB-D. No scene handle or object IDs."""

import cv2
import numpy as np

from duckworld.arena import GOAL, LIMIT, RADIUS
from duckworld.navigation import Planner


def detect(rgb, depth, eye, axes):
    r, g, b = rgb.astype(float).transpose(2, 0, 1)
    mask = (r > 35) & (g < 0.58 * r) & (b < 0.48 * r) & (depth > 0.09) & (depth < 3.2)
    v, u = np.where(mask)
    xyz = (
        eye
        + np.c_[(u + 0.5 - 160) / 160, (119.5 - v) / 160, -np.ones(len(u))]
        @ axes.T
        * depth[v, u, None]
    )
    keep = (
        (xyz[:, 0] < GOAL[0] + 0.5)
        & (np.linalg.norm(xyz - eye, axis=1) < 3.25)
        & (abs(xyz[:, 1]) < 1.46)
        & (xyz[:, 2] > 0.065)
        & (xyz[:, 2] < 0.24)
    )
    valid = np.zeros_like(mask, dtype="uint8")
    valid[v[keep], u[keep]] = 1
    n, labels, stats, _ = cv2.connectedComponentsWithStats(valid)
    hits = []
    for i in range(1, n):
        x, y, w, h, size = map(int, stats[i])
        if size < 45 or w < 6 or h < 6:
            continue
        pts = xyz[labels[v, u] == i, :2]
        # Fit a known-radius cylinder to the visible surface using robust residuals.
        near = np.median(pts, 0)
        center = near + RADIUS * (near - eye[:2]) / np.linalg.norm(near - eye[:2])
        for _ in range(4):
            vec = center - pts
            dist = np.maximum(np.linalg.norm(vec, axis=1), 1e-6)
            ok = abs(dist - RADIUS) < 0.035
            if ok.sum() < 30:
                break
            center += np.linalg.lstsq(
                vec[ok] / dist[ok, None], RADIUS - dist[ok], rcond=None
            )[0]
        if np.median(abs(np.linalg.norm(center - pts, axis=1) - RADIUS)) < 0.009:
            hits.append((center, [x, y, w, h]))
    return hits


class Tracks:
    def __init__(self):
        self.items = {}
        self.serial = 0

    def update(self, t, hits):
        self.items = {i: q for i, q in self.items.items() if t - q["t"] <= 4.0}
        available = set(self.items)
        for q in self.items.values():
            q["box"] = None
        for xy, box in hits:

            def error(i):
                q = self.items[i]
                return np.linalg.norm(q["p"] + q["v"] * (t - q["t"]) - xy)

            i = min(available, key=error, default=None)
            if i is None or error(i) > 0.24:
                self.serial += 1
                i = self.serial
                self.items[i] = dict(samples=[], v=np.zeros(2))
            else:
                available.remove(i)
            q = self.items[i]
            q["samples"] = [s for s in q["samples"] if t - s[0] < 0.81] + [(t, xy)]
            if len(q["samples"]) >= 3:
                ts, pts = zip(*q["samples"])
                dt = np.array(ts) - np.mean(ts)
                q["v"] = np.clip(dt @ np.array(pts) / (dt @ dt), -0.45, 0.45)
            q.update(p=xy, t=t, box=box)
        return [
            dict(
                id=i,
                xy=q["p"] + (t - q["t"]) * q["v"],
                vel=q["v"],
                age=t - q["t"],
                box=q["box"],
            )
            for i, q in self.items.items()
        ]


class Dynamic(Planner):
    def plan(self, pos, yaw, tracks):
        _, paths, _, _ = self.choose(pos, yaw, np.empty((0, 2)))
        gap = LIMIT - 0.12 - abs(paths[:, :, 1]).max(1)
        times = np.arange(1, paths.shape[1] + 1) * 0.1
        for q in tracks:
            future = q["xy"] + times[:, None] * q["vel"]
            margin = (
                np.linalg.norm(paths - future, axis=2)
                - RADIUS
                - 0.12
                - 0.025 * (times + q["age"])
            )
            gap = np.minimum(gap, margin.min(1))
        cost = (
            np.linalg.norm(paths[:, -1] - GOAL, axis=1)
            + 4 * np.maximum(0.20 - gap, 0)
            + 0.009 * abs(self.rates)
        )
        # Pass behind a lateral crossing instead of racing it to the far side.
        for q in tracks:
            dx = q["xy"][0] - pos[0]
            vy = q["vel"][1]
            if -0.08 < dx < 1.12 and abs(vy) > 0.055:
                intercept = q["xy"][1] + vy * max(0, dx) / 0.185
                if abs(intercept) < 0.52:
                    target = np.clip(intercept - np.sign(vy) * 0.49, -0.82, 0.82)
                    cost += 1.35 * abs(paths[:, -1, 1] - target)
        best = (
            int(np.argmin(np.where(gap >= 0.045, cost, np.inf)))
            if (gap >= 0.045).any()
            else -1
        )
        return best, paths, gap, cost
