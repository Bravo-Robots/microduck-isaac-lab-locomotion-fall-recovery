"""Local RGB-D navigation. The controller has no reference to the USD stage."""

import cv2
import numpy as np

from duckworld.calibrate import RATES
from rtx.motion import Tracks


def observe(rgb, depth, origin, axes, separate=False):
    # Back-project each second pixel, reject floor and spectator seating.
    z = depth[::2, ::2]
    v, u = np.where((z > 0.085) & (z < 3.75))
    v *= 2
    u *= 2
    pts = (
        origin
        + np.c_[(u - 159.5) / 96, (119.5 - v) / 96, -np.ones(len(u))]
        @ axes.T
        * depth[v, u, None]
    )
    keep = (
        (abs(pts[:, 1]) < 1.46)
        & (pts[:, 2] > 0.038)
        & (pts[:, 2] < 1.95)
        & (pts[:, 0] < 4.55)
        & (pts[:, 0] > -0.4)
    )
    pts = pts[keep]
    u = u[keep]
    v = v[keep]
    # Group disconnected pixels on the ground plane, including separated feet.
    grid = np.zeros((100, 145), np.uint8)
    x, y = ((pts[:, :2] + [0.6, 1.9]) / 0.04).astype(int).T
    grid[y, x] = 1
    kernel = 3 if separate else 6
    count, labels = cv2.connectedComponents(
        cv2.dilate(grid, np.ones((kernel, kernel), np.uint8))
    )
    hits = []
    for i in range(1, count):
        mask = labels[y, x] == i
        if mask.sum() < 15:
            continue
        p = pts[mask]
        h = np.percentile(p[:, 2], 98)
        c = rgb[v[mask], u[mask]].astype(float)
        blue = np.mean((c[:, 2] > c[:, 0] * 1.45) & (c[:, 2] > c[:, 1] * 1.18))
        orange = np.mean((c[:, 0] > c[:, 1] * 1.6) & (c[:, 2] < c[:, 0] * 0.52))
        kind = (
            "PEATON"
            if h > 0.36
            else "CAJA"
            if blue > 0.32
            else "BALON"
            if orange > 0.30
            else "OBJETO"
        )
        green = np.mean((c[:, 1] > c[:, 0] * 1.45) & (c[:, 1] > c[:, 2] * 1.04))
        if h < 0.22 and green > 0.21:
            kind = "RAMPA"
        yellow = np.mean(
            (c[:, 0] > c[:, 2] * 1.45)
            & (c[:, 1] > c[:, 2] * 1.5)
            & (c[:, 1] > c[:, 0] * 0.78)
        )
        if h < 0.34 and yellow > 0.28:
            kind = "CONO"
        offset = {
            "CONO": 0.061,
            "RAMPA": 0.025,
            "CAJA": 0.15,
            "BALON": 0.09,
            "PEATON": 0.07,
            "OBJETO": 0.09,
        }[kind]
        # Feet swing independently. Prefer the hips when visible.
        surface = p[(p[:, 2] > 0.83) & (p[:, 2] < 1.3)] if h > 1.0 else p
        if len(surface) < 5:
            surface = p
        point = np.median(surface[:, :2], 0)
        point += (
            offset
            * (point - origin[:2])
            / max(0.01, np.linalg.norm(point - origin[:2]))
        )
        box = [
            int(u[mask].min()),
            int(v[mask].min()),
            int(np.ptp(u[mask]) + 2),
            int(np.ptp(v[mask]) + 2),
        ]
        hits.append((point, box, kind))
    return hits


class Memory:
    def __init__(self, moving=False):
        self.moving = moving
        self.tracker = Tracks()
        self.labels = {}
        self.fixed = {}

    def update(self, t, hits):
        tracks = self.tracker.update(t, [(x, b) for x, b, _ in hits])
        result = []
        for q in tracks:
            i = q["id"]
            if q["box"]:
                kind = next(k for _, b, k in hits if b == q["box"])
                if (
                    i not in self.labels
                    or kind == "PEATON"
                    or (self.moving and kind == "BALON" and self.labels[i] == "CONO")
                    or (self.labels[i] == "OBJETO" and kind != "OBJETO")
                ):
                    self.labels[i] = kind
            kind = self.labels[i]
            q["kind"] = kind
            if kind in ("CAJA", "RAMPA", "CONO") or (
                kind == "BALON" and not self.moving
            ):
                samples = self.fixed.setdefault(i, [])
                if q["box"]:
                    samples.append(q["xy"])
                q["xy"] = np.median(samples, axis=0)
                q["vel"] = np.zeros(2)
                self.tracker.items[i]["v"] = np.zeros(2)
                self.tracker.items[i]["p"] = q["xy"]
            if self.moving and kind == "BALON" and q["age"] > 1.0:
                continue
            if kind == "PEATON" and q["age"] > 1.4:
                continue
            q["radius"] = {
                "PEATON": 0.325,
                "CAJA": 0.23,
                "CONO": 0.14,
                "RAMPA": 0.37,
                "BALON": 0.125,
                "OBJETO": 0.20,
            }[kind]
            result.append(q)
        return result


class Navigator:
    """Compare swept arcs, yielding and backing up on a verified approach."""

    def __init__(self, hz=5, crossing_guard=False):
        self.crossing_guard = crossing_guard
        self.hold = 0
        self.hz = hz
        self.scale = hz // 5
        self.stuck = 0
        self.back = 0
        self.history = []
        self.retired = False
        self.recoveries = 0

    def plan(self, pos, yaw, tracks, dt=0):
        elapsed = round(dt * self.hz, 3) if dt else 1
        t = np.arange(1, 21) * 0.1
        direction = yaw + RATES[:, None] * t
        paths = pos + (0.012 if self.scale > 1 else 0.018) * np.cumsum(
            np.stack([np.cos(direction), np.sin(direction)], 2), axis=1
        )
        gap = 1.18 - abs(paths[:, :, 1]).max(1)
        yield_now = self.hold > 0
        self.hold = max(0, self.hold - elapsed)
        for q in tracks:
            delta = q["xy"] - pos
            future = q["xy"] + q["vel"] * t[:, None]
            safe = q["radius"] + 0.115
            gap = np.minimum(gap, np.linalg.norm(paths - future, axis=2).min(1) - safe)
            if (
                q["kind"] == "BALON"
                and abs(q["vel"][1]) > 0.10
                and 0 < delta[0] < 0.76
                and np.min(abs(future[:, 1] - pos[1])) < 0.31
            ):
                yield_now = True
            # A stationary duck can still be struck after the two-second arc.
            # Reserve lateral crossing space before entering the ball's lane.
            if self.crossing_guard and q["kind"] == "BALON" and abs(q["vel"][1]) > 0.10:
                eta = -delta[1] / q["vel"][1]
                if 0 < eta < 6 and 0 < delta[0] < 0.60 and abs(q["vel"][0]) < 0.24:
                    yield_now = True
                    # Keep the crossing reserved through brief occlusions.
                    self.hold = max(self.hold, round(self.hz * min(eta + 0.55, 5.5)))
            if q["kind"] == "PEATON" and -0.17 < delta[0] < 0.95:
                if np.min(abs(future[:, 1] - pos[1])) < 0.52 and abs(delta[1]) < 1.17:
                    yield_now = True
        cost = (
            np.linalg.norm(paths[:, -1] - [3.65, 0], axis=1)
            + 0.038 * abs(RATES)
            + 2 * np.maximum(0.135 - gap, 0)
        )
        feasible = gap >= 0.045
        best = (
            int(np.argmin(np.where(feasible, cost, np.inf))) if feasible.any() else -1
        )
        if yield_now:
            best = -1
        if best < 0:
            self.stuck += elapsed
        else:
            self.stuck = 0
        # Only back along recently traversed ground. Veto predicted rear conflicts.
        self.history.append(pos.copy())
        rear = pos - 0.11 * np.array([np.cos(yaw), np.sin(yaw)])
        verified = (
            np.min(
                np.linalg.norm(
                    np.array(self.history[-45 * self.scale :]) - rear, axis=1
                )
            )
            < 0.055
        )
        clear = all(
            np.linalg.norm(q["xy"] + q["vel"] * 0.6 - rear) > q["radius"] + 0.14
            for q in tracks
        )
        if best >= 0 and not self.back:
            self.retired = False
        if (
            self.stuck >= 4 * self.scale
            and not self.back
            and not self.retired
            and verified
            and clear
        ):
            self.retired = True
            self.recoveries += 1
            self.back = 4 * self.scale
            self.stuck = 0
        speed, rate, mode = 0.22, float(RATES[max(0, best)]), "AVANCE"
        if self.back and not clear:
            self.back = 0
        if self.back:
            self.back = max(0, self.back - elapsed)
            best = -1
            speed, rate, mode = -0.135, 0.0, "RETROCESO"
            self.stuck = 0
        elif best < 0:
            speed, rate, mode = 0.0, 0.0, "CEDER PASO"
        return dict(
            pos=pos,
            best=best,
            paths=paths,
            gap=gap,
            cost=cost,
            tracks=tracks,
            speed=speed,
            rate=rate,
            mode=mode,
        )
