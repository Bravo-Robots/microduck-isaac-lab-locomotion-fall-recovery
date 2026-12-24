"""Monocular detection from RGB, calibrated optical pose and known pad dimensions."""

import cv2
import numpy as np


def detect(rgb, origin, rotation, radius):
    """Fit the lower circular seam to camera rays on the 38 mm plane.

    Adjacent orange objects often merge in the image. Their floor seams
    remain separate even when their silhouettes overlap.
    """
    h, w = rgb.shape[:2]
    f = w / 2
    r, g, b = rgb.astype(np.float32).transpose(2, 0, 1)
    orange = (r > 42) & (g < r * 0.49) & (b < r * 0.26) & (g > r * 0.09)
    dark = (r < 55) & (b > r * 1.25) & (g > r * 1.1)
    edge = orange[:-3] & (dark[1:-2] | dark[2:-1] | dark[3:])
    mask = cv2.dilate(edge.astype("uint8"), np.ones((3, 3), np.uint8))
    count, labels, stats, _ = cv2.connectedComponentsWithStats(mask)
    out = []
    for i in range(1, count):
        x, y, bw, bh, _ = map(int, stats[i])
        if bw < 10 or x <= 0 or x + bw >= w:
            continue
        v, u = np.where(edge & (labels == i))
        if len(u) < 8:
            continue
        # Use the last orange pixel in each column, at the subpixel boundary.
        xs, idx = np.unique(u[::-1], return_index=True)
        if len(xs) < 8:
            continue
        vs = v[::-1][idx] + 1
        rays = (
            np.c_[(xs + 0.5 - w / 2) / f, (h / 2 - vs) / f, -np.ones(len(xs))]
            @ rotation.T
        )
        if rays[:, 2].max() >= -0.04:
            continue
        points = origin[:2] + rays[:, :2] * ((0.038 - origin[2]) / rays[:, 2])[:, None]
        angles = np.unwrap(np.arctan2(rays[:, 1], rays[:, 0]))
        bearing = (angles.max() + angles.min()) / 2
        dist = np.percentile(np.linalg.norm(points - origin[:2], axis=1), 20) + radius
        if not 0.25 < dist < 2.45:
            continue
        ratio = np.ptp(angles) / (2 * np.arcsin(radius / dist))
        if not 0.58 < ratio < 1.17:
            continue
        center = origin[:2] + dist * np.array([np.cos(bearing), np.sin(bearing)])
        # Reject nearby furniture by demanding a substantial orange column above the seam.
        pix = (np.r_[center, 0.244] - origin) @ rotation
        top = int(h / 2 + f * pix[1] / pix[2])
        if top < 0 or y - top < 7:
            continue
        if orange[top:y, x : x + bw].mean() < 0.43:
            continue
        out.append((center, [x, top, bw, y + bh - top], float(dist)))
    return out


class Memory:
    """Static landmark tracks, updated only from measured images."""

    def __init__(self):
        self.tracks = []
        self.version = 0

    def observe(self, detections):
        visible = []
        for center, box, distance in sorted(detections, key=lambda v: v[2]):
            distances = [np.linalg.norm(t["xy"] - center) for t in self.tracks]
            if not distances or min(distances) > 0.22:
                self.tracks.append(dict(xy=center.copy(), samples=[], anchor=None))
                index = len(self.tracks) - 1
            else:
                index = int(np.argmin(distances))
            t = self.tracks[index]
            t["samples"].append(center)
            t["xy"] = np.median(t["samples"][-8:], axis=0)
            if len(t["samples"]) >= 2 and (
                t["anchor"] is None or np.linalg.norm(t["anchor"] - t["xy"]) > 0.025
            ):
                t["anchor"] = t["xy"].copy()
                self.version += 1
            visible.append(
                dict(
                    id=index + 1,
                    box=box,
                    distance=distance,
                    confirmed=t["anchor"] is not None,
                )
            )
        return visible

    def landmarks(self):
        return [
            dict(id=i + 1, xy=t["anchor"].tolist())
            for i, t in enumerate(self.tracks)
            if t["anchor"] is not None
        ]
