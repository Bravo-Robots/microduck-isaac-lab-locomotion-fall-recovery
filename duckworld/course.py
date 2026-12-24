"""Generate repeatable course variants and a coarse route through clear lanes."""

import numpy as np

from .arena import GOAL, POSTS, RADIUS


def layout(seed):
    posts = POSTS.copy()
    if seed:
        posts[:, 1] += np.random.default_rng(seed).uniform(-0.18, 0.18, len(posts))
    return posts


def guide(posts, start=(0.0, 0.0)):
    """Dynamic programming over a lateral lattice, with a swept segment clearance check."""
    ys = np.arange(-1.0, 1.001, 0.05)
    grid = np.arange(min(start[0], GOAL[0] - 0.01), GOAL[0], 0.25)
    grid = np.append(grid, GOAL[0])
    # Each edge spans 25 cm. Check six points, so spacing is under 7 cm.
    costs = np.where(np.arange(len(ys)) == np.argmin(abs(ys - start[1])), 0.0, np.inf)
    parents = []
    for a, b in zip(grid, grid[1:]):
        dy = ys[None, :] - ys[:, None]
        clearance = np.full(dy.shape, np.inf)
        for t in np.linspace(0, 1, 6):
            dx = a + (b - a) * t - posts[:, 0]
            y = ys[:, None] + t * dy
            clearance = np.minimum(
                clearance, np.sqrt((dx**2 + (y[:, :, None] - posts[:, 1]) ** 2).min(2))
            )
        edge = (
            dy**2 + 0.005 * ys[None, :] ** 2 + 3 * np.maximum(0.46 - clearance, 0) ** 2
        )
        edge[(clearance < RADIUS + 0.20) | (abs(dy) > 0.251)] = np.inf
        score = costs[:, None] + edge
        costs = score.min(0)
        parents.append(score.argmin(0))
    j = int(np.argmin(abs(ys)))
    if not np.isfinite(costs[j]):
        return None
    route = [ys[j]]
    for parent in reversed(parents):
        j = parent[j]
        route.append(ys[j])
    return np.c_[grid, route[::-1]]
