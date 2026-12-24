"""Balanced validation is independent of this training-only schedule."""

import numpy as np


def assignments(n, focused):
    if n % 128 or (focused and n != 1536):
        raise ValueError("Invalid training population size")
    idx = np.arange(n)
    group = idx % 4
    candidate = idx // 4 % 32
    if focused:
        # Keep the original 8 replicas per candidate and add 16 for 2/-15.
        group[1024:] = 3
        candidate[1024:] = idx[1024:] % 32
    return group, candidate


def support_score(trace, start):
    """Measure sliding per loaded sample, excluding airborne feet."""
    v = trace[round(start * 50) :]
    loaded = v[:, 5:7] > 0.15
    slide = (v[:, 9:11] > 0.03) & loaded
    if not loaded.any():
        return 0.0
    sustained = np.lib.stride_tricks.sliding_window_view(slide, 5, axis=0).all(-1).any()
    return float(
        1
        - slide.sum() / loaded.sum()
        + 2 * int(not sustained)
        + 4 * int(not slide.any())
    )


def profiles(rows, width=38):
    """Expand legacy profiles only when mixed with adaptive profiles."""
    lengths = {len(row) for row in rows}
    width = max(width, max(lengths))
    if not lengths <= {30, 38, 46}:
        raise ValueError("Expected 30, 38 or 46 parameters per profile")
    return np.array([list(row) + [0.0] * (width - len(row)) for row in rows])


def slip_cost(trace, start):
    """Separate impact and cruise peaks and measure sustained slip on each foot."""
    v = trace[round(start * 50) :]
    speed = np.where(v[:, 5:7] > 0.15, v[:, 9:11], 0.0)
    excess = np.maximum(speed - 0.03, 0.0)
    peak = np.log1p(excess.max(1) / 0.03)
    sustained = (
        np.lib.stride_tricks.sliding_window_view(excess > 0, 5, axis=0).all(-1).any()
    )
    return float(
        0.45 * peak[:15].max()
        + 0.65 * peak[15:].max()
        + 3 * peak.mean()
        + 1.5 * sustained
    )


def diverse_order(stats, clean_walks):
    """Keep the success leader and reserve a parent for clean walking."""
    order = np.argsort(-(stats @ [15, 1, 1]), axis=0, kind="stable")
    for k in range(order.shape[1]):
        best = stats[order[0, k], k, 0]
        if best == 0:
            continue
        # A low-slip specialist can cross a plateau without winning on count.
        eligible = stats[:, k, 0] >= 0.65 * best
        quality = np.where(
            eligible, clean_walks[:, k] / np.maximum(1, stats[:, k, 0]), -np.inf
        )
        idx = int(np.argmax(quality))
        if quality[idx] <= quality[order[0, k]]:
            continue
        rank = int(np.flatnonzero(order[:, k] == idx)[0])
        order[2 : rank + 1, k] = order[1:rank, k].copy()
        order[1, k] = idx
    return order
