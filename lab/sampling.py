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
