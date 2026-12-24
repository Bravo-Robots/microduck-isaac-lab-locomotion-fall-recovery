"""One rolling launch per ball. No corrections after release."""

import numpy as np


def sample(seed):
    rng = np.random.default_rng(seed)
    for x, delay, sign in [(1.04, 0.3, 1), (2.34, 9.6, -1), (3.60, 24.5, 1)]:
        yield (
            float(x + rng.uniform(-0.045, 0.045)),
            float(delay + rng.uniform(-0.2, 0.2) * (1 if delay < 1 else 6)),
            float(rng.uniform(-0.014, 0.014)),
            float(sign * rng.uniform(0.30, 0.44)),
        )
