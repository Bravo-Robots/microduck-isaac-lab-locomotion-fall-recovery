"""Free-base stride in radians. Only the fourteen revolute drives receive targets."""

import numpy as np


class Stride:
    def __init__(self, cycle):
        self.cycle = cycle
        self.phase = self.gain = self.steer = 0.0

    def step(self, speed, rate):
        # Blend over 200 ms to transfer weight rather than snapping to neutral.
        self.gain += np.clip(float(bool(speed)) - self.gain, -0.10, 0.10)
        self.steer += np.clip(rate - self.steer, -0.12, 0.12)
        i = int(self.phase) % len(self.cycle)
        q = self.cycle[i].copy()
        # Stance foot rotates opposite the commanded turn. Hip axes point down.
        offset = (self.steer - 0.105) * 0.10 * np.cos(i * np.pi / 8 + 0.4)
        q[0] += offset
        q[9] -= offset
        if self.gain:
            self.phase += -1 if speed < 0 else 1
        return q * self.gain
