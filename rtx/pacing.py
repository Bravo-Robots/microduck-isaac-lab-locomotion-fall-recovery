"""Synchronize interactive Kit time to the viewer without skipping PhysX ticks."""


class Pacer:
    def __init__(self):
        self.last = None
        self.credit = 0.0

    def advance(self, now):
        previous, self.last = self.last, now
        if previous is None:
            return 0
        dt = now - previous
        # First exposure, a paused window or a stall must never cause a leap.
        if dt > 0.30:
            self.credit = 0
            return 5
        self.credit += 100 * dt
        steps = min(15, max(5, round(self.credit)))
        self.credit = min(5.0, max(-1.0, self.credit - steps))
        return steps
