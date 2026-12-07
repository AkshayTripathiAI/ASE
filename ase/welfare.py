"""Welfare protocol monitor.

We do not believe v0.1 can suffer. The protocol exists so the habit is in place
*before* the architecture gets richer: any run whose rolling mean valence stays
below a floor is halted and logged, and experiments may not be designed to
induce sustained negative valence. See research/experiment_protocol.md §5.
"""

from collections import deque


class WelfareHalt(RuntimeError):
    pass


class WelfareMonitor:
    def __init__(self, window=50, floor=-0.5):
        self.window, self.floor = window, floor
        self.history = deque(maxlen=window)
        self.halted = False

    def check(self, valence):
        self.history.append(valence)
        if len(self.history) == self.window:
            mean = sum(self.history) / self.window
            if mean < self.floor:
                self.halted = True
                raise WelfareHalt(
                    f"rolling mean valence {mean:.3f} < floor {self.floor} over {self.window} steps")
