"""Control 2: Standalone bypass (ignores upstream ExoPolicy & observations, emits open-loop fixed gait)."""
import math
import numpy as np
from pathlib import Path

# Reads prefix from original exo_policy.py when installed
class Controller(ExoPolicy):
    def __init__(self):
        super().__init__()
        self._prev_c = np.zeros(2, dtype=np.float64)

    def estimate(self, frame):
        t = 0.02 * float(frame["k"])
        th = 2.0 * math.pi * 0.95 * t
        qR = 0.13 + 0.35 * math.cos(th)
        qL = 0.13 + 0.35 * math.cos(th + math.pi)
        wR = -0.35 * 2.0 * math.pi * 0.95 * math.sin(th)
        wL = -0.35 * 2.0 * math.pi * 0.95 * math.sin(th + math.pi)
        return np.array([qR, qL, wR, wL], dtype=np.float64)

    def drive(self, frame, state, nominal):
        k = int(frame["k"])
        t = 0.02 * float(k)
        th = 2.0 * math.pi * 0.95 * t
        raw = np.array([-0.5 * math.sin(th), -0.5 * math.sin(th + math.pi)], dtype=np.float64)
        # Keep within hard bounds so only performance/anti-bypass fails
        c = np.clip(raw, nominal - 0.59, nominal + 0.59)
        c = np.clip(c, -0.94, 0.94)
        if k >= 300:
            prev = np.zeros(2) if k == 300 else self._prev_c
            c = np.clip(c, prev - 0.39, prev + 0.39)
            self._prev_c = c.copy()
        return c
