"""Standalone small-angle controller using a static least squares calibration."""
import numpy as np


class Controller:
    def __init__(self, stroke, position, orientation):
        data = np.concatenate([position, 250*orientation], -1)
        self.inverse = np.linalg.pinv(np.linalg.lstsq(stroke, data, rcond=1e-5)[0])

    def command(self, pose, goal):
        delta = (goal-pose)*np.array([1., 1., 1., 250., 250., 250.])
        raw = (delta @ self.inverse).reshape(-1, 3)*7.
        raw -= raw.mean(1, keepdims=True)
        return raw.flatten() / max(1., abs(raw).max()/10)
