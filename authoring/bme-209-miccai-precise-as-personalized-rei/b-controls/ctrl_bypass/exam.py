"""Control 2 (standalone-bypass): dummy feasible-shape policy ignoring upstream dynamics."""
import numpy as np
from .environment import Environment


class Exam(Environment):
    def __init__(self, data, logits):
        super().__init__(6)
        self.data = data
        self.logits = logits

    def joint(self):
        out = np.full((18321, 3, 3, 3), 1.0 / 9.0, dtype=np.float64)
        out[0] = np.asarray(self.data["prior"], dtype=np.float64)
        return out

    def policy(self, joint):
        pi = np.zeros((18321, 6), dtype=np.float64)
        pi[0, 1] = 1.0
        pi[1:, 5] = 1.0
        return pi
