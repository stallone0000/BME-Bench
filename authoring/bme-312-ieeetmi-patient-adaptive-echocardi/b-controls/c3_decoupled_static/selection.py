import numpy as np


class Selector:
    """Static comb selector ignoring moving interfaces and refresh sweeping."""

    def __init__(self, width, n_actions):
        self.width = width
        self.n_actions = n_actions

    def sample(self, particles, entropy, current_lines, seed):
        return np.array([4, 12, 20, 28, 36, 44, 52, 60, 68, 76, 84, 92], dtype=np.int64)
