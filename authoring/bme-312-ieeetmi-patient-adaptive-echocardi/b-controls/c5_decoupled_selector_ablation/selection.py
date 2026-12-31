"""Control 5 (decoupled-selector-ablation): static uniform line selector."""
import numpy as np


class Selector:
    def __init__(self, width, n_actions):
        self.width = width
        self.n_actions = n_actions

    def sample(self, particles, entropy, current_lines, seed):
        return np.arange(self.n_actions, dtype=np.int64) * 8 + 4
