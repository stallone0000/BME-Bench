"""Longitudinal extension of the drift aggregation service."""
from .stats import standardize, apply_weights, w_avg
import numpy as np

# --- extension ---
class Monitor:
    def __init__(self, atlas, labels, stats, wards):
        self.wards = wards

    def step(self, evidence):
        return np.tile([1., 0, 0, 0, 0, 0, 0, 0., 1.], (self.wards, 1))
