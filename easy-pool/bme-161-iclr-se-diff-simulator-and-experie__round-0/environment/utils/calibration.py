"""Calibration of a paced twelve-lead source."""
import numpy as np


def fit(data):
    # Nominal instrument settings, no individual calibration.
    return (data["center"].copy(), np.zeros(5), data["width"].copy(),
            np.zeros((8, 5)), np.zeros((8, 5)))
