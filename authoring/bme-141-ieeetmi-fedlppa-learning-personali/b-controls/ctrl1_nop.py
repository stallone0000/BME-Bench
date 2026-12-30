"""Control 1: untouched starter nop decoder."""
import numpy as np


def calibrate(case):
    return np.ones_like(case["local"])


def refine(case, gates):
    return np.zeros_like(case["base"])
