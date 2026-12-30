"""Patient-specific parameter fitting entry point."""
import numpy as np
from engine import MODS, optParams, simulate

def evaluateModel(case, z):
    params = optParams(case['base'], z)
    return simulate(params, case['init'])[1]

def fit(case):
    # TODO identify the modifiers from this recording.
    return np.zeros(len(MODS))
