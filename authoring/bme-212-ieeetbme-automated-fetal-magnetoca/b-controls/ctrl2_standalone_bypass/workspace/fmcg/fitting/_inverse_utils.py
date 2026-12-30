import numpy as np


def recover(solver, field, r, lead, state):
    return np.zeros((*field.shape[:2], 2, 3), dtype=np.float64)
