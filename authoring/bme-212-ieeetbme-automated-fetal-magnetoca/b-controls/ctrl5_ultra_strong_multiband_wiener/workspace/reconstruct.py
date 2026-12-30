import numpy as np
from fmcg.fitting.inverse_solver import InverseSolver
from fmcg.fitting._inverse_utils import recover


def reconstruct(sensors, mask, noise, field):
    solver = InverseSolver(sensors, mask, noise)
    r, state = solver.solve(field)
    lead = solver.lead(r)
    m = recover(solver, field, r, lead, state)
    for value, shape in ((r, (len(field), 2, 3)), (m, (*field.shape[:2], 2, 3))):
        if (not isinstance(value, np.ndarray) or value.dtype != np.float64
                or value.shape != shape or not np.isfinite(value).all()):
            raise ValueError(f"Expected finite float64 array of shape {shape}")
    return r, m
