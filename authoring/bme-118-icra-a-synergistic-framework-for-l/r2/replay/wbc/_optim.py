"""Small bound-constrained quadratic solver used by the estimator and controller."""
import numpy as np


def box_quadratic(hessian, gradient, lower, upper, initial):
    """Minimize a positive definite quadratic with simple bounds."""
    x = np.clip(initial, lower, upper)
    at_lower = x <= lower + 1.e-10
    at_upper = x >= upper - 1.e-10
    fixed = upper - lower < 1.e-10
    active = at_lower | at_upper
    for _ in range(45):
        derivative = hessian @ x + gradient
        free = ~active
        step = np.zeros_like(x)
        if free.any():
            step[free] = np.linalg.solve(hessian[np.ix_(free, free)], -derivative[free])
        if np.max(np.abs(step)) < 1.e-9:
            violation = np.where(at_lower, -derivative, derivative)
            violation[~active | fixed] = -np.inf
            release = np.argmax(violation)
            if violation[release] < 1.e-8:
                break
            active[release] = False
            at_lower[release] = at_upper[release] = False
            continue
        travel = np.divide(np.where(step > 0., upper, lower) - x, step,
                           out=np.full_like(x, np.inf), where=np.abs(step) > 1.e-12)
        hit = np.argmin(travel)
        fraction = np.clip(travel[hit], 0., 1.)
        x = np.clip(x + fraction * step, lower, upper)
        if fraction < 1. - 1.e-10:
            active[hit] = True
            at_lower[hit] = step[hit] < 0.
            at_upper[hit] = step[hit] > 0.
    return x
