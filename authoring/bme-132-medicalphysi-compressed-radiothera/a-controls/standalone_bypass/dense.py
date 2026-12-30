"""A separate dense fluence optimizer without the required engine integration."""

import cvxpy as cp
import numpy as np


def standalone(c, A):
    u = c["rx"] / c["fractions"]
    x = cp.Variable(A.shape[1], nonneg=True)
    d = A @ x / u
    target = d[c["region"] == 0]
    constraints = [x <= c["cap"], d <= c["max_gy"][c["region"]] / c["rx"]]
    for region, lim in enumerate(c["mean_gy"], 1):
        vol = c["cc"] * (c["region"] == region)
        constraints.append(vol @ d <= vol.sum() * lim / c["rx"])
    objective = cp.sum_squares(target - 1) + 0.01 * cp.sum_squares(d) + 0.02 * cp.sum_squares(x)
    cp.Problem(cp.Minimize(objective), constraints).solve(solver="CLARABEL")
    return x.value
