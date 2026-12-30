"""Control 3: Decoupled/naive mechanical Huber fit ignoring clock, drift, assay, and mesh transfer."""
import math
import numpy as np
from scipy.optimize import least_squares
import wall

LO = np.array([140.0, 6.0, 0.8, 3.0, 0.025, 0.30, 0.0013], dtype=float)
HI = np.array([280.0, 22.0, 3.0, 7.5, 0.15, 0.52, 0.005], dtype=float)


def identify(case):
    n = int(case["n"])
    a0 = float(case["a0"])
    b0 = float(case["b0"])
    pressures = np.asarray(case["pressure"], dtype=float)
    sigma = np.asarray(case["sigma"], dtype=float)
    readings = case["readings"]

    if len(pressures) < 4:
        return [180.0, 14.0, 1.8, 5.0, 0.08, 0.40, 0.0028, 0.0, 0.012, 0.012, 1.2]

    best_cost = float("inf")
    best_m = None
    x0 = np.array([200.0, 13.0, 1.8, 5.2, 0.08, 0.41, 0.0028], dtype=float)

    for mode in (0.0, 1.0):
        def res_fn(x):
            m8 = np.append(x, mode)
            out = []
            for j, P in enumerate(pressures):
                try:
                    st = wall.sweep(case, m8, [P / 3.0, 2.0 * P / 3.0, P])[-1]
                except Exception:
                    return np.full(len(pressures) * 5, 1e3)
                u = st[:n + 1]
                q = st[n + 1]
                a = st[n + 2]
                b = st[n + 3]
                Q = -2.0 * math.pi * q
                pred = [
                    math.log(a / a0),
                    math.log((b - a) / (b0 - a0)),
                    math.log(Q),
                    (u[n // 2] - 0.5 * (u[0] + u[n])) / (b - a),
                    st[n + 4],
                ]
                for k in range(5):
                    obs = readings[j][k]
                    if obs is not None:
                        out.append((pred[k] - obs) / sigma[k])
            return np.asarray(out, dtype=float)

        sol = least_squares(res_fn, x0, bounds=(LO, HI), loss="soft_l1", f_scale=2.0, max_nfev=35)
        if sol.cost < best_cost:
            best_cost = sol.cost
            best_m = list(sol.x) + [mode]
    return best_m
