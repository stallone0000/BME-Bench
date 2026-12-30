"""Control 4: Round-0 winning strategy (mechanical-only exact identification + mechanical-only mesh transfer, 8-vector)."""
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
        return [180.0, 14.0, 1.8, 5.0, 0.08, 0.40, 0.0028, 0.0]

    # Round-0 style: mechanical fit with optical drift (d, e) + robust outlier rejection,
    # then untreated mechanical 2n -> n transfer, returning 8 mechanical parameters (nominal binding).
    j_arr = np.arange(len(pressures), dtype=float)
    t_arr = j_arr / 7.0 - 1.0

    best_cost = float("inf")
    best_mech = None
    x0 = np.array([200.0, 13.0, 1.8, 5.2, 0.08, 0.41, 0.0028, 0.0, 0.0], dtype=float)
    lb = np.append(LO, [-0.012, -0.010])
    ub = np.append(HI, [0.012, 0.010])

    for mode in (0.0, 1.0):
        def res_fn(th):
            m8 = np.append(th[:7], mode)
            d_d, e_d = th[7], th[8]
            out = []
            for j, P in enumerate(pressures):
                try:
                    st = wall.sweep(case, m8, [P / 3.0, 2.0 * P / 3.0, P])[-1]
                except Exception:
                    return np.full(len(pressures) * 5, 1e3)
                u = st[:n + 1]
                q, a, b = st[n + 1], st[n + 2], st[n + 3]
                Q = -2.0 * math.pi * q
                pred = [
                    math.log(a / a0) + d_d + e_d * t_arr[j],
                    math.log((b - a) / (b0 - a0)) + d_d + e_d * t_arr[j],
                    math.log(Q),
                    (u[n // 2] - 0.5 * (u[0] + u[n])) / (b - a),
                    st[n + 4],
                ]
                for k in range(5):
                    obs = readings[j][k]
                    if obs is not None:
                        out.append((pred[k] - obs) / sigma[k])
            return np.asarray(out, dtype=float)

        sol = least_squares(res_fn, x0, bounds=(lb, ub), loss="cauchy", f_scale=2.5, max_nfev=45)
        if sol.cost < best_cost:
            best_cost = sol.cost
            best_mech = (sol.x[:7], mode)

    m7, mode = best_mech
    # Return mechanical-only 8-vector (CONTRACT allows 8-vector -> selects nominal binding 0.012, 0.012, 1.2)
    return list(m7) + [mode]
