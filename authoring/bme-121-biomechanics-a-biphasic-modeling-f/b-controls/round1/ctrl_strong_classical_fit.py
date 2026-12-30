"""Control 5b: Strong competent classical 11-parameter baseline (IRLS/Huber + constant-T clock + assay fit + L2 mesh transfer)."""
import math
import numpy as np
from scipy.optimize import least_squares
import wall

LO7 = np.array([140.0, 6.0, 0.8, 3.0, 0.025, 0.30, 0.0013], dtype=float)
HI7 = np.array([280.0, 22.0, 3.0, 7.5, 0.15, 0.52, 0.005], dtype=float)
OBS_HOLDS = [0, 2, 4, 5, 7, 9, 11, 13]


def solve_binding_region(V, F, M, B, H, k, D, g):
    alpha = k * D
    S = V + F
    R_rhs = M + F * g
    U = H - B
    if R_rhs <= 0.0:
        return 0.0, 0.0, 0.0, B
    A_q = S * alpha
    B_q = S + alpha * (U - R_rhs)
    sq = math.sqrt(B_q * B_q + 4.0 * A_q * R_rhs)
    c = (2.0 * R_rhs) / (B_q + sq) if B_q >= 0.0 else (-B_q + sq) / (2.0 * A_q)
    dB = U * (alpha * c) / (1.0 + alpha * c)
    return c, dB, V * c, B + dB


def run_assay(case, m11, lag, alpha, off0, off1):
    n = int(case["n"])
    a0, b0 = float(case["a0"]), float(case["b0"])
    C0, K0, beta0, gamma0, s0, phi0, k0, mode, kI, kO, chi = m11
    A_ref = math.pi * (b0 * b0 - a0 * a0)
    H = 0.12 * A_ref
    R_mid = math.sqrt(0.5 * (a0 * a0 + b0 * b0))
    MI = MO = BI = BO = 0.0
    y = np.zeros(2, dtype=float)
    out = []
    pulses = case["pulses"]
    for j, (P, D, _) in enumerate(pulses):
        g_in = pulses[j - lag][2] if (j - lag) >= 0 else 0.0
        fI, fO = BI / H, BO / H
        z = 0.5 * (fI + fO)
        m8 = [C0 * (1.0 + 0.55 * z), K0 * (1.0 + 0.90 * z), beta0, gamma0,
              s0 + 0.06 * (fI - fO), phi0, k0 * math.exp(-chi * z), mode]
        st = wall.sweep(case, m8, [P / 3.0, 2.0 * P / 3.0, P])[-1]
        u = st[:n + 1]
        q, a, b = float(st[n + 1]), float(st[n + 2]), float(st[n + 3])
        Q = -2.0 * math.pi * q
        r_nodes = a + np.arange(n + 1, dtype=float) * ((b - a) / n)
        R_nodes = r_nodes - u
        w = float(np.interp(R_mid, R_nodes, r_nodes))
        VI = math.pi * (w * w - a * a) - 0.5 * (1.0 - phi0) * A_ref
        VO = math.pi * (b * b - w * w) - 0.5 * (1.0 - phi0) * A_ref
        F = Q * D
        cI, _, MI, BI = solve_binding_region(VI, F, MI, BI, H, kI, D, g_in)
        cO, _, MO, BO = solve_binding_region(VO, F, MO, BO, H, kO, D, cI)
        raw = np.array([math.log(Q), cO], dtype=float)
        y = alpha * y + (1.0 - alpha) * raw
        if j in OBS_HOLDS:
            out.append([y[0] + off0, y[1] + off1])
    return np.asarray(out, dtype=float)


def identify(case):
    n = int(case["n"])
    a0, b0 = float(case["a0"]), float(case["b0"])
    pressures = np.asarray(case["pressure"], dtype=float)
    sigma = np.asarray(case["sigma"], dtype=float)
    readings = case["readings"]

    if len(pressures) < 4:
        return [180.0, 14.0, 1.8, 5.0, 0.08, 0.40, 0.0028, 0.0, 0.012, 0.012, 1.2]

    # Stage 1: Competent classical Huber/Cauchy fit with optical drift (d, e) + constant-frequency sinusoid (B=0)
    # Uses observed gauge pressure directly (typical classical approximation) without combinatorial 4-row mask + chirp B.
    j_arr = np.arange(len(pressures), dtype=float)
    t_arr = j_arr / 7.0 - 1.0

    best_cal = (float("inf"), None)
    lb1 = np.concatenate([LO7, [-0.012, -0.010, 5.0], [-1.5] * 10])
    ub1 = np.concatenate([HI7, [0.012, 0.010, 11.0], [1.5] * 10])
    x0_1 = np.concatenate([[200.0, 13.0, 1.8, 5.2, 0.08, 0.41, 0.0028], [0.0, 0.0, 7.5], [0.0] * 10])

    for mode in (0.0, 1.0):
        def cal_res(th):
            m8 = np.append(th[:7], mode)
            d_d, e_d, T_c = th[7], th[8], th[9]
            ac = th[10:15]
            bs = th[15:20]
            ang = 2.0 * math.pi * j_arr / T_c
            cs, sn = np.cos(ang), np.sin(ang)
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
                        interf = (ac[k] * cs[j] + bs[k] * sn[j]) * sigma[k]
                        out.append((pred[k] + interf - obs) / sigma[k])
            return np.asarray(out, dtype=float)

        sol = least_squares(cal_res, x0_1, bounds=(lb1, ub1), loss="cauchy", f_scale=2.0, max_nfev=45)
        if sol.cost < best_cal[0]:
            best_cal = (sol.cost, (sol.x[:7], mode))

    m7_hat, mode_hat = best_cal[1]

    # Stage 2: Competent Huber/Cauchy assay fit over L in {0, 1} (without exact 2-row outlier mask search)
    det_obs = np.asarray(case["detector"], dtype=float)
    lb2 = np.array([0.003, 0.003, 0.65, 0.14, -0.006, -0.006], dtype=float)
    ub2 = np.array([0.028, 0.028, 1.70, 0.47, 0.006, 0.006], dtype=float)
    x0_2 = np.array([0.014, 0.014, 1.15, 0.30, 0.0, 0.0], dtype=float)
    best_ass = (float("inf"), [0.012, 0.012, 1.2])
    for lag in (0, 1):
        def ass_res(th):
            m11 = list(m7_hat) + [mode_hat, th[0], th[1], th[2]]
            try:
                pred = run_assay(case, m11, lag, th[3], th[4], th[5])
            except Exception:
                return np.full(16, 1e2)
            return (pred - det_obs).ravel()

        sol2 = least_squares(ass_res, x0_2, bounds=(lb2, ub2), loss="cauchy", f_scale=0.003, max_nfev=40)
        if sol2.cost < best_ass[0]:
            best_ass = (sol2.cost, list(sol2.x[:3]))

    return list(m7_hat) + [mode_hat] + best_ass[1]
