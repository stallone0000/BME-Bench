"""Control 4: strong-competent-baseline.

Full accurate DAE + joint nonlinear least squares over:
  - 11 biophysical parameters z in [-0.30, 0.30]
  - 3 instrument clock offsets a in [-2.4, 2.4] and drifts b in [-0.6, 0.6]
  - 3 per-channel calibration modes (exact ridge/MAP projection per channel)
  - Cauchy robust IRLS downweighting against impulses and zero shifts
BUT omits explicit cross-channel shared motion coupling and paired contiguous boxcar
shift detection/estimation.
"""
import numpy as np
from scipy.optimize import least_squares
from engine import MODS, optParams, simulate

U_DRIFT = 2.0 * np.arange(24, dtype=np.float64) / 23.0 - 1.0
INST_CH = ((0, 1, 2, 3, 4, 5), (6, 7), (8, 9, 10, 11))


def _interp_ch(y_col, coords):
    idx = np.clip(coords - 1.0, 0.0, 95.0)
    lo = np.floor(idx).astype(np.int64)
    hi = np.ceil(idx).astype(np.int64)
    w = idx - lo
    return (1.0 - w) * y_col[lo] + w * y_col[hi]


def _profile_modes_weighted(r_c, M_c, w_c):
    """Weighted ridge projection of per-channel residual r_c onto M_c with N(0, I_3) prior."""
    # min_g ||sqrt(w) * (r - M g)||^2 + ||g||^2
    Mw = M_c * w_c[:, None]
    A = M_c.T @ Mw + np.eye(3)
    b = Mw.T @ r_c
    g = np.linalg.solve(A, b)
    return r_c - M_c @ g, g


def fit(case):
    base = case["base"]
    init = case["init"]
    times = case["time"]
    val = case["value"]
    sig = case["sigma"]
    modes = case["modes"]
    valid = np.isfinite(val)

    # Step 1: Coarse grid search for each instrument's clock offset a_i at z=0
    p0 = optParams(base, np.zeros(11))
    _, y0 = simulate(p0, init)
    a_init = np.zeros(3)
    grid_a = np.linspace(-2.2, 2.2, 15)
    for inst_idx, chs in enumerate(INST_CH):
        best_score = np.inf
        best_a = 0.0
        for a_cand in grid_a:
            score = 0.0
            for c in chs:
                m = valid[c]
                pred = _interp_ch(y0[:, c], times[c, m] + a_cand)
                rc = (val[c, m] - pred) / sig[c]
                rc_proj, _ = _profile_modes_weighted(rc, modes[c, m, :], np.ones(m.sum()))
                # Cauchy score
                score += float(np.sum(np.log1p((rc_proj / 2.5) ** 2)))
            if score < best_score:
                best_score = score
                best_a = a_cand
        a_init[inst_idx] = best_a

    # Step 2: Alternating IRLS + Gauss-Newton over theta = [z (11), a (3), b (3)]
    # with per-channel mode profiling (ignoring shared motion & paired boxcar shift).
    weights = np.where(valid, 1.0, 0.0)
    theta = np.concatenate([np.zeros(11), a_init, np.zeros(3)])
    lb = np.concatenate([np.full(11, -0.30), np.full(3, -2.4), np.full(3, -0.6)])
    ub = np.concatenate([np.full(11, 0.30), np.full(3, 2.4), np.full(3, 0.6)])

    for outer in range(3):
        def resid(th):
            z = th[:11]
            a = th[11:14]
            b = th[14:17]
            try:
                p = optParams(base, z)
                _, y = simulate(p, init)
            except Exception:
                return np.full(int(valid.sum()) + 36, 1e3)
            out_r = []
            out_g = []
            for inst_idx, chs in enumerate(INST_CH):
                ai, bi = a[inst_idx], b[inst_idx]
                for c in chs:
                    m = valid[c]
                    coords = times[c, m] + ai + bi * U_DRIFT[m]
                    pred = _interp_ch(y[:, c], coords)
                    rc = (val[c, m] - pred) / sig[c]
                    wc = weights[c, m]
                    rc_net, gc = _profile_modes_weighted(rc, modes[c, m, :], wc)
                    out_r.append(np.sqrt(wc) * rc_net)
                    out_g.append(gc)
            return np.concatenate(out_r + out_g)

        res = least_squares(
            resid,
            theta,
            bounds=(lb, ub),
            loss="cauchy",
            f_scale=2.2,
            max_nfev=22 if outer < 2 else 28,
            diff_step=1e-3,
            ftol=1e-4,
            xtol=1e-4,
        )
        theta = np.clip(res.x, lb, ub)

        # Update Cauchy IRLS weights from current mode-profiled residuals
        z = theta[:11]
        a = theta[11:14]
        b = theta[14:17]
        p = optParams(base, z)
        _, y = simulate(p, init)
        for inst_idx, chs in enumerate(INST_CH):
            ai, bi = a[inst_idx], b[inst_idx]
            for c in chs:
                m = valid[c]
                coords = times[c, m] + ai + bi * U_DRIFT[m]
                pred = _interp_ch(y[:, c], coords)
                rc = (val[c, m] - pred) / sig[c]
                rc_net, _ = _profile_modes_weighted(rc, modes[c, m, :], weights[c, m])
                scale = 2.2
                weights[c, m] = 1.0 / (1.0 + (rc_net / scale) ** 2)

    return np.clip(theta[:11], -0.30, 0.30)
