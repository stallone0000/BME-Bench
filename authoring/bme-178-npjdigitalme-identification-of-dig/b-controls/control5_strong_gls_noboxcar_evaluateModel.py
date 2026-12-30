"""Control 5: super-strong baseline with exact DAE + joint (z, a, b) + exact GLS/MAP
for BOTH per-channel modes AND cross-channel shared motion + Cauchy IRLS,
ONLY omitting explicit paired contiguous boxcar zero-shift detection/estimation.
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


def _profile_modes_and_motion(R, modes, motion, W):
    """Alternating ridge projection for modes (12x3) and motion (24,) given weights W (12x24)."""
    g = np.zeros((12, 3))
    m_vec = np.zeros(24)
    for _ in range(4):
        # Update g_c per channel given m_vec
        R_no_m = R - motion[:, None] * m_vec[None, :]
        for c in range(12):
            wc = W[c]
            Mc = modes[c]
            Mw = Mc * wc[:, None]
            g[c] = np.linalg.solve(Mc.T @ Mw + np.eye(3), Mw.T @ R_no_m[c])
        # Update m_j per gate given g
        R_no_g = R - np.einsum("cjm,cm->cj", modes, g)
        num = np.sum(W * motion[:, None] * R_no_g, axis=0)
        den = 1.0 + np.sum(W * (motion[:, None] ** 2), axis=0)
        m_vec = num / den
    R_net = R - np.einsum("cjm,cm->cj", modes, g) - motion[:, None] * m_vec[None, :]
    return R_net, g, m_vec


def fit(case):
    base = case["base"]
    init = case["init"]
    times = case["time"]
    val = case["value"]
    sig = case["sigma"]
    modes = case["modes"]
    motion = case["motion"]
    valid = np.isfinite(val)
    val_clean = np.where(valid, val, 0.0)

    # Step 1: Coarse clock offset search per instrument at z=0
    p0 = optParams(base, np.zeros(11))
    _, y0 = simulate(p0, init)
    a_init = np.zeros(3)
    grid_a = np.linspace(-2.2, 2.2, 15)
    W0 = valid.astype(np.float64)
    for inst_idx, chs in enumerate(INST_CH):
        best_s = np.inf
        best_a = 0.0
        for a_cand in grid_a:
            score = 0.0
            for c in chs:
                m = valid[c]
                pred = _interp_ch(y0[:, c], times[c, m] + a_cand)
                rc = (val[c, m] - pred) / sig[c]
                Mc = modes[c, m, :]
                gc = np.linalg.solve(Mc.T @ Mc + np.eye(3), Mc.T @ rc)
                rnet = rc - Mc @ gc
                score += float(np.sum(np.log1p((rnet / 2.2) ** 2)))
            if score < best_s:
                best_s = score
                best_a = a_cand
        a_init[inst_idx] = best_a

    # Step 2: Alternating IRLS + joint Gauss-Newton over (z, a, b)
    # profiling BOTH modes and shared motion, using Cauchy IRLS weights (no boxcar shift model)
    W = W0.copy()
    theta = np.concatenate([np.zeros(11), a_init, np.zeros(3)])
    lb = np.concatenate([np.full(11, -0.30), np.full(3, -2.4), np.full(3, -0.6)])
    ub = np.concatenate([np.full(11, 0.30), np.full(3, 2.4), np.full(3, 0.6)])

    for outer in range(3):
        def resid(th):
            z, a, b = th[:11], th[11:14], th[14:17]
            try:
                p = optParams(base, z)
                _, y = simulate(p, init)
            except Exception:
                return np.full(int(valid.sum()) + 60, 1e3)
            R = np.zeros((12, 24))
            for inst_idx, chs in enumerate(INST_CH):
                ai, bi = a[inst_idx], b[inst_idx]
                for c in chs:
                    coords = times[c] + ai + bi * U_DRIFT
                    pred = _interp_ch(y[:, c], coords)
                    R[c] = np.where(valid[c], (val_clean[c] - pred) / sig[c], 0.0)
            R_net, g, m_vec = _profile_modes_and_motion(R, modes, motion, W)
            return np.concatenate([
                (np.sqrt(W) * R_net)[valid],
                g.ravel(),
                m_vec,
            ])

        res = least_squares(
            resid,
            theta,
            bounds=(lb, ub),
            loss="cauchy",
            f_scale=2.0,
            max_nfev=22 if outer < 2 else 28,
            diff_step=1e-3,
            ftol=1e-4,
            xtol=1e-4,
        )
        theta = np.clip(res.x, lb, ub)
        z, a, b = theta[:11], theta[11:14], theta[14:17]
        p = optParams(base, z)
        _, y = simulate(p, init)
        R = np.zeros((12, 24))
        for inst_idx, chs in enumerate(INST_CH):
            ai, bi = a[inst_idx], b[inst_idx]
            for c in chs:
                coords = times[c] + ai + bi * U_DRIFT
                pred = _interp_ch(y[:, c], coords)
                R[c] = np.where(valid[c], (val_clean[c] - pred) / sig[c], 0.0)
        R_net, _, _ = _profile_modes_and_motion(R, modes, motion, W)
        W = np.where(valid, 1.0 / (1.0 + (R_net / 2.0) ** 2), 0.0)

    return np.clip(theta[:11], -0.30, 0.30)
