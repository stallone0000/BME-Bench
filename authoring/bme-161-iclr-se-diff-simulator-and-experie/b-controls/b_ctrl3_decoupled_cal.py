"""Control 3: Decoupled / static / naive calibration.

Ignores limb permutations, ignores WCT bias, uses nominal timing/widths and dial pole,
uses unwhitened OLS for amplitudes, and holds previous amplitudes on missing chest leads
without correlated state-space Kalman propagation.
"""
import numpy as np
from scipy.signal import lfilter
from utils.plant import FS, M


def _detrend(arr):
    t = np.linspace(-1.0, 1.0, arr.shape[-1], dtype=np.float64)
    B = np.column_stack([np.ones(arr.shape[-1]), t])
    Q, _ = np.linalg.qr(B)
    return arr - (arr @ Q) @ Q.T


def _basis_for_timing(c, d, w, u, phase, p, hp):
    # Compute filtered clean wave basis for each landmark k=0..4 -> shape (10, 5, 300)
    offset = phase[:, :-1, None] - c - u[:, None, None] * d
    delta = (offset + np.pi) % (2.0 * np.pi) - np.pi
    force = -delta * np.exp(-0.5 * (delta / w) ** 2)  # (10, 299, 5)
    pad = np.pad(force.transpose(0, 2, 1), ((0, 0), (0, 0), (1, 0)))  # (10, 5, 300)
    V = lfilter([1.0 / FS], [1.0, -(1.0 - 1.0 / FS)], pad, axis=-1)
    L = lfilter([1.0 - p], [1.0, -p], V, axis=-1)
    H = lfilter([1.0, -1.0], [1.0, -hp], L, axis=-1)
    return _detrend(H)


def fit(data):
    c = data["center"].copy()
    d = np.zeros(5, dtype=np.float64)
    w = np.clip(data["width"].copy(), 0.035, 0.50)
    u = data["u"]
    phase = data["phase"]
    y = data["y"]
    p = float(data["dial"])
    hp = float(data["hp"])

    H = _basis_for_timing(c, d, w, u, phase, p, hp)  # (10, 5, 300)
    # Build design for A and B per independent lead (ignoring permutation & bias)
    prev = data["previous"]
    A = np.zeros((8, 5), dtype=np.float64) if prev is None else prev[3].copy()
    B = np.zeros((8, 5), dtype=np.float64) if prev is None else prev[4].copy()

    # Map independent leads directly to observed leads [0, 1, 6, 7, 8, 9, 10, 11]
    obs_idx = [0, 1, 6, 7, 8, 9, 10, 11]
    for s_idx, ch in enumerate(obs_idx):
        valid = np.all(np.isfinite(y[:, ch, :]), axis=-1)
        if np.sum(valid) < 2:
            continue
        yv = _detrend(y[valid, ch, :]).reshape(-1)
        Hv = H[valid]  # (nv, 5, 300)
        uv = u[valid]
        X_A = Hv.transpose(0, 2, 1).reshape(-1, 5)
        X_B = (Hv * uv[:, None, None]).transpose(0, 2, 1).reshape(-1, 5)
        X = np.hstack([X_A, X_B])
        # Ridge regression toward previous if available
        lam = 1e-4
        prior = np.concatenate([A[s_idx], B[s_idx]]) if prev is not None else np.zeros(10)
        rhs = X.T @ yv + lam * prior
        theta = np.linalg.solve(X.T @ X + lam * np.eye(10), rhs)
        A[s_idx] = theta[:5]
        B[s_idx] = theta[5:]

    # Enforce hard amplitude limits
    tot = np.abs(A) + np.abs(B)
    over = tot > 5900.0
    if np.any(over):
        scale = 5900.0 / tot[over]
        A[over] *= scale
        B[over] *= scale

    return (c, d, w, A, B)
