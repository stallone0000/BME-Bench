"""Control 3: Decoupled naive linear OLS at nominal (c, w), ignoring M, jitter, AR(1), and steps."""
import numpy as np
from scipy.signal import lfilter
from .plant import FS


def fit(data):
    y = data["y"]
    phase = data["phase"]
    u = data["u"]
    c = data["center"].copy().astype(np.float64)
    w = np.clip(data["width"].copy().astype(np.float64), 0.035, 0.50)
    d = np.zeros(5, dtype=np.float64)

    # Render unit-gain basis at nominal (c, w), zero jitter, zero d
    offset = phase[:, :-1, None] - c
    delta = (offset + np.pi) % (2.0 * np.pi) - np.pi
    force = -delta * np.exp(-0.5 * (delta / w) ** 2)
    padded = np.pad(force.transpose(0, 2, 1), ((0, 0), (0, 0), (1, 0)))
    basis = lfilter([1.0 / FS], [1.0, -(1.0 - 1.0 / FS)], padded, axis=-1)

    # Linear drift projection in raw voltage space
    t_lin = np.linspace(-1.0, 1.0, 300)
    Q_d, _ = np.linalg.qr(np.column_stack([np.ones(300), t_lin]))
    basis_p = basis - (basis @ Q_d) @ Q_d.T

    # Fit ONLY the 8 independent lead channels (I=0, II=1, V1..V6=6..11) independently, ignoring III/aVR/aVL/aVF!
    indep_leads = [0, 1, 6, 7, 8, 9, 10, 11]
    A = np.zeros((8, 5), dtype=np.float64)
    B = np.zeros((8, 5), dtype=np.float64)
    for s_idx, l_idx in enumerate(indep_leads):
        X_rows, y_rows = [], []
        for i in range(10):
            if not np.isfinite(y[i, l_idx, 0]):
                continue
            yi = y[i, l_idx]
            yp = yi - Q_d @ (Q_d.T @ yi)
            bp = basis_p[i].T  # (300, 5)
            X_rows.append(np.hstack([bp, u[i] * bp]))
            y_rows.append(yp)
        X = np.vstack(X_rows)
        yv = np.concatenate(y_rows)
        sol, _, _, _ = np.linalg.lstsq(X, yv, rcond=None)
        A[s_idx] = sol[:5]
        B[s_idx] = sol[5:]

    ab = np.abs(A) + np.abs(B)
    over = ab > 5900.0
    if np.any(over):
        sc = 5900.0 / ab[over]
        A[over] *= sc
        B[over] *= sc
    return (c, d, w, A, B)
