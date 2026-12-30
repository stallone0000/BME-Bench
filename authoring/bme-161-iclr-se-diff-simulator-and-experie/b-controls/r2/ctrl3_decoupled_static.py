"""Control 3: Decoupled static per-visit calibration (no h carryover, no limb perm, no chest motion)."""
import numpy as np
from scipy.signal import lfilter
from utils.plant import FS, M


def fit(data):
    center = data["center"].copy()
    width = data["width"].copy()
    u = data["u"]
    phase = data["phase"]
    y = data["y"]
    hp = data["hp"]
    dial = data["dial"]

    # Nominal geometry (static c, d=0, w=width)
    c = center.copy()
    d = np.zeros(5, dtype=np.float64)
    w = width.copy()

    # Build filtered landmark basis per beat (10, 300, 5)
    delta = (phase[:, :-1, None] - c[None, None, :] + np.pi) % (2.0 * np.pi) - np.pi
    force = -delta * np.exp(-0.5 * (delta / w[None, None, :]) ** 2) * (7.5 / (w[None, None, :] ** 2))
    pulse = lfilter([1.0 / FS], [1.0, -(1.0 - 1.0 / FS)], np.pad(force, ((0, 0), (1, 0), (0, 0))), axis=1)
    lp = lfilter([1.0 - dial], [1.0, -dial], pulse, axis=1)
    basis = lfilter([1.0, -1.0], [1.0, -hp], lp, axis=1)  # (10, 300, 5)

    # Demean/detrend basis and observations linearly per trace
    t = np.linspace(-1.0, 1.0, 300)
    B_lin = np.column_stack([np.ones(300), t])
    Q_lin, _ = np.linalg.qr(B_lin)

    def detrend(arr):
        return arr - (arr @ Q_lin) @ Q_lin.T

    prev = data["previous"]
    if prev is not None:
        prev_c, prev_d, prev_w, prev_A, prev_B = prev
        prev_a = prev_A * (prev_w[None, :] ** 2) / 7.5
        prev_b = prev_B * (prev_w[None, :] ** 2) / 7.5
    else:
        prev_a = np.zeros((8, 5), dtype=np.float64)
        prev_b = np.zeros((8, 5), dtype=np.float64)

    a_norm = prev_a.copy()
    b_norm = prev_b.copy()

    # Fit each independent source channel independently from its own observed traces (ignoring coupling/perms/D/F)
    src_to_lead = [0, 1, 6, 7, 8, 9, 10, 11]
    for s_idx, ch in enumerate(src_to_lead):
        rows = np.where(np.all(np.isfinite(y[:, ch, :]), axis=-1))[0]
        if rows.size < 2:
            continue
        Xs = []
        ys = []
        for r in rows:
            B_r = detrend(basis[r].T).T  # (300, 5)
            Xs.append(np.hstack([B_r, u[r] * B_r]))
            ys.append(detrend(y[r, ch]))
        X_mat = np.vstack(Xs)
        y_vec = np.concatenate(ys)
        reg = 1e-2 * np.eye(10)
        prior_vec = np.concatenate([prev_a[s_idx], prev_b[s_idx]])
        sol = np.linalg.solve(X_mat.T @ X_mat + reg, X_mat.T @ y_vec + reg @ prior_vec)
        a_norm[s_idx] = sol[:5]
        b_norm[s_idx] = sol[5:]

    inv_w2 = 7.5 / (w[None, :] ** 2)
    A = np.clip(a_norm * inv_w2, -2500.0, 2500.0)
    B = np.clip(b_norm * inv_w2, -2500.0, 2500.0)
    return (c, d, w, A, B, np.empty(0, dtype=np.float64))
