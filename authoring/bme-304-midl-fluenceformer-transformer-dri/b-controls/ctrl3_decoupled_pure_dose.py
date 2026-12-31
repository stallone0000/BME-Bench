"""Control 3: decoupled pure-dose solver (uses A, dose, valid, ptv, aperture, nominal; ignores drafts coupling)."""
import numpy as np
from scipy.optimize import minimize


def _huber(r, delta):
    ar = np.abs(r)
    q = ar <= delta
    return float(np.sum(np.where(q, 0.5 * r * r, delta * (ar - 0.5 * delta)))), np.where(q, r, delta * np.sign(r))


def recover(A, dose, valid, ptv, organ, angles, nominal, drafts, aperture):
    v_idx = np.flatnonzero(valid.ravel())
    A_v = A[v_idx]
    y_v = dose.ravel()[v_idx]
    ap_mask = aperture > 0.0
    active = np.flatnonzero(ap_mask.ravel())
    A_va = A_v[:, active]
    nom_a = (nominal * ap_mask).ravel()[active]

    def obj(x):
        r = A_va @ x - y_v
        fl, gl = _huber(r, 0.025)
        f = 1500.0 * fl + 0.06 * float(np.sum((x - nom_a) ** 2))
        g = 1500.0 * (A_va.T @ gl) + 0.12 * (x - nom_a)
        X3 = np.zeros(1728, dtype=np.float64)
        X3[active] = x
        X3 = X3.reshape(9, 12, 16)
        dz = X3[:, 1:, :] - X3[:, :-1, :]
        du = X3[:, :, 1:] - X3[:, :, :-1]
        lam = 2.5
        f += 0.5 * lam * float(np.sum(dz ** 2) + np.sum(du ** 2))
        G3 = np.zeros_like(X3)
        G3[:, 1:, :] += lam * dz
        G3[:, :-1, :] -= lam * dz
        G3[:, :, 1:] += lam * du
        G3[:, :, :-1] -= lam * du
        g += G3.ravel()[active]
        return f, g

    res = minimize(
        obj,
        np.clip(nom_a, 0.0, 4.0),
        jac=True,
        method="L-BFGS-B",
        bounds=[(0.0, 4.0)] * active.size,
        options={"maxiter": 60},
    )
    X = np.zeros(1728, dtype=np.float64)
    X[active] = res.x
    X = X.reshape(9, 12, 16)
    D = (A @ X.ravel()).reshape(12, 32, 32)
    m = float(D[ptv].mean())
    if m > 1e-8:
        X = np.clip(X / m, 0.0, 4.0)
    return X
