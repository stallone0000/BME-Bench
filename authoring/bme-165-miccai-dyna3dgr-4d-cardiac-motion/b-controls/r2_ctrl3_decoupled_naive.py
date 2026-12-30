"""Control 3: Decoupled naive per-frame solver using native lib but ignoring
two-pool exchange, interleaving, paired-slice leakage, ghosts, and temporal model."""
import numpy as np
from scipy.optimize import fmin_l_bfgs_b
from native import render, backward


def fit(case, lib):
    W, R, B = case["weights"], case["spatial"], case["basis"]
    obs, valid = case["cine"], case["valid"]
    T, D, H, Y = obs.shape
    N, M = W.shape
    spacing = case["spacing"]
    if T < 2:
        return np.zeros((T, M, 3)), np.ones((T, M, 3)), np.clip(case["peak"].copy(), 0.04, 1.0)

    a = np.clip(case["peak"].astype(np.float64, copy=True), 0.04, 1.0)
    d = np.zeros((T, M, 3), dtype=np.float64)
    s = np.ones((T, M, 3), dtype=np.float64)
    eye = np.eye(3)

    # Naive frame-by-frame registration of displacement only against raw cine[k]
    for k in range(1, T):
        mask = valid[k]
        target = obs[k]

        def obj(x):
            dk = x.reshape(M, 3)
            G = eye[None] + np.einsum("mi,nmj->nij", dk, R)
            J = np.linalg.det(G)
            if np.any(J <= 0.45) or np.any(J >= 1.55):
                return 1e6, np.zeros_like(x)
            invT = np.linalg.inv(G).swapaxes(-1, -2)
            A = (G @ B) * case["width"][:, None, :]
            Q = (invT @ B) / case["width"][:, None, :]
            P = Q @ Q.swapaxes(-1, -2)
            rec = np.zeros((N, 16), dtype=np.float64)
            rec[:, :3] = case["center"] + W @ dk
            rec[:, 3] = a / J
            rec[:, 4:13] = P.reshape(N, 9)
            rec[:, 13:] = 3.75 * np.sqrt((A * A).sum(-1))
            pred = render(lib, (D, H, Y), spacing, rec)
            res = np.where(mask, pred - target, 0.0)
            loss = 0.5 * float(np.sum(res ** 2)) + 1e-3 * float(np.sum(dk ** 2))
            g = backward(lib, spacing, rec, res)
            pgrad = g[:, 4:].reshape(N, 3, 3)
            sym = pgrad + pgrad.swapaxes(-1, -2)
            gG = -(P @ sym) @ invT - (g[:, 3] * rec[:, 3])[:, None, None] * invT
            gd = W.T @ g[:, :3] + np.einsum("nij,nmj->mi", gG, R) + 2e-3 * dk
            return loss, gd.ravel()

        x0 = d[k - 1].ravel().copy()
        bounds = [(-10.0, 10.0)] * (3 * M)
        x_opt, _, _ = fmin_l_bfgs_b(obj, x0, bounds=bounds, maxiter=15)
        d[k] = x_opt.reshape(M, 3)

    return d, s, a
