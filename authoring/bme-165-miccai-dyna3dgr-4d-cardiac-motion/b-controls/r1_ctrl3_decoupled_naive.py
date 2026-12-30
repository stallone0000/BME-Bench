"""Control 3 (Round 1): Decoupled / naive solver ignoring tagging, receiver drift, ghosts, and shape."""
import numpy as np
from scipy.optimize import fmin_l_bfgs_b
from native import render, backward


def fit(case, lib):
    W = case["weights"]
    R = case["spatial"]
    B = case["basis"]
    obs = case["cine"]
    valid = case["valid"]
    T, D, H, W_dim = obs.shape
    N, M = W.shape
    pitch = case["spacing"]
    a = np.clip(case["peak"].astype(np.float64, copy=True), 0.04, 1.0)
    eye = np.eye(3)

    d_all = np.zeros((T, M, 3), dtype=np.float64)
    s_all = np.ones((T, M, 3), dtype=np.float64)

    # Frame-by-frame naive optimization: ignores tagging m, profile, mix, receiver b, ghosts, shape s
    for k in range(1, T):
        target = obs[k]
        vmask = valid[k]

        def obj(xk):
            dk = xk.reshape(M, 3)
            G = eye[None] + np.einsum("mi,nmj->nij", dk, R)
            J = np.linalg.det(G)
            if np.any(J <= 0.42):
                return 1e9, np.zeros_like(xk)
            invT = np.linalg.inv(G).swapaxes(-1, -2)
            A = (G @ B) * case["width"][:, None, :]
            Q = (invT @ B) / case["width"][:, None, :]
            P = Q @ Q.swapaxes(-1, -2)
            rec = np.empty((N, 16), dtype=np.float64)
            rec[:, :3] = case["center"] + W @ dk
            rec[:, 3] = a / J
            rec[:, 4:13] = P.reshape(N, 9)
            rec[:, 13:] = 3.75 * np.sqrt(np.sum(A * A, axis=-1))
            vol = render(lib, (D, H, W_dim), pitch, rec)
            res = (vol - target) * vmask
            loss = 0.5 * float(np.sum(res * res)) + 1e-4 * float(np.sum(dk * dk))
            g = backward(lib, pitch, rec, res)
            pgrad = g[:, 4:].reshape(N, 3, 3)
            sym = pgrad + pgrad.swapaxes(-1, -2)
            gG = -(P @ sym) @ invT - (g[:, 3] * rec[:, 3])[:, None, None] * invT
            gd = W.T @ g[:, :3] + np.einsum("nij,nmj->mi", gG, R) + 2e-4 * dk
            return loss, gd.ravel()

        x0 = np.zeros(M * 3, dtype=np.float64)
        bounds = [(-12.0, 12.0)] * (M * 3)
        x_opt, _, _ = fmin_l_bfgs_b(obj, x0, bounds=bounds, maxiter=25)
        d_all[k] = x_opt.reshape(M, 3)

    return d_all, s_all, a
