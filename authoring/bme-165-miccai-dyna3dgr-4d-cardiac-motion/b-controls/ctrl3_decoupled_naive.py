"""Control 3: Decoupled naive frame-by-frame displacement-only L2 solver (ignores mix, s, a, outliers)."""
import numpy as np
from scipy.optimize import minimize
import native


def _build_records(center, width, basis, weights, d_t, s_t, a):
    U = weights @ d_t
    F = weights @ s_t
    c = center + U
    w = width * F
    Sigma = np.einsum("nij,nj,nkj->nik", basis, w * w, basis)
    P = np.einsum("nij,nj,nkj->nik", basis, 1.0 / (w * w), basis)
    hb = 3.75 * np.sqrt(np.diagonal(Sigma, axis1=1, axis2=2))
    rec = np.zeros((len(a), 16), dtype=np.float64)
    rec[:, 0:3] = c
    rec[:, 3] = a
    rec[:, 4:13] = P.reshape(len(a), 9)
    rec[:, 13:16] = hb
    return np.ascontiguousarray(rec, dtype=np.float64)


def fit(case, lib):
    T, D, H, W = case["cine"].shape
    M = len(case["nodes"])
    sp = np.ascontiguousarray(case["spacing"], dtype=np.float64)
    weights = case["weights"]
    center = case["center"]
    width = case["width"]
    basis = case["basis"]
    a = np.clip(case["peak"].copy(), 0.04, 1.0)
    s = np.ones((T, M, 3), dtype=np.float64)
    d = np.zeros((T, M, 3), dtype=np.float64)

    for t in range(1, T):
        target = case["cine"][t]
        mask = case["valid"][t].astype(np.float64)

        def loss_and_grad(x):
            dt = x.reshape(M, 3)
            rec = _build_records(center, width, basis, weights, dt, s[t], a)
            pred = native.render(lib, (D, H, W), sp, rec)
            diff = (pred - target) * mask
            loss = 0.5 * float(np.sum(diff * diff)) + 1e-3 * float(np.sum(dt * dt))
            g_rec = native.backward(lib, sp, rec, np.ascontiguousarray(diff, dtype=np.float64))
            g_c = g_rec[:, 0:3]
            g_d = weights.T @ g_c + 2e-3 * dt
            return loss, g_d.ravel()

        res = minimize(
            loss_and_grad, np.zeros(M * 3), method="L-BFGS-B", jac=True,
            bounds=[(-14.0, 14.0)] * (M * 3), options={"maxiter": 40},
        )
        d[t] = res.x.reshape(M, 3)
    d[0] = 0.0
    s[0] = 1.0
    return d, s, a
