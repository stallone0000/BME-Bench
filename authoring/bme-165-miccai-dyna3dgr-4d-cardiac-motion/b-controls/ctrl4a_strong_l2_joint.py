"""Control 4a: Strong competent baseline — full joint (d, s, a) L-BFGS-B with exact mix adjoint & Tikhonov reg, plain L2 loss."""
import numpy as np
from scipy.optimize import minimize
import native


def _records_and_meta(center, width, basis, weights, d_t, s_t, a):
    U = weights @ d_t
    F = weights @ s_t
    c = center + U
    w = width * F
    inv_w2 = 1.0 / (w * w)
    Sigma = np.einsum("nij,nj,nkj->nik", basis, w * w, basis)
    P = np.einsum("nij,nj,nkj->nik", basis, inv_w2, basis)
    hb = 3.75 * np.sqrt(np.diagonal(Sigma, axis1=1, axis2=2))
    rec = np.zeros((len(a), 16), dtype=np.float64)
    rec[:, 0:3] = c
    rec[:, 3] = a
    rec[:, 4:13] = P.reshape(len(a), 9)
    rec[:, 13:16] = hb
    return np.ascontiguousarray(rec, dtype=np.float64), F


def fit(case, lib):
    T, D, H, W = case["cine"].shape
    N = len(case["center"])
    M = len(case["nodes"])
    sp = np.ascontiguousarray(case["spacing"], dtype=np.float64)
    weights = case["weights"]
    center = case["center"]
    width = case["width"]
    basis = case["basis"]
    mix = case["mix"]  # (D, T, T)
    cine = case["cine"]
    valid = case["valid"].astype(np.float64)
    peak = np.clip(case["peak"], 0.04, 1.0)
    sigma = max(float(case["noise"]), 1e-4)

    # Spatial graph Laplacian on control nodes
    nodes = case["nodes"]
    rad = case["radius"]
    dist2 = np.sum((nodes[:, None, :] - nodes[None, :, :]) ** 2, axis=-1)
    r_mean = 0.5 * (rad[:, None] + rad[None, :])
    A_sp = np.exp(-0.5 * dist2 / (r_mean ** 2))
    np.fill_diagonal(A_sp, 0.0)
    L_sp = np.diag(A_sp.sum(axis=1)) - A_sp

    n_d = (T - 1) * M * 3
    n_s = (T - 1) * M * 3

    def unpack(x):
        d = np.zeros((T, M, 3), dtype=np.float64)
        s = np.ones((T, M, 3), dtype=np.float64)
        d[1:] = x[:n_d].reshape(T - 1, M, 3)
        s[1:] = x[n_d:n_d + n_s].reshape(T - 1, M, 3)
        a = x[n_d + n_s:]
        return d, s, a

    # Precompute B_outer[n, k, i, j] = B[n, i, k] * B[n, j, k] for dP/dF
    B_outer = np.einsum("nik,njk->nkij", basis, basis)  # (N, 3, 3, 3)

    inv_var = 1.0 / (sigma * sigma)
    w_peak = 1.0 / (0.12 * 0.12)

    def obj_and_grad(x):
        d, s, a = unpack(x)
        V = np.empty((T, D, H, W), dtype=np.float64)
        recs = []
        Fs = []
        for t in range(T):
            rec, F = _records_and_meta(center, width, basis, weights, d[t], s[t], a)
            recs.append(rec)
            Fs.append(F)
            V[t] = native.render(lib, (D, H, W), sp, rec)

        pred_acq = np.einsum("ztk,kzhw->tzhw", mix, V)
        resid = (pred_acq - cine) * valid
        loss = 0.5 * inv_var * float(np.sum(resid * resid))

        # Adjoint through mix: cot_V[k, z] = sum_t mix[z, t, k] * (inv_var * resid[t, z])
        cot_V = np.einsum("ztk,tzhw->kzhw", mix, inv_var * resid)

        g_d = np.zeros((T, M, 3), dtype=np.float64)
        g_s = np.zeros((T, M, 3), dtype=np.float64)
        g_a = np.zeros(N, dtype=np.float64)

        for t in range(T):
            g_rec = native.backward(lib, sp, recs[t], np.ascontiguousarray(cot_V[t], dtype=np.float64))
            g_a += g_rec[:, 3]
            if t > 0:
                g_d[t] = weights.T @ g_rec[:, 0:3]
                g_P = g_rec[:, 4:13].reshape(N, 3, 3)
                # dP / dF[n, k] = -2 / (width[n,k]^2 * F[n,k]^3) * B_outer[n, k]
                g_F = np.einsum("nij,nkij->nk", g_P, B_outer) * (-2.0 / (width * width * (Fs[t] ** 3)))
                g_s[t] = weights.T @ g_F

        # Weak calibrated prior on a
        rel_a = (a - peak) / peak
        loss += 0.5 * w_peak * float(np.sum(rel_a * rel_a))
        g_a += w_peak * rel_a / peak

        # Mild spatio-temporal smoothness on d and s
        lam_dt, lam_ds = 0.15, 0.05
        lam_st, lam_ss = 8.0, 2.0
        dd_t = np.diff(d, axis=0)
        ds_t = np.diff(s, axis=0)
        loss += 0.5 * lam_dt * float(np.sum(dd_t * dd_t)) + 0.5 * lam_st * float(np.sum(ds_t * ds_t))
        g_d[:-1] -= lam_dt * dd_t
        g_d[1:] += lam_dt * dd_t
        g_s[:-1] -= lam_st * ds_t
        g_s[1:] += lam_st * ds_t

        for t in range(1, T):
            Ld = L_sp @ d[t]
            Ls = L_sp @ (s[t] - 1.0)
            loss += 0.5 * lam_ds * float(np.sum(d[t] * Ld)) + 0.5 * lam_ss * float(np.sum((s[t] - 1.0) * Ls))
            g_d[t] += lam_ds * Ld
            g_s[t] += lam_ss * Ls

        grad = np.concatenate([g_d[1:].ravel(), g_s[1:].ravel(), g_a.ravel()])
        return loss, grad

    x0 = np.concatenate([
        np.zeros(n_d, dtype=np.float64),
        np.ones(n_s, dtype=np.float64),
        peak.copy(),
    ])
    bounds = [(-14.0, 14.0)] * n_d + [(0.55, 1.60)] * n_s + [(0.04, 1.0)] * N
    res = minimize(obj_and_grad, x0, method="L-BFGS-B", jac=True, bounds=bounds, options={"maxiter": 80, "ftol": 1e-10})
    d, s, a = unpack(res.x)
    d[0] = 0.0
    s[0] = 1.0
    return d, s, a
