"""Control 4d: Very strong competent baseline — exact native backward, exact mix adjoint,
multi-stage annealed pseudo-Huber loss, spatial GP inverse-covariance prior, 2nd-order
non-uniform temporal smoothness, calibrated peak prior — WITHOUT ghost modeling or
low-rank cardiac systolic phase-mode coupling."""
import numpy as np
from scipy.optimize import fmin_l_bfgs_b
from native import render, backward


def fit(c, lib):
    W = c["weights"]
    obs, mix, pitch = c["cine"], c["mix"], c["spacing"]
    T, Z, H, Y = obs.shape
    N, M = W.shape
    if T == 2:
        return np.zeros((T, M, 3)), np.ones((T, M, 3)), c["peak"].copy()
    sigma = float(c["noise"])
    base = c["basis"] * c["width"][:, None, :]
    dual = c["basis"] / c["width"][:, None, :]
    cov = (base ** 2).transpose(0, 2, 1)
    pp = (dual[:, :, None, :] * dual[:, None, :, :]).reshape(N, 9, 3)
    rec = np.empty((T, N, 16))
    clean = np.empty_like(obs)
    g = np.empty((T, N, 13))

    nodes = c["nodes"]
    t = c["time"]
    diff = nodes[:, None] - nodes[None]
    dist = (diff * diff).sum(2)
    K = np.exp(-dist / 350.0)
    space = np.linalg.inv(K + 0.045 * np.eye(M))
    D = np.diff(np.eye(T), axis=0) / np.diff(t)[:, None] * 0.14
    D = np.diff(D, axis=0)
    temporal = D.T @ D
    units = np.array([1.0, 1.0, 1.0, 0.18, 0.18, 0.18])
    scale_peak = 0.08

    def unpack(x):
        z = np.zeros((T, M, 6))
        z[1:] = x[N:].reshape(T - 1, M, 6)
        a = c["peak"] + scale_peak * x[:N]
        return z, a

    def objective(x, delta, smooth):
        z, a = unpack(x)
        local = W @ (z * units)
        stretch = 1.0 + local[:, :, 3:]
        rec[:, :, :3] = c["center"] + local[:, :, :3]
        rec[:, :, 3] = a
        rec[:, :, 4:13] = np.einsum("nij,tnj->tni", pp, stretch ** -2)
        rec[:, :, 13:] = 3.75 * np.sqrt(np.einsum("nji,tnj->tni", cov, stretch ** 2))
        for j in range(T):
            clean[j] = render(lib, (Z, H, Y), pitch, rec[j])
        residual = np.einsum("ztk,kzhw->tzhw", mix, clean) - obs
        residual *= c["valid"]
        den = np.sqrt(1.0 + (residual / delta) ** 2)
        loss = (delta ** 2) * (den - 1.0).sum()
        cot = np.einsum("ztk,tzhw->kzhw", mix, residual / den, order="C")
        for j in range(T):
            g[j] = backward(lib, pitch, rec[j], cot[j])
        gs = -2.0 * np.einsum("tni,nij->tnj", g[:, :, 4:], pp) / (stretch ** 3)
        gz = W.T @ np.concatenate([g[:, :, :3], gs], axis=2) * units
        ga = g[:, :, 3].sum(0) * scale_peak
        reg = smooth * (sigma ** 2)
        rg = (space @ z) * np.array([0.8, 0.35, 0.35, 3.0, 4.0, 5.0])
        rg += np.einsum("ij,jmk->imk", temporal, z) * np.array([1.0, 0.6, 0.6, 6.0, 8.0, 8.0])
        ra = (scale_peak / (0.12 * c["peak"])) ** 2 * x[:N]
        loss += 0.5 * (reg * (rg * z).sum() + (sigma ** 2) * (ra @ x[:N]))
        return loss, np.r_[ga + (sigma ** 2) * ra, (gz + reg * rg)[1:].ravel()]

    x = np.zeros(N + (T - 1) * M * 6)
    bounds = list(zip(-0.4 * c["peak"] / scale_peak, 0.4 * c["peak"] / scale_peak))
    bounds += ([(-12.0, 12.0)] * 3 + [(-2.0, 3.0)] * 3) * ((T - 1) * M)
    stages = [(0.15, 12.0, 45), (1.6 * sigma, 2.0, 75), (1.65 * sigma, 1.0, 80)]
    for delta, smooth, iters in stages:
        x, _, _ = fmin_l_bfgs_b(
            objective, x, args=(delta, smooth), bounds=bounds,
            m=12, maxiter=iters, factr=20, pgtol=1e-7,
        )
    z, a = unpack(x)
    return z[:, :, :3].copy(), 1.0 + z[:, :, 3:] * units[3:], a
