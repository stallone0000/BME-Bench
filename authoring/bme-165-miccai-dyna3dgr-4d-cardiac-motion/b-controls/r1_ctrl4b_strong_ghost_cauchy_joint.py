"""Control 4b (Round 1): Very strong competent full-rank joint solver WITH ghost subtraction & Cauchy impulse rejection, WITHOUT wall-frame low-rank cardiac mode decomposition."""
import numpy as np
from scipy.optimize import fmin_l_bfgs_b
from native import render, backward


def fit(c, lib):
    W, R, B = c["weights"], c["spatial"], c["basis"]
    obs, mix, profile = c["cine"].copy(), c["mix"], c["profile"]
    valid = c["valid"]
    T, Z, H, Y = obs.shape
    N, M = W.shape
    if T < 3:
        return np.zeros((T, M, 3)), np.ones((T, M, 3)), np.clip(c["peak"].copy(), 0.04, 1.0)

    pitch, sigma = c["spacing"], float(c["noise"])
    t, tag = c["time"], c["tag"]
    decay = np.exp(-np.diff(t)[:, None] / c["t1"])
    eye = np.eye(3)
    plane = np.array([[2.0, -1.0, -1.0], [0.0, 1.0, -1.0]]) / np.sqrt([[6.0], [2.0]])
    rec = np.empty((T, N, 16))
    prep = np.empty_like(obs)
    pred = np.empty_like(obs)
    g = np.empty((T, N, 13))
    mag = np.ones((T, N))
    gain_basis = c["sensitivity"][None, :, None, None]

    nodes = c["nodes"]
    dist = np.sum((nodes[:, None] - nodes[None]) ** 2, 2)
    space = np.linalg.inv(np.exp(-dist / 350.0) + 0.06 * np.eye(M))
    D = np.diff(np.eye(T), axis=0) / np.diff(t)[:, None] * 0.14
    D = np.diff(D, axis=0)
    temporal = D.T @ D

    gram = W.T @ W + 14.0 * np.einsum("nmi,nki->mk", R, R)
    eig, vec = np.linalg.eigh(gram)
    L = (vec * (eig + 0.08) ** (-0.42)) @ vec.T
    units = np.array([0.55, 0.55, 0.55, 0.11, 0.11])

    def unpack(x):
        z = np.zeros((T, M, 5))
        z[1:] = (L @ x[N + T:].reshape(T - 1, M, 5)) * units
        a = c["peak"] + 0.08 * x[:N]
        b = 0.009 * x[N:N + T]
        return z, a, b

    def correct_ghosts():
        for j, k in np.ndindex(T, Z):
            v = valid[j, k]
            target = c["cine"][j, k]
            signal = pred[j, k]
            r = (target - signal) * v
            obs[j, k] = target
            best = 7.0 * sigma
            clipped = np.clip(r, -9.0 * sigma, 9.0 * sigma)
            if np.linalg.norm(signal * v) < best:
                continue
            for axis, shift in np.ndindex(2, 9):
                ghost = np.roll(signal, shift + 6, axis=axis)
                norm = np.linalg.norm(ghost * v) + 1e-10
                score = np.sum(ghost * clipped) / norm
                if score > best:
                    best = score
                    alpha = score / norm
                    for _ in range(3):
                        alpha += np.sum(ghost * np.clip(r - alpha * ghost * v, -3.0 * sigma, 3.0 * sigma)) / (norm ** 2)
                    obs[j, k] = target - np.clip(alpha, 0.0, 0.35) * ghost

    def objective(x, delta, smooth, cauchy):
        z, a, b = unpack(x)
        d = z[:, :, :3]
        G = eye + np.einsum("tmi,nmj->tnij", d, R)
        J = np.linalg.det(G)
        if np.any(J <= 0.25):
            return 1e12, np.zeros_like(x)
        invT = np.linalg.inv(G).swapaxes(-1, -2)
        width = c["width"] * np.exp((W @ z[:, :, 3:]) @ plane)
        A = (G @ B) * width[:, :, None, :]
        Q = (invT @ B) / width[:, :, None, :]
        P = Q @ Q.swapaxes(-1, -2)
        rec[:, :, :3] = c["center"] + W @ d
        phase = np.einsum("tni,ti->tn", rec[:-1, :, :3], tag[:, :3]) + tag[:, 3, None]
        keep = 1.0 - tag[:, 4, None] * (1.0 + np.cos(phase))
        for j in range(T - 1):
            mag[j + 1] = 1.0 - decay[j] * (1.0 - keep[j] * mag[j])
        rec[:, :, 3] = mag * a / J
        rec[:, :, 4:13] = P.reshape(T, N, 9)
        rec[:, :, 13:] = 3.75 * np.sqrt((A * A).sum(-1))
        for j in range(T):
            prep[j] = render(lib, (Z, H, Y), pitch, rec[j])
        gain = np.exp(b[:, None, None, None] * gain_basis)
        slabs = np.einsum("kzi,kihw->kzhw", profile, prep)
        pred[:] = gain * np.einsum("ztk,kzhw->tzhw", mix, slabs)
        residual = (pred - obs) * valid
        if cauchy:
            ratio = (residual / (5.0 * sigma)) ** 2
            loss = 0.5 * ((5.0 * sigma) ** 2) * np.sum(ratio / (1.0 + ratio))
            v = residual / ((1.0 + ratio) ** 2)
        else:
            den = np.sqrt(1.0 + (residual / delta) ** 2)
            loss = delta ** 2 * (den - 1.0).sum()
            v = residual / den

        gb = np.einsum("tzhw,tzhw,z->t", v, pred, c["sensitivity"])
        u = np.einsum("ztk,tzhw->kzhw", mix, v * gain)
        cot = np.einsum("kzi,kzhw->kihw", profile, u, order="C")
        for j in range(T):
            g[j] = backward(lib, pitch, rec[j], cot[j])
        pgrad = g[:, :, 4:].reshape(T, N, 3, 3)
        sym = pgrad + pgrad.swapaxes(-1, -2)
        gG = -(P @ sym) @ invT - (g[:, :, 3] * rec[:, :, 3])[:, :, None, None] * invT
        gw = -np.sum(Q * (sym @ Q), axis=-2)
        ga = (g[:, :, 3] * mag / J).sum(0)
        gm = g[:, :, 3] * a / J
        for j in reversed(range(T - 1)):
            carry = gm[j + 1] * decay[j]
            gp = carry * mag[j] * tag[j, 4] * np.sin(phase[j])
            g[j, :, :3] += gp[:, None] * tag[j, :3]
            gm[j] += carry * keep[j]
        gd = W.T @ g[:, :, :3] + np.einsum("tnij,nmj->tmi", gG, R)
        gz = np.concatenate((gd, W.T @ (gw @ plane.T)), axis=2)

        reg = (sigma ** 2) * smooth
        rg = (space @ z) * np.array([0.65, 0.25, 0.25, 130.0, 260.0])
        rg += np.einsum("ij,jmk->imk", temporal, z) * np.array([0.7, 0.4, 0.4, 150.0, 240.0])
        ra = (sigma ** 2) * (a - c["peak"]) / ((0.12 * c["peak"]) ** 2)
        rb = (sigma ** 2) * b / (0.12 ** 2)
        loss += 0.5 * (reg * (rg * z).sum() + ra @ (a - c["peak"]) + rb @ b)
        gv = (gz + reg * rg)[1:]
        tail = ((L.T @ gv) * units).ravel()
        return loss, np.r_[0.08 * (ga + ra), 0.009 * (gb + rb), tail]

    x = np.zeros(N + T + (T - 1) * M * 5)
    bounds = list(zip((0.04 - c["peak"]) / 0.08, (1.0 - c["peak"]) / 0.08))
    bounds += [(-24.0, 24.0)] * T + [(None, None)] * ((T - 1) * M * 5)
    stages = [
        (0.09, 12.0, 43, False),
        (2.0 * sigma, 2.0, 58, False),
        (1.7 * sigma, 1.0, 95, True),
        (1.7 * sigma, 1.0, 78, True),
    ]
    for st, (delta, smooth, iters, cauchy) in enumerate(stages):
        x, _, _ = fmin_l_bfgs_b(objective, x, args=(delta, smooth, cauchy), bounds=bounds,
                                m=12, maxiter=iters, factr=20, pgtol=1e-7)
        if 0 < st < len(stages) - 1:
            correct_ghosts()
    z, a, _ = unpack(x)
    d = np.clip(z[:, :, :3].copy(), -14.0, 14.0)
    d[0] = 0.0
    s = np.exp(z[:, :, 3:] @ plane)
    s[0] = 1.0
    return d, s, np.clip(a, 0.04, 1.0)
