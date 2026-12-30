"""Control 4a (Strong Competent Baseline): Full joint L-BFGS + parametric mechanics +
gain + paired-slice leakage + ghost detection + robust pseudo-Huber/impulse masking,
but uses single-pool T1 approximation (ignoring bound-pool exchange & covariance visibility)
and averaged temporal exposure 0.5*(mix + alternate) (ignoring even/odd row interleaving)."""
import numpy as np
from scipy.optimize import fmin_l_bfgs_b
from native import render, backward


def fit(c, lib):
    W, R, B = c["weights"], c["spatial"], c["basis"]
    obs, mix, profile = c["cine"], c["mix"], c["profile"]
    T, Z, H, Y = obs.shape
    N, M = W.shape
    if T < 3:
        return np.zeros((T, M, 3)), np.ones((T, M, 3)), np.clip(c["peak"].copy(), 0.04, 1.0)

    pitch, sigma = c["spacing"], float(c["noise"])
    t, tag = c["time"], c["tag"]
    wave = tag[:, :3]
    eye = np.eye(3)
    plane = np.array([[2.0, -1.0, -1.0], [0.0, 1.0, -1.0]]) / np.sqrt([[6.0], [2.0]])
    rec = np.empty((T, N, 16))
    prep = np.empty_like(obs)
    g = np.empty((T, N, 13))
    pred = np.empty_like(obs)
    gain_basis = c["sensitivity"][None, :, None, None]
    pair_basis = c["folding"][None, :, None, None]
    # Approximation 1: average even and odd row exposures (ignores odd-row half-FOV shift)
    mean_exp = 0.5 * (mix + c["alternate"])
    # Approximation 2: single-pool T1 decay (ignores bound pool exchange & covariance visibility)
    e1 = np.exp(-np.diff(t)[:, None] / c["t1"][None, :])
    decay = np.exp(-np.diff(t)[:, None] / c["relax"])
    power = float(c["power"])

    dist = np.sum((c["nodes"][:, None] - c["nodes"][None]) ** 2, 2)
    K_inv = np.linalg.inv(np.exp(-dist / 500.0) + 0.15 * np.eye(M))

    ghosts = []
    live = c["valid"].copy()

    def unpack(x):
        a = c["peak"] + 0.09 * x[:N]
        b = 0.013 * x[N : N + T]
        leak = 0.012 * x[N + T : N + 2 * T]
        drive = 0.046 * x[N + 2 * T : N + 3 * T - 1]
        alpha = x[N + 3 * T - 1 : N + 3 * T - 1 + T * Z].reshape(T, Z) * 0.05
        params = x[N + 3 * T - 1 + T * Z :]
        return a, b, leak, drive, alpha, params

    def motion(x):
        peak = x[: 5 * M].reshape(M, 5)
        lag = 0.04 + 0.025 * x[5 * M : 6 * M]
        bulk = 0.08 * x[6 * M :].reshape(T - 1, 3)
        age = np.maximum(t[:, None] - lag, 1e-10)
        theta = np.pi * age ** power
        A = np.sin(theta) ** 2
        A[0] = 0.0
        S = np.zeros_like(A)
        for k in range(1, T):
            S[k] = A[k] + decay[k - 1] * (S[k - 1] - A[k])
        z = np.empty((T, M, 5))
        z[:, :, :3] = A[:, :, None] * peak[:, :3]
        z[1:, :, :3] += bulk[:, None]
        z[:, :, 3:] = S[:, :, None] * peak[:, 3:]

        def pull(v):
            gp = np.concatenate(
                [(v[:, :, :3] * A[:, :, None]).sum(0), (v[:, :, 3:] * S[:, :, None]).sum(0)],
                axis=1,
            )
            ga = (v[:, :, :3] * peak[:, :3]).sum(-1)
            gs = (v[:, :, 3:] * peak[:, 3:]).sum(-1)
            for k in range(T - 1, 0, -1):
                ga[k] += gs[k] * (1.0 - decay[k - 1])
                gs[k - 1] += gs[k] * decay[k - 1]
            glag = -(ga[1:] * np.sin(2.0 * theta[1:]) * power * theta[1:] / age[1:]).sum(0)
            return np.r_[gp.ravel(), 0.025 * glag, 0.08 * v[1:, :, :3].sum(1).ravel()]

        # Smoothness regularization
        reg_w = (sigma ** 2) * np.array([0.08, 0.08, 0.08, 12.0, 12.0])
        Kp = K_inv @ peak
        prior = 0.5 * np.sum(reg_w[None, :] * peak * Kp) + 0.5 * (sigma ** 2) * 200.0 * np.sum((lag - 0.04) ** 2)
        rp = np.zeros_like(x)
        rp[: 5 * M] = (reg_w[None, :] * Kp).ravel()
        rp[5 * M : 6 * M] = 0.025 * (sigma ** 2) * 200.0 * (lag - 0.04)
        return z, pull, prior, rp

    def paired(v):
        return np.roll(v, (Z // 2, Y // 2), axis=(1, 3))

    def objective(x, delta, final):
        a, b, leak, drive, alpha, params = unpack(x)
        z, pull, reg, rg = motion(params)
        d = z[:, :, :3]
        G = eye + np.einsum("tmi,nmj->tnij", d, R)
        J = np.linalg.det(G)
        if np.any(J <= 0.42) or np.any(J >= 1.58):
            return 1e8, np.zeros_like(x)
        invT = np.linalg.inv(G).swapaxes(-1, -2)
        width = c["width"] * np.exp((W @ z[:, :, 3:]) @ plane)
        A = (G @ B) * width[:, :, None, :]
        Q = (invT @ B) / width[:, :, None, :]
        P = Q @ Q.swapaxes(-1, -2)
        rec[:, :, :3] = c["center"] + W @ d

        # Single-pool free magnetization ignoring bound pool and visibility attenuation
        mag = np.ones((T, N))
        phase = np.einsum("tni,ti->tn", rec[:-1, :, :3], wave) + tag[:, 3, None]
        depth = tag[:, 4, None] * np.exp(drive[:, None])
        keep = 1.0 - depth * (1.0 + np.cos(phase))
        for j in range(T - 1):
            mag[j + 1] = 1.0 + e1[j] * (keep[j] * mag[j] - 1.0)

        rec[:, :, 3] = mag * a / J
        rec[:, :, 4:13] = P.reshape(T, N, 9)
        rec[:, :, 13:] = 3.75 * np.sqrt((A * A).sum(-1))
        for j in range(T):
            prep[j] = render(lib, (Z, H, Y), pitch, rec[j])

        gain = np.exp(b[:, None, None, None] * gain_basis)
        slabs = np.einsum("kzi,kihw->kzhw", profile, prep)
        base = gain * np.einsum("ztk,kzhw->tzhw", mean_exp, slabs)
        alias = pair_basis * paired(base)
        pred[:] = base + leak[:, None, None, None] * alias
        residual = pred - obs
        for j, k, shift, axis in ghosts:
            residual[j, k] += alpha[j, k] * np.roll(pred[j, k], shift, axis)
        residual *= live

        if final:
            loss = 0.5 * np.sum(residual ** 2)
            v = residual
        else:
            den = np.sqrt(1.0 + (residual / delta) ** 2)
            loss = (delta ** 2) * (den - 1.0).sum()
            v = residual / den

        galpha = np.zeros_like(alpha)
        for j, k, shift, axis in ghosts:
            adj = np.roll(v[j, k], -shift, axis)
            galpha[j, k] = (adj * pred[j, k]).sum()
            v[j, k] += alpha[j, k] * adj
        gl = np.einsum("tzhw,tzhw->t", v, alias)
        v += paired(v * pair_basis * leak[:, None, None, None])
        gb = np.einsum("tzhw,tzhw,z->t", v, base, c["sensitivity"])
        u = np.einsum("ztk,tzhw->kzhw", mean_exp, v * gain)
        cot = np.einsum("kzi,kzhw->kihw", profile, u, order="C")
        for j in range(T):
            g[j] = backward(lib, pitch, rec[j], cot[j])

        pgrad = g[:, :, 4:].reshape(T, N, 3, 3)
        sym = pgrad + pgrad.swapaxes(-1, -2)
        gG = -(P @ sym) @ invT - (g[:, :, 3] * rec[:, :, 3])[:, :, None, None] * invT
        gw = -np.sum(Q * (sym @ Q), axis=-2)
        ga = (g[:, :, 3] * mag / J).sum(0)

        gm = np.zeros_like(mag)
        gm[:] = g[:, :, 3] * a / J
        for j in reversed(range(T - 1)):
            carry = e1[j] * gm[j + 1]
            gm[j] += carry * keep[j]
            gm[j + 1] = carry * mag[j]
        gdrive = (gm[1:] * (keep - 1.0)).sum(1)
        g[:-1, :, :3] += (gm[1:] * depth * np.sin(phase))[:, :, None] * wave[:, None]

        gd = W.T @ g[:, :, :3] + np.einsum("tnij,nmj->tmi", gG, R)
        gz = np.concatenate((gd, W.T @ (gw @ plane.T)), axis=2)
        ra = (sigma ** 2) * (a - c["peak"]) / ((0.12 * c["peak"]) ** 2)
        loss += reg + 0.5 * ra @ (a - c["peak"])
        return loss, np.r_[0.09 * (ga + ra), 0.013 * gb, 0.012 * gl, 0.046 * gdrive, 0.05 * galpha.ravel(), pull(gz) + rg]

    def identify(x):
        ghosts.clear()
        live[:] = c["valid"]
        alpha = np.zeros((T, Z))
        for j, k in np.ndindex(T, Z):
            v = live[j, k]
            if not v.any():
                continue
            r = obs[j, k] - pred[j, k]
            cut = 4.0 * sigma
            def pen(res):
                return np.sum(np.minimum(np.abs(res), cut) ** 2 + 2.0 * cut * np.maximum(np.abs(res) - cut, 0.0))
            init = pen(r * v)
            best = (6.0 * sigma) ** 2
            winner = None
            for axis, shift in np.ndindex(2, 9):
                gh = np.roll(pred[j, k], shift + 6, axis) * v
                norm = np.linalg.norm(gh) + 1e-14
                sc = init - pen(r * v - 0.19 * gh)
                if sc > best:
                    best, winner = sc, (shift + 6, axis, gh, norm)
            if winner:
                shift, axis, gh, norm = winner
                q = 0.20
                for _ in range(4):
                    q += np.sum(gh * np.clip(r - q * gh, -4 * sigma, 4 * sigma)) / (norm ** 2)
                alpha[j, k] = np.clip(q, 0.15, 0.25)
                ghosts.append((j, k, shift, axis))
                r -= alpha[j, k] * gh
            live[j, k] &= np.abs(r) < 0.18
        x[N + 3 * T - 1 : N + 3 * T - 1 + T * Z] = alpha.ravel() / 0.05

    offset = N + 3 * T - 1 + T * Z
    bounds = list(zip((0.04 - c["peak"]) / 0.09, (1.0 - c["peak"]) / 0.09))
    bounds += [(-0.2 / 0.013, 0.2 / 0.013)] * T + [(-20.0, 20.0)] * T + [(-0.12 / 0.046, 0.12 / 0.046)] * (T - 1)
    bounds += [(0.0, 5.0)] * (T * Z)
    bounds += [(-10.0, 10.0)] * (5 * M) + [(-0.04 / 0.025, 0.10 / 0.025)] * M + [(None, None)] * ((T - 1) * 3)
    x = np.zeros(len(bounds))
    for stage, (delta, count) in enumerate([(0.05, 30), (0.018, 40), (sigma, 80)]):
        if stage:
            objective(x, delta, False)
            identify(x)
            bounds[N + 3 * T - 1 : offset] = [(0.0, 5.0)] * (T * Z)
            for j, k, _, _ in ghosts:
                bounds[N + 3 * T - 1 + j * Z + k] = (3.0, 5.0)
        x, _, _ = fmin_l_bfgs_b(objective, x, args=(delta, stage == 2), bounds=bounds, m=20, maxiter=count)
    a, _, _, _, _, params = unpack(x)
    z = motion(params)[0]
    log_s = z[:, :, 3:] @ plane
    # Scale down log_s proportionally only if needed to preserve exact unit product within [0.55, 1.60]
    lo, hi = np.log(0.56), np.log(1.59)
    scale = np.ones((T, M, 1))
    for k in range(T):
        for m in range(M):
            v = log_s[k, m]
            s_max = 1.0
            for c_val in v:
                if c_val > hi:
                    s_max = min(s_max, hi / c_val)
                elif c_val < lo:
                    s_max = min(s_max, lo / c_val)
            scale[k, m, 0] = s_max
    s_out = np.exp(log_s * scale)
    s_out[0] = 1.0
    d_out = np.clip(z[:, :, :3].copy(), -14.0, 14.0)
    d_out[0] = 0.0
    return d_out, s_out, np.clip(a, 0.04, 1.0)
