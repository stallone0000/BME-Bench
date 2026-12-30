"""Control 4b (Strong Competent Full-Physics Nonparametric Baseline):
Implements 100% exact forward & adjoint acquisition physics (two-pool exchange,
covariance visibility, even/odd row DFT interleaving, gain, paired-slice leakage,
ghost detection & refinement, impulse masking), but optimizes nonparametric
per-frame (d[1:], s[1:]) with spatial+temporal smoothness instead of the
electromechanical regional-delay / shape-relaxation dynamical model."""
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
    t, tag, E = c["time"], c["tag"], c["recovery"]
    wave = tag[:, :3]
    eye = np.eye(3)
    plane = np.array([[2.0, -1.0, -1.0], [0.0, 1.0, -1.0]]) / np.sqrt([[6.0], [2.0]])
    rec = np.empty((T, N, 16))
    prep = np.empty_like(obs)
    g = np.empty((T, N, 13))
    mag = np.ones((T, N, 2))
    pred = np.empty_like(obs)
    gain_basis = c["sensitivity"][None, :, None, None]
    pair_basis = c["folding"][None, :, None, None]
    mean = 0.5 * (mix + c["alternate"])
    diff = 0.5 * (mix - c["alternate"])

    dist = np.sum((c["nodes"][:, None] - c["nodes"][None]) ** 2, 2)
    K_sp = np.linalg.inv(np.exp(-dist / 700.0) + 0.25 * np.eye(M))
    dt = np.diff(t)

    ghosts = []
    live = c["valid"].copy()

    n_frame_p = (T - 1) * M * 5
    offset = N + 3 * T - 1 + T * Z

    def unpack(x):
        a = c["peak"] + 0.09 * x[:N]
        b = 0.013 * x[N : N + T]
        leak = 0.012 * x[N + T : N + 2 * T]
        drive = 0.046 * x[N + 2 * T : N + 3 * T - 1]
        alpha = x[N + 3 * T - 1 : offset].reshape(T, Z) * 0.05
        z_free = x[offset:].reshape(T - 1, M, 5)
        z = np.zeros((T, M, 5))
        z[1:, :, :3] = 0.5 * z_free[:, :, :3]
        z[1:, :, 3:] = 0.08 * z_free[:, :, 3:]
        return a, b, leak, drive, alpha, z

    def half_rows(v):
        return np.roll(v, H // 2, axis=2)

    def paired(v):
        return np.roll(v, (Z // 2, Y // 2), axis=(1, 3))

    def objective(x, delta, final):
        a, b, leak, drive, alpha, z = unpack(x)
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
        phase = np.einsum("tni,ti->tn", rec[:-1, :, :3], wave) + tag[:, 3, None]
        proj = np.einsum("tnij,ti->tnj", A[:-1], wave)
        vis = np.exp(-0.5 * (proj ** 2).sum(-1))
        depth = tag[:, 4, None] * np.exp(drive[:, None])
        keep = np.stack([1.0 - depth * (1.0 + vis * np.cos(phase)), 1.0 - depth * c["bound"]], axis=2)
        for j in range(T - 1):
            mag[j + 1] = 1.0 + np.einsum("nij,nj->ni", E[j], keep[j] * mag[j] - 1.0)
        rec[:, :, 3] = mag[:, :, 0] * a / J
        rec[:, :, 4:13] = P.reshape(T, N, 9)
        rec[:, :, 13:] = 3.75 * np.sqrt((A * A).sum(-1))
        for j in range(T):
            prep[j] = render(lib, (Z, H, Y), pitch, rec[j])

        gain = np.exp(b[:, None, None, None] * gain_basis)
        slabs = np.einsum("kzi,kihw->kzhw", profile, prep)
        base = gain * (
            np.einsum("ztk,kzhw->tzhw", mean, slabs)
            + half_rows(np.einsum("ztk,kzhw->tzhw", diff, slabs))
        )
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
        u = np.einsum("ztk,tzhw->kzhw", mean, v * gain)
        u += np.einsum("ztk,tzhw->kzhw", diff, half_rows(v * gain))
        cot = np.einsum("kzi,kzhw->kihw", profile, u, order="C")
        for j in range(T):
            g[j] = backward(lib, pitch, rec[j], cot[j])

        pgrad = g[:, :, 4:].reshape(T, N, 3, 3)
        sym = pgrad + pgrad.swapaxes(-1, -2)
        gG = -(P @ sym) @ invT - (g[:, :, 3] * rec[:, :, 3])[:, :, None, None] * invT
        gw = -np.sum(Q * (sym @ Q), axis=-2)
        ga = (g[:, :, 3] * mag[:, :, 0] / J).sum(0)

        gm = np.zeros_like(mag)
        gm[:, :, 0] = g[:, :, 3] * a / J
        for j in reversed(range(T - 1)):
            carry = np.einsum("nij,ni->nj", E[j], gm[j + 1])
            gm[j] += carry * keep[j]
            gm[j + 1] = carry * mag[j]
        gdrive = (gm[1:] * (keep - 1.0)).sum((1, 2))
        scale = gm[1:, :, 0] * depth * vis
        g[:-1, :, :3] += (scale * np.sin(phase))[:, :, None] * wave[:, None]
        gp = (scale * np.cos(phase))[:, :, None] * proj
        gw[:-1] += gp * proj
        gG[:-1] += wave[:, None, :, None] * np.einsum("nij,tnj->tni", B, gp * width[:-1])[:, :, None, :]

        gd = W.T @ g[:, :, :3] + np.einsum("tnij,nmj->tmi", gG, R)
        gz = np.concatenate((gd, W.T @ (gw @ plane.T)), axis=2)

        # Standard temporal + spatial smoothness prior (without parametric A/S delay-relaxation)
        w_sp = (sigma ** 2) * np.array([0.04, 0.04, 0.04, 10.0, 10.0])
        Kz = np.einsum("mn,tnk->tmk", K_sp, z[1:])
        reg = 0.5 * np.sum(w_sp[None, None, :] * z[1:] * Kz)
        gz[1:] += w_sp[None, None, :] * Kz

        # Temporal second-difference smoothness (cyclic)
        w_tm = (sigma ** 2) * np.array([0.06, 0.06, 0.06, 15.0, 15.0])
        z_next = np.roll(z, -1, axis=0)
        z_prev = np.roll(z, 1, axis=0)
        lap = 2.0 * z - z_next - z_prev
        reg += 0.5 * np.sum(w_tm[None, None, :] * lap * lap)
        glap = w_tm[None, None, :] * lap
        gz += 2.0 * glap - np.roll(glap, 1, axis=0) - np.roll(glap, -1, axis=0)

        ra = (sigma ** 2) * (a - c["peak"]) / ((0.12 * c["peak"]) ** 2)
        loss += reg + 0.5 * ra @ (a - c["peak"])

        gz_scaled = np.empty((T - 1, M, 5))
        gz_scaled[:, :, :3] = 0.5 * gz[1:, :, :3]
        gz_scaled[:, :, 3:] = 0.08 * gz[1:, :, 3:]
        return loss, np.r_[0.09 * (ga + ra), 0.013 * gb, 0.012 * gl, 0.046 * gdrive, 0.05 * galpha.ravel(), gz_scaled.ravel()]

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
        x[N + 3 * T - 1 : offset] = alpha.ravel() / 0.05

    bounds = list(zip((0.04 - c["peak"]) / 0.09, (1.0 - c["peak"]) / 0.09))
    bounds += [(-0.2 / 0.013, 0.2 / 0.013)] * T + [(-20.0, 20.0)] * T + [(-0.12 / 0.046, 0.12 / 0.046)] * (T - 1)
    bounds += [(0.0, 5.0)] * (T * Z)
    bounds += [(-20.0, 20.0)] * n_frame_p
    x = np.zeros(len(bounds))
    for stage, (delta, count) in enumerate([(0.053, 36), (0.018, 48), (sigma, 132)]):
        if stage:
            objective(x, delta, False)
            identify(x)
            bounds[N + 3 * T - 1 : offset] = [(0.0, 5.0)] * (T * Z)
            for j, k, _, _ in ghosts:
                bounds[N + 3 * T - 1 + j * Z + k] = (3.0, 5.0)
        x, _, _ = fmin_l_bfgs_b(objective, x, args=(delta, stage == 2), bounds=bounds, m=25, maxiter=count, factr=2, pgtol=1e-8)

    a, _, _, _, _, z = unpack(x)
    return np.clip(z[:, :, :3].copy(), -14.0, 14.0), np.clip(np.exp(z[:, :, 3:] @ plane), 0.55, 1.60), np.clip(a, 0.04, 1.0)
