"""Independent exact posterior reference solver for hidden verification."""
import numpy as np
from scipy.special import ndtr
from numpy.polynomial.legendre import leggauss

_GL_X, _GL_W = leggauss(32)
_GL_T = 0.5 * (_GL_X + 1.0)
_GL_WT = 0.5 * _GL_W
_INV_SQRT2PI = 1.0 / np.sqrt(2.0 * np.pi)
_INV_2PI = 1.0 / (2.0 * np.pi)


def _phi(x):
    return _INV_SQRT2PI * np.exp(-0.5 * x * x)


def _bvnd_upper(a0, a1, rho):
    """Exact P(Z0 > a0, Z1 > a1) for standard bivariate normal with correlation rho."""
    a0, a1, rho = np.broadcast_arrays(
        np.asarray(a0, dtype=np.float64),
        np.asarray(a1, dtype=np.float64),
        np.asarray(rho, dtype=np.float64),
    )
    shape = a0.shape
    a0f = a0.ravel()
    a1f = a1.ravel()
    rhof = np.clip(rho.ravel(), -1.0 + 1e-15, 1.0 - 1e-15)
    out = np.empty_like(a0f)

    small = np.abs(rhof) <= 0.925
    if np.any(small):
        h = a0f[small]
        k = a1f[small]
        r = rhof[small]
        asr = np.arcsin(r)
        theta = asr[:, None] * _GL_T[None, :]
        st = np.sin(theta)
        ct2 = np.cos(theta) ** 2
        exponent = -0.5 * ((h * h + k * k)[:, None] - 2.0 * (h * k)[:, None] * st) / ct2
        integrand = np.exp(np.maximum(exponent, -745.0))
        val = ndtr(-h) * ndtr(-k) + (_INV_2PI * asr) * (integrand @ _GL_WT)
        out[small] = np.clip(val, 0.0, 1.0)

    large = ~small
    if np.any(large):
        h = a0f[large]
        k = a1f[large]
        r = rhof[large]
        neg = r < 0
        kp = np.where(neg, -k, k)
        rp = np.abs(r)
        umax = np.arccos(rp)
        t = _GL_T[None, :]
        u = umax[:, None] * (t * t)
        su = np.sin(u)
        cu = np.cos(u)
        diff2 = ((h - kp) ** 2)[:, None]
        hkp = (h * kp)[:, None]
        exponent = -0.5 * diff2 / (su * su) - hkp / (1.0 + cu)
        integrand = np.exp(np.maximum(exponent, -745.0)) * (2.0 * t)
        integral = (_INV_2PI * umax) * (integrand @ _GL_WT)
        p_pos = ndtr(-np.maximum(h, kp)) - integral
        val = np.where(neg, ndtr(-h) - p_pos, p_pos)
        out[large] = np.clip(val, 0.0, 1.0)

    return out.reshape(shape)


def _bvn_quadrant_moments(mu, cov, thresh):
    """Exact unnormalized quadrant probabilities and 1st/2nd moments for U ~ N(mu, cov)."""
    bshape = mu.shape[:-1]
    sig0 = np.sqrt(cov[..., 0, 0])
    sig1 = np.sqrt(cov[..., 1, 1])
    rho = cov[..., 0, 1] / (sig0 * sig1)
    c0 = (thresh[..., 0] - mu[..., 0]) / sig0
    c1 = (thresh[..., 1] - mu[..., 1]) / sig1

    P_raw = np.empty(bshape + (2, 2), dtype=np.float64)
    dU1 = np.empty(bshape + (2, 2, 2), dtype=np.float64)
    dU2 = np.empty(bshape + (2, 2, 2, 2), dtype=np.float64)
    gamma = np.sqrt(np.maximum(1.0 - rho * rho, 1e-30))

    for w0 in (0, 1):
        s0 = 1.0 if w0 == 1 else -1.0
        a0 = s0 * c0
        phi_a0 = _phi(a0)
        for w1 in (0, 1):
            s1 = 1.0 if w1 == 1 else -1.0
            a1 = s1 * c1
            phi_a1 = _phi(a1)
            r = s0 * s1 * rho

            P = _bvnd_upper(a0, a1, r)
            A0 = phi_a0 * ndtr(-(a1 - r * a0) / gamma)
            A1 = phi_a1 * ndtr(-(a0 - r * a1) / gamma)
            q_exp = -0.5 * (a0 * a0 - 2.0 * r * a0 * a1 + a1 * a1) / (gamma * gamma)
            B01 = (_INV_2PI * gamma) * np.exp(np.maximum(q_exp, -745.0))

            m0 = A0 + r * A1
            m1 = A1 + r * A0
            m00 = P + a0 * A0 + r * r * a1 * A1 + r * B01
            m11 = P + a1 * A1 + r * r * a0 * A0 + r * B01
            m01 = r * P + r * a0 * A0 + r * a1 * A1 + B01

            P_raw[..., w0, w1] = P
            dU1[..., w0, w1, 0] = sig0 * s0 * m0
            dU1[..., w0, w1, 1] = sig1 * s1 * m1
            dU2[..., w0, w1, 0, 0] = sig0 * sig0 * m00
            dU2[..., w0, w1, 1, 1] = sig1 * sig1 * m11
            c01 = sig0 * sig1 * s0 * s1 * m01
            dU2[..., w0, w1, 0, 1] = c01
            dU2[..., w0, w1, 1, 0] = c01

    return P_raw, dU1, dU2


def _build_design(spec):
    B = spec["B"]
    basis = spec["basis"]
    C, K, D = B.shape
    T = basis.shape[1]
    V = 3
    W0 = np.einsum("ckd,kt->ctd", B, basis, optimize=True)
    W_del = np.zeros((4, V, C, T, D), dtype=np.float64)
    delay = spec["delay"]
    for b in range(4):
        for v in range(V):
            dl = int(delay[b, v])
            if dl == 0:
                W_del[b, v] = W0
            elif dl > 0:
                if dl < T:
                    W_del[b, v, :, dl:, :] = W0[:, :T - dl, :]
            else:
                adl = -dl
                if adl < T:
                    W_del[b, v, :, :T - adl, :] = W0[:, adl:, :]
    active = np.stack([spec["mix"], spec["backup"]], axis=0)
    return np.einsum("dbvce,bvetm->dbvctm", active, W_del, optimize=True)


def exact_posterior(spec, views, x, t, alphas_cumprod):
    """Compute exact conditional (m, S, L, H) given spec, views, x, t."""
    P, V, C, T = views.shape
    B = spec["B"]
    _, K, D = B.shape
    R = spec["artifact"].shape[3]
    ND = D + R

    q = float(alphas_cumprod[int(t)])
    sq = np.sqrt(q)
    omq = 1.0 - q

    masks = spec["masks"]
    pattern = spec["pattern"]
    artifact = spec["artifact"]
    color = spec["color"]
    sigma = spec["sigma"]
    rho = spec["rho"]
    gain = spec["gain"]
    settle = spec["settle"]

    G = _build_design(spec)
    F = B.reshape(C * K, D)
    y_tgt = x.reshape(P, C * K) @ F

    used_masks = np.unique(pattern)
    Q_ss = np.zeros((4, 2, 4, V, D, D), dtype=np.float64)
    Q_su = np.zeros((4, 2, 4, V, D, R), dtype=np.float64)
    Q_uu = np.zeros((4, R, R), dtype=np.float64)
    g_s = np.zeros((P, 2, 4, V, D), dtype=np.float64)
    g_u = np.zeros((P, R), dtype=np.float64)

    for m in used_masks:
        p_idx = np.where(pattern == m)[0]
        for v in range(V):
            for c in range(C):
                idx = np.flatnonzero(masks[m, v, c])
                if len(idx) == 0:
                    continue
                diff = np.abs(idx[:, None] - idx[None, :])
                cov = (sigma[v, c] ** 2) * (rho[v, c] ** diff)
                L_chol = np.linalg.cholesky(cov)

                G_sub = G[:, :, v, c, idx, :].transpose(2, 0, 1, 3).reshape(len(idx), 8 * D)
                H_sub = artifact[v, c, idx, :]
                y_sub = views[p_idx, v, c][:, idx].T
                GHY = np.concatenate([G_sub, H_sub, y_sub], axis=1)
                W_GHY = np.linalg.solve(L_chol, GHY)
                W_G = W_GHY[:, :8 * D].reshape(len(idx), 8, D).transpose(1, 0, 2)
                W_H = W_GHY[:, 8 * D:8 * D + R]
                W_Y = W_GHY[:, 8 * D + R:]

                Q_ss[m, :, :, v] += np.matmul(np.swapaxes(W_G, -1, -2), W_G).reshape(2, 4, D, D)
                Q_su[m, :, :, v] += np.matmul(np.swapaxes(W_G, -1, -2), W_H[None, :, :]).reshape(2, 4, D, R)
                Q_uu[m] += W_H.T @ W_H

                # g_s[p_idx, d, b, v] += W_G^T @ W_Y
                g_s_vc = np.einsum("kim,ip->pkm", W_G, W_Y, optimize=True)
                g_s[p_idx, :, :, v, :] += g_s_vc.reshape(len(p_idx), 2, 4, D)
                g_u[p_idx, :] += W_Y.T @ W_H

    C_a = np.linalg.cholesky(spec["prior"])
    T_a = np.zeros((4, ND, ND), dtype=np.float64)
    T_a[:, :D, :D] = C_a
    T_a[:, D:, D:] = np.eye(R)

    signs = np.array([1.0, -1.0])
    alpha_v = signs[None, None, :, None, None] * gain[None, None, None, None, :] * settle[:, :, None, :, :]

    J_obs_m = np.zeros((4, 4, 2, 2, 5, ND, ND), dtype=np.float64)
    for m in used_masks:
        J_ss = np.einsum("dbekv,dbvij->bdekij", alpha_v ** 2, Q_ss[m], optimize=True)
        J_ss += (q / omq) * np.eye(D)[None, None, None, None, :, :]
        J_su_raw = np.einsum("dbekv,dbvir->bdekir", alpha_v, Q_su[m], optimize=True)
        J_su = np.einsum("bdekir,brj->bdekij", J_su_raw, color, optimize=True)
        J_uu = np.einsum("bri,rs,bsj->bij", color, Q_uu[m], color, optimize=True)

        J_obs_m[m, :, :, :, :, :D, :D] = J_ss
        J_obs_m[m, :, :, :, :, :D, D:] = J_su
        J_obs_m[m, :, :, :, :, D:, :D] = np.swapaxes(J_su, -1, -2)
        J_obs_m[m, :, :, :, :, D:, D:] = J_uu[:, None, None, None, :, :]

    J_h_m = np.einsum("aip,mbdekij,ajq->mabdekpq", T_a, J_obs_m, T_a, optimize=True)

    eta_s = np.einsum("dbekv,pdbvi->pbdeki", alpha_v, g_s, optimize=True) + (sq / omq) * y_tgt[:, None, None, None, None, :]
    eta_u = np.einsum("bri,pr->pbi", color, g_u, optimize=True)
    eta_obs = np.empty((P, 4, 2, 2, 5, ND), dtype=np.float64)
    eta_obs[..., :D] = eta_s
    eta_obs[..., D:] = eta_u[:, :, None, None, None, :]
    eta_h = np.einsum("aio,pbdeki->pabdeko", T_a, eta_obs, optimize=True)

    drift = spec["drift"]
    Q_inv = np.empty((4, 4, 4, ND, ND), dtype=np.float64)
    logdet_Q = np.empty((4, 4, 4), dtype=np.float64)
    I16 = np.eye(ND)
    for a in range(4):
        for b in range(4):
            for k in range(4):
                A = drift[a, b, k]
                Qk = 0.5 * ((I16 - A @ A.T) + (I16 - A @ A.T).T)
                Lc = np.linalg.cholesky(Qk)
                logdet_Q[a, b, k] = 2.0 * np.sum(np.log(np.diag(Lc)))
                invLc = np.linalg.solve(Lc, I16)
                Q_inv[a, b, k] = invLc.T @ invLc

    Lam_prior = {}
    half_ld_prior = {}
    for n in range(1, min(5, P) + 1):
        dim = ND * n
        Lp = np.zeros((4, 4, dim, dim), dtype=np.float64)
        hld = np.zeros((4, 4), dtype=np.float64)
        for a in range(4):
            for b in range(4):
                Lp[a, b, :ND, :ND] = I16
                for k in range(n - 1):
                    A = drift[a, b, k]
                    Qi = Q_inv[a, b, k]
                    s0, s1 = k * ND, (k + 1) * ND
                    Lp[a, b, s0:s0 + ND, s0:s0 + ND] += A.T @ Qi @ A
                    Lp[a, b, s1:s1 + ND, s1:s1 + ND] += Qi
                    off = -A.T @ Qi
                    Lp[a, b, s0:s0 + ND, s1:s1 + ND] = off
                    Lp[a, b, s1:s1 + ND, s0:s0 + ND] = off.T
                    hld[a, b] -= 0.5 * logdet_Q[a, b, k]
        Lam_prior[n] = Lp
        half_ld_prior[n] = hld

    monitor = spec["monitor"]
    jitter = spec["jitter"]
    threshold = spec["threshold"]

    ep_data = {}
    for r in range(P):
        max_n = min(5, P - r)
        for n in range(1, max_n + 1):
            dim = ND * n
            Lam = np.broadcast_to(Lam_prior[n][:, :, None, None, :, :], (4, 4, 2, 2, dim, dim)).copy()
            eta = np.empty((4, 4, 2, 2, dim), dtype=np.float64)
            for k in range(n):
                p = r + k
                mp = pattern[p]
                sl = slice(k * ND, (k + 1) * ND)
                Lam[:, :, :, :, sl, sl] += J_h_m[mp, :, :, :, :, k]
                eta[:, :, :, :, sl] = eta_h[p, :, :, :, :, k]

            Lam = 0.5 * (Lam + np.swapaxes(Lam, -1, -2))
            Lc = np.linalg.cholesky(Lam)
            half_ld_post = np.sum(np.log(np.diagonal(Lc, axis1=-2, axis2=-1)), axis=-1)

            z_eta = np.linalg.solve(Lc, eta[..., None])[..., 0]
            mu_h = np.linalg.solve(np.swapaxes(Lc, -1, -2), z_eta[..., None])[..., 0]
            logZ = half_ld_prior[n][:, :, None, None] - half_ld_post + 0.5 * np.sum(z_eta * z_eta, axis=-1)

            eye_d = np.broadcast_to(np.eye(dim), (4, 4, 2, 2, dim, dim))
            inv_Lc = np.linalg.solve(Lc, eye_d)
            Sig_h = np.matmul(np.swapaxes(inv_Lc, -1, -2), inv_Lc)

            if r + n == P:
                mu_blocks = mu_h.reshape(4, 4, 2, 2, n, ND)[..., :D]
                Sig_blocks = Sig_h.reshape(4, 4, 2, 2, n, ND, n, ND)
                Sig_diag = np.stack([Sig_blocks[..., k, :D, k, :D] for k in range(n)], axis=4)
                Ehh_diag = Sig_diag + mu_blocks[..., :, None] * mu_blocks[..., None, :]
                if n > 1:
                    Sig_off = np.stack([Sig_blocks[..., k, :D, k + 1, :D] for k in range(n - 1)], axis=4)
                    Ehh_off = Sig_off + mu_blocks[..., :-1, :, None] * mu_blocks[..., 1:, None, :]
                else:
                    Ehh_off = np.zeros((4, 4, 2, 2, 0, D, D), dtype=np.float64)
                ep_data[(r, n)] = dict(
                    terminal=True, logZ=logZ,
                    mu=mu_blocks, Ehh_diag=Ehh_diag, Ehh_off=Ehh_off,
                )
            else:
                M = monitor[:, :, :n, :, :].transpose(0, 1, 3, 2, 4).reshape(4, 4, 2, dim) / np.sqrt(n)
                M_b = M[:, :, None, None, :, :]
                mu_U = np.matmul(M_b, mu_h[..., None])[..., 0]
                Sig_h_MT = np.matmul(Sig_h, np.swapaxes(M_b, -1, -2))
                Sig_U = np.matmul(M_b, Sig_h_MT) + jitter[:, :, None, None, :, :]
                Sig_U = 0.5 * (Sig_U + np.swapaxes(Sig_U, -1, -2))
                det_U = Sig_U[..., 0, 0] * Sig_U[..., 1, 1] - Sig_U[..., 0, 1] ** 2
                inv_Sig_U = np.empty_like(Sig_U)
                inv_Sig_U[..., 0, 0] = Sig_U[..., 1, 1] / det_U
                inv_Sig_U[..., 1, 1] = Sig_U[..., 0, 0] / det_U
                inv_Sig_U[..., 0, 1] = -Sig_U[..., 0, 1] / det_U
                inv_Sig_U[..., 1, 0] = -Sig_U[..., 0, 1] / det_U
                K_gain = np.matmul(Sig_h_MT, inv_Sig_U)

                P_raw, dU1, dU2 = _bvn_quadrant_moments(mu_U, Sig_U, threshold[:, :, None, None, :])
                P_wt = 0.98 * P_raw + 0.005
                ratio = 0.98 / P_wt

                dU1_flat = dU1.reshape(4, 4, 2, 2, 4, 2)
                delta_mu = np.matmul(K_gain, np.swapaxes(dU1_flat, -1, -2)).swapaxes(-1, -2).reshape(4, 4, 2, 2, 2, 2, dim)
                delta_mu *= ratio[..., None]
                mu_w = mu_h[:, :, :, :, None, None, :] + delta_mu

                dC = ratio[..., None, None] * (dU2 - P_raw[..., None, None] * Sig_U[:, :, :, :, None, None, :, :])
                mu_w_blk = mu_w.reshape(4, 4, 2, 2, 2, 2, n, ND)[..., :D]
                mu_h_blk = mu_h.reshape(4, 4, 2, 2, n, ND)[..., :D]
                dmu_blk = delta_mu.reshape(4, 4, 2, 2, 2, 2, n, ND)[..., :D]
                K_blk = K_gain.reshape(4, 4, 2, 2, n, ND, 2)[..., :D, :]
                Sig_blocks = Sig_h.reshape(4, 4, 2, 2, n, ND, n, ND)

                K_dC = np.matmul(K_blk[:, :, :, :, None, None, :, :, :], dC[:, :, :, :, :, :, None, :, :])
                corr_diag = np.matmul(K_dC, np.swapaxes(K_blk[:, :, :, :, None, None, :, :, :], -1, -2))
                Sig_diag = np.stack([Sig_blocks[..., k, :D, k, :D] for k in range(n)], axis=4)
                Ehh_diag = (
                    Sig_diag[:, :, :, :, None, None, :, :, :]
                    + corr_diag
                    + (mu_h_blk[..., :, None] * mu_h_blk[..., None, :])[:, :, :, :, None, None, :, :, :]
                    + mu_h_blk[:, :, :, :, None, None, :, :, None] * dmu_blk[..., None, :]
                    + dmu_blk[..., :, None] * mu_h_blk[:, :, :, :, None, None, :, None, :]
                )
                if n > 1:
                    corr_off = np.matmul(K_dC[..., :-1, :, :], np.swapaxes(K_blk[:, :, :, :, None, None, 1:, :, :], -1, -2))
                    Sig_off = np.stack([Sig_blocks[..., k, :D, k + 1, :D] for k in range(n - 1)], axis=4)
                    mh0, mh1 = mu_h_blk[..., :-1, :], mu_h_blk[..., 1:, :]
                    dm0, dm1 = dmu_blk[..., :-1, :], dmu_blk[..., 1:, :]
                    Ehh_off = (
                        Sig_off[:, :, :, :, None, None, :, :, :]
                        + corr_off
                        + (mh0[..., :, None] * mh1[..., None, :])[:, :, :, :, None, None, :, :, :]
                        + mh0[:, :, :, :, None, None, :, :, None] * dm1[..., None, :]
                        + dm0[..., :, None] * mh1[:, :, :, :, None, None, :, None, :]
                    )
                else:
                    Ehh_off = np.zeros((4, 4, 2, 2, 2, 2, 0, D, D), dtype=np.float64)

                ep_data[(r, n)] = dict(
                    terminal=False, logZ=logZ, P_wt=P_wt,
                    mu=mu_w_blk, Ehh_diag=Ehh_diag, Ehh_off=Ehh_off,
                )

    patch_shift = np.array([float(np.max(ep_data[(p, 1)]["logZ"])) for p in range(P)])
    cum_shift = np.concatenate([[0.0], np.cumsum(patch_shift)])

    jump = spec["jump"]
    duration = spec["duration"]
    flip = spec["flip"]
    TA = np.einsum("abA,AbL->abAL", jump[0], duration[0], optimize=True)
    TB = np.einsum("baB,BaL->abBL", jump[1], duration[1], optimize=True)
    TB0 = TB * (1.0 - flip)[:, :, :, None]
    TB1 = TB * flip[:, :, :, None]

    M_ed_0 = np.zeros((2, 2, 2, 2, 2, 2), dtype=np.float64)
    M_ed_1 = np.zeros((2, 2, 2, 2, 2, 2), dtype=np.float64)
    for d in (0, 1):
        for e in (0, 1):
            for w0 in (0, 1):
                for w1 in (0, 1):
                    dn = max(d, w1)
                    M_ed_0[d, e, w0, w1, dn, (e + w0) % 2] = 1.0
                    M_ed_1[d, e, w0, w1, dn, (e + w0 + 1) % 2] = 1.0

    L_ep = {}
    Z_term = {}
    for (r, n), dat in ep_data.items():
        sh = cum_shift[r + n] - cum_shift[r]
        z_scaled = np.exp(dat["logZ"] - sh)
        if dat["terminal"]:
            Z_term[(r, n)] = z_scaled
        else:
            L_ep[(r, n)] = z_scaled[..., None, None] * dat["P_wt"]

    alpha = np.zeros((P, 4, 4, 5, 5, 2, 2), dtype=np.float64)
    alpha[0, :, :, :, :, 0, :] = (
        spec["start"][:, :, None, None, None]
        * duration[0, :, :, :, None, None]
        * duration[1].transpose(1, 0, 2)[:, :, None, :, None]
        * spec["relay"][:, :, None, None, :]
    )
    alpha_s = np.zeros((P, 4, 4, 5, 5, 2, 2, D), dtype=np.float64)

    for r in range(P - 1):
        max_n = min(5, P - 1 - r)
        for n in range(1, max_n + 1):
            t_next = r + n
            ar = alpha[r]
            L_rn = L_ep[(r, n)]

            L0 = np.einsum("abdeuv,deuvDE->abdeDE", L_rn, M_ed_0, optimize=True)
            L1 = np.einsum("abdeuv,deuvDE->abdeDE", L_rn, M_ed_1, optimize=True)
            if n < 5:
                tmp = np.einsum("abjde,abdeDE->abjDE", ar[:, :, n - 1, n:, :, :], L0, optimize=True)
                alpha[t_next, :, :, :, :5 - n, :, :] += np.einsum("abjDE,abAi->AbijDE", tmp, TA, optimize=True)

                a_nb = ar[:, :, n:, n - 1, :, :]
                tmp0 = np.einsum("abide,abdeDE->abiDE", a_nb, L0, optimize=True)
                tmp1 = np.einsum("abide,abdeDE->abiDE", a_nb, L1, optimize=True)
                alpha[t_next, :, :, :5 - n, :, :, :] += (
                    np.einsum("abiDE,abBj->aBijDE", tmp0, TB0, optimize=True)
                    + np.einsum("abiDE,abBj->aBijDE", tmp1, TB1, optimize=True)
                )
            a_ab = ar[:, :, n - 1, n - 1, :, :]
            tmp0 = np.einsum("abde,abdeDE->abDE", a_ab, L0, optimize=True)
            tmp1 = np.einsum("abde,abdeDE->abDE", a_ab, L1, optimize=True)
            Z0 = np.einsum("abDE,abBj->abBjDE", tmp0, TB0, optimize=True) + np.einsum("abDE,abBj->abBjDE", tmp1, TB1, optimize=True)
            alpha[t_next] += np.einsum("abBjDE,abAi->ABijDE", Z0, TA, optimize=True)

            mu_s = np.einsum("amk,abdeuvk->abdeuvm", C_a, ep_data[(r, n)]["mu"][..., -1, :], optimize=True)
            L_s = L_rn[..., None] * mu_s
            Ls0 = np.einsum("abdeuvm,deuvDE->abdeDEm", L_s, M_ed_0, optimize=True)
            Ls1 = np.einsum("abdeuvm,deuvDE->abdeDEm", L_s, M_ed_1, optimize=True)
            if n < 5:
                tmp = np.einsum("abjde,abdeDEm->abjDEm", ar[:, :, n - 1, n:, :, :], Ls0, optimize=True)
                alpha_s[t_next, :, :, :, :5 - n, :, :, :] += np.einsum("abjDEm,abAi->AbijDEm", tmp, TA, optimize=True)

                a_nb = ar[:, :, n:, n - 1, :, :]
                tmp0 = np.einsum("abide,abdeDEm->abiDEm", a_nb, Ls0, optimize=True)
                tmp1 = np.einsum("abide,abdeDEm->abiDEm", a_nb, Ls1, optimize=True)
                alpha_s[t_next, :, :, :5 - n, :, :, :, :] += (
                    np.einsum("abiDEm,abBj->aBijDEm", tmp0, TB0, optimize=True)
                    + np.einsum("abiDEm,abBj->aBijDEm", tmp1, TB1, optimize=True)
                )
            tmp0 = np.einsum("abde,abdeDEm->abDEm", a_ab, Ls0, optimize=True)
            tmp1 = np.einsum("abde,abdeDEm->abDEm", a_ab, Ls1, optimize=True)
            Z0 = np.einsum("abDEm,abBj->abBjDEm", tmp0, TB0, optimize=True) + np.einsum("abDEm,abBj->abBjDEm", tmp1, TB1, optimize=True)
            alpha_s[t_next] += np.einsum("abBjDEm,abAi->ABijDEm", Z0, TA, optimize=True)

    beta = np.zeros((P, 4, 4, 5, 5, 2, 2), dtype=np.float64)
    beta_s = np.zeros((P, 4, 4, 5, 5, 2, 2, D), dtype=np.float64)
    W_nt = {}
    W_t = {}

    for r in range(P - 1, -1, -1):
        n_rem = P - r
        if n_rem <= 5:
            zt = Z_term[(r, n_rem)]
            beta[r, :, :, n_rem - 1:, n_rem - 1:, :, :] = zt[:, :, None, None, :, :]
            mu0_s = np.einsum("amk,abdek->abdem", C_a, ep_data[(r, n_rem)]["mu"][..., 0, :], optimize=True)
            beta_s[r, :, :, n_rem - 1:, n_rem - 1:, :, :, :] = (zt[..., None] * mu0_s)[:, :, None, None, :, :, :]

        max_n = min(5, P - 1 - r)
        for n in range(1, max_n + 1):
            t_next = r + n
            bt = beta[t_next]
            L_rn = L_ep[(r, n)]
            mu0_s = np.einsum("amk,abdeuvk->abdeuvm", C_a, ep_data[(r, n)]["mu"][..., 0, :], optimize=True)
            L_mu0 = L_rn[..., None] * mu0_s

            if n < 5:
                fut_na = np.einsum("abAi,AbijDE->abjDE", TA, bt[:, :, :, :5 - n, :, :], optimize=True)
                fut_na_uv = np.einsum("abjDE,deuvDE->abjdeuv", fut_na, M_ed_0, optimize=True)
                beta[r, :, :, n - 1, n:, :, :] = np.einsum("abjdeuv,abdeuv->abjde", fut_na_uv, L_rn, optimize=True)
                beta_s[r, :, :, n - 1, n:, :, :, :] = np.einsum("abjdeuv,abdeuvm->abjdem", fut_na_uv, L_mu0, optimize=True)

                fut_nb0 = np.einsum("abBj,aBijDE->abiDE", TB0, bt[:, :, :5 - n, :, :, :], optimize=True)
                fut_nb1 = np.einsum("abBj,aBijDE->abiDE", TB1, bt[:, :, :5 - n, :, :, :], optimize=True)
                fut_nb_uv = (
                    np.einsum("abiDE,deuvDE->abideuv", fut_nb0, M_ed_0, optimize=True)
                    + np.einsum("abiDE,deuvDE->abideuv", fut_nb1, M_ed_1, optimize=True)
                )
                beta[r, :, :, n:, n - 1, :, :] = np.einsum("abideuv,abdeuv->abide", fut_nb_uv, L_rn, optimize=True)
                beta_s[r, :, :, n:, n - 1, :, :, :] = np.einsum("abideuv,abdeuvm->abidem", fut_nb_uv, L_mu0, optimize=True)

            tmp_A = np.einsum("abAi,ABijDE->abBjDE", TA, bt, optimize=True)
            fut_ab0 = np.einsum("abBj,abBjDE->abDE", TB0, tmp_A, optimize=True)
            fut_ab1 = np.einsum("abBj,abBjDE->abDE", TB1, tmp_A, optimize=True)
            fut_ab_uv = (
                np.einsum("abDE,deuvDE->abdeuv", fut_ab0, M_ed_0, optimize=True)
                + np.einsum("abDE,deuvDE->abdeuv", fut_ab1, M_ed_1, optimize=True)
            )
            beta[r, :, :, n - 1, n - 1, :, :] = np.einsum("abdeuv,abdeuv->abde", fut_ab_uv, L_rn, optimize=True)
            beta_s[r, :, :, n - 1, n - 1, :, :, :] = np.einsum("abdeuv,abdeuvm->abdem", fut_ab_uv, L_mu0, optimize=True)

            w_uv = alpha[r, :, :, n - 1, n - 1, :, :][..., None, None] * L_rn * fut_ab_uv
            if n < 5:
                w_uv += np.einsum("abjde,abjdeuv->abdeuv", alpha[r, :, :, n - 1, n:, :, :], fut_na_uv, optimize=True) * L_rn
                w_uv += np.einsum("abide,abideuv->abdeuv", alpha[r, :, :, n:, n - 1, :, :], fut_nb_uv, optimize=True) * L_rn
            W_nt[(r, n)] = w_uv

    Z_total = float(np.sum(alpha[0] * beta[0]))
    for r in range(max(0, P - 5), P):
        n_rem = P - r
        w_t = np.sum(alpha[r, :, :, n_rem - 1:, n_rem - 1:, :, :], axis=(2, 3)) * Z_term[(r, n_rem)]
        W_t[(r, n_rem)] = w_t / Z_total

    H = np.zeros((P, 5, 5), dtype=np.float64)
    for r in range(P):
        post_r = np.sum(alpha[r] * beta[r], axis=(0, 1, 4, 5)) / Z_total
        for la in range(5):
            for lb in range(5):
                w = post_r[la, lb]
                if w == 0.0:
                    continue
                n_ep = min(la + 1, lb + 1, P - r)
                for k in range(n_ep):
                    H[r + k, la - k, lb - k] += w

    m = np.zeros((P, D), dtype=np.float64)
    E_ss = np.zeros((P, D, D), dtype=np.float64)
    E_lag = np.zeros((P - 1, D, D), dtype=np.float64)

    for (r, n), dat in ep_data.items():
        if dat["terminal"]:
            W = W_t[(r, n)]
            mu_a = np.einsum("abde,abdekm->akm", W, dat["mu"], optimize=True)
            diag_a = np.einsum("abde,abdekij->akij", W, dat["Ehh_diag"], optimize=True)
            m[r:r + n] += np.einsum("ami,aki->km", C_a, mu_a, optimize=True)
            E_ss[r:r + n] += np.einsum("ami,akij,anj->kmn", C_a, diag_a, C_a, optimize=True)
            if n > 1:
                off_a = np.einsum("abde,abdekij->akij", W, dat["Ehh_off"], optimize=True)
                E_lag[r:r + n - 1] += np.einsum("ami,akij,anj->kmn", C_a, off_a, C_a, optimize=True)
        else:
            W = W_nt[(r, n)] / Z_total
            mu_a = np.einsum("abdeuv,abdeuvkm->akm", W, dat["mu"], optimize=True)
            diag_a = np.einsum("abdeuv,abdeuvkij->akij", W, dat["Ehh_diag"], optimize=True)
            m[r:r + n] += np.einsum("ami,aki->km", C_a, mu_a, optimize=True)
            E_ss[r:r + n] += np.einsum("ami,akij,anj->kmn", C_a, diag_a, C_a, optimize=True)
            if n > 1:
                off_a = np.einsum("abdeuv,abdeuvkij->akij", W, dat["Ehh_off"], optimize=True)
                E_lag[r:r + n - 1] += np.einsum("ami,akij,anj->kmn", C_a, off_a, C_a, optimize=True)

    for t_b in range(1, P):
        E_lag[t_b - 1] += np.einsum("abijdem,abijden->mn", alpha_s[t_b], beta_s[t_b], optimize=True) / Z_total

    S = E_ss - m[:, :, None] * m[:, None, :]
    S = 0.5 * (S + np.swapaxes(S, -1, -2))
    L = E_lag - m[:-1, :, None] * m[1:, None, :]
    return m, S, L, H
