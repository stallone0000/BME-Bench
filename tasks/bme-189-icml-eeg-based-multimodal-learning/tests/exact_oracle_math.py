"""Independent exact Lorentz geometry, HSMM-HMM smoothing, and CONTRACT.md metric evaluator."""
import numpy as np
import torch


def lorentz_inner(x, y, keepdim=True):
    return (x * y).sum(-1, keepdim=keepdim) - 2.0 * (x[..., :1] * y[..., :1]).sum(-1, keepdim=keepdim)


def ref_frechet_midpoint(x, k, w=None, max_iter=100, tol=1e-13):
    """Exact Riemannian Frechet mean on upper hyperboloid H^D_k via Majorization-Minimization."""
    k_t = torch.as_tensor(k, dtype=torch.float64, device=x.device)
    squeeze_m = False
    if w is None:
        P = x.shape[-2]
        wn = torch.full((*x.shape[:-2], 1, P), 1.0 / P, dtype=torch.float64, device=x.device)
        squeeze_m = True
    else:
        wn = w.to(dtype=torch.float64)
        wn = wn / wn.sum(dim=-1, keepdim=True)

    avg = torch.matmul(wn, x)
    denom = (-lorentz_inner(avg, avg, keepdim=True)).clamp_min(1e-30).sqrt()
    p = k_t.sqrt() * avg / denom

    x_flip = x.clone()
    x_flip[..., 0].neg_()

    for _ in range(max_iter):
        ip = torch.matmul(p, x_flip.transpose(-1, -2))
        c = (-ip / k_t).clamp_min(1.0)
        theta = torch.acosh(c)
        small = theta < 1e-5
        t2 = theta * theta
        ratio_small = 1.0 - t2 / 6.0 + 7.0 * t2 * t2 / 360.0
        ratio_large = theta / torch.sinh(theta.clamp_min(1e-5))
        ratio = torch.where(small, ratio_small, ratio_large)

        alpha = wn * ratio
        v = torch.matmul(alpha, x)
        v_norm = (-lorentz_inner(v, v, keepdim=True)).clamp_min(1e-30).sqrt()
        p_new = k_t.sqrt() * v / v_norm
        if (p_new - p).abs().max().item() < tol:
            p = p_new
            break
        p = p_new

    if squeeze_m:
        p = p.squeeze(-2)
    return p


def ref_similarity(inner_products, k):
    """Exact negative squared intrinsic geodesic distance on H^D_k."""
    k_t = torch.as_tensor(k, dtype=inner_products.dtype, device=inner_products.device)
    c = (-inner_products / k_t).clamp_min(1.0)
    d = torch.acosh(c)
    return -k_t * (d * d)


def frechet_grad_norm(p, x, k, w=None):
    """Compute max Riemannian gradient norm of F(p) = 0.5 * sum w_j d_L(p, x_j)^2."""
    k_t = torch.as_tensor(k, dtype=torch.float64, device=x.device)
    if w is None:
        P = x.shape[-2]
        wn = torch.full((*x.shape[:-2], 1, P), 1.0 / P, dtype=torch.float64, device=x.device)
        p_use = p.unsqueeze(-2)
    else:
        wn = w.to(dtype=torch.float64)
        wn = wn / wn.sum(dim=-1, keepdim=True)
        p_use = p

    x_flip = x.clone()
    x_flip[..., 0].neg_()
    ip = torch.matmul(p_use, x_flip.transpose(-1, -2))
    c = (-ip / k_t).clamp_min(1.0)
    theta = torch.acosh(c)
    small = theta < 1e-5
    t2 = theta * theta
    ratio = torch.where(
        small,
        1.0 - t2 / 6.0 + 7.0 * t2 * t2 / 360.0,
        theta / torch.sinh(theta.clamp_min(1e-5)),
    )
    term1 = torch.matmul(wn * ratio, x)
    term2 = (wn * ratio * c).sum(dim=-1, keepdim=True) * p_use
    grad = -(term1 - term2)
    return lorentz_inner(grad, grad, keepdim=False).clamp_min(0.0).sqrt().max().item()


def exact_edge_posterior(case):
    """Exact full-sequence forward-backward posterior edge marginals q[b, t, 729]."""
    waves = case["waves"]
    y = case["y"]
    gain = case["gain"]
    mask = case["mask"]
    delay = case["delay"]
    mix = case["mix"]
    cov = case["cov"]
    retain = case["retain"]
    p0 = case["p0"]
    renew = case["renew"]
    dwell = case["dwell"]
    init = case["init"]
    source = case["source"]
    h0 = case["h0"]
    contact = case["contact"]

    B, T = mask.shape
    src_pair = np.empty((4, 3, 9, 100), dtype=np.float64)
    for h in range(4):
        for m in range(3):
            d = int(delay[h, m])
            for u in range(3):
                for v in range(3):
                    idx = 3 * u + v
                    src_pair[h, m, idx, :d] = waves[m, u, 100 - d:]
                    src_pair[h, m, idx, d:] = waves[m, v, :100 - d]

    e_idx = np.arange(729)
    ci = e_idx // 27
    cj = e_idx % 27
    p0_idx = 3 * (ci // 9) + (cj // 9)
    p1_idx = 3 * ((ci // 3) % 3) + ((cj // 3) % 3)
    p2_idx = 3 * (ci % 3) + (cj % 3)

    obs_info = {}
    for mv in range(8):
        obs_ch = [o for o in range(3) if (mv >> o) & 1]
        if not obs_ch:
            obs_info[mv] = None
            continue
        obs_idx = np.concatenate([np.arange(100 * o, 100 * o + 100) for o in obs_ch])
        n_obs = len(obs_idx)
        logdet = np.empty(4, dtype=np.float64)
        phi_inv = np.empty((4, 3, 9, n_obs), dtype=np.float64)
        gram = np.empty((4, 3, 3, 9, 9), dtype=np.float64)
        chol_L = np.empty((4, n_obs, n_obs), dtype=np.float64)
        for h in range(4):
            C_sub = cov[h][np.ix_(obs_idx, obs_idx)]
            L = np.linalg.cholesky(C_sub)
            chol_L[h] = L
            logdet[h] = 2.0 * np.log(np.diag(L)).sum()
            phis = []
            for m in range(3):
                coeff = mix[h, obs_ch, m]
                phi_m = (coeff[None, :, None] * src_pair[h, m, :, None, :]).reshape(9, n_obs)
                phis.append(phi_m)
                z = np.linalg.solve(L, phi_m.T)
                phi_inv[h, m] = np.linalg.solve(L.T, z).T
            for m1 in range(3):
                for m2 in range(3):
                    gram[h, m1, m2] = phis[m1] @ phi_inv[h, m2].T
        obs_info[mv] = (obs_idx, n_obs, logdet, chol_L, phi_inv, gram)

    log_retain = np.log(np.clip(retain, 1e-300, 1.0))
    L_log = np.empty((B, T, 4, 729), dtype=np.float64)
    y_flat = y.reshape(B, T, 300)

    for mv in range(8):
        pos = np.argwhere(mask == mv)
        if len(pos) == 0:
            continue
        bs = pos[:, 0]
        ts = pos[:, 1]
        if mv == 0:
            L_log[bs, ts] = log_retain[:, 0][None, :, None]
            continue
        obs_idx, n_obs, logdet, chol_L, phi_inv, gram = obs_info[mv]
        y_sel = y_flat[bs, ts][:, obs_idx]
        g_sel = gain[bs, ts]
        const = -0.5 * n_obs * np.log(2.0 * np.pi)
        out = np.empty((len(bs), 4, 729), dtype=np.float64)
        for h in range(4):
            z = np.linalg.solve(chol_L[h], y_sel.T)
            y_quad = np.sum(z * z, axis=0)
            lin0 = g_sel[:, 0:1] * (y_sel @ phi_inv[h, 0].T)
            lin1 = g_sel[:, 1:2] * (y_sel @ phi_inv[h, 1].T)
            lin2 = g_sel[:, 2:3] * (y_sel @ phi_inv[h, 2].T)
            d0 = (g_sel[:, 0:1] ** 2) * np.diag(gram[h, 0, 0])[None, :]
            d1 = (g_sel[:, 1:2] ** 2) * np.diag(gram[h, 1, 1])[None, :]
            d2 = (g_sel[:, 2:3] ** 2) * np.diag(gram[h, 2, 2])[None, :]
            c01 = (2.0 * g_sel[:, 0] * g_sel[:, 1])[:, None] * gram[h, 0, 1][p0_idx, p1_idx][None, :]
            c02 = (2.0 * g_sel[:, 0] * g_sel[:, 2])[:, None] * gram[h, 0, 2][p0_idx, p2_idx][None, :]
            c12 = (2.0 * g_sel[:, 1] * g_sel[:, 2])[:, None] * gram[h, 1, 2][p1_idx, p2_idx][None, :]
            q_form = (
                y_quad[:, None]
                - 2.0 * (lin0[:, p0_idx] + lin1[:, p1_idx] + lin2[:, p2_idx])
                + d0[:, p0_idx] + d1[:, p1_idx] + d2[:, p2_idx]
                + c01 + c02 + c12
            )
            out[:, h, :] = log_retain[h, mv] + const - 0.5 * logdet[h] - 0.5 * q_form
        L_log[bs, ts] = out

    L_max = L_log.max(axis=(2, 3), keepdims=True)
    L_prob = np.exp(L_log - L_max).reshape(B, T, 4, 27, 27)

    T_mr = np.zeros((5, 4, 5, 4), dtype=np.float64)
    for s in range(5):
        for r_idx in range(1, 4):
            T_mr[s, r_idx, s, r_idx - 1] = 1.0
        for s_next in range(5):
            T_mr[s, 0, s_next, :] = renew[s, s_next] * dwell[s_next, :]
    T_mr_flat = T_mr.reshape(20, 20)

    tilde_alphas = np.empty((T, B, 5, 4, 4, 27), dtype=np.float64)
    scales = np.empty((T, B), dtype=np.float64)

    h_init = np.einsum("h,shk->sk", h0, contact)
    ta0 = p0[:, None, None, None] * dwell[:, :, None, None] * h_init[:, None, :, None] * init[:, None, None, :]
    ta = np.broadcast_to(ta0[None], (B, 5, 4, 4, 27)).copy()

    for t in range(T):
        tilde_alphas[t] = ta
        W_t = source[None, :, None, :, :] * L_prob[:, t, None, :, :, :]
        alpha = np.einsum("bsrhi,bshij->bsrhj", ta, W_t)
        sc = alpha.sum(axis=(1, 2, 3, 4))
        scales[t] = sc
        alpha /= sc[:, None, None, None, None]
        if t < T - 1:
            a_mr = np.einsum("bmhj,mn->bnhj", alpha.reshape(B, 20, 4, 27), T_mr_flat).reshape(B, 5, 4, 4, 27)
            ta = np.einsum("bsrhi,shk->bsrki", a_mr, contact)

    q = np.empty((B, T, 729), dtype=np.float64)
    beta = np.ones((B, 5, 4, 4, 27), dtype=np.float64)
    for t in range(T - 1, -1, -1):
        W_t = source[None, :, None, :, :] * L_prob[:, t, None, :, :, :]
        M_t = np.einsum("bsrhi,bsrhj->bshij", tilde_alphas[t], beta)
        edge_unnorm = np.einsum("bshij,bshij->bij", M_t, W_t).reshape(B, 729)
        edge_unnorm /= edge_unnorm.sum(axis=1, keepdims=True)
        q[:, t, :] = edge_unnorm
        if t > 0:
            tb = np.einsum("bshij,bsrhj->bsrhi", W_t, beta)
            hb = np.einsum("shk,bsrki->bsrhi", contact, tb)
            beta = np.einsum("mn,bnhi->bmhi", T_mr_flat, hb.reshape(B, 20, 4, 27)).reshape(B, 5, 4, 4, 27)
            beta /= scales[t][:, None, None, None, None]

    return q


def score_regime_tracks(tracks, C_true, case, bank, q):
    """Evaluate all 6 CONTRACT.md metrics on a single regime."""
    waves = case["waves"]
    mask = case["mask"]
    A, Z, R = bank
    k_fus = 1.0 / float(np.mean(case["curvature"]))
    r = np.sqrt(k_fus)
    s = Z[:, 1:]
    n = np.linalg.norm(s, axis=-1, keepdims=True)
    L = np.where(n > 0.0, s * (r * np.arcsinh(n / r) / np.maximum(n, 1e-30)), 0.0)

    e_idx = np.arange(729)
    ci = e_idx // 27
    cj = e_idx % 27

    e0 = 27 * tracks[:, :-1, 0] + tracks[:, 1:, 0]
    e1 = 27 * tracks[:, :-1, 1] + tracks[:, 1:, 1]

    wave_sum = 0.0
    gap_num = 0.0
    gap_cnt = 0
    for m in range(3):
        if m == 0:
            Fm = waves[0, cj // 9]
        elif m == 1:
            Fm = waves[1, (cj // 3) % 3]
        else:
            Fm = waves[2, cj % 3]
        ms_m = float(np.mean(waves[m] ** 2))
        D_Fm = 0.5 * (Fm[e0] + Fm[e1])
        W_act = Fm[C_true[:, 1:]]
        wave_sum += float(np.mean((D_Fm - W_act) ** 2)) / ms_m

        miss = ((mask >> m) & 1) == 0
        if np.any(miss):
            U_Fm = q[miss] @ Fm
            gap_num += float(np.sum((D_Fm[miss] - U_Fm) ** 2)) / ms_m
            gap_cnt += int(np.sum(miss)) * 100

    wave = wave_sum / 3.0
    gap = gap_num / float(gap_cnt)

    J = np.stack([
        ((ci // 9) != (cj // 9)).astype(np.float64),
        (((ci // 3) % 3) != ((cj // 3) % 3)).astype(np.float64),
        ((ci % 3) != (cj % 3)).astype(np.float64),
    ], axis=-1)

    A_flat = A.reshape(729, -1)
    V_A = float(np.var(A_flat, axis=0, ddof=0).mean())
    V_L = float(np.var(L, axis=0, ddof=0).mean())
    V_R = float(np.var(R, axis=0, ddof=0).mean())

    def edge_mse(F_tab, norm):
        D_F = 0.5 * (F_tab[e0] + F_tab[e1])
        U_F = q @ F_tab
        return float(np.mean((D_F - U_F) ** 2)) / norm

    return {
        "wave": wave,
        "gap": gap,
        "change": edge_mse(J, 1.0),
        "routing": edge_mse(A_flat, V_A),
        "latent": edge_mse(L, V_L),
        "readout": edge_mse(R, V_R),
    }
