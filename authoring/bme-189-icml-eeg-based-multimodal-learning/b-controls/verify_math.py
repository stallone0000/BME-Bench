"""Independent math verification for hyperbolic geometry and exact HSMM-HMM forward-backward."""
import time
import numpy as np
import torch
from scipy.special import logsumexp


def lorentz_inner(x, y, keepdim=True):
    return (x * y).sum(-1, keepdim=keepdim) - 2 * (x[..., :1] * y[..., :1]).sum(-1, keepdim=keepdim)


def frechet_midpoint(x, k, w=None, max_iter=80, tol=1e-13):
    """Exact Riemannian Frechet mean on H^D_k via Majorization-Minimization (IRLS)."""
    k_t = torch.as_tensor(k, dtype=torch.float64, device=x.device)
    squeeze_m = False
    if w is None:
        P = x.shape[-2]
        wn = torch.full((*x.shape[:-2], 1, P), 1.0 / P, dtype=torch.float64, device=x.device)
        squeeze_m = True
    else:
        wn = w.to(dtype=torch.float64)
        wn = wn / wn.sum(dim=-1, keepdim=True)

    # Initial point: Lorentz centroid (wn @ x projected to hyperboloid)
    avg = torch.matmul(wn, x)  # (..., M, D)
    denom = (-lorentz_inner(avg, avg, keepdim=True)).clamp_min(1e-30).sqrt()
    p = k_t.sqrt() * avg / denom

    # x: (..., P, D), p: (..., M, D), wn: (..., M, P)
    # Compute pairwise inner products <p_m, x_j>_L: (..., M, P)
    x_flip = x.clone()
    x_flip[..., 0].neg_()

    for _ in range(max_iter):
        # <p, x>_L = sum_d p_d x_d - 2 p_0 x_0 = p @ x_flip^T
        ip = torch.matmul(p, x_flip.transpose(-1, -2))  # (..., M, P)
        c = (-ip / k_t).clamp_min(1.0)
        # theta = acosh(c), weight factor theta / sinh(theta)
        theta = torch.acosh(c)
        # Safe theta / sinh(theta): near 0 use Taylor 1 - theta^2/6 + 7*theta^4/360
        small = theta < 1e-5
        t2 = theta * theta
        ratio_small = 1.0 - t2 / 6.0 + 7.0 * t2 * t2 / 360.0
        ratio_large = theta / torch.sinh(theta.clamp_min(1e-5))
        ratio = torch.where(small, ratio_small, ratio_large)

        alpha = wn * ratio  # (..., M, P)
        v = torch.matmul(alpha, x)  # (..., M, D)
        v_norm = (-lorentz_inner(v, v, keepdim=True)).clamp_min(1e-30).sqrt()
        p_new = k_t.sqrt() * v / v_norm
        diff = (p_new - p).abs().max().item()
        p = p_new
        if diff < tol:
            break

    if squeeze_m:
        p = p.squeeze(-2)
    return p


def check_frechet_grad(p, x, k, w=None):
    """Compute max Riemannian gradient norm of F(p) = 0.5 * sum w_j d_L(p, x_j)^2."""
    k_t = torch.as_tensor(k, dtype=torch.float64)
    if w is None:
        P = x.shape[-2]
        wn = torch.full((*x.shape[:-2], 1, P), 1.0 / P, dtype=torch.float64)
        p_use = p.unsqueeze(-2)
    else:
        wn = w / w.sum(dim=-1, keepdim=True)
        p_use = p
    x_flip = x.clone()
    x_flip[..., 0].neg_()
    ip = torch.matmul(p_use, x_flip.transpose(-1, -2))
    c = (-ip / k_t).clamp_min(1.0)
    theta = torch.acosh(c)
    small = theta < 1e-5
    t2 = theta * theta
    ratio = torch.where(small, 1.0 - t2 / 6.0 + 7.0 * t2 * t2 / 360.0,
                        theta / torch.sinh(theta.clamp_min(1e-5)))
    # Log_p(x_j) = ratio * (x_j - c * p)
    # grad = -sum_j wn_j Log_p(x_j)
    # = -(sum_j wn_j ratio_j x_j - (sum_j wn_j ratio_j c_j) p)
    term1 = torch.matmul(wn * ratio, x)
    term2 = (wn * ratio * c).sum(dim=-1, keepdim=True) * p_use
    grad = -(term1 - term2)
    # Norm on T_p H_k: sqrt(<grad, grad>_L)
    gnorm = lorentz_inner(grad, grad, keepdim=False).clamp_min(0.0).sqrt()
    return gnorm.max().item()


def exact_loglik_and_posterior(case):
    """Exact forward-backward smoothing under the CONTRACT.md acquisition law."""
    waves = case["waves"]          # (3, 3, 100)
    y = case["y"]                  # (B, T, 3, 100)
    gain = case["gain"]            # (B, T, 3)
    mask = case["mask"]            # (B, T) int64
    delay = case["delay"]          # (4, 3) int64
    mix = case["mix"]              # (4, 3, 3)
    cov = case["cov"]              # (4, 300, 300)
    retain = case["retain"]        # (4, 8)
    p0 = case["p0"]                # (5,)
    renew = case["renew"]          # (5, 5)
    dwell = case["dwell"]          # (5, 4)
    init = case["init"]            # (5, 27)
    source = case["source"]        # (5, 27, 27)
    h0 = case["h0"]                # (4,)
    contact = case["contact"]      # (5, 4, 4)

    B, T = mask.shape
    # Build source pair waveforms for each (h, m, u_prev, u_curr): (4, 3, 9, 100)
    # Sample n < d comes from waves[m, u_prev, 100-d+n]; n >= d from waves[m, u_curr, n-d]
    src_pair = np.empty((4, 3, 9, 100), dtype=np.float64)
    for h in range(4):
        for m in range(3):
            d = int(delay[h, m])
            for u in range(3):
                for v in range(3):
                    idx = 3 * u + v
                    src_pair[h, m, idx, :d] = waves[m, u, 100 - d:]
                    src_pair[h, m, idx, d:] = waves[m, v, :100 - d]

    # Map edge e = 27*i + j -> per-source pair index (0..8)
    e_idx = np.arange(729)
    ci = e_idx // 27
    cj = e_idx % 27
    p0_idx = 3 * (ci // 9) + (cj // 9)
    p1_idx = 3 * ((ci // 3) % 3) + ((cj // 3) % 3)
    p2_idx = 3 * (ci % 3) + (cj % 3)

    # Precompute Cholesky / precision & Gram matrices per (h, mask_val)
    # For mask_val in 1..7, observed indices in 0..299
    obs_info = {}
    for mv in range(8):
        obs_ch = [o for o in range(3) if (mv >> o) & 1]
        if not obs_ch:
            obs_info[mv] = None
            continue
        obs_idx = np.concatenate([np.arange(100 * o, 100 * o + 100) for o in obs_ch])
        n_obs = len(obs_idx)
        logdet = np.empty(4, dtype=np.float64)
        # Phi_inv: (4, 3, 9, n_obs) = Sigma_obs^{-1} @ Phi_{h, m}
        phi_inv = np.empty((4, 3, 9, n_obs), dtype=np.float64)
        # Gram: (4, 3, 3, 9, 9) = Phi_{h, m}^T Sigma_obs^{-1} Phi_{h, m'}
        gram = np.empty((4, 3, 3, 9, 9), dtype=np.float64)
        # Chol L for y^T Sigma^{-1} y
        chol_L = np.empty((4, n_obs, n_obs), dtype=np.float64)
        for h in range(4):
            C_sub = cov[h][np.ix_(obs_idx, obs_idx)]
            L = np.linalg.cholesky(C_sub)
            chol_L[h] = L
            logdet[h] = 2.0 * np.log(np.diag(L)).sum()
            # Build Phi_{h, m} of shape (9, n_obs): for each sensor o in obs_ch, mix[h, o, m] * src_pair[h, m]
            phis = []
            for m in range(3):
                # (9, len(obs_ch), 100) -> (9, n_obs)
                coeff = mix[h, obs_ch, m]  # (len(obs_ch),)
                phi_m = (coeff[None, :, None] * src_pair[h, m, :, None, :]).reshape(9, n_obs)
                phis.append(phi_m)
                # Solve L L^T X = phi_m^T
                z = np.linalg.solve(L, phi_m.T)  # (n_obs, 9)
                phi_inv[h, m] = np.linalg.solve(L.T, z).T  # (9, n_obs)
            for m1 in range(3):
                for m2 in range(3):
                    gram[h, m1, m2] = phis[m1] @ phi_inv[h, m2].T
        obs_info[mv] = (obs_idx, n_obs, logdet, chol_L, phi_inv, gram)

    # Compute log emission L_log[b, t, h, i, j]
    log_retain = np.log(np.clip(retain, 1e-300, 1.0))  # (4, 8)
    L_log = np.empty((B, T, 4, 729), dtype=np.float64)
    y_flat = y.reshape(B, T, 300)

    for mv in range(8):
        pos = np.argwhere(mask == mv)
        if len(pos) == 0:
            continue
        bs = pos[:, 0]
        ts = pos[:, 1]
        if mv == 0:
            # No sensors observed; only mask emission retain[h, 0]
            L_log[bs, ts] = log_retain[:, 0][None, :, None]
            continue
        obs_idx, n_obs, logdet, chol_L, phi_inv, gram = obs_info[mv]
        y_sel = y_flat[bs, ts][:, obs_idx]  # (N_sel, n_obs)
        g_sel = gain[bs, ts]                # (N_sel, 3)
        N_sel = len(bs)
        const = -0.5 * n_obs * np.log(2.0 * np.pi)
        out = np.empty((N_sel, 4, 729), dtype=np.float64)
        for h in range(4):
            # y^T Sigma^{-1} y
            z = np.linalg.solve(chol_L[h], y_sel.T)  # (n_obs, N_sel)
            y_quad = np.sum(z * z, axis=0)            # (N_sel,)
            # Linear terms: lin[m] = g[:, m:m+1] * (y_sel @ phi_inv[h, m].T) -> (N_sel, 9)
            lin0 = g_sel[:, 0:1] * (y_sel @ phi_inv[h, 0].T)
            lin1 = g_sel[:, 1:2] * (y_sel @ phi_inv[h, 1].T)
            lin2 = g_sel[:, 2:3] * (y_sel @ phi_inv[h, 2].T)
            # Quadratic terms:
            # diag terms: g_m^2 * diag(gram[h, m, m])
            d0 = (g_sel[:, 0:1] ** 2) * np.diag(gram[h, 0, 0])[None, :]
            d1 = (g_sel[:, 1:2] ** 2) * np.diag(gram[h, 1, 1])[None, :]
            d2 = (g_sel[:, 2:3] ** 2) * np.diag(gram[h, 2, 2])[None, :]
            # cross terms: 2 * g_m1 * g_m2 * gram[h, m1, m2][p1, p2]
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

    # Scale L per (b, t) for numerical stability
    L_max = L_log.max(axis=(2, 3), keepdims=True)
    L_prob = np.exp(L_log - L_max).reshape(B, T, 4, 27, 27)  # (B, T, H, i, j)

    # Build (M, r) transition matrix T_mr: (5, 4, 5, 4) -> (20, 20)
    # Index mr = 4*s + (r-1), r in 1..4
    T_mr = np.zeros((5, 4, 5, 4), dtype=np.float64)
    for s in range(5):
        for r_idx in range(1, 4):  # r = 2, 3, 4 -> decrements to r-1
            T_mr[s, r_idx, s, r_idx - 1] = 1.0
        # r = 1 (r_idx=0): renew to s_next with dwell[s_next, r_next_idx]
        for s_next in range(5):
            T_mr[s, 0, s_next, :] = renew[s, s_next] * dwell[s_next, :]
    T_mr_flat = T_mr.reshape(20, 20)

    # Forward pass
    # tilde_alpha[t]: (B, 5, 4, 4, 27) for (s, r_idx, h_t, C_{t-1})
    tilde_alphas = np.empty((T, B, 5, 4, 4, 27), dtype=np.float64)
    scales = np.empty((T, B), dtype=np.float64)

    # Initial at t=0:
    # h_init[s, h0_next] = sum_{h_prev} h0[h_prev] * contact[s, h_prev, h0_next]
    h_init = np.einsum("h,shk->sk", h0, contact)  # (5, 4)
    ta0 = p0[:, None, None, None] * dwell[:, :, None, None] * h_init[:, None, :, None] * init[:, None, None, :]
    # Broadcast to B
    ta = np.broadcast_to(ta0[None], (B, 5, 4, 4, 27)).copy()

    for t in range(T):
        tilde_alphas[t] = ta
        # W_t[b, s, h, i, j] = source[s, i, j] * L_prob[b, t, h, i, j]
        # alpha_t[b, s, r, h, j] = sum_i ta[b, s, r, h, i] * source[s, i, j] * L_prob[b, t, h, i, j]
        W_t = source[None, :, None, :, :] * L_prob[:, t, None, :, :, :]  # (B, 5, 4, 27, 27)
        alpha = np.einsum("bsrhi,bshij->bsrhj", ta, W_t)
        sc = alpha.sum(axis=(1, 2, 3, 4))
        scales[t] = sc
        alpha /= sc[:, None, None, None, None]

        if t < T - 1:
            # Transition (s, r) -> (s', r')
            a_mr = np.einsum("bmhj,mn->bnhj", alpha.reshape(B, 20, 4, 27), T_mr_flat).reshape(B, 5, 4, 4, 27)
            # Transition h -> h' given s'
            ta = np.einsum("bsrhi,shk->bsrki", a_mr, contact)

    log_Z = np.sum(L_max[:, :, 0, 0] + np.log(scales.T), axis=1)  # (B,)

    # Backward pass & posterior edge marginals q[b, t, 729]
    q = np.empty((B, T, 729), dtype=np.float64)
    beta = np.ones((B, 5, 4, 4, 27), dtype=np.float64)

    for t in range(T - 1, -1, -1):
        W_t = source[None, :, None, :, :] * L_prob[:, t, None, :, :, :]  # (B, 5, 4, 27, 27)
        # Edge marginal: sum_{s, r, h} ta[b, s, r, h, i] * W_t[b, s, h, i, j] * beta[b, s, r, h, j]
        M_t = np.einsum("bsrhi,bsrhj->bshij", tilde_alphas[t], beta)
        edge_unnorm = np.einsum("bshij,bshij->bij", M_t, W_t).reshape(B, 729)
        edge_unnorm /= edge_unnorm.sum(axis=1, keepdims=True)
        q[:, t, :] = edge_unnorm

        if t > 0:
            # tilde_beta[b, s, r, h, i] = sum_j W_t[b, s, h, i, j] * beta[b, s, r, h, j]
            tb = np.einsum("bshij,bsrhj->bsrhi", W_t, beta)
            # Backward through contact[s, h_prev, h]
            hb = np.einsum("shk,bsrki->bsrhi", contact, tb)
            # Backward through T_mr_flat: (20, 20)
            beta = np.einsum("mn,bnhi->bmhi", T_mr_flat, hb.reshape(B, 20, 4, 27)).reshape(B, 5, 4, 4, 27)
            beta /= scales[t][:, None, None, None, None]

    return log_Z, q


def brute_force_test():
    """Verify exact_loglik_and_posterior against exhaustive enumeration on T=2 with 2-state reduced codes."""
    rng = np.random.default_rng(123)
    T = 2
    B = 2
    waves = rng.standard_normal((3, 3, 100))
    gain = rng.uniform(0.6, 1.5, (B, T, 3))
    delay = rng.integers(1, 100, (4, 3), dtype=np.int64)
    mix = rng.standard_normal((4, 3, 3))
    cov = np.empty((4, 300, 300))
    for h in range(4):
        A = rng.standard_normal((300, 300)) * 0.05
        cov[h] = A @ A.T + np.eye(300) * 0.5
    retain = rng.dirichlet(np.ones(8), size=4)
    p0 = rng.dirichlet(np.ones(5))
    renew = rng.dirichlet(np.ones(5), size=5)
    dwell = rng.dirichlet(np.ones(4), size=5)
    # Put support ONLY on codes {0, 14, 26} so brute-force over 3^3=27 code paths is exact!
    active_codes = [0, 14, 26]
    init = np.zeros((5, 27))
    init[:, active_codes] = rng.dirichlet(np.ones(3), size=5)
    source = np.zeros((5, 27, 27))
    for s in range(5):
        for c in active_codes:
            source[s, c, active_codes] = rng.dirichlet(np.ones(3))
    h0 = rng.dirichlet(np.ones(4))
    contact = rng.dirichlet(np.ones(4), size=(5, 4))

    mask = np.array([[5, 0], [7, 2]], dtype=np.int64)
    y = rng.standard_normal((B, T, 3, 100))
    for b in range(B):
        for t in range(T):
            for o in range(3):
                if not ((mask[b, t] >> o) & 1):
                    y[b, t, o, :] = 0.0

    case = dict(waves=waves, curvature=np.array([0.7, 1.3, 2.1]), y=y, gain=gain, mask=mask,
                delay=delay, mix=mix, cov=cov, retain=retain, p0=p0, renew=renew, dwell=dwell,
                init=init, source=source, h0=h0, contact=contact)

    log_Z, q = exact_loglik_and_posterior(case)

    # Brute force enumeration over all (M0, r0, M1, r1, H_prev, H0, H1, C_m1, C0, C1)
    def get_src(c_prev, c_curr, h):
        out = np.empty((3, 100))
        i0, j0, k0 = c_prev // 9, (c_prev // 3) % 3, c_prev % 3
        i1, j1, k1 = c_curr // 9, (c_curr // 3) % 3, c_curr % 3
        for m, (u, v) in enumerate([(i0, i1), (j0, j1), (k0, k1)]):
            d = int(delay[h, m])
            out[m, :d] = waves[m, u, 100 - d:]
            out[m, d:] = waves[m, v, :100 - d]
        return out

    def obs_logp(b, t, h, c_prev, c_curr):
        mv = int(mask[b, t])
        lp = np.log(retain[h, mv])
        obs_ch = [o for o in range(3) if (mv >> o) & 1]
        if not obs_ch:
            return lp
        s_vec = get_src(c_prev, c_curr, h) * gain[b, t, :, None]
        mu = mix[h] @ s_vec  # (3, 100)
        obs_idx = np.concatenate([np.arange(100 * o, 100 * o + 100) for o in obs_ch])
        diff = y[b, t].reshape(300)[obs_idx] - mu.reshape(300)[obs_idx]
        C_sub = cov[h][np.ix_(obs_idx, obs_idx)]
        sign, ld = np.linalg.slogdet(C_sub)
        return lp - 0.5 * (len(obs_idx) * np.log(2 * np.pi) + ld + diff @ np.linalg.solve(C_sub, diff))

    for b in range(B):
        # Precompute emission logp for (t, h, c_prev, c_curr)
        el = {}
        for t in range(T):
            for h in range(4):
                for cp in active_codes:
                    for cc in active_codes:
                        el[(t, h, cp, cc)] = obs_logp(b, t, h, cp, cc)

        # Enumerate (s0, r0, s1) and (h0_v, h1_v) and (cm1, c0, c1)
        log_terms = []
        edge0 = []
        edge1 = []
        for s0 in range(5):
            for r0 in range(1, 5):
                # Possible (s1, p_mr1)
                if r0 > 1:
                    s1_list = [(s0, 1.0)]
                else:
                    s1_list = [(s1, renew[s0, s1]) for s1 in range(5)]
                for s1, p_s1 in s1_list:
                    p_mr = p0[s0] * dwell[s0, r0 - 1] * p_s1
                    for h_init_v in range(4):
                        for h_0 in range(4):
                            for h_1 in range(4):
                                p_h = h0[h_init_v] * contact[s0, h_init_v, h_0] * contact[s1, h_0, h_1]
                                for cm1 in active_codes:
                                    for c0 in active_codes:
                                        for c1 in active_codes:
                                            p_c = init[s0, cm1] * source[s0, cm1, c0] * source[s1, c0, c1]
                                            lp = np.log(p_mr * p_h * p_c) + el[(0, h_0, cm1, c0)] + el[(1, h_1, c0, c1)]
                                            log_terms.append(lp)
                                            edge0.append(27 * cm1 + c0)
                                            edge1.append(27 * c0 + c1)
        log_terms = np.array(log_terms)
        bf_log_Z = logsumexp(log_terms)
        w_post = np.exp(log_terms - bf_log_Z)
        bf_q0 = np.zeros(729)
        bf_q1 = np.zeros(729)
        np.add.at(bf_q0, edge0, w_post)
        np.add.at(bf_q1, edge1, w_post)
        print(f"Record {b}: |log_Z diff| = {abs(log_Z[b] - bf_log_Z):.3e}, "
              f"|q0 diff| = {np.max(np.abs(q[b, 0] - bf_q0)):.3e}, "
              f"|q1 diff| = {np.max(np.abs(q[b, 1] - bf_q1)):.3e}")
        assert abs(log_Z[b] - bf_log_Z) < 1e-11
        assert np.max(np.abs(q[b, 0] - bf_q0)) < 1e-12
        assert np.max(np.abs(q[b, 1] - bf_q1)) < 1e-12


if __name__ == "__main__":
    torch.set_grad_enabled(False)
    # 1. Test Frechet mean
    rng = torch.Generator().manual_seed(42)
    for k in [0.1, 1.0, 5.0]:
        for P in [2, 3, 5]:
            space = torch.randn((50, P, 8), generator=rng, dtype=torch.float64) * 2.5
            time_c = torch.sqrt((space ** 2).sum(-1, keepdim=True) + k)
            x = torch.cat([time_c, space], dim=-1)
            p_eq = frechet_midpoint(x, k, None)
            g_eq = check_frechet_grad(p_eq, x, k, None)
            w = torch.rand((50, 1, P), generator=rng, dtype=torch.float64)
            w[0, 0, 0] = 0.0  # test zero weight
            w[1] = w[1] * 1e-6  # test tiny scale
            p_w = frechet_midpoint(x, k, w)
            g_w = check_frechet_grad(p_w, x, k, w)
            res = (-lorentz_inner(p_w, p_w, False) - k).abs().max().item()
            print(f"k={k} P={P}: grad_eq={g_eq:.2e}, grad_w={g_w:.2e}, manifold_res={res:.2e}")
            assert g_eq < 1e-11 and g_w < 1e-11 and res < 1e-13

    # 2. Test exact forward-backward vs brute force
    brute_force_test()
    print("ALL MATH VERIFICATIONS PASSED!")
