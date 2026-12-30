import sys, time
from itertools import permutations
sys.path.insert(0, "/tmp")
import numpy as np
import column
from calibrate_cohort import run_conditioning, run_connected, generate_cohort, compute_metrics

PERMS_24 = np.array(list(permutations(range(4))), dtype=np.int64)  # (24, 4)


def run_cond_fixed_bath(batch, theta, C_fixed=None, return_C=False):
    """Run conditioning in port coordinates. If C_fixed (B, R, 2M) is provided, use it (decouples ports)."""
    B, N, R, M2 = batch["drive"].shape
    M = M2 // 2
    initial = batch["initial"]
    drive = batch["drive"]
    dose = batch["dose"]
    use = batch["use"]
    recovery = batch["recovery"]

    E = initial[:, :, 0, 0].copy()
    I = initial[:, :, 0, 1].copy()
    W = initial[:, :, 0, 2].copy()
    X = np.ones((B, N), dtype=np.float64)
    Y = np.zeros((B, N), dtype=np.float64)
    D = np.zeros((B, N), dtype=np.float64)
    C = np.zeros((B,), dtype=np.float64)
    H = np.zeros((B, N), dtype=np.float64)
    T = np.zeros((B, N), dtype=np.float64)

    tau_e = theta[:, :, 0]
    tau_i0 = theta[:, :, 1]
    b_e = theta[:, :, 2]
    tonic = theta[:, :, 3]
    c_clear = -np.expm1(-2.5 / 12.0)
    c_refill = -np.expm1(-2.5 / recovery)

    frames = np.empty((B, N, R, M, 2), dtype=np.float64)
    C_hist = np.empty((B, R, M2), dtype=np.float64) if return_C else None

    for r in range(R):
        if r > 0:
            E = initial[:, :, r, 0].copy()
            I = initial[:, :, r, 1].copy()
            W = 0.82 * W + 0.18 * initial[:, :, r, 2]
        C = C + dose[:, r]
        for k in range(M2):
            C_cur = C_fixed[:, r, k] if C_fixed is not None else C
            if return_C:
                C_hist[:, r, k] = C_cur
            tau_i_eff = tau_i0 + 1.15 * (H + T)
            net_u = drive[:, :, r, k] - 0.12 * (1.0 - X) * E
            E1, I1, W1 = column.advance((E, I, W), (tau_e, tau_i_eff, b_e, tonic), net_u)
            released = X * (-np.expm1(-0.0025 * use * E))
            cleared = Y * c_clear
            refilled = D * c_refill
            X1 = X - released + refilled
            Y1 = Y + released - cleared
            D1 = D + cleared - refilled

            capture = C_cur[:, None] * (1.0 - H - T) * (-np.expm1(-0.009 * I))
            detach = 0.016 * H
            lock = 0.009 * H
            if C_fixed is None:
                C = C + np.mean(detach - capture, axis=1)
            H1 = H + capture - detach - lock
            T1 = T + lock
            E, I, W, X, Y, D, H, T = E1, I1, W1, X1, Y1, D1, H1, T1
            if k % 2 == 1:
                m = k // 2
                frames[:, :, r, m, 0] = E
                frames[:, :, r, m, 1] = I
    if return_C:
        return frames, C_hist
    return frames


def z_to_theta_g(z, mean, spread):
    """z: (B, N, 5) -> theta (B, N, 4), g (B, N)."""
    th = np.tanh(0.7 * z[..., :4])
    theta = mean[:, None, :] + spread[:, None, :] * th
    g = 1.0 + 0.20 * np.tanh(0.7 * z[..., 4])
    return theta, g


def precompute_whitened(batch):
    obs = batch["obs"]
    sensor = batch["sensor"]
    color = batch["color"]
    # Invert color (B, N, R, 2, 2)
    Cinv = np.linalg.inv(color)
    A = np.einsum("bnrij,bnrjk->bnrik", Cinv, sensor)  # (B, N, R, 2, 2)
    valid = np.isfinite(obs[..., 0]) & np.isfinite(obs[..., 1])  # (B, N, R, M)
    obs_clean = np.where(valid[..., None], obs, 0.0)
    y_w = np.einsum("bnrij,bnrmj->bnrmi", Cinv, obs_clean)  # (B, N, R, M, 2)
    return A, y_w, valid


def pair_gn_step(batch, z, A, y_w, valid, prior_mean, prior_prec, n_iter=6,
                 use_outliers=True, use_drift=True, eps_fd=1e-3, damp=1e-2):
    """Vectorized Gauss-Newton on all B*N/2 detector pairs with exact drift marginalization & mixture IRLS."""
    B, N, R, M, _ = y_w.shape
    P = N // 2
    mean = batch["mean"]
    spread = batch["spread"]
    leak = batch["leak"]
    drift = batch["drift"]  # (B,)
    t_lin = 2.0 * np.arange(M, dtype=np.float64) / (M - 1) - 1.0  # (M,)
    X_dr = np.stack([np.ones(M), t_lin], axis=-1)  # (M, 2)

    # Prior precision on (intercept, slope) per subject: (B, 2, 2)
    P0 = np.zeros((B, 2, 2), dtype=np.float64)
    P0[:, 0, 0] = 1.0 / ((1.6 * drift) ** 2)
    P0[:, 1, 1] = 1.0 / ((0.95 * drift) ** 2)

    # Mixture precision weights lam: (B, N, R, M, 2)
    lam = np.where(np.broadcast_to(valid[..., None], y_w.shape), 1.0, 0.0)

    for it in range(n_iter):
        theta, g = z_to_theta_g(z, mean, spread)
        frames0, C_hist = run_cond_fixed_bath(batch, theta, C_fixed=None, return_C=True)
        logEI0 = np.log1p(frames0)  # (B, N, R, M, 2)
        s0 = g[:, :, None, None, None] * logEI0  # (B, N, R, M, 2)

        # Compute derivatives ds/dz_j for j=0..4: shape (B, N, R, M, 2, 5)
        ds = np.empty((B, N, R, M, 2, 5), dtype=np.float64)
        for j in range(4):
            zp = z.copy()
            zp[:, :, j] += eps_fd
            thp, _ = z_to_theta_g(zp, mean, spread)
            fp = run_cond_fixed_bath(batch, thp, C_fixed=C_hist, return_C=False)
            ds[..., j] = g[:, :, None, None, None] * (np.log1p(fp) - logEI0) / eps_fd
        # Analytic derivative wrt z_4 (g)
        dg_dz4 = 0.20 * 0.7 / (np.cosh(0.7 * z[:, :, 4]) ** 2)
        ds[..., 4] = dg_dz4[:, :, None, None, None] * logEI0

        # Reshape into pairs (B, P, 2, R, M, ...)
        s0_p = s0.reshape(B, P, 2, R, M, 2)
        ds_p = ds.reshape(B, P, 2, R, M, 2, 5)
        f_p = leak.reshape(B, P, 2, R, M)
        A_p = A.reshape(B, P, 2, R, 2, 2)
        yw_p = y_w.reshape(B, P, 2, R, M, 2)
        val_p = valid.reshape(B, P, 2, R, M)
        lam_p = lam.reshape(B, P, 2, R, M, 2)

        # Detector d in {0, 1} observes (1 - f_d) * s_d + f_d * s_{1-d}
        # Build predicted mu_w (B, P, 2, R, M, 2) and Jacobian J_w (B, P, 2, R, M, 2, 10)
        # where 10 params = [port 0 (5), port 1 (5)]
        f0 = f_p[:, :, 0, :, :, None]  # (B, P, R, M, 1)
        f1 = f_p[:, :, 1, :, :, None]
        mix0 = (1.0 - f0) * s0_p[:, :, 0] + f0 * s0_p[:, :, 1]
        mix1 = (1.0 - f1) * s0_p[:, :, 1] + f1 * s0_p[:, :, 0]
        mix = np.stack([mix0, mix1], axis=2)  # (B, P, 2, R, M, 2)
        mu_w = np.einsum("bpdrxy,bpdrmy->bpdrmx", A_p, mix)

        # J_mix: (B, P, 2, R, M, 2, 10)
        # For det 0: cols 0:5 are (1-f0)*ds_0, cols 5:10 are f0*ds_1
        # For det 1: cols 0:5 are f1*ds_0, cols 5:10 are (1-f1)*ds_1
        A_ds0 = np.einsum("bpdrxy,bprmyj->bpdrmxj", A_p, ds_p[:, :, 0])  # det d applied to port 0
        A_ds1 = np.einsum("bpdrxy,bprmyj->bpdrmxj", A_p, ds_p[:, :, 1])  # det d applied to port 1
        J_w = np.empty((B, P, 2, R, M, 2, 10), dtype=np.float64)
        J_w[:, :, 0, :, :, :, 0:5] = (1.0 - f0[..., None]) * A_ds0[:, :, 0]
        J_w[:, :, 0, :, :, :, 5:10] = f0[..., None] * A_ds1[:, :, 0]
        J_w[:, :, 1, :, :, :, 0:5] = f1[..., None] * A_ds0[:, :, 1]
        J_w[:, :, 1, :, :, :, 5:10] = (1.0 - f1[..., None]) * A_ds1[:, :, 1]

        res = np.where(val_p[..., None], yw_p - mu_w, 0.0)  # (B, P, 2, R, M, 2)

        # Update mixture outlier weights (E-step) after first iter or from current residual
        if use_outliers and it >= 1:
            if use_drift:
                # Estimate (intercept, slope) per (B, P, 2, R, ch=2)
                w = lam_p  # (B, P, 2, R, M, 2)
                # XtWX: (B, P, 2, R, 2, 2, 2) -> channel c at axis 4
                w_c = np.moveaxis(w, -1, 4)  # (B, P, 2, R, 2, M)
                res_c = np.moveaxis(res, -1, 4)  # (B, P, 2, R, 2, M)
                XtWX = np.einsum("bpdrcm,mi,mj->bpdrcji", w_c, X_dr, X_dr)
                XtWX = XtWX + P0[:, None, None, None, None, :, :]
                XtWr = np.einsum("bpdrcm,mi,bpdrcm->bpdrci", w_c, X_dr, res_c)
                beta = np.linalg.solve(XtWX, XtWr[..., None])[..., 0]  # (B, P, 2, R, 2, 2)
                dr_fit = np.einsum("bpdrci,mi->bpdrcm", beta, X_dr)
                innov = res_c - dr_fit  # (B, P, 2, R, 2, M)
                innov = np.moveaxis(innov, 4, -1)  # (B, P, 2, R, M, 2)
            else:
                innov = res
            # Exact log-ratio for 0.945 N(0,1) vs 0.055 N(0,100)
            # log p_in - log p_out = log(0.945/0.055) + log(10) - 0.5 * e^2 * (1 - 0.01)
            lr = np.log(0.945 / 0.055) + np.log(10.0) - 0.495 * (innov ** 2)
            p_in = 1.0 / (1.0 + np.exp(-np.clip(lr, -40.0, 40.0)))
            lam_p = np.where(val_p[..., None], p_in * 1.0 + (1.0 - p_in) * 0.01, 0.0)
            lam = lam_p.reshape(B, N, R, M, 2)

        # Assemble exact Woodbury-marginalized Hessian H_lik (B, P, 10, 10) and grad g_lik (B, P, 10)
        # Move channel c to axis 4: shapes (B, P, 2, R, 2, M, ...)
        w_c = np.moveaxis(lam_p, -1, 4)        # (B, P, 2, R, 2, M)
        r_c = np.moveaxis(res, -1, 4)          # (B, P, 2, R, 2, M)
        J_c = np.moveaxis(J_w, -2, 4)          # (B, P, 2, R, 2, M, 10)

        # Weighted J and r
        wJ = w_c[..., None] * J_c              # (B, P, 2, R, 2, M, 10)
        wr = w_c * r_c                         # (B, P, 2, R, 2, M)

        # Base J^T W J and J^T W r
        H_lik = np.einsum("bpdrcmi,bpdrcmj->bpij", J_c, wJ)
        g_lik = np.einsum("bpdrcmi,bpdrcm->bpi", J_c, wr)

        if use_drift:
            # Subtract Woodbury rank-2 term: (X^T W J)^T (P0 + X^T W X)^{-1} (X^T W J)
            XtWX = np.einsum("bpdrcm,mx,my->bpdrcxy", w_c, X_dr, X_dr) + P0[:, None, None, None, None, :, :]
            XtWJ = np.einsum("mx,bpdrcmi->bpdrcxi", X_dr, wJ)  # (B, P, 2, R, 2, 2, 10)
            XtWr = np.einsum("mx,bpdrcm->bpdrcx", X_dr, wr)    # (B, P, 2, R, 2, 2)
            Sinv_XtWJ = np.linalg.solve(XtWX, XtWJ)            # (B, P, 2, R, 2, 2, 10)
            Sinv_XtWr = np.linalg.solve(XtWX, XtWr[..., None])[..., 0]
            H_lik -= np.einsum("bpdrcxi,bpdrcxj->bpij", XtWJ, Sinv_XtWJ)
            g_lik -= np.einsum("bpdrcxi,bpdrcx->bpi", XtWJ, Sinv_XtWr)

        # Add prior on z_pair (B, P, 10)
        z_p = z.reshape(B, P, 10)
        pm_p = prior_mean.reshape(B, P, 10)
        # prior_prec: (B, P, 10, 10)
        H_tot = H_lik + prior_prec + damp * np.eye(10)[None, None, :, :]
        g_tot = g_lik - np.einsum("bpij,bpj->bpi", prior_prec, z_p - pm_p)

        dz = np.linalg.solve(H_tot, g_tot[..., None])[..., 0]
        # Trust-region clip step
        dz = np.clip(dz, -1.0, 1.0)
        z = np.clip((z_p + dz).reshape(B, N, 5), -4.5, 4.5)

    return z, H_lik


def solve_spatial_permutations(z_port, H_lik_pair, basis, q, n_restarts=32, n_em=18, seed=0):
    """
    Jointly infer latent spatial modes U (B, 5, K) and posterior over S_4 permutations per bundle.
    z_port: (B, N, 5) MAP/MLE estimate in port coordinates (from Stage 1 with N(0,I) prior)
    H_lik_pair: (B, N//2, 10, 10) likelihood Hessian at z_port
    Returns:
      z_anat_mmse: (B, N, 5) posterior mean in anatomical coordinates
      pi_map: (B, N) best permutation map pi[b, port] = anat
      prior_mean_port: (B, N, 5) conditional prior mean mapped back to port coords for Stage 3
    """
    B, N, _ = z_port.shape
    G = N // 4
    K = basis.shape[2]
    alpha = np.sqrt(1.0 - q * q)
    q2 = q * q
    inv_q2 = 1.0 / q2

    # Recover pure likelihood canonical parameters (approx block-diagonal per port from H_lik_pair)
    # Using exact 5x5 diagonal blocks of H_lik_pair (or full 10x10; 5x5 is super fast for 24-perm scoring!)
    # Recall z_port solved (H_lik + I) z_port = h_lik_linear -> h_lik_lin = (H_lik + I) z_port?
    # Actually around z_port, quadratic log-lik is -0.5 (z - z_mle)^T H_lik (z - z_mle),
    # and since z_port maximized -0.5 z^T I z + loglik(z), at z_port: grad loglik = z_port!
    # So local quadratic approximation of loglik(z) around z_port is:
    # loglik(z) ~ const + z_port^T (z - z_port) - 0.5 (z - z_port)^T H_lik (z - z_port)
    #           = const + ((H_lik + I) z_port)^T z - 0.5 z^T H_lik z  (wait: grad at z_port is (H+I)z_port - H z_port = z_port! Exact!)
    H_port = np.zeros((B, N, 5, 5), dtype=np.float64)
    H_port[:, 0::2] = H_lik_pair[:, :, 0:5, 0:5]
    H_port[:, 1::2] = H_lik_pair[:, :, 5:10, 5:10]
    # Symmetrize and ensure PSD
    H_port = 0.5 * (H_port + np.swapaxes(H_port, -1, -2))
    # Linear term h_p = H_port @ z_port + z_port (from removing N(0,I) prior!)
    h_port = np.einsum("bnij,bnj->bni", H_port, z_port) + z_port  # (B, N, 5)

    # Posterior precision of port given U: P_post = H_port + inv_q2 * I
    P_post = H_port + inv_q2 * np.eye(5)[None, None, :, :]
    P_post_inv = np.linalg.inv(P_post)  # (B, N, 5, 5)
    # Precompute log-lik terms that depend on (port, anat_prior_mean m):
    # For a single port a assigned to anatomical site n with prior mean m (length 5):
    # log int exp(h_a^T z - 0.5 z^T H_a z - 0.5 inv_q2 ||z - m||^2) dz
    # = const - 0.5 inv_q2 ||m||^2 + 0.5 (h_a + inv_q2 m)^T P_post_inv_a (h_a + inv_q2 m)
    # = const_a + (inv_q2 P_post_inv_a h_a)^T m - 0.5 m^T (inv_q2 I - inv_q2^2 P_post_inv_a) m
    # Let mu_eff_a = P_post_inv_a @ h_a, and W_eff_a = inv_q2 * I - inv_q2^2 * P_post_inv_a
    # Wait! Even cleaner:
    # A_a = inv_q2 * I - inv_q2^2 * P_post_inv_a (PSD!)
    # b_a = inv_q2 * P_post_inv_a @ h_a
    # Then score(port a -> anat n) = b_a^T m_n - 0.5 m_n^T A_a m_n !
    # Notice: this is EXACT for the quadratic Laplace likelihood!
    I5 = np.eye(5)[None, None, :, :]
    A_eff = inv_q2 * I5 - (inv_q2 ** 2) * P_post_inv  # (B, N, 5, 5)
    b_eff = inv_q2 * np.einsum("bnij,bnj->bni", P_post_inv, h_port)  # (B, N, 5)

    # Reshape into bundles (B, G, 4, ...)
    A_g = A_eff.reshape(B, G, 4, 5, 5)
    b_g = b_eff.reshape(B, G, 4, 5)
    Pinv_g = P_post_inv.reshape(B, G, 4, 5, 5)
    h_g = h_port.reshape(B, G, 4, 5)
    B_g = basis.reshape(B, G, 4, K)

    # Precompute ridge solver for U: (I_K + (alpha^2 / q^2) B^T B)^{-1} (alpha / q^2) B^T
    # shape (B, K, N)
    BtB = np.einsum("bnk,bnl->bkl", basis, basis)
    M_u = np.linalg.inv(np.eye(K)[None, :, :] + (alpha * alpha * inv_q2) * BtB)
    U_proj = np.einsum("bkl,bnl->bkn", M_u, (alpha * inv_q2) * basis)  # (B, K, N)

    rng = np.random.default_rng(seed)
    best_elbo = np.full(B, -np.inf)
    best_U = np.zeros((B, 5, K))
    best_w = np.full((B, G, 24), 1.0 / 24.0)

    # Multi-start EM across all B subjects simultaneously
    # Restart 0: identity pi; Restarts 1..n_restarts-1: random U draws
    for rs in range(n_restarts):
        if rs == 0:
            # Initialize from port z directly (identity permutation)
            U = np.einsum("bkn,bnj->bjk", U_proj, z_port)
        else:
            U = rng.normal(0.0, 0.85, size=(B, 5, K))

        for em_it in range(n_em):
            # m_anat: (B, G, 4, 5)
            m_anat = alpha * np.einsum("bgak,bjk->bgaj", B_g, U)
            # Pairwise score table S[b, g, port=p, anat=a] = b_p^T m_a - 0.5 m_a^T A_p m_a
            # b_g: (B,G,4,5), m_anat: (B,G,4,5) -> term1: (B,G,4,4)
            t1 = np.einsum("bgpj,bgaj->bgpa", b_g, m_anat)
            t2 = -0.5 * np.einsum("bgai,bgpj,bgaj->bgpa", m_anat,
                                  np.zeros((1,1,1,1)), m_anat) if False else \
                 -0.5 * np.einsum("bgai,bgpij,bgaj->bgpa", m_anat, A_g, m_anat)
            S_pa = t1 + t2  # (B, G, 4_port, 4_anat)

            # Sum over 4 ports for each of 24 permutations pi[port] = anat
            # PERMS_24: (24, 4)
            lp = (S_pa[:, :, 0, PERMS_24[:, 0]] +
                  S_pa[:, :, 1, PERMS_24[:, 1]] +
                  S_pa[:, :, 2, PERMS_24[:, 2]] +
                  S_pa[:, :, 3, PERMS_24[:, 3]])  # (B, G, 24)
            lp_max = np.max(lp, axis=-1, keepdims=True)
            lse = lp_max[..., 0] + np.log(np.sum(np.exp(lp - lp_max), axis=-1))  # (B, G)
            w_perm = np.exp(lp - lse[..., None])  # (B, G, 24)

            # Posterior mean of z_anat[b, g, a, j] given (U, w_perm):
            # If port p maps to anat a, E[z | p->a, U] = Pinv_p @ (h_p + inv_q2 * m_a)
            # First compute marginal assignment prob P(port p -> anat a):
            # Q_pa[b, g, p, a] = sum_{perm: perm[p]==a} w_perm[b, g, perm]
            Q_pa = np.zeros((B, G, 4, 4), dtype=np.float64)
            for p_i in range(4):
                for a_i in range(4):
                    mask_pa = (PERMS_24[:, p_i] == a_i)
                    Q_pa[:, :, p_i, a_i] = np.sum(w_perm[:, :, mask_pa], axis=-1)

            # E[z_p | p->a, U] = Pinv_p @ h_p + inv_q2 * Pinv_p @ m_a
            mu_p0 = np.einsum("bgpij,bgpj->bgpi", Pinv_g, h_g)  # (B, G, 4, 5)
            # Expected z at anat a: sum_p Q_pa[p,a] * (mu_p0[p] + inv_q2 * Pinv_p @ m_a)
            z_anat = np.einsum("bgpa,bgpj->bgaj", Q_pa, mu_p0) + \
                     inv_q2 * np.einsum("bgpa,bgpij,bgaj->bgai", Q_pa, Pinv_g, m_anat)

            # M-step for U
            z_flat = z_anat.reshape(B, N, 5)
            U = np.einsum("bkn,bnj->bjk", U_proj, z_flat)

        # Evaluate exact marginal log-posterior objective at final U:
        # sum_g logsumexp_pi log p(data_g | pi, U) - 0.5 ||U||_F^2
        elbo = np.sum(lse, axis=1) - 0.5 * np.sum(U * U, axis=(1, 2))
        better = elbo > best_elbo
        best_elbo[better] = elbo[better]
        best_U[better] = U[better]
        best_w[better] = w_perm[better]

    # Compute final MMSE anatomical z and MAP permutation
    m_anat = alpha * np.einsum("bgak,bjk->bgaj", B_g, best_U)
    Q_pa = np.zeros((B, G, 4, 4), dtype=np.float64)
    for p_i in range(4):
        for a_i in range(4):
            mask_pa = (PERMS_24[:, p_i] == a_i)
            Q_pa[:, :, p_i, a_i] = np.sum(best_w[:, :, mask_pa], axis=-1)
    mu_p0 = np.einsum("bgpij,bgpj->bgpi", Pinv_g, h_g)
    z_anat_mmse = (np.einsum("bgpa,bgpj->bgaj", Q_pa, mu_p0) +
                   inv_q2 * np.einsum("bgpa,bgpij,bgaj->bgai", Q_pa, Pinv_g, m_anat)).reshape(B, N, 5)

    # MAP permutation per bundle
    best_p_idx = np.argmax(best_w, axis=-1)  # (B, G)
    pi_map = np.empty((B, N), dtype=np.int64)
    for g_idx in range(G):
        pi_map[:, 4*g_idx:4*g_idx+4] = 4*g_idx + PERMS_24[best_p_idx[:, g_idx]]

    # Prior mean in port coordinates under Q_pa (or MAP)
    m_port = np.einsum("bgpa,bgaj->bgpj", Q_pa, m_anat).reshape(B, N, 5)
    return z_anat_mmse, pi_map, m_port, best_w, best_U


def identify_indep(batch):
    B, N, K = batch["basis"].shape
    q = float(batch["nugget"])
    A, y_w, valid = precompute_whitened(batch)

    # Stage 1: Port-space GN with N(0, I_5) prior
    z = np.zeros((B, N, 5), dtype=np.float64)
    prior_mean = np.zeros((B, N, 5), dtype=np.float64)
    prior_prec = np.broadcast_to(np.eye(10), (B, N // 2, 10, 10)).copy()
    z_port, H_lik = pair_gn_step(batch, z, A, y_w, valid, prior_mean, prior_prec, n_iter=7,
                                 use_outliers=True, use_drift=True, damp=2e-2)

    # Stage 2: Joint spatial prior + S_4 permutation EM
    z_anat, pi_map, m_port, w_perm, U = solve_spatial_permutations(
        z_port, H_lik, batch["basis"], q, n_restarts=36, n_em=20, seed=123
    )

    # Stage 3: Coupled port-space refinement with conditional spatial prior N(m_port, q^2 I)
    inv_q2 = 1.0 / (q * q)
    prior_prec_s3 = np.broadcast_to(inv_q2 * np.eye(10), (B, N // 2, 10, 10)).copy()
    z_port_ref, H_lik_ref = pair_gn_step(batch, z_port, A, y_w, valid, m_port, prior_prec_s3, n_iter=4,
                                         use_outliers=True, use_drift=True, damp=1e-2)

    # Final permutation & MMSE projection with refined likelihood
    # Remove Stage-3 prior before re-running final EM polish from best U
    # Or map z_port_ref directly using Q_pa from Stage 2 (plus 1 quick polish)!
    G = N // 4
    Q_pa = np.zeros((B, G, 4, 4), dtype=np.float64)
    for p_i in range(4):
        for a_i in range(4):
            mask_pa = (PERMS_24[:, p_i] == a_i)
            Q_pa[:, :, p_i, a_i] = np.sum(w_perm[:, :, mask_pa], axis=-1)
    z_final = np.einsum("bgpa,bgpj->bgaj", Q_pa, z_port_ref.reshape(B, G, 4, 5)).reshape(B, N, 5)

    theta, _ = z_to_theta_g(z_final, batch["mean"], batch["spread"])
    return theta, pi_map, w_perm


if __name__ == "__main__":
    t0 = time.time()
    batch, true_theta, true_g, true_pi, true_out = generate_cohort(
        seed=20260401, B_per_regime=8, noise_scale=0.025, drift_scale=0.8, miss_prob=0.14, nugget_val=0.28
    )
    t1 = time.time()
    theta_hat, pi_map, w_perm = identify_indep(batch)
    t2 = time.time()
    _, cf = run_conditioning(batch, theta_hat, check_conservation=False)
    out_hat = run_connected(batch, theta_hat, cf, check_conservation=False)
    m = compute_metrics(theta_hat, out_hat, true_theta, true_out, batch["spread"], 8)
    perm_acc = np.mean(pi_map == true_pi)
    max_w = np.mean(np.max(w_perm, axis=-1))
    print(f"Gen: {t1-t0:.2f}s, Solve: {t2-t1:.2f}s | Perm accuracy: {perm_acc*100:.2f}%, mean max posterior w: {max_w:.3f}")
    ceilings = {
        "Rest":                 dict(Decay=0.393, Adaptation=0.436, Tonic=0.388, Population=0.756, Evoked=1.187),
        "Elevated adaptation":  dict(Decay=0.375, Adaptation=0.489, Tonic=0.369, Population=0.425, Evoked=0.600),
        "Prolonged inhibition": dict(Decay=0.425, Adaptation=0.538, Tonic=0.440, Population=0.723, Evoked=0.990),
        "Fast excitation":      dict(Decay=0.391, Adaptation=0.449, Tonic=0.402, Population=0.668, Evoked=1.115),
        "Pooled":               dict(Decay=0.389, Adaptation=0.470, Tonic=0.393, Population=0.632, Evoked=0.956),
    }
    print("\n--- Independent Solver vs CONTRACT.md Ceilings ---")
    for rname in ceilings:
        parts = []
        for k in ("Decay", "Adaptation", "Tonic", "Population", "Evoked"):
            v = m[rname][k]
            c = ceilings[rname][k]
            hr = (1.0 - v / c) * 100.0
            parts.append(f"{k}={v:.3f}/{c:.3f}({hr:+.0f}%)")
        print(f"{rname:22s}: " + "  ".join(parts))
