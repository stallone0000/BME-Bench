import sys, time
from itertools import permutations
sys.path.insert(0, "/tmp")
import numpy as np
import column
from calibrate_cohort import run_conditioning, run_connected, make_connectome, compute_metrics
from indep_solver import run_cond_fixed_bath, z_to_theta_g, precompute_whitened, solve_spatial_permutations, PERMS_24


def eval_pair_loss(batch, z, A, y_w, valid, prior_mean, prior_prec_diag, lam_p, use_drift=True, C_fixed=None):
    """Exact marginalized negative log-posterior per pair (B, P) using current precision weights lam_p."""
    B, N, R, M, _ = y_w.shape
    P = N // 2
    mean, spread, leak, drift = batch["mean"], batch["spread"], batch["leak"], batch["drift"]
    t_lin = 2.0 * np.arange(M, dtype=np.float64) / (M - 1) - 1.0
    X_dr = np.stack([np.ones(M), t_lin], axis=-1)
    P0 = np.zeros((B, 2, 2))
    P0[:, 0, 0] = 1.0 / ((1.6 * drift) ** 2)
    P0[:, 1, 1] = 1.0 / ((0.95 * drift) ** 2)

    theta, g = z_to_theta_g(z, mean, spread)
    frames0 = run_cond_fixed_bath(batch, theta, C_fixed=C_fixed, return_C=False)
    s0 = g[:, :, None, None, None] * np.log1p(frames0)
    s0_p = s0.reshape(B, P, 2, R, M, 2)
    f_p = leak.reshape(B, P, 2, R, M)
    A_p = A.reshape(B, P, 2, R, 2, 2)
    yw_p = y_w.reshape(B, P, 2, R, M, 2)
    val_p = valid.reshape(B, P, 2, R, M)

    f0 = f_p[:, :, 0, :, :, None]
    f1 = f_p[:, :, 1, :, :, None]
    mix = np.stack([(1.0 - f0) * s0_p[:, :, 0] + f0 * s0_p[:, :, 1],
                    (1.0 - f1) * s0_p[:, :, 1] + f1 * s0_p[:, :, 0]], axis=2)
    mu_w = np.einsum("bpdrxy,bpdrmy->bpdrmx", A_p, mix)
    res = np.where(val_p[..., None], yw_p - mu_w, 0.0)

    w_c = np.moveaxis(lam_p, -1, 4)
    r_c = np.moveaxis(res, -1, 4)
    wr = w_c * r_c
    q_form = np.sum(r_c * wr, axis=(2, 3, 4, 5))
    if use_drift:
        XtWX = np.einsum("bpdrcm,mx,my->bpdrcxy", w_c, X_dr, X_dr) + P0[:, None, None, None, None, :, :]
        XtWr = np.einsum("mx,bpdrcm->bpdrcx", X_dr, wr)
        Sinv_XtWr = np.linalg.solve(XtWX, XtWr[..., None])[..., 0]
        q_form -= np.sum(XtWr * Sinv_XtWr, axis=(2, 3, 4, 5))

    dz_p = (z - prior_mean).reshape(B, P, 10)
    p_term = np.sum(prior_prec_diag * (dz_p ** 2), axis=-1)
    return 0.5 * (q_form + p_term)


def pair_lm_solve(batch, z_init, A, y_w, valid, prior_mean, prior_prec_diag,
                  n_iter=12, use_outliers=True, use_drift=True, eps_fd=1e-3):
    """Per-pair adaptive Levenberg-Marquardt with exact drift marginalization & mixture IRLS."""
    B, N, R, M, _ = y_w.shape
    P = N // 2
    mean, spread, leak, drift = batch["mean"], batch["spread"], batch["leak"], batch["drift"]
    t_lin = 2.0 * np.arange(M, dtype=np.float64) / (M - 1) - 1.0
    X_dr = np.stack([np.ones(M), t_lin], axis=-1)
    P0 = np.zeros((B, 2, 2))
    P0[:, 0, 0] = 1.0 / ((1.6 * drift) ** 2)
    P0[:, 1, 1] = 1.0 / ((0.95 * drift) ** 2)

    z = z_init.copy()
    lam_p = np.where(np.broadcast_to(valid.reshape(B, P, 2, R, M, 1), (B, P, 2, R, M, 2)), 1.0, 0.0)
    damp = np.full((B, P), 0.15, dtype=np.float64)
    I10 = np.eye(10)[None, None, :, :]

    for it in range(n_iter):
        theta, g = z_to_theta_g(z, mean, spread)
        frames0, C_hist = run_cond_fixed_bath(batch, theta, C_fixed=None, return_C=True)
        logEI0 = np.log1p(frames0)
        s0 = g[:, :, None, None, None] * logEI0

        ds = np.empty((B, N, R, M, 2, 5), dtype=np.float64)
        for j in range(4):
            zp = z.copy()
            zp[:, :, j] += eps_fd
            thp, _ = z_to_theta_g(zp, mean, spread)
            fp = run_cond_fixed_bath(batch, thp, C_fixed=C_hist, return_C=False)
            ds[..., j] = g[:, :, None, None, None] * (np.log1p(fp) - logEI0) / eps_fd
        dg_dz4 = 0.20 * 0.7 / (np.cosh(0.7 * z[:, :, 4]) ** 2)
        ds[..., 4] = dg_dz4[:, :, None, None, None] * logEI0

        s0_p = s0.reshape(B, P, 2, R, M, 2)
        ds_p = ds.reshape(B, P, 2, R, M, 2, 5)
        f_p = leak.reshape(B, P, 2, R, M)
        A_p = A.reshape(B, P, 2, R, 2, 2)
        yw_p = y_w.reshape(B, P, 2, R, M, 2)
        val_p = valid.reshape(B, P, 2, R, M)

        f0 = f_p[:, :, 0, :, :, None]
        f1 = f_p[:, :, 1, :, :, None]
        mix = np.stack([(1.0 - f0) * s0_p[:, :, 0] + f0 * s0_p[:, :, 1],
                        (1.0 - f1) * s0_p[:, :, 1] + f1 * s0_p[:, :, 0]], axis=2)
        mu_w = np.einsum("bpdrxy,bpdrmy->bpdrmx", A_p, mix)
        res = np.where(val_p[..., None], yw_p - mu_w, 0.0)

        if use_outliers and it >= 2:
            if use_drift:
                w_c = np.moveaxis(lam_p, -1, 4)
                r_c = np.moveaxis(res, -1, 4)
                XtWX = np.einsum("bpdrcm,mx,my->bpdrcxy", w_c, X_dr, X_dr) + P0[:, None, None, None, None, :, :]
                XtWr = np.einsum("mx,bpdrcm->bpdrcx", X_dr, w_c * r_c)
                beta = np.linalg.solve(XtWX, XtWr[..., None])[..., 0]
                innov = np.moveaxis(r_c - np.einsum("bpdrcx,mx->bpdrcm", beta, X_dr), 4, -1)
            else:
                innov = res
            # Anneal outlier sensitivity gently early on
            lr = np.log(0.945 / 0.055) + np.log(10.0) - 0.495 * (innov ** 2)
            p_in = 1.0 / (1.0 + np.exp(-np.clip(lr, -40.0, 40.0)))
            lam_p = np.where(val_p[..., None], p_in * 1.0 + (1.0 - p_in) * 0.01, 0.0)

        A_ds0 = np.einsum("bpdrxy,bprmyj->bpdrmxj", A_p, ds_p[:, :, 0])
        A_ds1 = np.einsum("bpdrxy,bprmyj->bpdrmxj", A_p, ds_p[:, :, 1])
        J_w = np.empty((B, P, 2, R, M, 2, 10), dtype=np.float64)
        J_w[:, :, 0, :, :, :, 0:5] = (1.0 - f0[..., None]) * A_ds0[:, :, 0]
        J_w[:, :, 0, :, :, :, 5:10] = f0[..., None] * A_ds1[:, :, 0]
        J_w[:, :, 1, :, :, :, 0:5] = f1[..., None] * A_ds0[:, :, 1]
        J_w[:, :, 1, :, :, :, 5:10] = (1.0 - f1[..., None]) * A_ds1[:, :, 1]

        w_c = np.moveaxis(lam_p, -1, 4)
        r_c = np.moveaxis(res, -1, 4)
        J_c = np.moveaxis(J_w, -2, 4)
        wJ = w_c[..., None] * J_c
        wr = w_c * r_c

        H_lik = np.einsum("bpdrcmi,bpdrcmj->bpij", J_c, wJ)
        g_lik = np.einsum("bpdrcmi,bpdrcm->bpi", J_c, wr)
        q_cur = np.sum(r_c * wr, axis=(2, 3, 4, 5))

        if use_drift:
            XtWX = np.einsum("bpdrcm,mx,my->bpdrcxy", w_c, X_dr, X_dr) + P0[:, None, None, None, None, :, :]
            XtWJ = np.einsum("mx,bpdrcmi->bpdrcxi", X_dr, wJ)
            XtWr = np.einsum("mx,bpdrcm->bpdrcx", X_dr, wr)
            Sinv_XtWJ = np.linalg.solve(XtWX, XtWJ)
            Sinv_XtWr = np.linalg.solve(XtWX, XtWr[..., None])[..., 0]
            H_lik -= np.einsum("bpdrcxi,bpdrcxj->bpij", XtWJ, Sinv_XtWJ)
            g_lik -= np.einsum("bpdrcxi,bpdrcx->bpi", XtWJ, Sinv_XtWr)
            q_cur -= np.sum(XtWr * Sinv_XtWr, axis=(2, 3, 4, 5))

        z_p = z.reshape(B, P, 10)
        pm_p = prior_mean.reshape(B, P, 10)
        loss_cur = 0.5 * (q_cur + np.sum(prior_prec_diag * ((z_p - pm_p) ** 2), axis=-1))

        # LM trial step with adaptive damping per pair
        P_diag = prior_prec_diag[:, :, :, None] * I10
        H_tot = H_lik + P_diag + damp[:, :, None, None] * I10
        g_tot = g_lik - prior_prec_diag * (z_p - pm_p)
        dz = np.linalg.solve(H_tot, g_tot[..., None])[..., 0]
        dz = np.clip(dz, -1.2, 1.2)
        z_cand = np.clip((z_p + dz).reshape(B, N, 5), -4.5, 4.5)

        loss_cand = eval_pair_loss(batch, z_cand, A, y_w, valid, prior_mean, prior_prec_diag, lam_p,
                                   use_drift=use_drift, C_fixed=C_hist)
        accept = loss_cand <= loss_cur + 1e-9
        z_p_new = np.where(accept[:, :, None], z_cand.reshape(B, P, 10), z_p)
        z = z_p_new.reshape(B, N, 5)
        damp = np.where(accept, np.maximum(damp * 0.45, 1e-4), np.minimum(damp * 4.0, 1e3))

    return z, H_lik


def test_config(noise_scale=0.008, drive_scale=0.55, q_val=0.25, B_per_regime=8):
    from calibrate_cohort import make_connectome
    rng = np.random.default_rng(20260403)
    B, N, R, M, K, L = 4 * B_per_regime, 68, 3, 16, 9, 120
    G = N // 4
    # Physiological regimes matching CONTRACT.md profile
    regime_specs = [
        ("Rest",                 np.array([5.0, 5.0, 16.0, 0.46]), np.array([0.45, 0.55, 6.5, 0.14]), 0.10, 0.42),
        ("Elevated adaptation",  np.array([5.0, 5.0, 54.0, 0.52]), np.array([0.45, 0.55, 14.0, 0.14]), 0.10, 0.42),
        ("Prolonged inhibition", np.array([5.0, 6.8, 22.0, 0.54]), np.array([0.45, 0.70, 8.5, 0.14]), 0.14, 0.62),
        ("Fast excitation",      np.array([4.3, 5.0, 19.0, 0.58]), np.array([0.38, 0.55, 7.5, 0.14]), 0.12, 0.52),
    ]
    W_base, lag_base = make_connectome(rng, N)
    mean = np.empty((B, 4)); spread = np.empty((B, 4)); basis = np.empty((B, N, K))
    dose = np.empty((B, R)); initial = np.empty((B, N, R, 3)); drive = np.empty((B, N, R, 2*M))
    use = np.empty((B, N)); recovery = np.empty((B, N))
    sensor = np.empty((B, N, R, 2, 2)); color = np.empty((B, N, R, 2, 2))
    leak = np.empty((B, N, R, M)); drift = np.empty((B,))
    start = np.empty((B, N, 3)); weight = np.empty((B, N, N)); lag = np.empty((B, N, N), dtype=np.int64)
    sham = np.empty((B, N, L)); probe = np.empty((B, N, L))

    C4 = np.array([[.5,-.5,.5,-.5],[.5,.5,-.5,-.5],[.5,-.5,-.5,.5]], dtype=np.float64)
    t_k = np.arange(2 * M)
    for reg_idx, (rname, mu0, sp0, gain0, stim0) in enumerate(regime_specs):
        for j_sub in range(B_per_regime):
            b = reg_idx * B_per_regime + j_sub
            mean[b] = mu0 * rng.uniform(0.96, 1.04, size=4)
            spread[b] = sp0 * rng.uniform(0.94, 1.06, size=4)
            Bmat = np.zeros((N, K))
            for g_idx in range(G):
                block = C4.T @ rng.normal(0.0, 1.0, size=(3, K)) + rng.normal(0.0, 0.06, size=(1, K))
                Bmat[4*g_idx:4*g_idx+4, :] = block
            Bmat /= np.linalg.norm(Bmat, axis=1, keepdims=True)
            basis[b] = Bmat
            dose[b] = rng.uniform(0.20, 0.31, size=R)

            for g_idx in range(G):
                sl = slice(4*g_idx, 4*g_idx+4)
                use[b, sl] = rng.uniform(0.40, 0.72)
                recovery[b, sl] = rng.uniform(280.0, 620.0)
                init_g = np.zeros((R, 3))
                init_g[:, 0] = rng.uniform(1.5, 5.5, size=R)
                init_g[:, 1] = rng.uniform(5.0, 13.0, size=R)
                init_g[:, 2] = rng.uniform(8.0, 30.0, size=R)
                initial[b, sl, :, :] = init_g[None, :, :]

                drv_g = np.zeros((R, 2 * M))
                # Moderate smooth multi-phase drives avoiding violent saturation spikes
                drv_g[0] = drive_scale * (rng.uniform(1.2, 2.2) * ((t_k >= 4) & (t_k < 12))
                                         - 0.45 * ((t_k >= 13) & (t_k < 19))
                                         + rng.uniform(1.5, 2.6) * ((t_k >= 20) & (t_k < 27)))
                drv_g[1] = drive_scale * (rng.uniform(2.0, 3.4) * ((t_k >= 2) & (t_k < 13))
                                         - 0.50 * ((t_k >= 14) & (t_k < 20))
                                         + rng.uniform(1.6, 2.8) * ((t_k >= 21) & (t_k < 28)))
                drv_g[2] = drive_scale * (-0.30 * ((t_k >= 0) & (t_k < 6))
                                         + rng.uniform(1.8, 3.2) * ((t_k >= 6) & (t_k < 15))
                                         + rng.uniform(1.2, 2.4) * ((t_k >= 21) & (t_k < 28)))
                drive[b, sl, :, :] = drv_g[None, :, :]

            for a in range(N):
                for r in range(R):
                    ang = rng.uniform(-0.55, 0.55)
                    Rmat = np.array([[np.cos(ang), -np.sin(ang)], [np.sin(ang), np.cos(ang)]])
                    sc = rng.uniform(0.85, 1.25, size=2)
                    sh = np.array([[1.0, rng.uniform(-0.22, 0.22)], [rng.uniform(-0.22, 0.22), 1.0]])
                    sensor[b, a, r] = Rmat @ np.diag(sc) @ sh
                    ang2 = rng.uniform(0, 2*np.pi)
                    R2 = np.array([[np.cos(ang2), -np.sin(ang2)], [np.sin(ang2), np.cos(ang2)]])
                    color[b, a, r] = R2 @ np.diag(noise_scale * rng.uniform(0.82, 1.20, size=2))
                    t_m = np.linspace(0, 1, M)
                    leak[b, a, r] = np.clip(rng.uniform(0.12, 0.42) + rng.uniform(0.08, 0.25)*np.sin(np.pi*t_m + rng.uniform(0, 2*np.pi)), 0.0, 0.85)
            for gp in range(N // 2):
                if rng.random() < 0.30:
                    rs, ms = rng.integers(0, R), rng.integers(2, M - 2)
                    leak[b, 2*gp, rs, ms] = 0.50; leak[b, 2*gp+1, rs, ms] = 0.50

            drift[b] = rng.uniform(0.55, 1.35)
            start[b, :, 0] = rng.uniform(1.5, 4.5, size=N)
            start[b, :, 1] = rng.uniform(5.0, 12.0, size=N)
            start[b, :, 2] = rng.uniform(8.0, 22.0, size=N)
            W_sub = W_base * rng.uniform(0.85, 1.15, size=(N, N)) * gain0
            np.fill_diagonal(W_sub, 0.0)
            weight[b] = W_sub
            lag[b] = np.clip(lag_base + rng.integers(-1, 2, size=(N, N)), 1, 18)
            sham_b = rng.normal(0.0, 0.03, size=(N, L))
            probe_b = sham_b.copy()
            stim_sites = rng.choice(N, size=4, replace=False)
            for ps in (12, 48, 84):
                probe_b[stim_sites, ps:ps+8] += stim0
            sham[b] = sham_b; probe[b] = probe_b

    u_lat = rng.normal(0.0, 1.0, size=(B, 5, K))
    v_lat = rng.normal(0.0, 1.0, size=(B, 5, N))
    z_true = np.sqrt(1.0 - q_val*q_val) * np.einsum("bnk,bjk->bjn", basis, u_lat) + q_val * v_lat
    true_theta = mean[:, None, :] + spread[:, None, :] * np.tanh(0.7 * np.transpose(z_true[:, :4, :], (0, 2, 1)))
    true_g = 1.0 + 0.20 * np.tanh(0.7 * z_true[:, 4, :])
    pi = np.empty((B, N), dtype=np.int64)
    for b in range(B):
        for g_idx in range(G):
            pi[b, 4*g_idx:4*g_idx+4] = 4*g_idx + rng.permutation(4)

    batch = dict(mean=mean, spread=spread, basis=basis, nugget=np.array(q_val, dtype=np.float64),
                 dose=dose, initial=initial, drive=drive, use=use, recovery=recovery,
                 sensor=sensor, color=color, leak=leak, drift=drift,
                 start=start, weight=weight, lag=lag, sham=sham, probe=probe)
    frames_EI, cond_final = run_conditioning(batch, true_theta, check_conservation=True)
    true_out = run_connected(batch, true_theta, cond_final, check_conservation=True)

    s_anat = true_g[:, :, None, None, None] * np.log1p(frames_EI)
    s_port = s_anat[np.arange(B)[:, None], pi]
    mixed = (1.0 - leak[..., None]) * s_port + leak[..., None] * s_port[:, np.arange(N) ^ 1]
    sig_obs = np.einsum("bnrij,bnrmj->bnrmi", sensor, mixed)
    t_lin = (2.0 * np.arange(M) / (M - 1) - 1.0)[None, None, None, :, None]
    err = (rng.normal(0.0, 1.6 * drift[:, None, None, None, None], size=(B, N, R, 1, 2))
         + rng.normal(0.0, 0.95 * drift[:, None, None, None, None], size=(B, N, R, 1, 2)) * t_lin
         + rng.normal(0.0, 1.0, size=(B, N, R, M, 2)) * np.where(rng.random((B, N, R, M, 2)) >= 0.945, 10.0, 1.0))
    obs = sig_obs + np.einsum("bnrij,bnrmj->bnrmi", color, err)
    miss = (rng.random((B, N, R, M)) < 0.14) | (rng.random((B, N, R, 1)) < 0.04)
    obs[miss] = np.nan
    batch["obs"] = obs

    A, y_w, valid = precompute_whitened(batch)
    z0 = np.zeros((B, N, 5))
    pm0 = np.zeros((B, N, 5))
    pp0 = np.ones((B, N // 2, 10))
    t0 = time.time()
    z_port, H_lik = pair_lm_solve(batch, z0, A, y_w, valid, pm0, pp0, n_iter=12)
    z_anat_s2, pi_map, m_port, w_perm, U = solve_spatial_permutations(
        z_port, H_lik, basis, q_val, n_restarts=48, n_em=25, seed=123
    )
    inv_q2 = 1.0 / (q_val * q_val)
    pp3 = np.full((B, N // 2, 10), inv_q2)
    z_port_ref, _ = pair_lm_solve(batch, z_port, A, y_w, valid, m_port, pp3, n_iter=6)
    Q_pa = np.zeros((B, G, 4, 4))
    for p_i in range(4):
        for a_i in range(4):
            Q_pa[:, :, p_i, a_i] = np.sum(w_perm[:, :, PERMS_24[:, p_i] == a_i], axis=-1)
    z_final = np.einsum("bgpa,bgpj->bgaj", Q_pa, z_port_ref.reshape(B, G, 4, 5)).reshape(B, N, 5)
    th_s3, _ = z_to_theta_g(z_final, mean, spread)
    _, cf = run_conditioning(batch, th_s3, check_conservation=False)
    out_s3 = run_connected(batch, th_s3, cf, check_conservation=False)
    m = compute_metrics(th_s3, out_s3, true_theta, true_out, spread, B_per_regime)
    perm_acc = np.mean(pi_map == pi)
    print(f"\n=== noise={noise_scale}, drv={drive_scale}, q={q_val} | t={time.time()-t0:.2f}s | perm_acc={perm_acc*100:.2f}% ===")
    ceilings = {
        "Rest":                 dict(Decay=0.393, Adaptation=0.436, Tonic=0.388, Population=0.756, Evoked=1.187),
        "Elevated adaptation":  dict(Decay=0.375, Adaptation=0.489, Tonic=0.369, Population=0.425, Evoked=0.600),
        "Prolonged inhibition": dict(Decay=0.425, Adaptation=0.538, Tonic=0.440, Population=0.723, Evoked=0.990),
        "Fast excitation":      dict(Decay=0.391, Adaptation=0.449, Tonic=0.402, Population=0.668, Evoked=1.115),
        "Pooled":               dict(Decay=0.389, Adaptation=0.470, Tonic=0.393, Population=0.632, Evoked=0.956),
    }
    for rname in ceilings:
        parts = []
        for k in ("Decay", "Adaptation", "Tonic", "Population", "Evoked"):
            v, c = m[rname][k], ceilings[rname][k]
            parts.append(f"{k}={v:.3f}({(1-v/c)*100:+.0f}%)")
        print(f"  {rname:22s}: " + "  ".join(parts))

for ns in (0.0045, 0.0032):
    test_config(noise_scale=ns, drive_scale=0.65, q_val=0.24, B_per_regime=8)
