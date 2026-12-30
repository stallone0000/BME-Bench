import sys, time
sys.path.insert(0, "/tmp")
import numpy as np
from calibrate_cohort import run_conditioning, run_connected, make_connectome, compute_metrics
from indep_solver import precompute_whitened, z_to_theta_g, PERMS_24
from test_v5 import pair_lm_solve, CEILINGS


def solve_spatial_exact_mstep(z_port, H_lik_pair, basis, q, n_restarts=48, n_em=16, seed=123):
    B, N, _ = z_port.shape
    G = N // 4
    K = basis.shape[2]
    alpha = np.sqrt(1.0 - q * q)
    inv_q2 = 1.0 / (q * q)

    H_port = np.zeros((B, N, 5, 5), dtype=np.float64)
    H_port[:, 0::2] = H_lik_pair[:, :, 0:5, 0:5]
    H_port[:, 1::2] = H_lik_pair[:, :, 5:10, 5:10]
    H_port = 0.5 * (H_port + np.swapaxes(H_port, -1, -2))
    h_port = np.einsum("bnij,bnj->bni", H_port, z_port) + z_port

    I5 = np.eye(5)[None, None, :, :]
    P_post = H_port + inv_q2 * I5
    P_post_inv = np.linalg.inv(P_post)
    A_eff = inv_q2 * I5 - (inv_q2 ** 2) * P_post_inv
    b_eff = inv_q2 * np.einsum("bnij,bnj->bni", P_post_inv, h_port)

    A_g = A_eff.reshape(B, G, 4, 5, 5)
    b_g = b_eff.reshape(B, G, 4, 5)
    Pinv_g = P_post_inv.reshape(B, G, 4, 5, 5)
    h_g = h_port.reshape(B, G, 4, 5)
    B_g = basis.reshape(B, G, 4, K)
    mu_p0 = np.einsum("bgpij,bgpj->bgpi", Pinv_g, h_g)

    M_pa = np.zeros((24, 4, 4), dtype=np.float64)
    for k_i in range(24):
        for p_i in range(4):
            M_pa[k_i, p_i, PERMS_24[k_i, p_i]] = 1.0

    betas = np.concatenate([np.geomspace(0.2, 1.0, n_em // 2), np.ones(n_em - n_em // 2)])
    I5K = np.eye(5 * K)[None, :, :]
    rng = np.random.default_rng(seed)

    best_elbo = np.full(B, -np.inf)
    best_U = np.zeros((B, 5, K))
    best_w = np.full((B, G, 24), 1.0 / 24.0)

    def exact_mstep_U(Q_pa):
        A_bar = np.einsum("bgpa,bgpij->bgaij", Q_pa, A_g).reshape(B, N, 5, 5)
        b_bar = np.einsum("bgpa,bgpj->bgaj", Q_pa, b_g).reshape(B, N, 5)
        H_U = (alpha * alpha) * np.einsum("bnk,bnl,bnij->bikjl", basis, basis, A_bar).reshape(B, 5 * K, 5 * K) + I5K
        rhs = alpha * np.einsum("bnk,bni->bik", basis, b_bar).reshape(B, 5 * K)
        return np.linalg.solve(H_U, rhs[..., None])[..., 0].reshape(B, 5, K)

    for rs in range(n_restarts):
        if rs == 0:
            U = exact_mstep_U(np.broadcast_to(np.eye(4), (B, G, 4, 4)).copy())
        else:
            U = rng.normal(0.0, 0.9, size=(B, 5, K))
        for beta in betas:
            m_anat = alpha * np.einsum("bgak,bjk->bgaj", B_g, U)
            S_pa = (np.einsum("bgpj,bgaj->bgpa", b_g, m_anat)
                    - 0.5 * np.einsum("bgai,bgpij,bgaj->bgpa", m_anat, A_g, m_anat))
            lp = (S_pa[:, :, 0, PERMS_24[:, 0]] + S_pa[:, :, 1, PERMS_24[:, 1]] +
                  S_pa[:, :, 2, PERMS_24[:, 2]] + S_pa[:, :, 3, PERMS_24[:, 3]])
            lp_b = beta * lp
            w_perm = np.exp(lp_b - np.max(lp_b, axis=-1, keepdims=True))
            w_perm /= np.sum(w_perm, axis=-1, keepdims=True)
            U = exact_mstep_U(np.einsum("bgk,kpa->bgpa", w_perm, M_pa))

        m_anat = alpha * np.einsum("bgak,bjk->bgaj", B_g, U)
        S_pa = (np.einsum("bgpj,bgaj->bgpa", b_g, m_anat)
                - 0.5 * np.einsum("bgai,bgpij,bgaj->bgpa", m_anat, A_g, m_anat))
        lp = (S_pa[:, :, 0, PERMS_24[:, 0]] + S_pa[:, :, 1, PERMS_24[:, 1]] +
              S_pa[:, :, 2, PERMS_24[:, 2]] + S_pa[:, :, 3, PERMS_24[:, 3]])
        lp_max = np.max(lp, axis=-1, keepdims=True)
        lse = lp_max[..., 0] + np.log(np.sum(np.exp(lp - lp_max), axis=-1))
        w_perm = np.exp(lp - lse[..., None])
        elbo = np.sum(lse, axis=1) - 0.5 * np.sum(U * U, axis=(1, 2))
        better = elbo > best_elbo
        best_elbo[better] = elbo[better]; best_U[better] = U[better]; best_w[better] = w_perm[better]

    m_anat = alpha * np.einsum("bgak,bjk->bgaj", B_g, best_U)
    Q_pa = np.einsum("bgk,kpa->bgpa", best_w, M_pa)
    z_anat_mmse = (np.einsum("bgpa,bgpj->bgaj", Q_pa, mu_p0)
                   + inv_q2 * np.einsum("bgpa,bgpij,bgaj->bgai", Q_pa, Pinv_g, m_anat)).reshape(B, N, 5)
    best_p_idx = np.argmax(best_w, axis=-1)
    pi_map = np.empty((B, N), dtype=np.int64)
    for g_idx in range(G):
        pi_map[:, 4*g_idx:4*g_idx+4] = 4*g_idx + PERMS_24[best_p_idx[:, g_idx]]
    m_port = np.einsum("bgpa,bgaj->bgpj", Q_pa, m_anat).reshape(B, N, 5)
    return z_anat_mmse, pi_map, m_port, best_w, Q_pa


def generate_cohort_v7(seed=20260419, B_per_regime=24, N=68, R=3, M=16, K=9, L=120, q_val=0.14):
    rng = np.random.default_rng(seed)
    B = 4 * B_per_regime
    G = N // 4

    # (name, mean[4], spread[4], noise_scale, conn_gain, stim_amp, sham_bias)
    regime_specs = [
        ("Rest",                 np.array([5.0, 5.0, 18.0, 0.44]), np.array([0.42, 0.52, 9.2, 0.17]), 0.0038, 0.056, 0.28, 0.00),
        ("Elevated adaptation",  np.array([5.0, 5.0, 46.0, 0.48]), np.array([0.42, 0.52, 11.8, 0.17]), 0.0034, 0.055, 0.65, 0.00),
        ("Prolonged inhibition", np.array([5.0, 7.0, 22.0, 0.50]), np.array([0.42, 0.68, 9.8, 0.17]), 0.0044, 0.135, 1.15, 0.10),
        ("Fast excitation",      np.array([4.3, 5.0, 20.0, 0.55]), np.array([0.36, 0.52, 9.0, 0.17]), 0.0044, 0.075, 0.40, 0.01),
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

    for reg_idx, (rname, mu0, sp0, nsc, gain0, stim0, sbias) in enumerate(regime_specs):
        for j_sub in range(B_per_regime):
            b = reg_idx * B_per_regime + j_sub
            mean[b] = mu0 * rng.uniform(0.96, 1.04, size=4)
            spread[b] = sp0 * rng.uniform(0.94, 1.06, size=4)

            Bmat = np.zeros((N, K))
            for g_idx in range(G):
                block = C4.T @ rng.normal(0.0, 1.0, size=(3, K)) + rng.normal(0.0, 0.05, size=(1, K))
                Bmat[4*g_idx:4*g_idx+4, :] = block
            Bmat /= np.linalg.norm(Bmat, axis=1, keepdims=True)
            basis[b] = Bmat

            dose[b] = rng.uniform(0.20, 0.31, size=R)

            for g_idx in range(G):
                sl = slice(4*g_idx, 4*g_idx+4)
                use[b, sl] = rng.uniform(0.40, 0.72)
                recovery[b, sl] = rng.uniform(280.0, 620.0)
                init_g = np.zeros((R, 3))
                init_g[:, 0] = rng.uniform(1.5, 5.0, size=R)
                init_g[:, 1] = rng.uniform(5.0, 12.5, size=R)
                init_g[:, 2] = rng.uniform(8.0, 28.0, size=R)
                initial[b, sl, :, :] = init_g[None, :, :]

                drv_g = np.zeros((R, 2 * M))
                drv_g[0] = (rng.uniform(1.0, 1.7) * ((t_k >= 6) & (t_k < 13))
                           - rng.uniform(0.16, 0.28) * ((t_k >= 14) & (t_k < 20))
                           + rng.uniform(1.3, 2.0) * ((t_k >= 21) & (t_k < 27)))
                drv_g[1] = (rng.uniform(1.7, 2.6) * ((t_k >= 2) & (t_k < 13))
                           - rng.uniform(0.18, 0.30) * ((t_k >= 14) & (t_k < 20))
                           + rng.uniform(1.2, 1.9) * ((t_k >= 21) & (t_k < 27)))
                drv_g[2] = (-rng.uniform(0.10, 0.22) * ((t_k >= 0) & (t_k < 6))
                           + rng.uniform(1.5, 2.3) * ((t_k >= 6) & (t_k < 15))
                           + rng.uniform(0.0, 0.12) * ((t_k >= 15) & (t_k < 22))
                           + rng.uniform(1.1, 1.8) * ((t_k >= 22) & (t_k < 28)))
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
                    color[b, a, r] = R2 @ np.diag(nsc * rng.uniform(0.82, 1.20, size=2))
                    t_m = np.linspace(0, 1, M)
                    leak[b, a, r] = np.clip(
                        rng.uniform(0.12, 0.42) + rng.uniform(0.08, 0.25) * np.sin(np.pi * t_m + rng.uniform(0, 2*np.pi)),
                        0.0, 0.85
                    )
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

            sham_b = sbias + rng.normal(0.0, 0.03, size=(N, L))
            probe_b = sham_b.copy()
            stim_sites = rng.choice(N, size=5, replace=False)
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
    return batch, true_theta, true_g, pi, true_out


if __name__ == "__main__":
    B_per = 24
    batch, true_theta, true_g, pi, true_out = generate_cohort_v7(B_per_regime=B_per, q_val=0.14)
    B, N, K = batch["basis"].shape; G = N // 4; q_val = float(batch["nugget"])
    A, y_w, valid = precompute_whitened(batch)

    t0 = time.time()
    z_port, H_lik = pair_lm_solve(batch, np.zeros((B, N, 5)), A, y_w, valid,
                                  np.zeros((B, N, 5)), np.ones((B, N // 2, 10)), n_iter=12, outlier_start=4)
    z_anat_s2, pi_map, m_port, w_perm, Q_pa = solve_spatial_exact_mstep(
        z_port, H_lik, batch["basis"], q_val, n_restarts=48, n_em=16, seed=123
    )
    inv_q2 = 1.0 / (q_val * q_val)
    z_port_ref, _ = pair_lm_solve(batch, m_port, A, y_w, valid,
                                  m_port, np.full((B, N // 2, 10), inv_q2), n_iter=6, outlier_start=1)
    z_final = np.einsum("bgpa,bgpj->bgaj", Q_pa, z_port_ref.reshape(B, G, 4, 5)).reshape(B, N, 5)
    th_s3, _ = z_to_theta_g(z_final, batch["mean"], batch["spread"])
    _, cf = run_conditioning(batch, th_s3, check_conservation=False)
    out_s3 = run_connected(batch, th_s3, cf, check_conservation=False)
    m = compute_metrics(th_s3, out_s3, true_theta, true_out, batch["spread"], B_per)
    print(f"Elapsed: {time.time()-t0:.2f}s | perm_acc={np.mean(pi_map == pi)*100:.2f}%")
    min_hr, max_hr = 999.0, -999.0
    for rname in CEILINGS:
        parts = []
        for k in ("Decay", "Adaptation", "Tonic", "Population", "Evoked"):
            v, c = m[rname][k], CEILINGS[rname][k]
            hr = (1.0 - v / c) * 100.0
            min_hr = min(min_hr, hr); max_hr = max(max_hr, hr)
            parts.append(f"{k}={v:.3f}({hr:+.0f}%)")
        print(f"  {rname:22s}: " + "  ".join(parts))
    print(f"Headroom range across all 25 cells: min={min_hr:+.1f}%, max={max_hr:+.1f}%")

    # Strong Baseline 1: Inferred pi, NO spatial shrinkage
    z_nosp = np.einsum("bgpa,bgpj->bgaj", Q_pa, z_port.reshape(B, G, 4, 5)).reshape(B, N, 5)
    th_nosp, _ = z_to_theta_g(z_nosp, batch["mean"], batch["spread"])
    _, cf_ns = run_conditioning(batch, th_nosp, check_conservation=False)
    out_ns = run_connected(batch, th_nosp, cf_ns, check_conservation=False)
    m_ns = compute_metrics(th_nosp, out_ns, true_theta, true_out, batch["spread"], B_per)
    print("\n--- Strong Baseline A (inferred pi, NO spatial shrinkage) ---")
    print("  Pooled: " + "  ".join(f"{k}={m_ns['Pooled'][k]:.3f}/{CEILINGS['Pooled'][k]:.3f}" for k in ("Decay","Adaptation","Tonic","Population","Evoked")))

    # Strong Baseline 2: No outlier mixture (L2 only, WITH full spatial EM & shrinkage!)
    z_no, H_no = pair_lm_solve(batch, np.zeros((B, N, 5)), A, y_w, valid,
                               np.zeros((B, N, 5)), np.ones((B, N // 2, 10)), n_iter=12, use_outliers=False)
    _, _, mp_no, _, Q_no = solve_spatial_exact_mstep(z_no, H_no, batch["basis"], q_val, n_restarts=48, n_em=16, seed=123)
    z_no_r, _ = pair_lm_solve(batch, mp_no, A, y_w, valid, mp_no, np.full((B, N // 2, 10), inv_q2), n_iter=6, use_outliers=False)
    z_fin_no = np.einsum("bgpa,bgpj->bgaj", Q_no, z_no_r.reshape(B, G, 4, 5)).reshape(B, N, 5)
    th_no, _ = z_to_theta_g(z_fin_no, batch["mean"], batch["spread"])
    _, cf_no = run_conditioning(batch, th_no, check_conservation=False)
    out_no = run_connected(batch, th_no, cf_no, check_conservation=False)
    m_no = compute_metrics(th_no, out_no, true_theta, true_out, batch["spread"], B_per)
    print("\n--- Strong Baseline B (L2 only, NO outlier mixture) ---")
    print("  Pooled: " + "  ".join(f"{k}={m_no['Pooled'][k]:.3f}/{CEILINGS['Pooled'][k]:.3f}" for k in ("Decay","Adaptation","Tonic","Population","Evoked")))
