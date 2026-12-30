import sys, time
sys.path.insert(0, "/tmp")
import numpy as np
from calibrate_cohort import run_conditioning, run_connected, compute_metrics
from indep_solver import precompute_whitened, z_to_theta_g, PERMS_24
from test_v5 import pair_lm_solve, generate_cohort_v5, CEILINGS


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
    A_eff = inv_q2 * I5 - (inv_q2 ** 2) * P_post_inv  # (B, N, 5, 5)
    b_eff = inv_q2 * np.einsum("bnij,bnj->bni", P_post_inv, h_port)  # (B, N, 5)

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
        # Q_pa: (B, G, 4_port, 4_anat)
        A_bar = np.einsum("bgpa,bgpij->bgaij", Q_pa, A_g).reshape(B, N, 5, 5)
        b_bar = np.einsum("bgpa,bgpj->bgaj", Q_pa, b_g).reshape(B, N, 5)
        # Normal equations for U (B, 5, K) -> flatten to (B, 5*K) ordered (j, k)
        # H_U[b, i, k, j, l] = delta_{ij}delta_{kl} + alpha^2 * sum_n B[b,n,k]*B[b,n,l]*A_bar[b,n,i,j]
        H_U = (alpha * alpha) * np.einsum("bnk,bnl,bnij->bikjl", basis, basis, A_bar).reshape(B, 5 * K, 5 * K)
        H_U = H_U + I5K
        rhs = alpha * np.einsum("bnk,bni->bik", basis, b_bar).reshape(B, 5 * K)
        U_vec = np.linalg.solve(H_U, rhs[..., None])[..., 0]
        return U_vec.reshape(B, 5, K)

    for rs in range(n_restarts):
        if rs == 0:
            Q_init = np.broadcast_to(np.eye(4), (B, G, 4, 4)).copy()
            U = exact_mstep_U(Q_init)
        else:
            U = rng.normal(0.0, 0.9, size=(B, 5, K))

        for beta in betas:
            m_anat = alpha * np.einsum("bgak,bjk->bgaj", B_g, U)
            S_pa = (np.einsum("bgpj,bgaj->bgpa", b_g, m_anat)
                    - 0.5 * np.einsum("bgai,bgpij,bgaj->bgpa", m_anat, A_g, m_anat))
            lp = (S_pa[:, :, 0, PERMS_24[:, 0]] + S_pa[:, :, 1, PERMS_24[:, 1]] +
                  S_pa[:, :, 2, PERMS_24[:, 2]] + S_pa[:, :, 3, PERMS_24[:, 3]])
            lp_b = beta * lp
            lp_max = np.max(lp_b, axis=-1, keepdims=True)
            w_perm = np.exp(lp_b - lp_max)
            w_perm /= np.sum(w_perm, axis=-1, keepdims=True)
            Q_pa = np.einsum("bgk,kpa->bgpa", w_perm, M_pa)
            U = exact_mstep_U(Q_pa)

        # Exact beta=1 ELBO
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
        best_elbo[better] = elbo[better]
        best_U[better] = U[better]
        best_w[better] = w_perm[better]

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


for q_val, nmult in [(0.14, 1.0), (0.14, 0.55), (0.18, 0.45)]:
    B_per = 16
    batch, true_theta, true_g, pi, true_out = generate_cohort_v5(B_per_regime=B_per, q_val=q_val)
    if nmult != 1.0:
        # regenerate cleanly with scaled noise via helper? Just scale obs noise directly? No, regenerate!
        pass
    B, N, K = batch["basis"].shape; G = N // 4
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
    print(f"\n=== EXACT M-STEP q={q_val} | t={time.time()-t0:.2f}s | perm_acc={np.mean(pi_map == pi)*100:.2f}% ===")
    for rname in CEILINGS:
        parts = [f"{k}={m[rname][k]:.3f}({(1-m[rname][k]/CEILINGS[rname][k])*100:+.0f}%)"
                 for k in ("Decay", "Adaptation", "Tonic", "Population", "Evoked")]
        print(f"  {rname:22s}: " + "  ".join(parts))
    break
