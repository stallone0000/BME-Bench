import sys, time
sys.path.insert(0, "/tmp")
import numpy as np
from calibrate_cohort import run_conditioning, run_connected, generate_cohort, compute_metrics
from indep_solver import precompute_whitened, pair_gn_step, solve_spatial_permutations, z_to_theta_g, PERMS_24

for noise_scale, q_val in [(0.025, 0.28), (0.008, 0.28), (0.004, 0.25), (0.0025, 0.22)]:
    batch, true_theta, true_g, true_pi, true_out = generate_cohort(
        seed=20260401, B_per_regime=6, noise_scale=noise_scale, drift_scale=0.8, miss_prob=0.14, nugget_val=q_val
    )
    B, N, K = batch["basis"].shape
    A, y_w, valid = precompute_whitened(batch)
    z0 = np.zeros((B, N, 5))
    pm0 = np.zeros((B, N, 5))
    pp0 = np.broadcast_to(np.eye(10), (B, N // 2, 10, 10)).copy()
    z_port, H_lik = pair_gn_step(batch, z0, A, y_w, valid, pm0, pp0, n_iter=8, damp=1e-2)

    # Check Stage-1 error if oracle true_pi were known
    b_idx = np.arange(B)[:, None]
    # inverse permutation: z_anat_s1[b, true_pi[b, a]] = z_port[b, a]
    z_anat_s1 = np.empty_like(z_port)
    z_anat_s1[b_idx, true_pi] = z_port
    th_s1, _ = z_to_theta_g(z_anat_s1, batch["mean"], batch["spread"])
    e_s1 = np.arcsinh(np.abs(th_s1 - true_theta) / (0.10 * batch["spread"][:, None, :]))

    # Stage 2
    z_anat_s2, pi_map, m_port, w_perm, U = solve_spatial_permutations(
        z_port, H_lik, batch["basis"], q_val, n_restarts=36, n_em=20, seed=123
    )
    # Stage 3
    inv_q2 = 1.0 / (q_val * q_val)
    pp3 = np.broadcast_to(inv_q2 * np.eye(10), (B, N // 2, 10, 10)).copy()
    z_port_ref, _ = pair_gn_step(batch, z_port, A, y_w, valid, m_port, pp3, n_iter=5, damp=1e-2)
    G = N // 4
    Q_pa = np.zeros((B, G, 4, 4))
    for p_i in range(4):
        for a_i in range(4):
            Q_pa[:, :, p_i, a_i] = np.sum(w_perm[:, :, PERMS_24[:, p_i] == a_i], axis=-1)
    z_final = np.einsum("bgpa,bgpj->bgaj", Q_pa, z_port_ref.reshape(B, G, 4, 5)).reshape(B, N, 5)
    th_s3, _ = z_to_theta_g(z_final, batch["mean"], batch["spread"])
    _, cf = run_conditioning(batch, th_s3, check_conservation=False)
    out_s3 = run_connected(batch, th_s3, cf, check_conservation=False)
    m = compute_metrics(th_s3, out_s3, true_theta, true_out, batch["spread"], 6)
    perm_acc = np.mean(pi_map == true_pi)
    print(f"\n=== noise={noise_scale}, q={q_val} | perm_acc={perm_acc*100:.2f}% ===")
    print(f"Stage1(oracle pi) Pooled: Decay={e_s1[:,:,0:2].mean():.3f} Adap={e_s1[:,:,2].mean():.3f} Tonic={e_s1[:,:,3].mean():.3f}")
    print(f"Stage3(inferred ) Pooled: Decay={m['Pooled']['Decay']:.3f} Adap={m['Pooled']['Adaptation']:.3f} Tonic={m['Pooled']['Tonic']:.3f} Pop={m['Pooled']['Population']:.3f} Evk={m['Pooled']['Evoked']:.3f}")
    for rn in ("Rest", "Elevated adaptation", "Prolonged inhibition", "Fast excitation"):
        v = m[rn]
        print(f"  {rn:22s}: Dec={v['Decay']:.3f} Ada={v['Adaptation']:.3f} Ton={v['Tonic']:.3f} Pop={v['Population']:.3f} Evk={v['Evoked']:.3f}")
