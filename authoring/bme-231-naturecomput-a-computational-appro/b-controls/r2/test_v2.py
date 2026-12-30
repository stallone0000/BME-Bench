import sys, time
sys.path.insert(0, "/tmp")
import numpy as np
from calibrate_cohort import run_conditioning, run_connected, make_connectome, compute_metrics
from indep_solver import precompute_whitened, pair_gn_step, solve_spatial_permutations, z_to_theta_g, PERMS_24

def generate_cohort_v2(seed=20260402, B_per_regime=8, N=68, R=3, M=16, K=9, L=120):
    rng = np.random.default_rng(seed)
    B = 4 * B_per_regime
    G = N // 4

    # Regime specs: (name, mean, spread, noise_scale, gain, stim_amp, base_tonic_sham)
    # Note: CONTRACT ceilings:
    # Rest:                 Dec=0.393 Ada=0.436 Ton=0.388 Pop=0.756 Evk=1.187
    # Elevated adaptation:  Dec=0.375 Ada=0.489 Ton=0.369 Pop=0.425 Evk=0.600
    # Prolonged inhibition: Dec=0.425 Ada=0.538 Ton=0.440 Pop=0.723 Evk=0.990
    # Fast excitation:      Dec=0.391 Ada=0.449 Ton=0.402 Pop=0.668 Evk=1.115
    # Pooled:               Dec=0.389 Ada=0.470 Ton=0.393 Pop=0.632 Evk=0.956
    regime_specs = [
        ("Rest",                 np.array([5.0, 5.0, 15.0, 0.45]), np.array([0.45, 0.55, 6.0, 0.14]), 0.0085, 0.09, 0.35),
        ("Elevated adaptation",  np.array([5.0, 5.0, 55.0, 0.50]), np.array([0.45, 0.55, 14.0, 0.14]), 0.0085, 0.09, 0.35),
        ("Prolonged inhibition", np.array([5.0, 6.8, 20.0, 0.55]), np.array([0.45, 0.72, 8.0, 0.14]), 0.0085, 0.11, 0.45),
        ("Fast excitation",      np.array([4.3, 5.0, 18.0, 0.58]), np.array([0.38, 0.55, 7.5, 0.14]), 0.0085, 0.10, 0.40),
    ]

    W_base, lag_base = make_connectome(rng, N)

    mean = np.empty((B, 4))
    spread = np.empty((B, 4))
    basis = np.empty((B, N, K))
    dose = np.empty((B, R))
    initial = np.empty((B, N, R, 3))
    drive = np.empty((B, N, R, 2 * M))
    use = np.empty((B, N))
    recovery = np.empty((B, N))
    sensor = np.empty((B, N, R, 2, 2))
    color = np.empty((B, N, R, 2, 2))
    leak = np.empty((B, N, R, M))
    drift = np.empty((B,))
    start = np.empty((B, N, 3))
    weight = np.empty((B, N, N))
    lag = np.empty((B, N, N), dtype=np.int64)
    sham = np.empty((B, N, L))
    probe = np.empty((B, N, L))

    C4 = np.array([
        [ 0.5, -0.5,  0.5, -0.5],
        [ 0.5,  0.5, -0.5, -0.5],
        [ 0.5, -0.5, -0.5,  0.5],
    ], dtype=np.float64)

    for reg_idx, (rname, mu0, sp0, nsc, gain0, stim0) in enumerate(regime_specs):
        for j_sub in range(B_per_regime):
            b = reg_idx * B_per_regime + j_sub
            mean[b] = mu0 * rng.uniform(0.96, 1.04, size=4)
            spread[b] = sp0 * rng.uniform(0.94, 1.06, size=4)

            # Nearly-cancelling spatial basis within each 4-site bundle
            Bmat = np.zeros((N, K))
            for g_idx in range(G):
                coeffs = rng.normal(0.0, 1.0, size=(3, K))
                block = C4.T @ coeffs
                block += rng.normal(0.0, 0.06, size=(1, K))
                Bmat[4*g_idx:4*g_idx+4, :] = block
            Bmat /= np.linalg.norm(Bmat, axis=1, keepdims=True)
            basis[b] = Bmat

            dose[b] = rng.uniform(0.20, 0.31, size=R)

            # Multi-phase rich conditioning protocol (orthogonal to constant + linear drift!)
            t_k = np.arange(2 * M)
            for g_idx in range(G):
                sl = slice(4*g_idx, 4*g_idx+4)
                use[b, sl] = rng.uniform(0.40, 0.72)
                recovery[b, sl] = rng.uniform(300.0, 650.0)
                init_g = np.zeros((R, 3))
                init_g[:, 0] = rng.uniform(1.0, 5.0, size=R)
                init_g[:, 1] = rng.uniform(4.0, 12.0, size=R)
                init_g[:, 2] = rng.uniform(5.0, 30.0, size=R)
                initial[b, sl, :, :] = init_g[None, :, :]

                drv_g = np.zeros((R, 2 * M))
                # Epoch 0: low baseline -> pulse -> trough -> pulse -> low (probes tonic, tau_e, tau_i, g)
                a0 = rng.uniform(1.6, 2.8)
                a1 = rng.uniform(2.5, 4.2)
                drv_g[0] = (a0 * ((t_k >= 4) & (t_k < 11))
                           - 0.25 * ((t_k >= 12) & (t_k < 17))
                           + a1 * ((t_k >= 18) & (t_k < 25)))
                # Epoch 1: strong double burst to build large W and deplete X + capture ligand
                b0 = rng.uniform(3.8, 5.8)
                b1 = rng.uniform(2.2, 3.8)
                drv_g[1] = (b0 * ((t_k >= 2) & (t_k < 12))
                           - 0.30 * ((t_k >= 13) & (t_k < 19))
                           + b1 * ((t_k >= 20) & (t_k < 26)))
                # Epoch 2: post-adaptation low-drive probe + sharp burst + recovery
                c0 = rng.uniform(3.0, 4.8)
                c1 = rng.uniform(1.8, 3.2)
                drv_g[2] = (-0.15 * ((t_k >= 0) & (t_k < 6))
                           + c0 * ((t_k >= 6) & (t_k < 14))
                           + c1 * ((t_k >= 20) & (t_k < 26)))
                drive[b, sl, :, :] = drv_g[None, :, :]

            for a in range(N):
                for r in range(R):
                    ang = rng.uniform(-0.55, 0.55)
                    c_a, s_a = np.cos(ang), np.sin(ang)
                    Rmat = np.array([[c_a, -s_a], [s_a, c_a]])
                    sc = rng.uniform(0.85, 1.25, size=2)
                    sh = np.array([[1.0, rng.uniform(-0.22, 0.22)], [rng.uniform(-0.22, 0.22), 1.0]])
                    sensor[b, a, r] = Rmat @ np.diag(sc) @ sh

                    ang2 = rng.uniform(0, 2*np.pi)
                    c2, s2 = np.cos(ang2), np.sin(ang2)
                    R2 = np.array([[c2, -s2], [s2, c2]])
                    sc2 = nsc * rng.uniform(0.82, 1.20, size=2)
                    color[b, a, r] = R2 @ np.diag(sc2)

                    t_m = np.linspace(0, 1, M)
                    base_f = rng.uniform(0.12, 0.42)
                    amp_f = rng.uniform(0.08, 0.25)
                    phase_f = rng.uniform(0, 2 * np.pi)
                    leak[b, a, r] = np.clip(base_f + amp_f * np.sin(np.pi * t_m + phase_f), 0.0, 0.85)
            for g_pair in range(N // 2):
                a0, a1 = 2 * g_pair, 2 * g_pair + 1
                if rng.random() < 0.30:
                    r_sing = rng.integers(0, R)
                    m_sing = rng.integers(2, M - 2)
                    leak[b, a0, r_sing, m_sing] = 0.50
                    leak[b, a1, r_sing, m_sing] = 0.50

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
            for pulse_start in (12, 48, 84):
                probe_b[stim_sites, pulse_start:pulse_start+8] += stim0
            sham[b] = sham_b
            probe[b] = probe_b

    q = 0.25
    u_lat = rng.normal(0.0, 1.0, size=(B, 5, K))
    v_lat = rng.normal(0.0, 1.0, size=(B, 5, N))
    z = np.sqrt(1.0 - q * q) * np.einsum("bnk,bjk->bjn", basis, u_lat) + q * v_lat
    true_theta = mean[:, None, :] + spread[:, None, :] * np.tanh(0.7 * np.transpose(z[:, :4, :], (0, 2, 1)))
    true_g = 1.0 + 0.20 * np.tanh(0.7 * z[:, 4, :])

    pi = np.empty((B, N), dtype=np.int64)
    for b in range(B):
        for g_idx in range(G):
            pi[b, 4*g_idx:4*g_idx+4] = 4*g_idx + rng.permutation(4)

    batch = dict(
        mean=mean, spread=spread, basis=basis, nugget=np.array(q, dtype=np.float64),
        dose=dose, initial=initial, drive=drive, use=use, recovery=recovery,
        sensor=sensor, color=color, leak=leak, drift=drift,
        start=start, weight=weight, lag=lag, sham=sham, probe=probe,
    )
    frames_EI, cond_final = run_conditioning(batch, true_theta, check_conservation=True)
    true_out = run_connected(batch, true_theta, cond_final, check_conservation=True)

    s_anat = true_g[:, :, None, None, None] * np.log1p(frames_EI)
    b_idx = np.arange(B)[:, None]
    s_port = s_anat[b_idx, pi]
    s_partner = s_port[:, np.arange(N) ^ 1]
    f = leak[..., None]
    mixed = (1.0 - f) * s_port + f * s_partner
    sig_obs = np.einsum("bnrij,bnrmj->bnrmi", sensor, mixed)

    t_lin = (2.0 * np.arange(M) / (M - 1) - 1.0)[None, None, None, :, None]
    intercept = rng.normal(0.0, 1.6 * drift[:, None, None, None, None], size=(B, N, R, 1, 2))
    slope = rng.normal(0.0, 0.95 * drift[:, None, None, None, None], size=(B, N, R, 1, 2))
    is_out = rng.random((B, N, R, M, 2)) >= 0.945
    innov = rng.normal(0.0, 1.0, size=(B, N, R, M, 2)) * np.where(is_out, 10.0, 1.0)
    err = intercept + slope * t_lin + innov
    obs = sig_obs + np.einsum("bnrij,bnrmj->bnrmi", color, err)

    miss = rng.random((B, N, R, M)) < 0.14
    full_gap = rng.random((B, N, R)) < 0.04
    miss |= full_gap[..., None]
    obs[miss] = np.nan
    batch["obs"] = obs
    return batch, true_theta, true_g, pi, true_out

batch, true_theta, true_g, true_pi, true_out = generate_cohort_v2(B_per_regime=8)
B, N, K = batch["basis"].shape
q = float(batch["nugget"])
A, y_w, valid = precompute_whitened(batch)
z0 = np.zeros((B, N, 5))
pm0 = np.zeros((B, N, 5))
pp0 = np.broadcast_to(np.eye(10), (B, N // 2, 10, 10)).copy()
z_port, H_lik = pair_gn_step(batch, z0, A, y_w, valid, pm0, pp0, n_iter=9, damp=1e-2)

# Check Stage 1 (oracle pi)
b_idx = np.arange(B)[:, None]
z_anat_s1 = np.empty_like(z_port)
z_anat_s1[b_idx, true_pi] = z_port
th_s1, _ = z_to_theta_g(z_anat_s1, batch["mean"], batch["spread"])
e_s1 = np.arcsinh(np.abs(th_s1 - true_theta) / (0.10 * batch["spread"][:, None, :]))
print(f"Stage1(oracle pi) Pooled: Decay={e_s1[:,:,0:2].mean():.3f} Adap={e_s1[:,:,2].mean():.3f} Tonic={e_s1[:,:,3].mean():.3f}")

# Stage 2
z_anat_s2, pi_map, m_port, w_perm, U = solve_spatial_permutations(
    z_port, H_lik, batch["basis"], q, n_restarts=48, n_em=25, seed=123
)
# Check per-subject perm accuracy!
sub_pacc = np.mean(pi_map == true_pi, axis=1)
print("Per-subject perm_acc min/mean/count<100%:", sub_pacc.min(), sub_pacc.mean(), np.sum(sub_pacc < 1.0))
for reg_idx, rname in enumerate(("Rest", "Elevated adaptation", "Prolonged inhibition", "Fast excitation")):
    print(f"  {rname:22s}: perm_acc={sub_pacc[reg_idx*8:(reg_idx+1)*8].mean()*100:.2f}% (min={sub_pacc[reg_idx*8:(reg_idx+1)*8].min()*100:.1f}%)")

# Stage 3
inv_q2 = 1.0 / (q * q)
pp3 = np.broadcast_to(inv_q2 * np.eye(10), (B, N // 2, 10, 10)).copy()
z_port_ref, _ = pair_gn_step(batch, z_port, A, y_w, valid, m_port, pp3, n_iter=6, damp=1e-2)
G = N // 4
Q_pa = np.zeros((B, G, 4, 4))
for p_i in range(4):
    for a_i in range(4):
        Q_pa[:, :, p_i, a_i] = np.sum(w_perm[:, :, PERMS_24[:, p_i] == a_i], axis=-1)
z_final = np.einsum("bgpa,bgpj->bgaj", Q_pa, z_port_ref.reshape(B, G, 4, 5)).reshape(B, N, 5)
th_s3, _ = z_to_theta_g(z_final, batch["mean"], batch["spread"])
_, cf = run_conditioning(batch, th_s3, check_conservation=False)
out_s3 = run_connected(batch, th_s3, cf, check_conservation=False)
m = compute_metrics(th_s3, out_s3, true_theta, true_out, batch["spread"], 8)

ceilings = {
    "Rest":                 dict(Decay=0.393, Adaptation=0.436, Tonic=0.388, Population=0.756, Evoked=1.187),
    "Elevated adaptation":  dict(Decay=0.375, Adaptation=0.489, Tonic=0.369, Population=0.425, Evoked=0.600),
    "Prolonged inhibition": dict(Decay=0.425, Adaptation=0.538, Tonic=0.440, Population=0.723, Evoked=0.990),
    "Fast excitation":      dict(Decay=0.391, Adaptation=0.449, Tonic=0.402, Population=0.668, Evoked=1.115),
    "Pooled":               dict(Decay=0.389, Adaptation=0.470, Tonic=0.393, Population=0.632, Evoked=0.956),
}
print("\n--- v2 Independent Solver vs CONTRACT.md Ceilings ---")
for rname in ceilings:
    parts = []
    for k in ("Decay", "Adaptation", "Tonic", "Population", "Evoked"):
        v = m[rname][k]
        c = ceilings[rname][k]
        hr = (1.0 - v / c) * 100.0
        parts.append(f"{k}={v:.3f}/{c:.3f}({hr:+.0f}%)")
    print(f"{rname:22s}: " + "  ".join(parts))
