import sys, time
sys.path.insert(0, "/tmp")
import numpy as np
import column

# ============================================================
# 1. Exact forward simulator strictly from CONTRACT.md
# ============================================================

def run_conditioning(batch, theta, shift=0.0, check_conservation=True):
    """Run all R conditioning epochs. Returns frames_EI (B,N,R,M,2) and final state tuple."""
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
    cum_dose = np.zeros((B,), dtype=np.float64)

    for r in range(R):
        if r > 0:
            E = initial[:, :, r, 0].copy()
            I = initial[:, :, r, 1].copy()
            W = 0.82 * W + 0.18 * initial[:, :, r, 2]
        C = C + dose[:, r]
        cum_dose = cum_dose + dose[:, r]
        for k in range(2 * M):
            tau_i_eff = tau_i0 + 1.15 * (H + T)
            net_u = drive[:, :, r, k] - 0.12 * (1.0 - X) * E + shift
            E1, I1, W1 = column.advance((E, I, W), (tau_e, tau_i_eff, b_e, tonic), net_u)
            released = X * (-np.expm1(-0.0025 * use * E))
            cleared = Y * c_clear
            refilled = D * c_refill
            X1 = X - released + refilled
            Y1 = Y + released - cleared
            D1 = D + cleared - refilled

            capture = C[:, None] * (1.0 - H - T) * (-np.expm1(-0.009 * I))
            detach = 0.016 * H
            lock = 0.009 * H
            C1 = C + np.mean(detach - capture, axis=1)
            H1 = H + capture - detach - lock
            T1 = T + lock

            if check_conservation:
                assert np.all(X1 >= -1e-12) and np.all(Y1 >= -1e-12) and np.all(D1 >= -1e-12)
                assert np.max(np.abs(X1 + Y1 + D1 - 1.0)) <= 1e-12
                assert np.all(C1 >= -1e-12) and np.all(H1 >= -1e-12) and np.all(T1 >= -1e-12)
                assert np.all(1.0 - H1 - T1 >= -1e-12)
                assert np.all(T1 >= T - 1e-12)
                assert np.max(np.abs(C1 + np.mean(H1 + T1, axis=1) - cum_dose)) <= 1e-12

            E, I, W, X, Y, D, C, H, T = E1, I1, W1, X1, Y1, D1, C1, H1, T1
            if k % 2 == 1:
                m = k // 2
                frames[:, :, r, m, 0] = E
                frames[:, :, r, m, 1] = I

    return frames, (E, I, W, X, Y, D, C, H, T, cum_dose)


def run_connected(batch, theta, cond_final, shift=0.0, check_conservation=True):
    """Run connected sham and probe arms from final conditioning state."""
    B, N, L = batch["sham"].shape
    E_f, I_f, W_f, X_f, Y_f, D_f, C_f, H_f, T_f, cum_dose = cond_final
    start = batch["start"]
    weight = batch["weight"]
    lag = batch["lag"]
    use = batch["use"]
    recovery = batch["recovery"]

    tau_e = theta[:, :, 0]
    tau_i0 = theta[:, :, 1]
    b_e = theta[:, :, 2]
    tonic = theta[:, :, 3]
    c_clear = -np.expm1(-2.5 / 12.0)
    c_refill = -np.expm1(-2.5 / recovery)

    E0 = start[:, :, 0].copy()
    I0 = start[:, :, 1].copy()
    W0 = 0.82 * W_f + 0.18 * start[:, :, 2]

    out = np.empty((B, N, 2, L, 3), dtype=np.float64)
    b_idx = np.arange(B)[:, None, None]
    s_idx = np.arange(N)[None, None, :]

    for arm_idx, arm_key in enumerate(("sham", "probe")):
        arm_u = batch[arm_key]
        E = E0.copy(); I = I0.copy(); W = W0.copy()
        X = X_f.copy(); Y = Y_f.copy(); D = D_f.copy()
        C = C_f.copy(); H = H_f.copy(); T = T_f.copy()
        hist_XE = np.empty((B, L + 1, N), dtype=np.float64)
        hist_XE[:, 0, :] = X * E

        for k in range(L):
            t_idx = np.maximum(0, k - lag)  # (B, N, N)
            delayed_XE = hist_XE[b_idx, t_idx, s_idx]  # (B, N, N)
            syn_in = np.sum(weight * delayed_XE, axis=-1)  # (B, N)
            u = arm_u[:, :, k] + syn_in
            tau_i_eff = tau_i0 + 1.15 * (H + T)
            net_u = u - 0.12 * (1.0 - X) * E + shift
            E1, I1, W1 = column.advance((E, I, W), (tau_e, tau_i_eff, b_e, tonic), net_u)
            released = X * (-np.expm1(-0.0025 * use * E))
            cleared = Y * c_clear
            refilled = D * c_refill
            X1 = X - released + refilled
            Y1 = Y + released - cleared
            D1 = D + cleared - refilled

            capture = C[:, None] * (1.0 - H - T) * (-np.expm1(-0.009 * I))
            detach = 0.016 * H
            lock = 0.009 * H
            C1 = C + np.mean(detach - capture, axis=1)
            H1 = H + capture - detach - lock
            T1 = T + lock

            if check_conservation:
                assert np.all(X1 >= -1e-12) and np.all(Y1 >= -1e-12) and np.all(D1 >= -1e-12)
                assert np.max(np.abs(X1 + Y1 + D1 - 1.0)) <= 1e-12
                assert np.all(C1 >= -1e-12) and np.all(H1 >= -1e-12) and np.all(T1 >= -1e-12)
                assert np.all(1.0 - H1 - T1 >= -1e-12)
                assert np.all(T1 >= T - 1e-12)
                assert np.max(np.abs(C1 + np.mean(H1 + T1, axis=1) - cum_dose)) <= 1e-12

            E, I, W, X, Y, D, C, H, T = E1, I1, W1, X1, Y1, D1, C1, H1, T1
            hist_XE[:, k + 1, :] = X * E
            out[:, :, arm_idx, k, 0] = E
            out[:, :, arm_idx, k, 1] = I
            out[:, :, arm_idx, k, 2] = W

    return out


# ============================================================
# 2. Independent cohort generator
# ============================================================

def make_connectome(rng, N=68):
    """Build a realistic modular hemispheric cortical connectome."""
    # Place N regions on two hemispheres (N/2 each) with 3D coordinates
    half = N // 2
    angles = np.linspace(0, 2 * np.pi, half, endpoint=False)
    coords = np.zeros((N, 3))
    for h in range(2):
        s = 1.0 if h == 0 else -1.0
        for i in range(half):
            theta = angles[i]
            phi = 0.6 * np.sin(3 * theta) + 0.25 * np.cos(5 * theta)
            coords[h * half + i] = [
                s * (25.0 + 35.0 * np.cos(phi) * np.abs(np.sin(theta / 2 + 0.3))),
                65.0 * np.cos(theta) * np.cos(phi),
                50.0 * np.sin(theta) * np.cos(phi) + 15.0 * np.sin(phi),
            ]
    dist = np.linalg.norm(coords[:, None, :] - coords[None, :, :], axis=-1)
    # Distance-dependent weight + homotopic + modular boost
    W = np.exp(-dist / 35.0) * rng.uniform(0.6, 1.4, size=(N, N))
    # Homotopic contralateral connections
    for i in range(half):
        W[i, i + half] += 0.35
        W[i + half, i] += 0.35
    # Sparsify ~45% weak connections
    mask = rng.random((N, N)) < 0.55
    W *= mask
    np.fill_diagonal(W, 0.0)
    # Normalize incoming row sum to realistic cortical coupling gain
    row_sums = W.sum(axis=1, keepdims=True)
    W = np.where(row_sums > 0, W / np.maximum(row_sums, 1e-12), 0.0)
    # Lags in ticks (2.5 ms/tick, conduction ~6-10 mm/ms -> 15-25 mm/tick)
    lags = np.clip(np.round(dist / 16.0).astype(np.int64), 1, 14)
    np.fill_diagonal(lags, 1)
    return W, lags


def generate_cohort(seed=20260401, B_per_regime=8, N=68, R=3, M=16, K=9, L=120,
                    noise_scale=0.022, drift_scale=0.8, miss_prob=0.14, nugget_val=0.28):
    rng = np.random.default_rng(seed)
    B = 4 * B_per_regime
    G = N // 4  # bundles

    # Regime physiological specifications: (mean_center, spread_center, coupling_gain, stim_amp)
    regime_specs = [
        ("Rest",                 np.array([5.0, 5.0, 18.0, 0.42]), np.array([0.42, 0.55, 7.5, 0.14]), 0.14, 0.65),
        ("Elevated adaptation",  np.array([5.0, 5.0, 52.0, 0.48]), np.array([0.42, 0.55, 14.0, 0.14]), 0.14, 0.65),
        ("Prolonged inhibition", np.array([5.0, 7.0, 22.0, 0.48]), np.array([0.42, 0.72, 8.5, 0.14]), 0.14, 0.65),
        ("Fast excitation",      np.array([4.1, 5.0, 20.0, 0.48]), np.array([0.36, 0.55, 8.0, 0.14]), 0.14, 0.65),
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

    # Zero-mean contrast basis for 4-site bundles (3 orthonormal contrasts)
    C4 = np.array([
        [ 0.5, -0.5,  0.5, -0.5],
        [ 0.5,  0.5, -0.5, -0.5],
        [ 0.5, -0.5, -0.5,  0.5],
    ], dtype=np.float64)  # (3, 4)

    for reg_idx, (rname, mu0, sp0, gain0, stim0) in enumerate(regime_specs):
        for j_sub in range(B_per_regime):
            b = reg_idx * B_per_regime + j_sub
            mean[b] = mu0 * rng.uniform(0.95, 1.05, size=4)
            spread[b] = sp0 * rng.uniform(0.92, 1.08, size=4)

            # Build spatial basis (N, K) with nearly cancelling within-bundle loadings
            Bmat = np.zeros((N, K))
            # 8 modes nearly zero-sum within each bundle, 1 mode with weak bundle-level variation
            for g_idx in range(G):
                coeffs = rng.normal(0.0, 1.0, size=(3, K))
                block = C4.T @ coeffs  # (4, K), exact zero column sums
                # add tiny bundle-mean offset to break exact rank deficiency while staying nearly cancelling
                block += rng.normal(0.0, 0.08, size=(1, K))
                block[:, -1] += rng.normal(0.0, 0.35)
                Bmat[4*g_idx:4*g_idx+4, :] = block
            Bmat /= np.linalg.norm(Bmat, axis=1, keepdims=True)
            basis[b] = Bmat

            # Dose across R=3 epochs, sum <= 0.92
            d_raw = rng.uniform(0.18, 0.30, size=R)
            dose[b] = d_raw

            # Bundle-constant conditioning protocol (initial, drive, use, recovery)
            for g_idx in range(G):
                sl = slice(4*g_idx, 4*g_idx+4)
                use[b, sl] = rng.uniform(0.35, 0.68)
                recovery[b, sl] = rng.uniform(320.0, 680.0)
                # Initial (E, I, W) per epoch
                init_g = np.zeros((R, 3))
                init_g[:, 0] = rng.uniform(1.0, 6.0, size=R)
                init_g[:, 1] = rng.uniform(4.0, 14.0, size=R)
                init_g[:, 2] = rng.uniform(5.0, 35.0, size=R)
                initial[b, sl, :, :] = init_g[None, :, :]

                # Rich conditioning drive waveforms over 3 epochs x 32 ticks
                drv_g = np.zeros((R, 2 * M))
                t_grid = np.linspace(0, 1, 2 * M)
                # Epoch 0: step + burst to probe E/I rise, tonic, initial adaptation
                drv_g[0] = rng.uniform(0.8, 2.2) * (t_grid >= 0.15) * (t_grid < 0.65) + rng.uniform(-0.3, 0.3)
                # Epoch 1: strong drive pulse to build W and deplete X + capture ligand
                drv_g[1] = rng.uniform(2.5, 4.5) * (t_grid >= 0.08) * (t_grid < 0.55) - rng.uniform(0.1, 0.5) * (t_grid >= 0.65)
                # Epoch 2: dual pulse under trapped ligand + high W carryover
                drv_g[2] = rng.uniform(1.8, 3.6) * ((t_grid >= 0.10) * (t_grid < 0.40) + 0.7 * (t_grid >= 0.60) * (t_grid < 0.85))
                drive[b, sl, :, :] = drv_g[None, :, :]

            # Acquisition matrices (detector order)
            for a in range(N):
                for r in range(R):
                    ang = rng.uniform(-0.55, 0.55)
                    c_a, s_a = np.cos(ang), np.sin(ang)
                    Rmat = np.array([[c_a, -s_a], [s_a, c_a]])
                    sc = rng.uniform(0.85, 1.25, size=2)
                    sh = np.array([[1.0, rng.uniform(-0.25, 0.25)], [rng.uniform(-0.25, 0.25), 1.0]])
                    sensor[b, a, r] = Rmat @ np.diag(sc) @ sh

                    ang2 = rng.uniform(0, 2*np.pi)
                    c2, s2 = np.cos(ang2), np.sin(ang2)
                    R2 = np.array([[c2, -s2], [s2, c2]])
                    sc2 = noise_scale * rng.uniform(0.8, 1.25, size=2)
                    color[b, a, r] = R2 @ np.diag(sc2)

                    # Time-varying leak including frames passing through non-invertible f0+f1~1
                    t_m = np.linspace(0, 1, M)
                    base_f = rng.uniform(0.10, 0.45)
                    amp_f = rng.uniform(0.08, 0.28)
                    phase_f = rng.uniform(0, 2 * np.pi)
                    f_curve = np.clip(base_f + amp_f * np.sin(np.pi * t_m + phase_f), 0.0, 0.85)
                    leak[b, a, r] = f_curve
                # Make ~15% of pairs have a frame crossing near f_a + f_p = 1
            for g_pair in range(N // 2):
                a0, a1 = 2 * g_pair, 2 * g_pair + 1
                if rng.random() < 0.3:
                    r_sing = rng.integers(0, R)
                    m_sing = rng.integers(2, M - 2)
                    leak[b, a0, r_sing, m_sing] = 0.50
                    leak[b, a1, r_sing, m_sing] = 0.50

            drift[b] = drift_scale * rng.uniform(0.6, 1.4)

            # Reconnection settings
            start[b, :, 0] = rng.uniform(1.5, 4.5, size=N)
            start[b, :, 1] = rng.uniform(5.0, 12.0, size=N)
            start[b, :, 2] = rng.uniform(8.0, 25.0, size=N)

            # Subject connectome perturbation
            W_sub = W_base * rng.uniform(0.85, 1.15, size=(N, N)) * gain0
            np.fill_diagonal(W_sub, 0.0)
            weight[b] = W_sub
            lag[b] = np.clip(lag_base + rng.integers(-1, 2, size=(N, N)), 1, 18)

            # Sham and repeated focal probe stimulation (starting at step 12)
            sham_b = rng.normal(0.0, 0.04, size=(N, L))
            probe_b = sham_b.copy()
            stim_sites = rng.choice(N, size=4, replace=False)
            for pulse_start in (12, 48, 84):
                probe_b[stim_sites, pulse_start:pulse_start+8] += stim0
            sham[b] = sham_b
            probe[b] = probe_b

    # Sample ground-truth z_0..z_4 with covariance (1-q^2) B B^T + q^2 I
    q = float(nugget_val)
    u_lat = rng.normal(0.0, 1.0, size=(B, 5, K))
    v_lat = rng.normal(0.0, 1.0, size=(B, 5, N))
    # z: (B, 5, N)
    z = np.sqrt(1.0 - q * q) * np.einsum("bnk,bjk->bjn", basis, u_lat) + q * v_lat
    true_theta = mean[:, None, :] + spread[:, None, :] * np.tanh(0.7 * np.transpose(z[:, :4, :], (0, 2, 1)))
    true_g = 1.0 + 0.20 * np.tanh(0.7 * z[:, 4, :])

    # Random bundle permutations pi[b, port] = region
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

    # Simulate true conditioning & connected trajectories
    frames_EI, cond_final = run_conditioning(batch, true_theta, check_conservation=True)
    true_out = run_connected(batch, true_theta, cond_final, check_conservation=True)

    # Generate observations in detector order
    # s_anat: (B, N, R, M, 2)
    s_anat = true_g[:, :, None, None, None] * np.log1p(frames_EI)
    # Map port a -> anatomical pi[b, a]
    b_idx = np.arange(B)[:, None]
    s_port = s_anat[b_idx, pi]  # (B, N, R, M, 2)
    partner = np.arange(N) ^ 1
    s_partner = s_port[:, partner]
    f = leak[..., None]  # (B, N, R, M, 1)
    mixed = (1.0 - f) * s_port + f * s_partner
    sig_obs = np.einsum("bnrij,bnrmj->bnrmi", sensor, mixed)

    # Error: intercept + slope * (2m/(M-1) - 1) + innovation
    t_lin = (2.0 * np.arange(M) / (M - 1) - 1.0)[None, None, None, :, None]
    intercept = rng.normal(0.0, 1.6 * drift[:, None, None, None, None], size=(B, N, R, 1, 2))
    slope = rng.normal(0.0, 0.95 * drift[:, None, None, None, None], size=(B, N, R, 1, 2))
    is_out = rng.random((B, N, R, M, 2)) >= 0.945
    innov = rng.normal(0.0, 1.0, size=(B, N, R, M, 2)) * np.where(is_out, 10.0, 1.0)
    err = intercept + slope * t_lin + innov
    noise_obs = np.einsum("bnrij,bnrmj->bnrmi", color, err)
    obs = sig_obs + noise_obs

    # Missingness: random frames + occasional full-epoch gaps
    miss = rng.random((B, N, R, M)) < miss_prob
    full_gap = rng.random((B, N, R)) < 0.04
    miss |= full_gap[..., None]
    obs[miss] = np.nan

    batch["obs"] = obs
    return batch, true_theta, true_g, pi, true_out


def compute_metrics(theta_hat, out_hat, true_theta, true_out, spread, B_per_regime):
    # Parameter losses
    err_param = np.arcsinh(np.abs(theta_hat - true_theta) / (0.10 * spread[:, None, :]))
    # Rate losses
    d = np.log1p(out_hat[..., :2]) - np.log1p(true_out[..., :2])  # (B, N, 2, L, 2)
    pop_all = np.arcsinh(np.abs(d) / 0.015)
    evk_diff = d[:, :, 1, 12:, :] - d[:, :, 0, 12:, :]
    evk_all = np.arcsinh(np.abs(evk_diff) / 0.0005)

    res = {}
    names = ["Rest", "Elevated adaptation", "Prolonged inhibition", "Fast excitation"]
    for i, name in enumerate(names):
        sl = slice(i * B_per_regime, (i + 1) * B_per_regime)
        res[name] = {
            "Decay": float(np.mean(err_param[sl, :, 0:2])),
            "Adaptation": float(np.mean(err_param[sl, :, 2])),
            "Tonic": float(np.mean(err_param[sl, :, 3])),
            "Population": float(np.mean(pop_all[sl])),
            "Evoked": float(np.mean(evk_all[sl])),
        }
    res["Pooled"] = {
        k: float(np.mean([res[n][k] for n in names]))
        for k in ("Decay", "Adaptation", "Tonic", "Population", "Evoked")
    }
    return res

if __name__ == "__main__":
    t0 = time.time()
    batch, true_theta, true_g, pi, true_out = generate_cohort(B_per_regime=8)
    print(f"Generated B=32 cohort in {time.time()-t0:.2f}s")
    for i, name in enumerate(["Rest", "Elevated adaptation", "Prolonged inhibition", "Fast excitation"]):
        sl = slice(i*8, (i+1)*8)
        E_sham = true_out[sl, :, 0, :, 0]
        E_probe = true_out[sl, :, 1, :, 0]
        d_evk = np.abs(np.log1p(E_probe[:, :, 12:]) - np.log1p(E_sham[:, :, 12:]))
        print(f"{name:22s}: mean E_sham={E_sham.mean():.2f} (max {E_sham.max():.1f}), mean |d_evk|={d_evk.mean():.4f} (p95={np.percentile(d_evk, 95):.4f})")
    # Check sensitivity of metrics to 3% spread Gaussian noise on theta
    rng = np.random.default_rng(1)
    th_noisy = np.clip(
        true_theta + rng.normal(0, 0.032, size=true_theta.shape) * batch["spread"][:, None, :],
        batch["mean"][:, None, :] - batch["spread"][:, None, :],
        batch["mean"][:, None, :] + batch["spread"][:, None, :],
    )
    _, cf = run_conditioning(batch, th_noisy, check_conservation=False)
    out_noisy = run_connected(batch, th_noisy, cf, check_conservation=False)
    m = compute_metrics(th_noisy, out_noisy, true_theta, true_out, batch["spread"], 8)
    print("\n--- Metrics under 3.2%-spread synthetic error ---")
    for rname, vals in m.items():
        print(f"{rname:22s}: " + "  ".join(f"{k}={v:.3f}" for k, v in vals.items()))
