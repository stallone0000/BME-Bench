"""Design and calibrate 12 hidden biomedical regimes against CONTRACT.md ceilings."""
import time
import numpy as np
import torch
from nets.HMultimodalNet import HMultimodalNet
from verify_math import frechet_midpoint, exact_loglik_and_posterior


CEILINGS = {
    "wave":    (0.205,  0.260),
    "gap":     (0.0336, 0.0452),
    "change":  (0.0185, 0.0240),
    "routing": (0.0485, 0.0662),
    "latent":  (0.0353, 0.0446),
    "readout": (0.0309, 0.0384),
}


def patch_model_exact():
    """Patch CustomLorentz.mid_point and CurvatureAwareCrossAttention.similarity for reference bank."""
    from lib.lorentz.manifold import CustomLorentz
    from nets.HMultimodalNet import CurvatureAwareCrossAttention

    def exact_mid_point(self, x, w=None, eps=1e-8):
        return frechet_midpoint(x, self.k, w=w, max_iter=80, tol=1e-13)

    def exact_similarity(self, inner_products):
        c = (-inner_products / self.manifold.k).clamp_min(1.0)
        d = torch.acosh(c)
        return -self.manifold.k * (d * d)

    CustomLorentz.mid_point = exact_mid_point
    CurvatureAwareCrossAttention.similarity = exact_similarity


def make_psg_waves(rng, variant=0):
    """Generate physiologically plausible 100 Hz 1-second EEG, EOG, EMG motifs (3, 3, 100)."""
    t = np.arange(100, dtype=np.float64) / 100.0
    waves = np.zeros((3, 3, 100), dtype=np.float64)

    # Slight per-regime frequency/phase variation
    f_jit = rng.uniform(0.9, 1.1, size=9)
    ph = rng.uniform(0, 2 * np.pi, size=9)

    # EEG (lead 0): slow delta/K-complex, sigma spindle burst, alpha/sawtooth
    env_k = np.exp(-0.5 * ((t - rng.uniform(0.35, 0.65)) / 0.14) ** 2)
    waves[0, 0] = 1.15 * np.sin(2 * np.pi * 1.4 * f_jit[0] * t + ph[0]) - 0.85 * env_k * np.cos(2 * np.pi * 2.5 * t)
    env_sp = np.exp(-0.5 * ((t - rng.uniform(0.4, 0.6)) / 0.18) ** 2)
    waves[0, 1] = 0.45 * np.sin(2 * np.pi * 4.5 * f_jit[1] * t + ph[1]) + 1.25 * env_sp * np.sin(2 * np.pi * 13.0 * f_jit[2] * t + ph[2])
    waves[0, 2] = 0.95 * np.sin(2 * np.pi * 9.5 * f_jit[3] * t + ph[3]) + 0.45 * np.sin(2 * np.pi * 19.0 * f_jit[3] * t + 0.5)

    # EOG (lead 1): quiet baseline, slow rolling eye movement, rapid saccade
    waves[1, 0] = 0.18 * np.sin(2 * np.pi * 0.8 * t + ph[4]) + 0.12 * np.cos(2 * np.pi * 1.7 * t)
    waves[1, 1] = 1.05 * np.sin(2 * np.pi * 0.65 * f_jit[4] * t + ph[5]) + 0.35 * np.sin(2 * np.pi * 1.3 * t)
    c1 = rng.uniform(0.25, 0.45)
    c2 = c1 + rng.uniform(0.18, 0.30)
    waves[1, 2] = (1.55 * np.exp(-0.5 * ((t - c1) / 0.055) ** 2)
                   - 1.35 * np.exp(-0.5 * ((t - c2) / 0.065) ** 2))

    # Chin EMG (lead 2): REM atonia, moderate tonic tone, phasic twitch burst
    n1 = rng.standard_normal(100)
    n2 = rng.standard_normal(100)
    # Bandpass-like high-frequency harmonics
    freqs_tonic = np.array([18.0, 23.0, 29.0, 34.0, 41.0]) * f_jit[5]
    waves[2, 0] = 0.15 * np.sin(2 * np.pi * 21.0 * t + ph[6]) + 0.10 * np.cos(2 * np.pi * 33.0 * t + ph[7])
    waves[2, 1] = sum(0.38 * np.sin(2 * np.pi * f * t + rng.uniform(0, 2 * np.pi)) for f in freqs_tonic)
    env_tw = np.exp(-0.5 * ((t - rng.uniform(0.3, 0.7)) / 0.11) ** 2)
    freqs_ph = np.array([22.0, 28.0, 35.0, 42.0]) * f_jit[6]
    waves[2, 2] = env_tw * sum(0.75 * np.sin(2 * np.pi * f * t + rng.uniform(0, 2 * np.pi)) for f in freqs_ph) + 0.25 * waves[2, 1]

    # Normalize each lead's RMS across its 3 motifs to ~1.0 (keeping relative motif amplitude contrast)
    for m in range(3):
        rms = np.sqrt(np.mean(waves[m] ** 2))
        waves[m] /= rms
    # Add small variant-specific spectral tilt
    if variant % 2 == 1:
        waves[0] = waves[0] * rng.uniform(0.85, 1.15, size=(3, 1))
        waves[1] = waves[1] * rng.uniform(0.85, 1.15, size=(3, 1))
        waves[2] = waves[2] * rng.uniform(0.85, 1.15, size=(3, 1))
        for m in range(3):
            waves[m] /= np.sqrt(np.mean(waves[m] ** 2))
    return waves


def make_structured_cov(rng, base_std, rho_t, cross_corr, hum_amp=0.0):
    """Build positive-definite 300x300 sensor covariance with AR(1) temporal + cross-channel + hum."""
    idx = np.arange(100)
    diff = np.abs(idx[:, None] - idx[None, :])
    cov = np.zeros((300, 300), dtype=np.float64)
    # Channel scale variation
    stds = base_std * rng.uniform(0.85, 1.15, size=3)
    # Cross-channel correlation matrix (SPD)
    C_ch = np.eye(3)
    for i in range(3):
        for j in range(i + 1, 3):
            v = cross_corr * rng.uniform(0.6, 1.0) * rng.choice([-1.0, 1.0])
            C_ch[i, j] = C_ch[j, i] = v
    # Ensure SPD
    eigvals = np.linalg.eigvalsh(C_ch)
    if eigvals.min() < 0.15:
        C_ch = (C_ch + (0.2 - eigvals.min()) * np.eye(3))
        d = np.sqrt(np.diag(C_ch))
        C_ch = C_ch / np.outer(d, d)

    R_t = (rho_t ** diff)
    # Add small power-line hum covariance (50/60 Hz aliased at 100Hz -> e.g. 40Hz/10Hz sinusoid)
    if hum_amp > 0:
        t = idx / 100.0
        f_hum = rng.choice([25.0, 40.0])
        c_v = np.cos(2 * np.pi * f_hum * t)
        s_v = np.sin(2 * np.pi * f_hum * t)
        R_hum = hum_amp * (np.outer(c_v, c_v) + np.outer(s_v, s_v))
    else:
        R_hum = 0.0

    for i in range(3):
        for j in range(3):
            block = stds[i] * stds[j] * C_ch[i, j] * R_t
            if i == j:
                block = block + (stds[i] ** 2) * R_hum + (0.04 * stds[i] ** 2) * np.eye(100)
            cov[100 * i:100 * (i + 1), 100 * j:100 * (j + 1)] = block
    # Symmetrize
    cov = 0.5 * (cov + cov.T)
    return cov


def make_source_transitions(rng, stay_prob, coupling_strength=0.6):
    """Build microstate-dependent (5, 27, 27) motif transition matrices with physiological coupling."""
    # Each microstate s in 0..4 prefers specific (eeg, eog, emg) motifs
    # s=0: N3 (0,0,0/1), s=1: N2 (1,0,1), s=2: N1 (1/2,1,1), s=3: REM (2,2,0), s=4: Wake (2,2,2)
    prefs = [
        ([0.65, 0.25, 0.10], [0.70, 0.20, 0.10], [0.40, 0.50, 0.10]),
        ([0.25, 0.60, 0.15], [0.65, 0.25, 0.10], [0.25, 0.60, 0.15]),
        ([0.20, 0.45, 0.35], [0.20, 0.60, 0.20], [0.20, 0.55, 0.25]),
        ([0.15, 0.25, 0.60], [0.15, 0.20, 0.65], [0.75, 0.18, 0.07]),
        ([0.10, 0.25, 0.65], [0.15, 0.25, 0.60], [0.08, 0.27, 0.65]),
    ]
    source = np.zeros((5, 27, 27), dtype=np.float64)
    init = np.zeros((5, 27), dtype=np.float64)
    for s in range(5):
        p_lead = [np.array(x, dtype=np.float64) for x in prefs[s]]
        # Perturb slightly per regime
        for m in range(3):
            p_lead[m] = p_lead[m] * rng.uniform(0.85, 1.15, size=3)
            p_lead[m] /= p_lead[m].sum()
        # Init distribution: product + joint coupling
        for c in range(27):
            i, j, k = c // 9, (c // 3) % 3, c % 3
            init[s, c] = p_lead[0][i] * p_lead[1][j] * p_lead[2][k]
        # Add mild cross-lead synergy
        synergy = rng.uniform(1.0 - 0.3 * coupling_strength, 1.0 + 0.3 * coupling_strength, size=27)
        init[s] = init[s] * synergy
        init[s] /= init[s].sum()

        # Transition matrix from c_prev to c_curr
        for cp in range(27):
            ip, jp, kp = cp // 9, (cp // 3) % 3, cp % 3
            # Per-lead stay vs draw from microstate preference
            t0 = stay_prob * np.eye(3)[ip] + (1.0 - stay_prob) * p_lead[0]
            t1 = stay_prob * np.eye(3)[jp] + (1.0 - stay_prob) * p_lead[1]
            t2 = stay_prob * np.eye(3)[kp] + (1.0 - stay_prob) * p_lead[2]
            for cc in range(27):
                ic, jc, kc = cc // 9, (cc // 3) % 3, cc % 3
                # Cross-lead transition coupling: simultaneous transitions slightly favored/modulated
                n_chg = int(ic != ip) + int(jc != jp) + int(kc != kp)
                mult = 1.0 + coupling_strength * (0.25 if n_chg in (0, 2) else -0.1)
                source[s, cp, cc] = max(1e-6, t0[ic] * t1[jc] * t2[kc] * mult)
            source[s, cp] /= source[s, cp].sum()
    return init, source


def sample_regime(cfg, seed):
    """Generate one regime case dict + ground truth C (B, T+1) under the exact acquisition law."""
    rng = np.random.default_rng(seed)
    B = cfg["B"]
    T = cfg["T"]
    waves = make_psg_waves(rng, variant=cfg["idx"])
    curvature = np.array(cfg["curvature"], dtype=np.float64)

    # Delays in 1..99
    delay = np.array(cfg["delay"], dtype=np.int64)

    # Mixing matrices (4, 3, 3)
    mix = np.zeros((4, 3, 3), dtype=np.float64)
    for h in range(4):
        M = np.eye(3) + rng.normal(0.0, cfg["mix_offdiag"], size=(3, 3))
        np.fill_diagonal(M, rng.uniform(cfg["mix_diag"][0], cfg["mix_diag"][1], size=3))
        if cfg.get("invert_h3") and h == 3:
            M[0] *= -1.0
            M[1, 0] += 0.45
        if cfg.get("heavy_xtalk") and h >= 2:
            M[0, 1] += 0.55
            M[0, 2] -= 0.40
            M[1, 2] += 0.35
        mix[h] = M

    # Covariances (4, 300, 300)
    cov = np.empty((4, 300, 300), dtype=np.float64)
    for h in range(4):
        std_h = cfg["noise_std"] * cfg["hw_noise_mult"][h]
        cov[h] = make_structured_cov(rng, std_h, cfg["rho_t"], cfg["cross_corr"], cfg.get("hum_amp", 0.0))

    # Retain probabilities (4, 8)
    retain = np.array(cfg["retain"], dtype=np.float64)
    retain = retain / retain.sum(axis=1, keepdims=True)

    # Microstate dynamics
    p0 = rng.dirichlet(np.full(5, 3.0))
    renew = np.array(cfg["renew"], dtype=np.float64)
    renew = renew / renew.sum(axis=1, keepdims=True)
    dwell = np.array(cfg["dwell"], dtype=np.float64)
    dwell = dwell / dwell.sum(axis=1, keepdims=True)

    init, source = make_source_transitions(rng, cfg["stay_prob"], cfg.get("coupling", 0.5))

    h0 = np.array([0.45, 0.25, 0.20, 0.10], dtype=np.float64)
    contact = np.zeros((5, 4, 4), dtype=np.float64)
    for s in range(5):
        base = np.full((4, 4), (1.0 - cfg["hw_stay"]) / 3.0)
        np.fill_diagonal(base, cfg["hw_stay"])
        # Couple wake/REM arousals (s=3,4) with degraded hardware contact (h=2,3)
        if s >= 3:
            bias = np.array([0.7, 0.9, 1.3, 1.5])
        else:
            bias = np.array([1.4, 1.1, 0.8, 0.6])
        base = base * bias[None, :]
        base /= base.sum(axis=1, keepdims=True)
        contact[s] = base

    # Exogenous gains (B, T, 3)
    gain = rng.uniform(cfg["gain_range"][0], cfg["gain_range"][1], size=(B, T, 3))

    # Sample latent trajectories and observations
    C = np.empty((B, T + 1), dtype=np.int64)
    H = np.empty((B, T), dtype=np.int64)
    mask = np.empty((B, T), dtype=np.int64)
    y = np.zeros((B, T, 3, 100), dtype=np.float64)

    chol = [np.linalg.cholesky(cov[h]) for h in range(4)]

    for b in range(B):
        s = int(rng.choice(5, p=p0))
        rem = int(rng.choice(4, p=dwell[s])) + 1
        c_prev = int(rng.choice(27, p=init[s]))
        h_prev = int(rng.choice(4, p=h0))
        C[b, 0] = c_prev
        for t in range(T):
            h = int(rng.choice(4, p=contact[s, h_prev]))
            c_curr = int(rng.choice(27, p=source[s, c_prev]))
            mv = int(rng.choice(8, p=retain[h]))
            H[b, t] = h
            C[b, t + 1] = c_curr
            mask[b, t] = mv

            # Clean source waveform
            src = np.empty((3, 100), dtype=np.float64)
            u_prev = (c_prev // 9, (c_prev // 3) % 3, c_prev % 3)
            u_curr = (c_curr // 9, (c_curr // 3) % 3, c_curr % 3)
            for m in range(3):
                d = int(delay[h, m])
                src[m, :d] = waves[m, u_prev[m], 100 - d:]
                src[m, d:] = waves[m, u_curr[m], :100 - d]
                src[m] *= gain[b, t, m]
            mu = mix[h] @ src  # (3, 100)
            eps = chol[h] @ rng.standard_normal(300)
            obs = mu + eps.reshape(3, 100)
            for o in range(3):
                if (mv >> o) & 1:
                    y[b, t, o] = obs[o]
                else:
                    y[b, t, o] = 0.0

            c_prev = c_curr
            h_prev = h
            rem -= 1
            if rem == 0:
                s = int(rng.choice(5, p=renew[s]))
                rem = int(rng.choice(4, p=dwell[s])) + 1

    # Ensure at least some missing samples exist
    assert np.any(mask != 7), f"Regime {cfg['name']} has no missing leads!"

    case = dict(
        waves=waves, curvature=curvature, y=y, gain=gain, mask=mask,
        delay=delay, mix=mix, cov=cov, retain=retain,
        p0=p0, renew=renew, dwell=dwell, init=init, source=source,
        h0=h0, contact=contact,
    )
    return case, C


def compute_tables(case, bank):
    """Build edge feature tables F_wave (3,729,100), J (729,3), A (729,36), L (729,8), R (729,5) + normalizers."""
    waves = case["waves"]
    A, Z, R = bank
    k_fus = 1.0 / np.mean(case["curvature"])
    r = np.sqrt(k_fus)
    s = Z[:, 1:]
    n = np.linalg.norm(s, axis=-1, keepdims=True)
    L = np.where(n > 0, s * (r * np.arcsinh(n / r) / np.maximum(n, 1e-30)), 0.0)

    e_idx = np.arange(729)
    ci = e_idx // 27
    cj = e_idx % 27
    # Current waveform table per lead: F_m(i, j) = W(j, m)
    F_wave = np.empty((3, 729, 100), dtype=np.float64)
    F_wave[0] = waves[0, cj // 9]
    F_wave[1] = waves[1, (cj // 3) % 3]
    F_wave[2] = waves[2, cj % 3]
    ms = np.array([np.mean(waves[m] ** 2) for m in range(3)], dtype=np.float64)

    J = np.stack([
        ((ci // 9) != (cj // 9)).astype(np.float64),
        (((ci // 3) % 3) != ((cj // 3) % 3)).astype(np.float64),
        ((ci % 3) != (cj % 3)).astype(np.float64),
    ], axis=-1)

    A_flat = A.reshape(729, -1)
    V_A = np.var(A_flat, axis=0, ddof=0).mean()
    V_L = np.var(L, axis=0, ddof=0).mean()
    V_R = np.var(R, axis=0, ddof=0).mean()
    return dict(F_wave=F_wave, ms=ms, J=J, A=A_flat, L=L, R=R, V_A=V_A, V_L=V_L, V_R=V_R)


def score_tracks(tracks, C_true, mask, q, tabs):
    """Compute exact 6 CONTRACT.md metrics for one regime."""
    B, T = mask.shape
    e0 = 27 * tracks[:, :-1, 0] + tracks[:, 1:, 0]  # (B, T)
    e1 = 27 * tracks[:, :-1, 1] + tracks[:, 1:, 1]  # (B, T)

    # Wave: normalized MSE of D(F_m) against actual W(C[t], m)
    wave_err = 0.0
    gap_num = 0.0
    gap_cnt = 0
    for m in range(3):
        Fm = tabs["F_wave"][m]  # (729, 100)
        ms_m = tabs["ms"][m]
        D_Fm = 0.5 * (Fm[e0] + Fm[e1])  # (B, T, 100)
        # Actual C[t] is C_true[:, 1:]
        c_act = C_true[:, 1:]
        if m == 0:
            u_act = c_act // 9
        elif m == 1:
            u_act = (c_act // 3) % 3
        else:
            u_act = c_act % 3
        # Fm indexed by j (since Fm(0, j) == W(j, m))
        W_act = Fm[c_act]  # Wait: e = 27*0 + c_act = c_act has current code c_act!
        wave_err += np.mean((D_Fm - W_act) ** 2) / ms_m

        # Gap: where mask bit m is clear
        miss = ((mask >> m) & 1) == 0
        if np.any(miss):
            U_Fm = q[miss] @ Fm  # (N_miss, 100)
            gap_num += np.sum((D_Fm[miss] - U_Fm) ** 2) / ms_m
            gap_cnt += int(np.sum(miss)) * 100

    wave = wave_err / 3.0
    gap = gap_num / gap_cnt

    def edge_mse(F_tab, norm=1.0):
        D_F = 0.5 * (F_tab[e0] + F_tab[e1])
        U_F = q @ F_tab
        return np.mean((D_F - U_F) ** 2) / norm

    change = edge_mse(tabs["J"], 1.0)
    routing = edge_mse(tabs["A"], tabs["V_A"])
    latent = edge_mse(tabs["L"], tabs["V_L"])
    readout = edge_mse(tabs["R"], tabs["V_R"])
    return dict(wave=wave, gap=gap, change=change, routing=routing, latent=latent, readout=readout)


def solve_reference_two_track(case, bank, q, tabs, weights=None, beam_k=12):
    """Independent reference solver: joint multi-objective two-track DP over top-K candidate codes."""
    B, T = case["mask"].shape
    if weights is None:
        # Weight inversely proportional to ceilings (with extra emphasis on gap)
        weights = dict(wave=1.0 / 0.205, gap=1.4 / 0.0336, change=1.0 / 0.0185,
                       routing=1.1 / 0.0485, latent=1.0 / 0.0353, readout=1.0 / 0.0309)

    # Precompute static edge feature matrix Phi_edge (729, D_e) for non-wave features (J, A, L, R)
    s_chg = np.sqrt(weights["change"] / 3.0)
    s_rot = np.sqrt(weights["routing"] / (36.0 * tabs["V_A"]))
    s_lat = np.sqrt(weights["latent"] / (8.0 * tabs["V_L"]))
    s_rdo = np.sqrt(weights["readout"] / (5.0 * tabs["V_R"]))
    Phi_e = np.concatenate([
        tabs["J"] * s_chg,
        tabs["A"] * s_rot,
        tabs["L"] * s_lat,
        tabs["R"] * s_rdo,
    ], axis=1)  # (729, 52)
    # Gram & norms for Phi_e
    G_e = Phi_e @ Phi_e.T  # (729, 729)
    N_e = np.diag(G_e)     # (729,)

    # Wave features depend ONLY on j (27 values) per lead m
    # Compute 3 Gram matrices G_w[m] (27, 27) normalized by (100 * ms_m)
    W27 = [tabs["F_wave"][m, :27] for m in range(3)]  # each (27, 100)
    G_w = [((W27[m] @ W27[m].T) / (100.0 * tabs["ms"][m])) for m in range(3)]
    N_w = [np.diag(G_w[m]) for m in range(3)]

    # Gap fraction per lead in this regime
    total_miss = sum(int(np.sum(((case["mask"] >> m) & 1) == 0)) for m in range(3))
    gap_mult = (B * T * 3.0) / max(total_miss, 1)

    # Compute node marginals p(C_t = c) for pruning candidates at each (b, t)
    q_mat = q.reshape(B, T, 27, 27)
    node_marg = np.zeros((B, T + 1, 27), dtype=np.float64)
    node_marg[:, 0] = q_mat[:, 0].sum(axis=2)
    node_marg[:, 1:] = q_mat.sum(axis=2)

    # Target expectations U_e[b, t] = q[b, t] @ Phi_e
    U_e = q @ Phi_e  # (B, T, 52)
    # Linear dot products <Phi_e, U_e>: (B, T, 729)
    dot_e = U_e @ Phi_e.T  # (B, T, 729)

    # Wave expectations U_w[m][b, t] = node_marg[:, 1:] @ W27[m] -> dot_w[m] = node_marg[:, 1:] @ G_w[m]
    dot_w = [node_marg[:, 1:] @ G_w[m] for m in range(3)]  # each (B, T, 27)

    # Precompute unordered pairs among K candidates
    K = beam_k
    ui, uj = np.triu_indices(K)
    n_pairs = len(ui)  # K*(K+1)//2

    tracks = np.empty((B, T + 1, 2), dtype=np.int64)

    for b in range(B):
        # Select top-K codes per time slot t=0..T
        cands = np.argsort(-node_marg[b], axis=1)[:, :K]  # (T+1, K)
        # DP over unordered pairs (p_idx -> (cands[t, ui], cands[t, uj]))
        dp = np.zeros(n_pairs, dtype=np.float64)
        back_pair = np.empty((T, n_pairs), dtype=np.int32)
        back_swap = np.empty((T, n_pairs), dtype=np.int8)

        for t in range(T):
            cp = cands[t]      # (K,)
            cc = cands[t + 1]  # (K,)
            # Edge indices for all (k1, k2) in K x K
            E_mat = 27 * cp[:, None] + cc[None, :]  # (K, K)

            # Lead weights at (b, t)
            mv = int(case["mask"][b, t])
            lw = [weights["wave"] / 3.0 + (weights["gap"] * gap_mult / 3.0 if not ((mv >> m) & 1) else 0.0)
                  for m in range(3)]

            # Wave cost matrix for unordered pair (c1, c2) at t+1:
            # 0.25*(N[c1]+N[c2]) + 0.5*G[c1,c2] - dot[c1] - dot[c2]
            cw_node = np.zeros((K, K), dtype=np.float64)
            for m in range(3):
                Gm = G_w[m][np.ix_(cc, cc)]
                Nm = N_w[m][cc]
                dm = dot_w[m][b, t, cc]
                cw_node += lw[m] * (0.25 * (Nm[:, None] + Nm[None, :]) + 0.5 * Gm - dm[:, None] - dm[None, :])
            # Extract for unordered pairs at t+1: shape (n_pairs,)
            cw_next = cw_node[ui, uj]

            # Non-wave edge cost:
            # For prev pair p=(a, b) and next pair q=(c, d):
            # Straight: e1 = (a, c), e2 = (b, d)
            # Crossed:  e1 = (a, d), e2 = (b, c)
            # Cost(e1, e2) = 0.25*(N_e[e1] + N_e[e2]) + 0.5*G_e[e1, e2] - dot_e[e1] - dot_e[e2]
            e_flat = E_mat.ravel()  # (K*K,)
            lin_e = (0.25 * N_e[e_flat] - dot_e[b, t, e_flat]).reshape(K, K)
            G_sub = (0.5 * G_e[np.ix_(e_flat, e_flat)]).reshape(K, K, K, K)

            # Evaluate straight: (ui_p -> ui_q, uj_p -> uj_q)
            # Shape (n_pairs_prev, n_pairs_next)
            c_str = (lin_e[ui[:, None], ui[None, :]]
                     + lin_e[uj[:, None], uj[None, :]]
                     + G_sub[ui[:, None], ui[None, :], uj[:, None], uj[None, :]])
            c_crs = (lin_e[ui[:, None], uj[None, :]]
                     + lin_e[uj[:, None], ui[None, :]]
                     + G_sub[ui[:, None], uj[None, :], uj[:, None], ui[None, :]])

            swap = c_crs < c_str
            c_edge = np.where(swap, c_crs, c_str)
            tot = dp[:, None] + c_edge  # (n_pairs_prev, n_pairs_next)
            best_prev = np.argmin(tot, axis=0)
            dp = tot[best_prev, np.arange(n_pairs)] + cw_next
            back_pair[t] = best_prev
            back_swap[t] = swap[best_prev, np.arange(n_pairs)]

        # Backtrack
        cur_p = int(np.argmin(dp))
        a_seq = np.empty(T + 1, dtype=np.int64)
        b_seq = np.empty(T + 1, dtype=np.int64)
        # Track slot permutation (0: normal, 1: swapped)
        a_seq[T] = cands[T, ui[cur_p]]
        b_seq[T] = cands[T, uj[cur_p]]
        swapped_now = False
        for t in range(T - 1, -1, -1):
            sw = bool(back_swap[t, cur_p])
            prev_p = int(back_pair[t, cur_p])
            if sw:
                swapped_now = not swapped_now
            ca = cands[t, ui[prev_p]]
            cb = cands[t, uj[prev_p]]
            if swapped_now:
                a_seq[t] = cb
                b_seq[t] = ca
            else:
                a_seq[t] = ca
                b_seq[t] = cb
            cur_p = prev_p
        tracks[b, :, 0] = a_seq
        tracks[b, :, 1] = b_seq

    return tracks


def solve_single_track_mmse(case, bank, q, tabs):
    """Strong baseline 1: Exact posterior + optimal SINGLE track (duplicated on both slots)."""
    B, T = case["mask"].shape
    weights = dict(wave=1.0 / 0.205, gap=1.4 / 0.0336, change=1.0 / 0.0185,
                   routing=1.1 / 0.0485, latent=1.0 / 0.0353, readout=1.0 / 0.0309)
    s_chg = np.sqrt(weights["change"] / 3.0)
    s_rot = np.sqrt(weights["routing"] / (36.0 * tabs["V_A"]))
    s_lat = np.sqrt(weights["latent"] / (8.0 * tabs["V_L"]))
    s_rdo = np.sqrt(weights["readout"] / (5.0 * tabs["V_R"]))
    Phi_e = np.concatenate([tabs["J"] * s_chg, tabs["A"] * s_rot, tabs["L"] * s_lat, tabs["R"] * s_rdo], axis=1)
    N_e = np.sum(Phi_e ** 2, axis=1)
    W27 = [tabs["F_wave"][m, :27] for m in range(3)]
    G_w = [((W27[m] @ W27[m].T) / (100.0 * tabs["ms"][m])) for m in range(3)]
    N_w = [np.diag(G_w[m]) for m in range(3)]
    total_miss = sum(int(np.sum(((case["mask"] >> m) & 1) == 0)) for m in range(3))
    gap_mult = (B * T * 3.0) / max(total_miss, 1)
    q_mat = q.reshape(B, T, 27, 27)
    node_marg = np.zeros((B, T + 1, 27), dtype=np.float64)
    node_marg[:, 0] = q_mat[:, 0].sum(axis=2)
    node_marg[:, 1:] = q_mat.sum(axis=2)
    dot_e = (q @ Phi_e) @ Phi_e.T  # (B, T, 729)
    dot_w = [node_marg[:, 1:] @ G_w[m] for m in range(3)]

    tracks = np.empty((B, T + 1, 2), dtype=np.int64)
    for b in range(B):
        dp = np.zeros(27, dtype=np.float64)
        back = np.empty((T, 27), dtype=np.int32)
        for t in range(T):
            mv = int(case["mask"][b, t])
            lw = [weights["wave"] / 3.0 + (weights["gap"] * gap_mult / 3.0 if not ((mv >> m) & 1) else 0.0)
                  for m in range(3)]
            cw = sum(lw[m] * (N_w[m] - 2.0 * dot_w[m][b, t]) for m in range(3))  # (27,)
            ce = (N_e - 2.0 * dot_e[b, t]).reshape(27, 27)
            tot = dp[:, None] + ce
            bp = np.argmin(tot, axis=0)
            dp = tot[bp, np.arange(27)] + cw
            back[t] = bp
        c = int(np.argmin(dp))
        seq = np.empty(T + 1, dtype=np.int64)
        seq[T] = c
        for t in range(T - 1, -1, -1):
            c = int(back[t, c])
            seq[t] = c
        tracks[b, :, 0] = seq
        tracks[b, :, 1] = seq
    return tracks


def solve_wave_only_two_track(case, bank, q, tabs):
    """Strong baseline 2: Exact posterior + optimal TWO tracks optimizing ONLY Wave + Gap (ignoring A, L, R, J)."""
    B, T = case["mask"].shape
    W27 = [tabs["F_wave"][m, :27] for m in range(3)]
    G_w = [((W27[m] @ W27[m].T) / (100.0 * tabs["ms"][m])) for m in range(3)]
    N_w = [np.diag(G_w[m]) for m in range(3)]
    total_miss = sum(int(np.sum(((case["mask"] >> m) & 1) == 0)) for m in range(3))
    gap_mult = (B * T * 3.0) / max(total_miss, 1)
    q_mat = q.reshape(B, T, 27, 27)
    node_marg = np.zeros((B, T + 1, 27), dtype=np.float64)
    node_marg[:, 0] = q_mat[:, 0].sum(axis=2)
    node_marg[:, 1:] = q_mat.sum(axis=2)
    dot_w = [node_marg[:, 1:] @ G_w[m] for m in range(3)]
    ui, uj = np.triu_indices(27)
    tracks = np.empty((B, T + 1, 2), dtype=np.int64)
    # Pre-roll: top 2 codes from node_marg[:, 0]
    top0 = np.argsort(-node_marg[:, 0], axis=1)[:, :2]
    tracks[:, 0, :] = top0
    for b in range(B):
        for t in range(T):
            mv = int(case["mask"][b, t])
            lw = [1.0 / 0.205 / 3.0 + (1.4 / 0.0336 * gap_mult / 3.0 if not ((mv >> m) & 1) else 0.0)
                  for m in range(3)]
            cw = np.zeros((27, 27), dtype=np.float64)
            for m in range(3):
                cw += lw[m] * (0.25 * (N_w[m][:, None] + N_w[m][None, :]) + 0.5 * G_w[m]
                               - dot_w[m][b, t][:, None] - dot_w[m][b, t][None, :])
            p_best = int(np.argmin(cw[ui, uj]))
            tracks[b, t + 1, 0] = ui[p_best]
            tracks[b, t + 1, 1] = uj[p_best]
    return tracks


def build_12_regime_configs(noise_scale=1.0):
    """12 distinct hidden biomedical regimes spanning 6 clinical/physical families."""
    # Standard renew matrix (zero diagonal, structured nocturnal transitions)
    renew_std = np.array([
        [0.00, 0.55, 0.20, 0.15, 0.10],
        [0.35, 0.00, 0.25, 0.25, 0.15],
        [0.15, 0.45, 0.00, 0.20, 0.20],
        [0.10, 0.30, 0.25, 0.00, 0.35],
        [0.10, 0.25, 0.45, 0.20, 0.00],
    ])
    renew_frag = np.array([
        [0.00, 0.30, 0.25, 0.20, 0.25],
        [0.25, 0.00, 0.30, 0.20, 0.25],
        [0.20, 0.25, 0.00, 0.25, 0.30],
        [0.15, 0.25, 0.25, 0.00, 0.35],
        [0.20, 0.25, 0.30, 0.25, 0.00],
    ])
    dwell_std = np.array([
        [0.10, 0.25, 0.35, 0.30],
        [0.15, 0.30, 0.35, 0.20],
        [0.30, 0.35, 0.25, 0.10],
        [0.15, 0.25, 0.35, 0.25],
        [0.25, 0.35, 0.25, 0.15],
    ])
    dwell_short = np.array([
        [0.45, 0.35, 0.15, 0.05],
        [0.40, 0.35, 0.15, 0.10],
        [0.50, 0.30, 0.15, 0.05],
        [0.35, 0.40, 0.15, 0.10],
        [0.50, 0.30, 0.15, 0.05],
    ])
    dwell_long = np.array([
        [0.05, 0.10, 0.35, 0.50],
        [0.05, 0.15, 0.35, 0.45],
        [0.10, 0.20, 0.35, 0.35],
        [0.05, 0.15, 0.30, 0.50],
        [0.10, 0.20, 0.35, 0.35],
    ])
    # Retain tables: mask bits (0..7)
    ret_mild = [
        [0.01, 0.01, 0.01, 0.04, 0.01, 0.04, 0.04, 0.84],
        [0.02, 0.02, 0.02, 0.07, 0.02, 0.07, 0.07, 0.71],
        [0.03, 0.04, 0.04, 0.10, 0.04, 0.10, 0.10, 0.55],
        [0.06, 0.06, 0.06, 0.12, 0.06, 0.12, 0.12, 0.40],
    ]
    ret_heavy = [
        [0.02, 0.03, 0.03, 0.09, 0.03, 0.09, 0.09, 0.62],
        [0.04, 0.05, 0.05, 0.12, 0.05, 0.12, 0.12, 0.45],
        [0.07, 0.08, 0.08, 0.14, 0.08, 0.14, 0.13, 0.28],
        [0.12, 0.10, 0.10, 0.14, 0.10, 0.14, 0.12, 0.18],
    ]
    ret_blackout = [
        [0.06, 0.02, 0.02, 0.06, 0.02, 0.06, 0.06, 0.70],
        [0.12, 0.03, 0.03, 0.08, 0.03, 0.08, 0.08, 0.55],
        [0.20, 0.04, 0.04, 0.09, 0.04, 0.09, 0.09, 0.41],
        [0.32, 0.05, 0.05, 0.08, 0.05, 0.08, 0.08, 0.29],
    ]

    ns = noise_scale
    cfgs = [
        # Family 1: Nocturnal Architecture & Microstate Fragmentation
        dict(idx=0, name="R01_nocturnal_architecture", family="architecture", B=128, T=32,
             curvature=[0.8, 1.1, 1.5], delay=[[18, 25, 14], [34, 42, 28], [52, 31, 47], [65, 58, 39]],
             mix_offdiag=0.14, mix_diag=(0.88, 1.12), noise_std=2.3 * ns, hw_noise_mult=[0.85, 1.0, 1.18, 1.38],
             rho_t=0.45, cross_corr=0.22, retain=ret_mild, renew=renew_std, dwell=dwell_std,
             stay_prob=0.58, hw_stay=0.68, gain_range=(0.80, 1.25)),
        dict(idx=1, name="R02_microstate_fragmentation", family="architecture", B=128, T=32,
             curvature=[0.7, 1.3, 1.8], delay=[[22, 35, 19], [48, 24, 53], [61, 44, 29], [33, 72, 64]],
             mix_offdiag=0.16, mix_diag=(0.85, 1.15), noise_std=2.2 * ns, hw_noise_mult=[0.90, 1.0, 1.15, 1.30],
             rho_t=0.40, cross_corr=0.25, retain=ret_mild, renew=renew_frag, dwell=dwell_short,
             stay_prob=0.38, hw_stay=0.60, gain_range=(0.75, 1.30)),

        # Family 2: Severe Missing-Lead Dropout & Complete Blackout
        dict(idx=2, name="R03_asymmetric_lead_dropout", family="dropout", B=144, T=32,
             curvature=[0.9, 1.4, 1.2], delay=[[27, 41, 33], [55, 19, 62], [38, 67, 25], [71, 49, 58]],
             mix_offdiag=0.18, mix_diag=(0.85, 1.15), noise_std=2.0 * ns, hw_noise_mult=[0.85, 1.0, 1.20, 1.35],
             rho_t=0.35, cross_corr=0.20, retain=ret_heavy, renew=renew_std, dwell=dwell_std,
             stay_prob=0.62, hw_stay=0.65, gain_range=(0.80, 1.25)),
        dict(idx=3, name="R04_telemetry_blackout", family="dropout", B=144, T=36,
             curvature=[1.1, 0.7, 2.0], delay=[[15, 30, 45], [40, 55, 20], [60, 25, 70], [35, 65, 50]],
             mix_offdiag=0.15, mix_diag=(0.88, 1.12), noise_std=1.9 * ns, hw_noise_mult=[0.85, 1.0, 1.22, 1.40],
             rho_t=0.42, cross_corr=0.18, retain=ret_blackout, renew=renew_std, dwell=dwell_long,
             stay_prob=0.66, hw_stay=0.72, gain_range=(0.80, 1.25)),

        # Family 3: Sensor Cross-Talk & Impedance/Polarity Shift
        dict(idx=4, name="R05_ocular_myogenic_crosstalk", family="crosstalk", B=128, T=32,
             curvature=[0.6, 1.5, 2.2], delay=[[24, 38, 16], [51, 29, 44], [63, 47, 32], [39, 69, 54]],
             mix_offdiag=0.26, mix_diag=(0.82, 1.18), heavy_xtalk=True,
             noise_std=2.2 * ns, hw_noise_mult=[0.88, 1.0, 1.15, 1.30],
             rho_t=0.45, cross_corr=0.35, retain=ret_mild, renew=renew_std, dwell=dwell_std,
             stay_prob=0.55, hw_stay=0.66, gain_range=(0.75, 1.30)),
        dict(idx=5, name="R06_impedance_polarity_shift", family="crosstalk", B=128, T=36,
             curvature=[1.3, 0.8, 1.7], delay=[[19, 46, 28], [43, 21, 59], [68, 37, 24], [31, 64, 73]],
             mix_offdiag=0.22, mix_diag=(0.75, 1.25), invert_h3=True,
             noise_std=2.1 * ns, hw_noise_mult=[0.85, 1.0, 1.20, 1.38],
             rho_t=0.38, cross_corr=0.30, retain=ret_mild, renew=renew_frag, dwell=dwell_std,
             stay_prob=0.52, hw_stay=0.62, gain_range=(0.65, 1.45)),

        # Family 4: Extreme Asynchronous Delays & Boundary-Splitting Telemetry
        dict(idx=6, name="R07_extreme_boundary_delays", family="delay", B=128, T=32,
             curvature=[0.85, 1.25, 1.9], delay=[[1, 99, 50], [98, 2, 12], [7, 88, 99], [95, 11, 3]],
             mix_offdiag=0.16, mix_diag=(0.88, 1.12), noise_std=2.2 * ns, hw_noise_mult=[0.90, 1.0, 1.15, 1.30],
             rho_t=0.40, cross_corr=0.22, retain=ret_mild, renew=renew_std, dwell=dwell_std,
             stay_prob=0.50, hw_stay=0.64, gain_range=(0.80, 1.25)),
        dict(idx=7, name="R08_staggered_multirate_skew", family="delay", B=144, T=36,
             curvature=[1.0, 1.6, 0.75], delay=[[14, 78, 42], [82, 19, 65], [28, 86, 15], [74, 33, 89]],
             mix_offdiag=0.18, mix_diag=(0.85, 1.15), noise_std=2.2 * ns, hw_noise_mult=[0.88, 1.0, 1.18, 1.32],
             rho_t=0.48, cross_corr=0.25, retain=ret_mild, renew=renew_std, dwell=dwell_short,
             stay_prob=0.46, hw_stay=0.58, gain_range=(0.75, 1.35)),

        # Family 5: Correlated Colored/Hum Covariance & Dynamic Gain Drift
        dict(idx=8, name="R09_colored_hum_crosscorr", family="noise_cov", B=128, T=32,
             curvature=[0.75, 1.15, 2.4], delay=[[30, 45, 22], [58, 32, 48], [26, 64, 39], [70, 29, 55]],
             mix_offdiag=0.15, mix_diag=(0.88, 1.12), noise_std=2.6 * ns, hw_noise_mult=[0.85, 1.0, 1.15, 1.32],
             rho_t=0.82, cross_corr=0.55, hum_amp=0.60, retain=ret_mild, renew=renew_std, dwell=dwell_std,
             stay_prob=0.56, hw_stay=0.68, gain_range=(0.80, 1.25)),
        dict(idx=9, name="R10_low_snr_gain_drift", family="noise_cov", B=144, T=36,
             curvature=[1.2, 0.9, 1.6], delay=[[21, 36, 49], [44, 27, 61], [66, 52, 18], [38, 75, 43]],
             mix_offdiag=0.15, mix_diag=(0.85, 1.15), noise_std=2.35 * ns, hw_noise_mult=[0.85, 1.0, 1.18, 1.35],
             rho_t=0.50, cross_corr=0.28, retain=ret_mild, renew=renew_std, dwell=dwell_long,
             stay_prob=0.60, hw_stay=0.70, gain_range=(0.55, 1.65)),

        # Family 6: Hyperbolic Curvature Heterogeneity & Full-Envelope Stress
        dict(idx=10, name="R11_anisotropic_curvature", family="curvature", B=160, T=40,
             curvature=[0.28, 1.35, 4.20], delay=[[16, 48, 31], [53, 22, 67], [37, 73, 19], [69, 41, 56]],
             mix_offdiag=0.17, mix_diag=(0.85, 1.15), noise_std=2.15 * ns, hw_noise_mult=[0.88, 1.0, 1.16, 1.32],
             rho_t=0.45, cross_corr=0.25, retain=ret_mild, renew=renew_std, dwell=dwell_std,
             stay_prob=0.54, hw_stay=0.66, gain_range=(0.75, 1.30)),
        dict(idx=11, name="R12_high_curvature_full_envelope", family="curvature", B=192, T=48,
             curvature=[2.1, 3.6, 5.2], delay=[[23, 57, 17], [62, 28, 49], [41, 76, 33], [79, 39, 64]],
             mix_offdiag=0.19, mix_diag=(0.82, 1.18), noise_std=2.15 * ns, hw_noise_mult=[0.88, 1.0, 1.18, 1.34],
             rho_t=0.52, cross_corr=0.30, retain=ret_heavy, renew=renew_frag, dwell=dwell_std,
             stay_prob=0.56, hw_stay=0.64, gain_range=(0.70, 1.35)),
    ]
    return cfgs


def run_calibration(noise_scale=1.0):
    torch.set_num_threads(2)
    torch.use_deterministic_algorithms(True)
    torch.set_grad_enabled(False)
    patch_model_exact()

    cfgs = build_12_regime_configs(noise_scale=noise_scale)
    res_ref, res_single, res_wave = [], [], []
    t0_all = time.perf_counter()
    t_fb_tot = 0.0
    t_dp_tot = 0.0

    for cfg in cfgs:
        case, C_true = sample_regime(cfg, seed=189000 + cfg["idx"] * 97)
        model = HMultimodalNet(case["curvature"])
        bank = tuple(x.numpy() for x in model(case["waves"]))
        tabs = compute_tables(case, bank)

        t0 = time.perf_counter()
        _, q = exact_loglik_and_posterior(case)
        t_fb = time.perf_counter() - t0
        t_fb_tot += t_fb

        t1 = time.perf_counter()
        tr_ref = solve_reference_two_track(case, bank, q, tabs, beam_k=10)
        t_dp = time.perf_counter() - t1
        t_dp_tot += t_dp

        tr_s = solve_single_track_mmse(case, bank, q, tabs)
        tr_w = solve_wave_only_two_track(case, bank, q, tabs)

        s_ref = score_tracks(tr_ref, C_true, case["mask"], q, tabs)
        s_s = score_tracks(tr_s, C_true, case["mask"], q, tabs)
        s_w = score_tracks(tr_w, C_true, case["mask"], q, tabs)
        res_ref.append((cfg["name"], s_ref))
        res_single.append((cfg["name"], s_s))
        res_wave.append((cfg["name"], s_w))
        print(f"{cfg['name']:32s} | fb={t_fb:.2f}s dp={t_dp:.2f}s | "
              f"REF: W={s_ref['wave']:.4f} G={s_ref['gap']:.4f} C={s_ref['change']:.4f} "
              f"R={s_ref['routing']:.4f} L={s_ref['latent']:.4f} O={s_ref['readout']:.4f}")

    print(f"\nTotal time: {time.perf_counter()-t0_all:.2f}s (FB={t_fb_tot:.2f}s, DP={t_dp_tot:.2f}s)")
    print("\n=== SUMMARY (noise_scale =", noise_scale, ") ===")
    keys = ["wave", "gap", "change", "routing", "latent", "readout"]
    print(f"{'Metric':8s} | {'PoolCeil':8s} {'RefPool':8s} {'HR%':6s} | {'RegCeil':8s} {'RefMax':8s} {'HR%':6s} | {'SinglePool':10s} {'WaveOnlyPool':12s}")
    for k in keys:
        pc, rc = CEILINGS[k]
        rp = np.mean([r[k] for _, r in res_ref])
        rm = np.max([r[k] for _, r in res_ref])
        sp = np.mean([r[k] for _, r in res_single])
        wp = np.mean([r[k] for _, r in res_wave])
        hr_p = 100.0 * (pc - rp) / pc
        hr_r = 100.0 * (rc - rm) / rc
        print(f"{k:8s} | {pc:8.4f} {rp:8.4f} {hr_p:5.1f}% | {rc:8.4f} {rm:8.4f} {hr_r:5.1f}% | {sp:10.4f} {wp:12.4f}")


if __name__ == "__main__":
    import sys
    ns = float(sys.argv[1]) if len(sys.argv) > 1 else 1.0
    run_calibration(noise_scale=ns)
