"""Deterministic hidden workload generator for 12 runs across 6 adversarial physical regimes."""
import numpy as np

LIMITS_MEAN = {
    "s": 0.327,
    "h": 0.156,
    "d0": 0.057,
    "d_pos": 0.0655,
    "nuc": 0.234,
}
LIMITS_MAX = {
    "s": 0.648,
    "h": 0.251,
    "d0": 0.098,
    "d_pos": 0.116,
    "nuc": 0.328,
}


def generate_panel(rng, n_reads, T, homology_mode, homopolymer_p=0.0):
    L = T + 2
    panel = np.empty((n_reads, 8, L), dtype=np.int64)

    def _make_seq(size_n):
        if homopolymer_p <= 0.0:
            return rng.integers(4, size=(size_n, L), dtype=np.int64)
        seq = np.empty((size_n, L), dtype=np.int64)
        seq[:, 0] = rng.integers(4, size=size_n)
        for pos in range(1, L):
            stay = rng.random(size_n) < homopolymer_p
            rnd = rng.integers(4, size=size_n)
            seq[:, pos] = np.where(stay, seq[:, pos - 1], rnd)
        return seq

    def _mutate(base_seq, mut_rate):
        out = base_seq.copy()
        m = rng.random(out.shape) < mut_rate
        shift = rng.integers(1, 4, size=out.shape)
        out[m] = (out[m] + shift[m]) % 4
        return out

    if homology_mode == "pairs_high":
        root = _make_seq(n_reads)
        for g in range(4):
            parent = _mutate(root, 0.45)
            panel[:, 2 * g, :] = _mutate(parent, 0.085)
            panel[:, 2 * g + 1, :] = _mutate(parent, 0.085)
    elif homology_mode == "clusters_very_high":
        root = _make_seq(n_reads)
        for fam in range(2):
            anc = _mutate(root, 0.38)
            for k in range(4):
                panel[:, 4 * fam + k, :] = _mutate(anc, 0.092)
    elif homology_mode == "tree_moderate":
        root = _make_seq(n_reads)
        for b1 in range(2):
            br = _mutate(root, 0.28)
            for b2 in range(2):
                sub = _mutate(br, 0.20)
                for b3 in range(2):
                    idx = 4 * b1 + 2 * b2 + b3
                    panel[:, idx, :] = _mutate(sub, 0.15)
    elif homology_mode == "star_medium":
        root = _make_seq(n_reads)
        for s in range(8):
            panel[:, s, :] = _mutate(root, 0.28)
    elif homology_mode == "pairs_medium":
        for g in range(4):
            parent = _make_seq(n_reads)
            panel[:, 2 * g, :] = _mutate(parent, 0.15)
            panel[:, 2 * g + 1, :] = _mutate(parent, 0.15)
    elif homology_mode == "diverse_homologous":
        root = _make_seq(n_reads)
        conserved = rng.random((n_reads, L)) < 0.25
        for s in range(8):
            seq = _mutate(root, 0.50)
            panel[:, s, :] = np.where(conserved, root, seq)
    else:
        raise ValueError(f"Unknown homology_mode: {homology_mode}")

    return panel


def sample_run(seed, cfg):
    """Draw independent calibration and query batches strictly conforming to CONTRACT.md."""
    rng = np.random.default_rng(seed)
    B, C, T = cfg["B"], cfg["C"], cfg["T"]

    perm = rng.permutation(4)
    P = np.eye(4)[perm]
    gains = rng.uniform(cfg["gain_lo"], cfg["gain_hi"], size=4)
    xt = cfg["crosstalk"]
    X = np.eye(4) + xt * rng.uniform(0.35, 1.0, size=(4, 4)) * (1.0 - np.eye(4))
    M = P @ (X * gains[None, :])
    beta = rng.uniform(cfg["bg_lo"], cfg["bg_hi"], size=4)

    stray_gains = rng.uniform(cfg["stray_lo"], cfg["stray_hi"], size=4)
    stray_vecs = np.zeros((4, 4), dtype=np.float64)
    for k in range(4):
        e_k = np.zeros(4)
        e_k[k] = stray_gains[k]
        stray_vecs[k] = M @ e_k

    mu = np.zeros((4, 5, 4), dtype=np.float64)
    for b in range(4):
        e_b = np.zeros(4)
        e_b[b] = 1.0
        base_sig = M @ e_b + beta
        mu[b, 0] = base_sig
        for d in range(1, 5):
            mu[b, d] = base_sig + stray_vecs[d - 1]

    if cfg.get("equicorr", False):
        rho = cfg["noise_corr"]
        R_corr = np.full((4, 4), rho)
        np.fill_diagonal(R_corr, 1.0)
    else:
        A_cov = rng.normal(0.0, 1.0, size=(4, 4))
        corr_mat = A_cov @ A_cov.T
        d_scale = np.sqrt(np.diag(corr_mat))
        corr_mat = corr_mat / np.outer(d_scale, d_scale)
        corr_strength = cfg["noise_corr"]
        R_corr = (1.0 - corr_strength) * np.eye(4) + corr_strength * corr_mat

    sigmas = rng.uniform(cfg["noise_lo"], cfg["noise_hi"], size=4)
    cov_clean = np.outer(sigmas, sigmas) * R_corr
    cov_contam = cov_clean * cfg.get("contam_var_mult", 1.12)
    L_clean = np.linalg.cholesky(cov_clean)
    L_contam = np.linalg.cholesky(cov_contam)

    pi_s, pi_h, pi_d = cfg["pi_s"], cfg["pi_h"], cfg["pi_d"]

    Ts_off = np.zeros((8, 8), dtype=np.float64)
    succ_mode = cfg["succ_mode"]
    for i in range(8):
        if succ_mode == "cyclic_strong":
            w = np.full(8, 0.02)
            w[(i + 1) % 8] = 0.68
            w[(i + 2) % 8] = 0.18
            w[i] = 0.0
        elif succ_mode == "pair_swap":
            w = np.full(8, 0.03)
            w[i ^ 1] = 0.78
            w[i] = 0.0
        elif succ_mode == "block_directed":
            fam = i // 4
            w = np.full(8, 0.02)
            w[fam * 4 + (i + 1) % 4] = 0.60
            w[fam * 4 + (i + 2) % 4] = 0.18
            w[(1 - fam) * 4 + (i % 4)] = 0.14
            w[i] = 0.0
        else:
            w = rng.dirichlet(np.full(8, 0.40))
            w[i] = 0.0
        Ts_off[i] = w / w.sum()

    Th_off = np.zeros((3, 3), dtype=np.float64)
    p_jump2 = cfg.get("phase_jump2", 0.15)
    Th_off[0] = [0.0, 1.0 - p_jump2, p_jump2]
    Th_off[1] = [0.5, 0.0, 0.5]
    Th_off[2] = [p_jump2, 1.0 - p_jump2, 0.0]

    Td_off = np.zeros((5, 5), dtype=np.float64)
    dye_w = rng.dirichlet(np.full(4, 2.5))
    Td_off[0, 1:] = dye_w
    p_dye_switch_direct = cfg.get("dye_direct_switch", 0.02)
    for k in range(1, 5):
        Td_off[k, 0] = 1.0 - p_dye_switch_direct
        for j in range(1, 5):
            if j != k:
                Td_off[k, j] = p_dye_switch_direct / 3.0

    p_s = cfg["p_s"]
    p_h = cfg["p_h"]
    p_d_on = cfg["p_d_on"]
    p_d_off = cfg["p_d_off"]
    p_coupled_sh = cfg.get("p_coupled_sh", 0.0)
    p_coupled_hd = cfg.get("p_coupled_hd", 0.0)
    p_coupled_sd = cfg.get("p_coupled_sd", 0.0)

    flag_tp = cfg["flag_tp"]
    flag_fa = cfg["flag_fa"]
    eps_mis = cfg["eps_mis"]
    drop_start = cfg["drop_start"]
    drop_cont = cfg["drop_cont"]

    def _draw_batch(n_reads):
        panel = generate_panel(
            rng, n_reads, T, cfg["homology_mode"], cfg.get("homopolymer_p", 0.0)
        )
        states = np.zeros((n_reads, T, 3), dtype=np.int64)
        flags = np.zeros((n_reads, T, 3), dtype=bool)

        states[:, 0, 0] = rng.choice(8, size=n_reads, p=pi_s)
        states[:, 0, 1] = rng.choice(3, size=n_reads, p=pi_h)
        states[:, 0, 2] = rng.choice(5, size=n_reads, p=pi_d)

        for t in range(1, T):
            prev_s = states[:, t - 1, 0]
            prev_h = states[:, t - 1, 1]
            prev_d = states[:, t - 1, 2]

            u_s = rng.random(n_reads) < p_s
            u_h = rng.random(n_reads) < p_h
            p_d_cur = np.where(prev_d == 0, p_d_on, p_d_off)
            u_d = rng.random(n_reads) < p_d_cur

            if p_coupled_sh > 0:
                c_sh = rng.random(n_reads) < p_coupled_sh
                u_s |= c_sh
                u_h |= c_sh
            if p_coupled_hd > 0:
                c_hd = rng.random(n_reads) < p_coupled_hd
                u_h |= c_hd
                u_d |= c_hd
            if p_coupled_sd > 0:
                c_sd = rng.random(n_reads) < p_coupled_sd
                u_s |= c_sd
                u_d |= c_sd

            nxt_s = prev_s.copy()
            for i in np.where(u_s)[0]:
                nxt_s[i] = rng.choice(8, p=Ts_off[prev_s[i]])

            nxt_h = prev_h.copy()
            for i in np.where(u_h)[0]:
                nxt_h[i] = rng.choice(3, p=Th_off[prev_h[i]])

            nxt_d = prev_d.copy()
            for i in np.where(u_d)[0]:
                nxt_d[i] = rng.choice(5, p=Td_off[prev_d[i]])

            states[:, t, 0] = nxt_s
            states[:, t, 1] = nxt_h
            states[:, t, 2] = nxt_d

            for k, changed in enumerate((u_s, u_h, u_d)):
                pf = np.where(changed, flag_tp[k], flag_fa[k])
                flags[:, t, k] = rng.random(n_reads) < pf

        r_idx = np.arange(n_reads)[:, None]
        t_idx = np.arange(T)[None, :]
        phys_b = panel[r_idx, states[:, :, 0], t_idx + states[:, :, 1]]

        mis = rng.random((n_reads, T)) < eps_mis
        shift = rng.integers(1, 4, size=(n_reads, T))
        emit_b = np.where(mis, (phys_b + shift) % 4, phys_b)
        d_arr = states[:, :, 2]

        mean_sig = mu[emit_b, d_arr]
        z_noise = rng.normal(0.0, 1.0, size=(n_reads, T, 4))
        n_clean = np.einsum("ij,rtj->rti", L_clean, z_noise)
        n_cont = np.einsum("ij,rtj->rti", L_contam, z_noise)
        signal = mean_sig + np.where((d_arr == 0)[:, :, None], n_clean, n_cont)

        dropped = np.zeros((n_reads, T), dtype=bool)
        if drop_start > 0.0:
            p_init_drop = drop_start / max(drop_start + (1.0 - drop_cont), 1e-6)
            dropped[:, 0] = rng.random(n_reads) < p_init_drop
            for t in range(1, T):
                pd = np.where(dropped[:, t - 1], drop_cont, drop_start)
                dropped[:, t] = rng.random(n_reads) < pd
        signal[dropped] = np.nan

        return panel, signal, flags, states

    cal = _draw_batch(C)
    q = _draw_batch(B)
    return q, cal


def get_12_run_specs():
    """Return 12 hidden run specs grouped into 6 distinct biomedical/physical regimes."""
    pi_s_unif = np.full(8, 1.0 / 8.0)
    pi_s_skew = np.array([0.24, 0.18, 0.14, 0.12, 0.10, 0.09, 0.07, 0.06])
    pi_h_nom = np.array([0.12, 0.76, 0.12])
    pi_h_wide = np.array([0.22, 0.56, 0.22])
    pi_d_bal = np.array([0.52, 0.12, 0.12, 0.12, 0.12])
    pi_d_heavy = np.array([0.44, 0.16, 0.14, 0.13, 0.13])

    specs = [
        # Regime 1 (F3): High-homology template families & preferred successors
        dict(
            family="F3_regime_homology_and_preferred_successors",
            name="R1a_homology_pairs_succ",
            seed=20260700 + 137 * 0,
            B=128, C=256, T=44,
            homology_mode="pairs_high", homopolymer_p=0.04, succ_mode="pair_swap",
            gain_lo=2.1, gain_hi=3.3, crosstalk=0.25, bg_lo=-2.5, bg_hi=2.0,
            stray_lo=0.66, stray_hi=0.82, noise_lo=0.38, noise_hi=0.50, noise_corr=0.35,
            pi_s=pi_s_unif, pi_h=pi_h_nom, pi_d=pi_d_bal,
            p_s=0.044, p_h=0.042, p_d_on=0.042, p_d_off=0.032, dye_direct_switch=0.02,
            flag_tp=(0.72, 0.74, 0.70), flag_fa=(0.05, 0.04, 0.05),
            eps_mis=0.065, drop_start=0.026, drop_cont=0.44,
        ),
        dict(
            family="F3_regime_homology_and_preferred_successors",
            name="R1b_superfamily_cyclic",
            seed=20260700 + 137 * 1,
            B=128, C=256, T=48,
            homology_mode="clusters_very_high", homopolymer_p=0.0, succ_mode="cyclic_strong",
            gain_lo=2.0, gain_hi=3.2, crosstalk=0.28, bg_lo=-3.0, bg_hi=1.5,
            stray_lo=0.68, stray_hi=0.84, noise_lo=0.38, noise_hi=0.48, noise_corr=0.30,
            pi_s=pi_s_skew, pi_h=pi_h_nom, pi_d=pi_d_bal,
            p_s=0.066, p_h=0.045, p_d_on=0.038, p_d_off=0.030, dye_direct_switch=0.02,
            flag_tp=(0.68, 0.72, 0.70), flag_fa=(0.05, 0.05, 0.05),
            eps_mis=0.065, drop_start=0.030, drop_cont=0.44,
        ),
        # Regime 2 (F4): Severe optical crosstalk, channel permutation, negative baseline & common-mode correlated noise
        dict(
            family="F4_regime_optical_crosstalk_and_correlated_noise",
            name="R2a_optical_crosstalk_corr",
            seed=20260700 + 137 * 2,
            B=128, C=256, T=44,
            homology_mode="tree_moderate", homopolymer_p=0.03, succ_mode="block_directed",
            gain_lo=1.7, gain_hi=3.5, crosstalk=0.55, bg_lo=-7.5, bg_hi=-1.5,
            stray_lo=0.64, stray_hi=0.80, noise_lo=0.85, noise_hi=1.10, noise_corr=0.88, equicorr=True,
            pi_s=pi_s_unif, pi_h=pi_h_nom, pi_d=pi_d_bal,
            p_s=0.044, p_h=0.044, p_d_on=0.040, p_d_off=0.032, dye_direct_switch=0.02,
            flag_tp=(0.74, 0.74, 0.72), flag_fa=(0.05, 0.04, 0.05),
            eps_mis=0.065, drop_start=0.028, drop_cont=0.42,
        ),
        dict(
            family="F4_regime_optical_crosstalk_and_correlated_noise",
            name="R2b_anisotropic_gain_corr",
            seed=20260700 + 137 * 3,
            B=128, C=256, T=52,
            homology_mode="pairs_medium", homopolymer_p=0.04, succ_mode="dirichlet",
            gain_lo=1.5, gain_hi=3.9, crosstalk=0.52, bg_lo=-5.0, bg_hi=4.5,
            stray_lo=0.64, stray_hi=0.80, noise_lo=0.82, noise_hi=1.08, noise_corr=0.87, equicorr=True,
            pi_s=pi_s_skew, pi_h=pi_h_wide, pi_d=pi_d_heavy,
            p_s=0.042, p_h=0.045, p_d_on=0.042, p_d_off=0.030, dye_direct_switch=0.02,
            flag_tp=(0.74, 0.74, 0.72), flag_fa=(0.05, 0.04, 0.05),
            eps_mis=0.065, drop_start=0.028, drop_cont=0.42,
        ),
        # Regime 3 (F5): Heavy isolated erroneous dye incorporation & dense persistent contamination tracts
        dict(
            family="F5_regime_outliers_and_contamination_tracts",
            name="R3a_heavy_outliers_clean_vs_dye",
            seed=20260700 + 137 * 4,
            B=144, C=288, T=48,
            homology_mode="tree_moderate", homopolymer_p=0.0, succ_mode="cyclic_strong",
            gain_lo=2.2, gain_hi=3.4, crosstalk=0.22, bg_lo=-2.0, bg_hi=2.0,
            stray_lo=0.66, stray_hi=0.82, noise_lo=0.38, noise_hi=0.50, noise_corr=0.35,
            pi_s=pi_s_unif, pi_h=pi_h_nom, pi_d=pi_d_bal,
            p_s=0.038, p_h=0.042, p_d_on=0.042, p_d_off=0.032, dye_direct_switch=0.02,
            flag_tp=(0.74, 0.74, 0.70), flag_fa=(0.05, 0.04, 0.05),
            eps_mis=0.130, drop_start=0.025, drop_cont=0.40,
        ),
        dict(
            family="F5_regime_outliers_and_contamination_tracts",
            name="R3b_dense_contamination_outliers",
            seed=20260700 + 137 * 5,
            B=144, C=288, T=50,
            homology_mode="star_medium", homopolymer_p=0.04, succ_mode="block_directed",
            gain_lo=2.1, gain_hi=3.3, crosstalk=0.28, bg_lo=-3.5, bg_hi=1.0,
            stray_lo=0.62, stray_hi=0.78, noise_lo=0.40, noise_hi=0.52, noise_corr=0.40,
            pi_s=pi_s_skew, pi_h=pi_h_nom, pi_d=pi_d_heavy,
            p_s=0.038, p_h=0.044, p_d_on=0.055, p_d_off=0.036, dye_direct_switch=0.03,
            flag_tp=(0.72, 0.74, 0.68), flag_fa=(0.05, 0.05, 0.06),
            eps_mis=0.120, drop_start=0.026, drop_cont=0.42,
        ),
        # Regime 4 (F6): Phase slippage & homopolymer/repeat ambiguity
        dict(
            family="F6_regime_phase_slippage_and_homopolymers",
            name="R4a_phase_slip_homopolymer",
            seed=20260700 + 137 * 6,
            B=128, C=256, T=48,
            homology_mode="pairs_medium", homopolymer_p=0.28, succ_mode="dirichlet",
            gain_lo=2.1, gain_hi=3.3, crosstalk=0.24, bg_lo=-2.5, bg_hi=2.5,
            stray_lo=0.66, stray_hi=0.82, noise_lo=0.38, noise_hi=0.50, noise_corr=0.30,
            pi_s=pi_s_unif, pi_h=pi_h_wide, pi_d=pi_d_bal,
            p_s=0.040, p_h=0.070, p_d_on=0.038, p_d_off=0.032, phase_jump2=0.24,
            flag_tp=(0.74, 0.70, 0.72), flag_fa=(0.04, 0.06, 0.05),
            eps_mis=0.065, drop_start=0.028, drop_cont=0.42,
        ),
        dict(
            family="F6_regime_phase_slippage_and_homopolymers",
            name="R4b_rapid_phase_high_repeat",
            seed=20260700 + 137 * 7,
            B=128, C=256, T=56,
            homology_mode="diverse_homologous", homopolymer_p=0.30, succ_mode="cyclic_strong",
            gain_lo=2.0, gain_hi=3.3, crosstalk=0.30, bg_lo=-3.0, bg_hi=2.0,
            stray_lo=0.66, stray_hi=0.82, noise_lo=0.38, noise_hi=0.50, noise_corr=0.38,
            pi_s=pi_s_skew, pi_h=pi_h_wide, pi_d=pi_d_bal,
            p_s=0.038, p_h=0.071, p_d_on=0.040, p_d_off=0.032, phase_jump2=0.25,
            flag_tp=(0.74, 0.70, 0.70), flag_fa=(0.05, 0.06, 0.05),
            eps_mis=0.070, drop_start=0.026, drop_cont=0.42,
        ),
        # Regime 5 (F7): Burst dropouts & short/long sequence horizon extremes
        dict(
            family="F7_regime_burst_dropouts_and_horizon_extremes",
            name="R5a_short_horizon_burst_drop",
            seed=20260700 + 137 * 8,
            B=192, C=320, T=14,
            homology_mode="pairs_medium", homopolymer_p=0.06, succ_mode="pair_swap",
            gain_lo=2.1, gain_hi=3.4, crosstalk=0.26, bg_lo=-2.0, bg_hi=2.0,
            stray_lo=0.66, stray_hi=0.82, noise_lo=0.38, noise_hi=0.48, noise_corr=0.32,
            pi_s=pi_s_skew, pi_h=pi_h_nom, pi_d=pi_d_heavy,
            p_s=0.042, p_h=0.044, p_d_on=0.052, p_d_off=0.035,
            flag_tp=(0.74, 0.76, 0.70), flag_fa=(0.04, 0.04, 0.06),
            eps_mis=0.060, drop_start=0.048, drop_cont=0.50,
        ),
        dict(
            family="F7_regime_burst_dropouts_and_horizon_extremes",
            name="R5b_long_horizon_heavy_bursts",
            seed=20260700 + 137 * 9,
            B=96, C=224, T=96,
            homology_mode="tree_moderate", homopolymer_p=0.08, succ_mode="block_directed",
            gain_lo=2.0, gain_hi=3.4, crosstalk=0.28, bg_lo=-4.0, bg_hi=3.0,
            stray_lo=0.64, stray_hi=0.80, noise_lo=0.38, noise_hi=0.50, noise_corr=0.40,
            pi_s=pi_s_unif, pi_h=pi_h_nom, pi_d=pi_d_bal,
            p_s=0.044, p_h=0.044, p_d_on=0.042, p_d_off=0.032,
            flag_tp=(0.74, 0.74, 0.72), flag_fa=(0.04, 0.04, 0.05),
            eps_mis=0.065, drop_start=0.058, drop_cont=0.58,
        ),
        # Regime 6 (F8): Coupled multi-factor boundary jumps, noisy/weak flags & small calibration batch
        dict(
            family="F8_regime_coupled_jumps_noisy_flags_small_cal",
            name="R6a_coupled_jumps_noisy_flags",
            seed=20260700 + 137 * 10,
            B=128, C=192, T=44,
            homology_mode="tree_moderate", homopolymer_p=0.06, succ_mode="cyclic_strong",
            gain_lo=2.0, gain_hi=3.3, crosstalk=0.30, bg_lo=-3.0, bg_hi=2.0,
            stray_lo=0.66, stray_hi=0.82, noise_lo=0.40, noise_hi=0.50, noise_corr=0.42,
            pi_s=pi_s_skew, pi_h=pi_h_wide, pi_d=pi_d_heavy,
            p_s=0.028, p_h=0.030, p_d_on=0.044, p_d_off=0.032,
            p_coupled_sh=0.028, p_coupled_hd=0.016, p_coupled_sd=0.012,
            flag_tp=(0.74, 0.74, 0.72), flag_fa=(0.12, 0.12, 0.08),
            eps_mis=0.070, drop_start=0.032, drop_cont=0.44,
        ),
        dict(
            family="F8_regime_coupled_jumps_noisy_flags_small_cal",
            name="R6b_small_cal_weak_flags_coupled",
            seed=20260700 + 137 * 11,
            B=128, C=128, T=40,
            homology_mode="star_medium", homopolymer_p=0.05, succ_mode="pair_swap",
            gain_lo=2.1, gain_hi=3.3, crosstalk=0.26, bg_lo=-2.5, bg_hi=2.5,
            stray_lo=0.64, stray_hi=0.80, noise_lo=0.40, noise_hi=0.50, noise_corr=0.35,
            pi_s=pi_s_unif, pi_h=pi_h_nom, pi_d=pi_d_bal,
            p_s=0.032, p_h=0.034, p_d_on=0.044, p_d_off=0.038,
            p_coupled_sh=0.032, p_coupled_hd=0.016, p_coupled_sd=0.012,
            flag_tp=(0.56, 0.60, 0.60), flag_fa=(0.05, 0.05, 0.05),
            eps_mis=0.075, drop_start=0.035, drop_cont=0.45,
        ),
    ]
    return specs
