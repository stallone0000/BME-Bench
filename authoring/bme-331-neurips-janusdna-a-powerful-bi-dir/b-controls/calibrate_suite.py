"""Calibration script v4: fine-tune all 10 CONTRACT.md metrics into 15-24% headroom."""
import time
import numpy as np
import torch
import sys

sys.path.insert(0, "/workspace")
sys.path.insert(0, "/controls")
from model import Fusion
from blind_ref_model import encode_hmm

LIMITS_MEAN = {"s": 0.327, "h": 0.156, "d0": 0.057, "d_pos": 0.0655, "nuc": 0.234}
LIMITS_MAX = {"s": 0.648, "h": 0.251, "d0": 0.098, "d_pos": 0.116, "nuc": 0.328}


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
        raise ValueError(homology_mode)

    return panel


def sample_run(seed, cfg):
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
        panel = generate_panel(rng, n_reads, T, cfg["homology_mode"], cfg.get("homopolymer_p", 0.0))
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
        n_clean = np.einsum('ij,rtj->rti', L_clean, z_noise)
        n_cont = np.einsum('ij,rtj->rti', L_contam, z_noise)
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


def score_run(logits_np, panel, states):
    B, T, _ = logits_np.shape
    z = logits_np.astype(np.float64)
    z = z - np.max(z, axis=-1, keepdims=True)
    e = np.exp(z)
    p = e / np.sum(e, axis=-1, keepdims=True)
    p3 = p.reshape(B, T, 8, 3, 5)

    s_true, h_true, d_true = states[:, :, 0], states[:, :, 1], states[:, :, 2]
    b_idx = np.arange(B)[:, None]
    t_idx = np.arange(T)[None, :]

    p_s = p3.sum(axis=(3, 4))[b_idx, t_idx, s_true]
    p_h = p3.sum(axis=(2, 4))[b_idx, t_idx, h_true]
    p_d = p3.sum(axis=(2, 3))[b_idx, t_idx, d_true]

    true_base = panel[b_idx, s_true, t_idx + h_true]
    p_sh = p3.sum(axis=4)
    base_sh = np.stack([
        panel[:, :, np.arange(T) + 0].transpose(0, 2, 1),
        panel[:, :, np.arange(T) + 1].transpose(0, 2, 1),
        panel[:, :, np.arange(T) + 2].transpose(0, 2, 1),
    ], axis=-1)
    p_nuc = np.sum(np.where(base_sh == true_base[:, :, None, None], p_sh, 0.0), axis=(2, 3))

    def _nll(prob):
        return -np.log(np.clip(prob, 1e-12, 1.0))

    d0_mask = (d_true == 0)
    dp_mask = (d_true > 0)
    assert np.any(d0_mask) and np.any(dp_mask)

    return {
        "s": float(np.mean(_nll(p_s))),
        "h": float(np.mean(_nll(p_h))),
        "d0": float(np.mean(_nll(p_d[d0_mask]))),
        "d_pos": float(np.mean(_nll(p_d[dp_mask]))),
        "nuc": float(np.mean(_nll(p_nuc))),
    }


def make_12_configs():
    pi_s_unif = np.full(8, 1.0 / 8.0)
    pi_s_skew = np.array([0.24, 0.18, 0.14, 0.12, 0.10, 0.09, 0.07, 0.06])
    pi_h_nom = np.array([0.12, 0.76, 0.12])
    pi_h_wide = np.array([0.22, 0.56, 0.22])
    pi_d_bal = np.array([0.52, 0.12, 0.12, 0.12, 0.12])
    pi_d_heavy = np.array([0.44, 0.16, 0.14, 0.13, 0.13])

    return [
        # Regime 1: High-homology template families & preferred successors (runs 0, 1)
        dict(name="R1a_homology_pairs_succ", B=128, C=256, T=44,
             homology_mode="pairs_high", homopolymer_p=0.04, succ_mode="pair_swap",
             gain_lo=2.1, gain_hi=3.3, crosstalk=0.25, bg_lo=-2.5, bg_hi=2.0,
             stray_lo=0.66, stray_hi=0.82, noise_lo=0.38, noise_hi=0.50, noise_corr=0.35,
             pi_s=pi_s_unif, pi_h=pi_h_nom, pi_d=pi_d_bal,
             p_s=0.044, p_h=0.042, p_d_on=0.042, p_d_off=0.032, dye_direct_switch=0.02,
             flag_tp=(0.72, 0.74, 0.70), flag_fa=(0.05, 0.04, 0.05),
             eps_mis=0.065, drop_start=0.026, drop_cont=0.44),

        dict(name="R1b_superfamily_cyclic", B=128, C=256, T=48,
             homology_mode="clusters_very_high", homopolymer_p=0.0, succ_mode="cyclic_strong",
             gain_lo=2.0, gain_hi=3.2, crosstalk=0.28, bg_lo=-3.0, bg_hi=1.5,
             stray_lo=0.68, stray_hi=0.84, noise_lo=0.38, noise_hi=0.48, noise_corr=0.30,
             pi_s=pi_s_skew, pi_h=pi_h_nom, pi_d=pi_d_bal,
             p_s=0.066, p_h=0.045, p_d_on=0.038, p_d_off=0.030, dye_direct_switch=0.02,
             flag_tp=(0.68, 0.72, 0.70), flag_fa=(0.05, 0.05, 0.05),
             eps_mis=0.065, drop_start=0.030, drop_cont=0.44),

        # Regime 2: Severe optical crosstalk, channel permutation, negative baseline & strong common-mode correlated noise (runs 2, 3)
        dict(name="R2a_optical_crosstalk_corr", B=128, C=256, T=44,
             homology_mode="tree_moderate", homopolymer_p=0.03, succ_mode="block_directed",
             gain_lo=1.7, gain_hi=3.5, crosstalk=0.55, bg_lo=-7.5, bg_hi=-1.5,
             stray_lo=0.64, stray_hi=0.80, noise_lo=0.85, noise_hi=1.10, noise_corr=0.88, equicorr=True,
             pi_s=pi_s_unif, pi_h=pi_h_nom, pi_d=pi_d_bal,
             p_s=0.044, p_h=0.044, p_d_on=0.040, p_d_off=0.032, dye_direct_switch=0.02,
             flag_tp=(0.74, 0.74, 0.72), flag_fa=(0.05, 0.04, 0.05),
             eps_mis=0.065, drop_start=0.028, drop_cont=0.42),

        dict(name="R2b_anisotropic_gain_corr", B=128, C=256, T=52,
             homology_mode="pairs_medium", homopolymer_p=0.04, succ_mode="dirichlet",
             gain_lo=1.5, gain_hi=3.9, crosstalk=0.52, bg_lo=-5.0, bg_hi=4.5,
             stray_lo=0.64, stray_hi=0.80, noise_lo=0.82, noise_hi=1.08, noise_corr=0.87, equicorr=True,
             pi_s=pi_s_skew, pi_h=pi_h_wide, pi_d=pi_d_heavy,
             p_s=0.042, p_h=0.045, p_d_on=0.042, p_d_off=0.030, dye_direct_switch=0.02,
             flag_tp=(0.74, 0.74, 0.72), flag_fa=(0.05, 0.04, 0.05),
             eps_mis=0.065, drop_start=0.028, drop_cont=0.42),

        # Regime 3: High erroneous dye incorporation (outliers) & persistent contamination tracts (runs 4, 5)
        dict(name="R3a_heavy_outliers_clean_vs_dye", B=144, C=288, T=48,
             homology_mode="tree_moderate", homopolymer_p=0.0, succ_mode="cyclic_strong",
             gain_lo=2.2, gain_hi=3.4, crosstalk=0.22, bg_lo=-2.0, bg_hi=2.0,
             stray_lo=0.66, stray_hi=0.82, noise_lo=0.38, noise_hi=0.50, noise_corr=0.35,
             pi_s=pi_s_unif, pi_h=pi_h_nom, pi_d=pi_d_bal,
             p_s=0.038, p_h=0.042, p_d_on=0.042, p_d_off=0.032, dye_direct_switch=0.02,
             flag_tp=(0.74, 0.74, 0.70), flag_fa=(0.05, 0.04, 0.05),
             eps_mis=0.130, drop_start=0.025, drop_cont=0.40),

        dict(name="R3b_dense_contamination_outliers", B=144, C=288, T=50,
             homology_mode="star_medium", homopolymer_p=0.04, succ_mode="block_directed",
             gain_lo=2.1, gain_hi=3.3, crosstalk=0.28, bg_lo=-3.5, bg_hi=1.0,
             stray_lo=0.62, stray_hi=0.78, noise_lo=0.40, noise_hi=0.52, noise_corr=0.40,
             pi_s=pi_s_skew, pi_h=pi_h_nom, pi_d=pi_d_heavy,
             p_s=0.038, p_h=0.044, p_d_on=0.055, p_d_off=0.036, dye_direct_switch=0.03,
             flag_tp=(0.72, 0.74, 0.68), flag_fa=(0.05, 0.05, 0.06),
             eps_mis=0.120, drop_start=0.026, drop_cont=0.42),

        # Regime 4: Phase slippage & homopolymer/repeat ambiguity (runs 6, 7)
        dict(name="R4a_phase_slip_homopolymer", B=128, C=256, T=48,
             homology_mode="pairs_medium", homopolymer_p=0.28, succ_mode="dirichlet",
             gain_lo=2.1, gain_hi=3.3, crosstalk=0.24, bg_lo=-2.5, bg_hi=2.5,
             stray_lo=0.66, stray_hi=0.82, noise_lo=0.38, noise_hi=0.50, noise_corr=0.30,
             pi_s=pi_s_unif, pi_h=pi_h_wide, pi_d=pi_d_bal,
             p_s=0.040, p_h=0.070, p_d_on=0.038, p_d_off=0.032, phase_jump2=0.24,
             flag_tp=(0.74, 0.70, 0.72), flag_fa=(0.04, 0.06, 0.05),
             eps_mis=0.065, drop_start=0.028, drop_cont=0.42),

        dict(name="R4b_rapid_phase_high_repeat", B=128, C=256, T=56,
             homology_mode="diverse_homologous", homopolymer_p=0.30, succ_mode="cyclic_strong",
             gain_lo=2.0, gain_hi=3.3, crosstalk=0.30, bg_lo=-3.0, bg_hi=2.0,
             stray_lo=0.66, stray_hi=0.82, noise_lo=0.38, noise_hi=0.50, noise_corr=0.38,
             pi_s=pi_s_skew, pi_h=pi_h_wide, pi_d=pi_d_bal,
             p_s=0.038, p_h=0.071, p_d_on=0.040, p_d_off=0.032, phase_jump2=0.25,
             flag_tp=(0.74, 0.70, 0.70), flag_fa=(0.05, 0.06, 0.05),
             eps_mis=0.070, drop_start=0.026, drop_cont=0.42),

        # Regime 5: Burst dropouts & short/long sequence horizon extremes (runs 8, 9)
        dict(name="R5a_short_horizon_burst_drop", B=192, C=320, T=14,
             homology_mode="pairs_medium", homopolymer_p=0.06, succ_mode="pair_swap",
             gain_lo=2.1, gain_hi=3.4, crosstalk=0.26, bg_lo=-2.0, bg_hi=2.0,
             stray_lo=0.66, stray_hi=0.82, noise_lo=0.38, noise_hi=0.48, noise_corr=0.32,
             pi_s=pi_s_skew, pi_h=pi_h_nom, pi_d=pi_d_heavy,
             p_s=0.042, p_h=0.044, p_d_on=0.052, p_d_off=0.035,
             flag_tp=(0.74, 0.76, 0.70), flag_fa=(0.04, 0.04, 0.06),
             eps_mis=0.060, drop_start=0.048, drop_cont=0.50),

        dict(name="R5b_long_horizon_heavy_bursts", B=96, C=224, T=96,
             homology_mode="tree_moderate", homopolymer_p=0.08, succ_mode="block_directed",
             gain_lo=2.0, gain_hi=3.4, crosstalk=0.28, bg_lo=-4.0, bg_hi=3.0,
             stray_lo=0.64, stray_hi=0.80, noise_lo=0.38, noise_hi=0.50, noise_corr=0.40,
             pi_s=pi_s_unif, pi_h=pi_h_nom, pi_d=pi_d_bal,
             p_s=0.044, p_h=0.044, p_d_on=0.042, p_d_off=0.032,
             flag_tp=(0.74, 0.74, 0.72), flag_fa=(0.04, 0.04, 0.05),
             eps_mis=0.065, drop_start=0.058, drop_cont=0.58),

        # Regime 6: Coupled multi-factor jumps, noisy/weak flags & small calibration batch (runs 10, 11)
        dict(name="R6a_coupled_jumps_noisy_flags", B=128, C=192, T=44,
             homology_mode="tree_moderate", homopolymer_p=0.06, succ_mode="cyclic_strong",
             gain_lo=2.0, gain_hi=3.3, crosstalk=0.30, bg_lo=-3.0, bg_hi=2.0,
             stray_lo=0.66, stray_hi=0.82, noise_lo=0.40, noise_hi=0.50, noise_corr=0.42,
             pi_s=pi_s_skew, pi_h=pi_h_wide, pi_d=pi_d_heavy,
             p_s=0.028, p_h=0.030, p_d_on=0.044, p_d_off=0.032,
             p_coupled_sh=0.028, p_coupled_hd=0.016, p_coupled_sd=0.012,
             flag_tp=(0.74, 0.74, 0.72), flag_fa=(0.12, 0.12, 0.08),
             eps_mis=0.070, drop_start=0.032, drop_cont=0.44),

        dict(name="R6b_small_cal_weak_flags_coupled", B=128, C=128, T=40,
             homology_mode="star_medium", homopolymer_p=0.05, succ_mode="pair_swap",
             gain_lo=2.1, gain_hi=3.3, crosstalk=0.26, bg_lo=-2.5, bg_hi=2.5,
             stray_lo=0.64, stray_hi=0.80, noise_lo=0.40, noise_hi=0.50, noise_corr=0.35,
             pi_s=pi_s_unif, pi_h=pi_h_nom, pi_d=pi_d_bal,
             p_s=0.032, p_h=0.034, p_d_on=0.044, p_d_off=0.038,
             p_coupled_sh=0.032, p_coupled_hd=0.016, p_coupled_sd=0.012,
             flag_tp=(0.56, 0.60, 0.60), flag_fa=(0.05, 0.05, 0.05),
             eps_mis=0.075, drop_start=0.035, drop_cont=0.45),
    ]


def eval_variant(runs, label, **kwargs):
    fusion = Fusion()
    t0 = time.perf_counter()
    res = []
    for cfg, q, cal in runs:
        q_panel, q_signal, q_flags, q_states = q
        left, right = encode_hmm(q_panel, q_signal, q_flags, cal, **kwargs)
        with torch.no_grad():
            fused = fusion(torch.from_numpy(np.concatenate([left, right], axis=1))).numpy()
        res.append(score_run(fused, q_panel, q_states))
    dt = time.perf_counter() - t0
    means = {k: float(np.mean([r[k] for r in res])) for k in LIMITS_MEAN}
    maxes = {k: float(np.max([r[k] for r in res])) for k in LIMITS_MAX}
    fails = []
    for k in LIMITS_MEAN:
        if means[k] > LIMITS_MEAN[k]:
            fails.append(f"mean_{k}:{means[k]:.4f}>{LIMITS_MEAN[k]}")
        if maxes[k] > LIMITS_MAX[k]:
            fails.append(f"max_{k}:{maxes[k]:.4f}>{LIMITS_MAX[k]}")
    print(f"\n=== {label} ({dt:.2f}s) | PASS={len(fails)==0} | fails={len(fails)} ===")
    for k in ("s", "h", "d0", "d_pos", "nuc"):
        hm = (1.0 - means[k] / LIMITS_MEAN[k]) * 100.0
        hx = (1.0 - maxes[k] / LIMITS_MAX[k]) * 100.0
        print(f"  {k:5s}: mean={means[k]:.4f} (lim {LIMITS_MEAN[k]:.4f}, hdrm {hm:+5.1f}%) | max={maxes[k]:.4f} (lim {LIMITS_MAX[k]:.4f}, hdrm {hx:+5.1f}%)")
    if label == "FULL_BLIND_REF":
        print("  Per-run breakdown:")
        for (cfg, _, _), r in zip(runs, res):
            print(f"    {cfg['name']:34s}: s={r['s']:.4f} h={r['h']:.4f} d0={r['d0']:.4f} d+={r['d_pos']:.4f} nuc={r['nuc']:.4f}")
    if fails:
        print("  FAILED:", ", ".join(fails))


def main():
    cfgs = make_12_configs()
    runs = []
    for idx, cfg in enumerate(cfgs):
        q, cal = sample_run(20260700 + 137 * idx, cfg)
        runs.append((cfg, q, cal))

    eval_variant(runs, "FULL_BLIND_REF")
    eval_variant(runs, "ABL_GAUSSIAN_NO_OUTLIER_MIX", use_outlier_mix=False)
    eval_variant(runs, "ABL_NO_FLAGS", use_flags=False)
    eval_variant(runs, "ABL_DIAG_COV", use_full_cov=False)
    eval_variant(runs, "ABL_UNIFORM_SUCC_NO_JOINT", use_joint_trans=False, use_preferred_succ=False)


if __name__ == "__main__":
    main()
