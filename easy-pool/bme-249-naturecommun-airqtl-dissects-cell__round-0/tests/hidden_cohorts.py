"""Independent adversarial hidden cohort & boundary workload generator.
Designed strictly from environment/CONTRACT.md across 6 distinct biomedical regimes (12 cohorts)
plus boundary, invariance, and Stage-2 isolation fixtures.
"""
import numpy as np
from scipy.stats import norm

CONTRACT_LIMITS = {
    "shared":     {"pool": 0.136,  "worst": 0.155},
    "restricted": {"pool": 0.110,  "worst": 0.124},
    "reversed":   {"pool": 0.091,  "worst": 0.112},
    "null":       {"pool": 0.0284, "worst": 0.034},
    "spurious":   {"pool": 0.0257, "worst": 0.033},
}

# 12 hidden cohorts spanning 6 distinct adversarial biomedical regimes (2 cohorts per regime)
HIDDEN_COHORT_SPECS = [
    # Regime 1: paired_ld_core — High-LD multi-causal cis panels with paired donor sharing & common coded alleles
    dict(
        name="R1_paired_ld_core_a",
        family="paired_ld_core",
        seed=7101, M=560, D=96,
        ld_range=(0.48, 0.78), block_ld=False,
        r_pop=3, pop_strength=0.35,
        K_prog=6, prog_sd=0.80,
        sd_shared=0.31, sd_s0=0.13, sd_s1=0.13, sd_poly=0.12, sd_cell=0.54,
        q_nl_sd=0.32, q_group_sd=0.35,
        outlier_rate=0.018, outlier_amp=7.5,
        count_mode="moderate",
        n_causal_probs=(0.45, 0.38, 0.17), class_probs=(0.46, 0.40, 0.14),
    ),
    dict(
        name="R1_paired_ld_core_b",
        family="paired_ld_core",
        seed=7102, M=600, D=104,
        ld_range=(0.50, 0.80), block_ld=True,
        r_pop=4, pop_strength=0.38,
        K_prog=7, prog_sd=0.85,
        sd_shared=0.32, sd_s0=0.13, sd_s1=0.13, sd_poly=0.13, sd_cell=0.56,
        q_nl_sd=0.34, q_group_sd=0.38,
        outlier_rate=0.020, outlier_amp=7.5,
        count_mode="moderate",
        n_causal_probs=(0.44, 0.38, 0.18), class_probs=(0.45, 0.41, 0.14),
    ),

    # Regime 2: ancestry_program_confound — Clustered population structure + 10-12 ancestry/depth-coupled programs
    dict(
        name="R2_ancestry_program_a",
        family="ancestry_program_confound",
        seed=7201, M=560, D=100,
        ld_range=(0.44, 0.76), clustered_pop=True,
        r_pop=5, pop_strength=0.55,
        K_prog=10, prog_sd=1.20,
        sd_shared=0.31, sd_s0=0.12, sd_s1=0.12, sd_poly=0.15, sd_cell=0.53,
        q_nl_sd=0.30, q_group_sd=0.35,
        outlier_rate=0.018, outlier_amp=7.0,
        count_mode="moderate",
        n_causal_probs=(0.46, 0.38, 0.16), class_probs=(0.47, 0.39, 0.14),
    ),
    dict(
        name="R2_ancestry_program_b",
        family="ancestry_program_confound",
        seed=7202, M=560, D=108,
        ld_range=(0.46, 0.78), clustered_pop=True,
        r_pop=6, pop_strength=0.58,
        K_prog=11, prog_sd=1.25,
        sd_shared=0.31, sd_s0=0.12, sd_s1=0.12, sd_poly=0.16, sd_cell=0.54,
        q_nl_sd=0.28, q_group_sd=0.35,
        outlier_rate=0.016, outlier_amp=7.5,
        count_mode="wide",
        n_causal_probs=(0.47, 0.37, 0.16), class_probs=(0.46, 0.40, 0.14),
    ),

    # Regime 3: imbalanced_asymmetric_recovery — Severe state/donor cell count imbalance + asymmetric state variance
    dict(
        name="R3_imbalanced_recovery_a",
        family="imbalanced_asymmetric_recovery",
        seed=7301, M=560, D=100,
        ld_range=(0.44, 0.75),
        r_pop=3, pop_strength=0.38,
        K_prog=7, prog_sd=0.85,
        sd_shared=0.32, sd_s0=0.16, sd_s1=0.10, sd_poly=0.12, sd_cell=0.54,
        q_nl_sd=0.32, q_group_sd=0.38,
        outlier_rate=0.018, outlier_amp=7.5,
        count_mode="severe_imbalance",
        n_causal_probs=(0.46, 0.38, 0.16), class_probs=(0.45, 0.41, 0.14),
    ),
    dict(
        name="R3_imbalanced_recovery_b",
        family="imbalanced_asymmetric_recovery",
        seed=7302, M=580, D=104,
        ld_range=(0.46, 0.76),
        r_pop=4, pop_strength=0.40,
        K_prog=8, prog_sd=0.90,
        sd_shared=0.33, sd_s0=0.10, sd_s1=0.16, sd_poly=0.12, sd_cell=0.55,
        q_nl_sd=0.34, q_group_sd=0.40,
        outlier_rate=0.020, outlier_amp=7.5,
        count_mode="severe_imbalance",
        n_causal_probs=(0.45, 0.37, 0.18), class_probs=(0.46, 0.40, 0.14),
    ),

    # Regime 4: nonlinear_quality_outliers — Heavy nonlinear cell-quality confounding + extreme outlier cells
    dict(
        name="R4_nonlinear_outliers_a",
        family="nonlinear_quality_outliers",
        seed=7401, M=560, D=98,
        ld_range=(0.44, 0.76),
        r_pop=3, pop_strength=0.35,
        K_prog=6, prog_sd=0.78,
        sd_shared=0.31, sd_s0=0.13, sd_s1=0.13, sd_poly=0.12, sd_cell=0.54,
        q_nl_sd=0.72, q_group_sd=0.55,
        outlier_rate=0.036, outlier_amp=10.0,
        count_mode="moderate",
        n_causal_probs=(0.45, 0.38, 0.17), class_probs=(0.46, 0.40, 0.14),
    ),
    dict(
        name="R4_nonlinear_outliers_b",
        family="nonlinear_quality_outliers",
        seed=7402, M=580, D=104,
        ld_range=(0.46, 0.77),
        r_pop=4, pop_strength=0.36,
        K_prog=7, prog_sd=0.82,
        sd_shared=0.32, sd_s0=0.13, sd_s1=0.13, sd_poly=0.12, sd_cell=0.55,
        q_nl_sd=0.82, q_group_sd=0.60,
        outlier_rate=0.042, outlier_amp=11.0,
        count_mode="moderate",
        n_causal_probs=(0.46, 0.37, 0.17), class_probs=(0.45, 0.41, 0.14),
    ),

    # Regime 5: reversal_and_restricted_stress — High shared donor variance + enriched 2-causal reversals/restricted
    dict(
        name="R5_reversal_stress_a",
        family="reversal_and_restricted_stress",
        seed=7501, M=560, D=100,
        ld_range=(0.48, 0.78), block_ld=True,
        r_pop=3, pop_strength=0.36,
        K_prog=6, prog_sd=0.80,
        sd_shared=0.39, sd_s0=0.12, sd_s1=0.12, sd_poly=0.12, sd_cell=0.52,
        q_nl_sd=0.32, q_group_sd=0.35,
        outlier_rate=0.018, outlier_amp=7.5,
        count_mode="moderate",
        n_causal_probs=(0.44, 0.36, 0.20), class_probs=(0.42, 0.40, 0.18),
    ),
    dict(
        name="R5_reversal_stress_b",
        family="reversal_and_restricted_stress",
        seed=7502, M=580, D=104,
        ld_range=(0.50, 0.80),
        r_pop=4, pop_strength=0.38,
        K_prog=7, prog_sd=0.85,
        sd_shared=0.40, sd_s0=0.12, sd_s1=0.13, sd_poly=0.12, sd_cell=0.53,
        q_nl_sd=0.32, q_group_sd=0.38,
        outlier_rate=0.020, outlier_amp=7.5,
        count_mode="moderate",
        n_causal_probs=(0.44, 0.36, 0.20), class_probs=(0.42, 0.40, 0.18),
    ),

    # Regime 6: heteroskedastic_collinear_shift — Wide gene noise spread, near-collinear SNPs, negative baselines
    dict(
        name="R6_het_collinear_a",
        family="heteroskedastic_collinear_shift",
        seed=7601, M=560, D=100,
        ld_range=(0.46, 0.78), extra_collinear=True,
        r_pop=4, pop_strength=0.40,
        K_prog=8, prog_sd=0.88,
        sd_shared=0.31, sd_s0=0.12, sd_s1=0.12, sd_poly=0.12, sd_cell=0.53,
        gene_het_sd=0.34, mu_loc=-2.5,
        q_nl_sd=0.36, q_group_sd=0.40,
        outlier_rate=0.024, outlier_amp=8.5,
        count_mode="wide",
        n_causal_probs=(0.45, 0.38, 0.17), class_probs=(0.46, 0.40, 0.14),
    ),
    dict(
        name="R6_het_collinear_b",
        family="heteroskedastic_collinear_shift",
        seed=7602, M=600, D=108,
        ld_range=(0.48, 0.79), extra_collinear=True, block_ld=True,
        r_pop=4, pop_strength=0.42,
        K_prog=9, prog_sd=0.92,
        sd_shared=0.32, sd_s0=0.12, sd_s1=0.12, sd_poly=0.13, sd_cell=0.54,
        gene_het_sd=0.35, mu_loc=-3.0,
        q_nl_sd=0.38, q_group_sd=0.42,
        outlier_rate=0.026, outlier_amp=9.0,
        count_mode="severe_imbalance",
        n_causal_probs=(0.45, 0.37, 0.18), class_probs=(0.45, 0.41, 0.14),
    ),
]


def generate_cohort(cfg):
    """Generate one independent synthetic cohort strictly following CONTRACT.md."""
    rng = np.random.default_rng(cfg["seed"])
    M = cfg["M"]
    D = cfg["D"]
    P = 6
    H = 2 * D

    # 1. Population structure across donors
    r_pop = cfg.get("r_pop", 3)
    pop_strength = cfg.get("pop_strength", 0.35)
    if cfg.get("clustered_pop", False):
        centers = rng.normal(0, 1.4, size=(4, r_pop))
        assign = rng.integers(0, 4, size=D)
        anc = centers[assign] + rng.normal(0, 0.55, size=(D, r_pop))
    else:
        anc = rng.normal(0, 1.0, size=(D, r_pop))
    anc = (anc - anc.mean(0)) / (anc.std(0) + 1e-8)

    # 2. Local genotypes with within-panel LD + population structure + common coded alleles
    dosage = np.zeros((M, P, D), dtype=np.int8)
    ld_lo, ld_hi = cfg.get("ld_range", (0.45, 0.78))
    idx = np.arange(P)
    for i in range(M):
        rho = rng.uniform(ld_lo, ld_hi)
        if cfg.get("block_ld", False) and (i % 3 == 0):
            cov = np.eye(P)
            for b0 in (0, 3):
                for a in range(b0, b0 + 3):
                    for b in range(b0, b0 + 3):
                        cov[a, b] = rho ** abs(a - b) if a != b else 1.0
        else:
            cov = rho ** np.abs(idx[:, None] - idx[None, :])
        L = np.linalg.cholesky(cov + 1e-6 * np.eye(P))
        base_p = rng.uniform(0.16, 0.84, size=P)
        thresh = norm.ppf(base_p)[:, None]
        pop_w = rng.normal(0, pop_strength, size=(P, r_pop))
        shift = pop_w @ anc.T
        g_tot = np.zeros((P, D), dtype=np.int8)
        for _ in range(2):
            z_lat = L @ rng.normal(size=(P, D)) + shift
            g_tot += (z_lat < thresh).astype(np.int8)
        if cfg.get("extra_collinear", False) and (i % 15 == 0):
            j1, j2 = rng.choice(P, size=2, replace=False)
            g_copy = g_tot[j1].copy()
            flip_mask = rng.random(D) < 0.05
            g_copy[flip_mask] = np.clip(
                g_copy[flip_mask] + rng.choice([-1, 1], size=int(flip_mask.sum())), 0, 2
            )
            g_tot[j2] = g_copy
        dosage[i] = g_tot

    # 3. True genetic effects: 0, 1, or 2 active variants per gene
    # Classes: 0=null, 1=shared, 2=restricted, 3=reversed
    beta_true = np.zeros((M, 2, P), dtype=np.float64)
    truth_cls = np.zeros((M, P), dtype=np.int8)

    p_zero, p_one, p_two = cfg.get("n_causal_probs", (0.45, 0.38, 0.17))
    p_sh, p_re, p_rv = cfg.get("class_probs", (0.46, 0.40, 0.14))
    mag_lo, mag_hi = cfg.get("mag_range", (0.22, 0.62))

    for i in range(M):
        u = rng.random()
        if u < p_zero:
            k_act = 0
        elif u < p_zero + p_one:
            k_act = 1
        else:
            k_act = 2
        if k_act == 0:
            continue
        var_ok = np.where(dosage[i].std(axis=1) > 0.22)[0]
        if len(var_ok) < k_act:
            continue
        chosen = rng.choice(var_ok, size=k_act, replace=False)
        for j in chosen:
            c_u = rng.random()
            mag = rng.uniform(mag_lo, mag_hi)
            sgn = rng.choice([-1.0, 1.0])
            b = sgn * mag
            if c_u < p_sh:
                beta_true[i, 0, j] = b
                beta_true[i, 1, j] = b
                truth_cls[i, j] = 1
            elif c_u < p_sh + p_re:
                st = int(rng.integers(0, 2))
                beta_true[i, st, j] = b
                truth_cls[i, j] = 2
            else:
                beta_true[i, 0, j] = b
                beta_true[i, 1, j] = -b
                truth_cls[i, j] = 3

    # Verify all four truth classes are present
    for cls_code in (0, 1, 2, 3):
        if not np.any(truth_cls == cls_code):
            raise RuntimeError(f"Cohort {cfg['name']} missing truth class {cls_code}")

    # 4. Group cell counts in [2, 32]
    c_mode = cfg.get("count_mode", "moderate")
    if c_mode == "severe_imbalance":
        log_n0 = 1.45 + 0.45 * anc[:, 0] + rng.normal(0, 0.42, size=D)
        log_n1 = 2.45 - 0.35 * anc[:, 0] + rng.normal(0, 0.45, size=D)
        n0 = np.clip(np.round(np.exp(log_n0)), 2, 32).astype(np.int64)
        n1 = np.clip(np.round(np.exp(log_n1)), 2, 32).astype(np.int64)
        counts = np.concatenate([n0, n1])
    elif c_mode == "wide":
        log_n = rng.uniform(np.log(3.0), np.log(26.0), size=H)
        counts = np.clip(np.round(np.exp(log_n)), 2, 32).astype(np.int64)
    else:
        donor_depth = rng.normal(0, 0.32, size=D) + 0.25 * anc[:, 0]
        log_n0 = 2.25 + donor_depth + rng.normal(0, 0.25, size=D)
        log_n1 = 2.25 + donor_depth + rng.normal(0, 0.25, size=D)
        counts = np.clip(np.round(np.exp(np.concatenate([log_n0, log_n1]))), 2, 32).astype(np.int64)

    N = int(counts.sum())
    group_of_cell = np.repeat(np.arange(H), counts)

    # 5. Cell-level technical quality
    q_group_shift = rng.normal(0, cfg.get("q_group_sd", 0.35), size=H)
    q_group_shift += 0.25 * (np.log(counts) - np.log(counts).mean())
    quality = (q_group_shift[group_of_cell] + rng.normal(0, 1.0, size=N)).astype(np.float64)

    # 6. Low-dimensional expression programs spanning many genes
    K_prog = cfg.get("K_prog", 6)
    prog_sd = cfg.get("prog_sd", 0.80)
    F = rng.normal(0, 1.0, size=(H, K_prog))
    anc_H = np.vstack([anc, anc])
    anc_diff = np.vstack([anc, -anc])
    log_c = (np.log(counts) - np.log(counts).mean()) / (np.log(counts).std() + 1e-8)
    if K_prog >= 3:
        F[:, 0] = 0.70 * anc_H[:, 0] + 0.45 * log_c + 0.55 * F[:, 0]
        F[:, 1] = 0.60 * anc_H[:, min(1, r_pop - 1)] - 0.50 * log_c + 0.60 * F[:, 1]
        F[:, 2] = 0.60 * anc_diff[:, 0] + 0.70 * F[:, 2]
    F = (F - F.mean(0)) / (F.std(0) + 1e-8)
    L_prog = rng.normal(0, prog_sd / np.sqrt(K_prog), size=(M, K_prog))

    # 7. Gene-dependent baselines & noise scales
    mu0 = rng.normal(cfg.get("mu_loc", 0.0), 1.2, size=M)
    mu1 = mu0 + rng.normal(0.0, 0.7, size=M)
    gene_scale = np.exp(rng.normal(0, cfg.get("gene_het_sd", 0.22), size=M))
    gene_scale = np.clip(gene_scale, 0.50, 2.1)

    # 8. Group-level genetic + program + donor random effects
    g_eff = np.zeros((M, H), dtype=np.float64)
    g_eff[:, :D] = np.einsum("mp,mpd->md", beta_true[:, 0, :], dosage)
    g_eff[:, D:] = np.einsum("mp,mpd->md", beta_true[:, 1, :], dosage)

    sd_shared = cfg.get("sd_shared", 0.30)
    sd_s0 = cfg.get("sd_s0", 0.16)
    sd_s1 = cfg.get("sd_s1", 0.16)
    sd_poly = cfg.get("sd_poly", 0.12)

    u_shared = rng.normal(0, sd_shared, size=(M, D)) * gene_scale[:, None]
    u_s0 = rng.normal(0, sd_s0, size=(M, D)) * gene_scale[:, None]
    u_s1 = rng.normal(0, sd_s1, size=(M, D)) * gene_scale[:, None]
    u_poly = (rng.normal(0, sd_poly / np.sqrt(r_pop), size=(M, r_pop)) @ anc.T) * gene_scale[:, None]

    group_mean = np.zeros((M, H), dtype=np.float64)
    group_mean[:, :D] = mu0[:, None] + g_eff[:, :D] + u_shared + u_s0 + u_poly
    group_mean[:, D:] = mu1[:, None] + g_eff[:, D:] + u_shared + u_s1 + u_poly
    group_mean += L_prog @ F.T

    # 9. Expand to cells + nonlinear quality effects + cell noise + outliers
    sd_cell = cfg.get("sd_cell", 0.60)
    y = group_mean[:, group_of_cell]

    q_nl = cfg.get("q_nl_sd", 0.32)
    q1 = quality
    q2 = (quality ** 2 - 1.0) / np.sqrt(2.0)
    q3 = np.tanh(1.2 * quality)
    q4 = np.sin(0.8 * quality)
    Q_basis = np.vstack([q1, q2, q3, q4])
    q_coef = rng.normal(0, q_nl, size=(M, 4))
    y += q_coef @ Q_basis

    y += rng.normal(0, sd_cell, size=(M, N)) * gene_scale[:, None]

    out_rate = cfg.get("outlier_rate", 0.018)
    out_amp = cfg.get("outlier_amp", 7.5)
    if out_rate > 0:
        mask = rng.random((M, N)) < (0.7 * out_rate)
        n_out = int(mask.sum())
        if n_out > 0:
            y[mask] += rng.choice([-1.0, 1.0], size=n_out) * rng.uniform(0.6 * out_amp, 1.4 * out_amp, size=n_out)
        bad_cells = rng.random(N) < (0.5 * out_rate)
        n_bad = int(bad_cells.sum())
        if n_bad > 0:
            y[:, bad_cells] += rng.normal(0, out_amp, size=(M, n_bad))

    return y.astype(np.float32), dosage, counts, quality, beta_true, truth_cls


def score_cohort(beta_hat, beta_true, truth_cls):
    """Compute the exact 5 CONTRACT.md cohort metrics in float64 without rounding."""
    e0 = beta_hat[:, 0, :].astype(np.float64) - beta_true[:, 0, :]
    e1 = beta_hat[:, 1, :].astype(np.float64) - beta_true[:, 1, :]
    sq_avg = 0.5 * (e0 ** 2 + e1 ** 2)
    out = {}
    for name, code in (("null", 0), ("shared", 1), ("restricted", 2), ("reversed", 3)):
        m = (truth_cls == code)
        out[name] = float(np.sqrt(np.mean(sq_avg[m])))
    m_sp = (truth_cls == 0) | (truth_cls == 1)
    out["spurious"] = float(np.sqrt(np.mean((e1[m_sp] - e0[m_sp]) ** 2)))
    return out
