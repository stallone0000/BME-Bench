"""Blind calibration v2: test bug-free strong competent baselines & balance all 5 CONTRACT.md axes."""
import time
import numpy as np
from scipy.stats import norm

LIMITS = {
    "shared":     {"pool": 0.136,  "worst": 0.155},
    "restricted": {"pool": 0.110,  "worst": 0.124},
    "reversed":   {"pool": 0.091,  "worst": 0.112},
    "null":       {"pool": 0.0284, "worst": 0.034},
    "spurious":   {"pool": 0.0257, "worst": 0.033},
}

from calibrate import generate_cohort, score_cohort, bridge_engine, blind_prepare, blind_infer, classical_stage1_prepare


def joint_12d_lasso_bic_infer(gram, cross, energy, df):
    """Bug-free strong classical Stage 2: joint 12-variable coordinate-descent LASSO with BIC-tuned lambda + OLS debiasing."""
    M, Q, _ = gram.shape
    P = Q // 2
    df_val = float(df)
    beta = np.zeros((M, Q), dtype=np.float64)
    lam_grid = np.array([0.8, 1.2, 1.6, 2.0, 2.4, 2.8, 3.2])
    eyeQ = np.eye(Q)
    for i in range(M):
        Gi, ci = gram[i], cross[i]
        tr = np.trace(Gi) / Q + 1e-6
        b_r = np.linalg.solve(Gi + 0.05 * tr * eyeQ, ci)
        rss0 = max(energy[i] - float(ci @ b_r), 0.05 * energy[i])
        s2 = max(rss0 / max(df_val - 4.0, 1.0), 1e-6)
        diag = np.maximum(np.diag(Gi), 1e-8)
        best_bic = df_val * np.log(max(energy[i] / df_val, 1e-12))
        best_b = np.zeros(Q)
        for mult in lam_grid:
            lam = mult * np.sqrt(s2 * diag)
            b = np.zeros(Q)
            for _ in range(25):
                for j in range(Q):
                    r_j = ci[j] - (Gi[j] @ b - Gi[j, j] * b[j])
                    if r_j > lam[j]:
                        b[j] = (r_j - lam[j]) / diag[j]
                    elif r_j < -lam[j]:
                        b[j] = (r_j + lam[j]) / diag[j]
                    else:
                        b[j] = 0.0
            supp = np.where(np.abs(b) > 1e-6)[0]
            k = len(supp)
            if k == 0 or k > 6:
                continue
            Gs = Gi[np.ix_(supp, supp)]
            cs = ci[supp]
            b_ref = np.linalg.solve(Gs + 1e-4 * np.eye(k), cs)
            rss = max(energy[i] - 2.0 * float(cs @ b_ref) + float(b_ref @ (Gs @ b_ref)), 1e-12)
            bic = df_val * np.log(rss / df_val) + k * np.log(df_val)
            if bic < best_bic:
                best_bic = bic
                best_b = np.zeros(Q)
                best_b[supp] = b_ref
        beta[i] = best_b
    return np.clip(beta.reshape(M, 2, P), -1.5, 1.5)


def joint_12d_unstructured_eb_infer(gram, cross, energy, df):
    """Very strong bug-free Stage 2: joint 12D forward-stepwise + independent-prior spike-and-slab / EB (no paired-state structure)."""
    M, Q, _ = gram.shape
    P = Q // 2
    df_val = float(df)
    eyeQ = np.eye(Q)
    beta = np.zeros((M, Q), dtype=np.float64)
    # Use full 12D exact 0/1/2-entry independent spike-and-slab (1 + 12 + 66 = 79 models, no shared/reversed linking!)
    pairs = [(a, b) for a in range(Q) for b in range(a + 1, Q)]
    s2 = np.empty(M)
    for i in range(M):
        Gi, ci = gram[i], cross[i]
        tr = np.trace(Gi) / Q + 1e-6
        b_tmp = np.linalg.solve(Gi + 0.05 * tr * eyeQ, ci)
        rss = max(energy[i] - float(ci @ b_tmp), 0.05 * energy[i])
        s2[i] = max(rss / max(df_val - 4.0, 1.0), 1e-6)
    inv_s2 = 1.0 / s2
    tau2 = 0.16

    # 1-entry models
    g1 = np.diagonal(gram, axis1=1, axis2=2)  # (M, 12)
    prec1 = g1 * inv_s2[:, None] + 1.0 / tau2
    m1 = (cross * inv_s2[:, None]) / prec1
    lbf1 = 0.5 * (cross * inv_s2[:, None]) * m1 - 0.5 * np.log(1.0 + tau2 * inv_s2[:, None] * np.maximum(g1, 0.0))

    # 2-entry models (joint 12D! handles state0+state1 of same SNP as 2 separate draws, without shared/reversed prior!)
    lbf2 = np.empty((M, len(pairs)))
    m2 = np.empty((M, len(pairs), 2))
    for k_idx, (a, b) in enumerate(pairs):
        a00 = gram[:, a, a] * inv_s2 + 1.0 / tau2
        a11 = gram[:, b, b] * inv_s2 + 1.0 / tau2
        a01 = gram[:, a, b] * inv_s2
        detA = np.maximum(a00 * a11 - a01 * a01, 1e-12)
        r0, r1 = cross[:, a] * inv_s2, cross[:, b] * inv_s2
        b0 = (a11 * r0 - a01 * r1) / detA
        b1 = (-a01 * r0 + a00 * r1) / detA
        m2[:, k_idx, 0], m2[:, k_idx, 1] = b0, b1
        lbf2[:, k_idx] = 0.5 * (r0 * b0 + r1 * b1) - 0.5 * np.log(np.maximum(tau2**2 * detA, 1e-12))

    lp0 = np.full((M, 1), np.log(0.45))
    lp1 = np.log(0.35 / Q) + lbf1
    lp2 = np.log(0.20 / len(pairs)) + lbf2
    lp_all = np.concatenate([lp0, lp1, lp2], axis=1)
    lp_all -= lp_all.max(axis=1, keepdims=True)
    post = np.exp(lp_all)
    post /= post.sum(axis=1, keepdims=True)

    out = post[:, 1:1+Q] * m1
    for k_idx, (a, b) in enumerate(pairs):
        w = post[:, 1+Q+k_idx]
        out[:, a] += w * m2[:, k_idx, 0]
        out[:, b] += w * m2[:, k_idx, 1]
    return np.clip(out.reshape(M, 2, P), -1.5, 1.5)


COHORTS_V2 = [
    # Regime 1: paired_ld_core (2 cohorts)
    dict(name="R1_paired_ld_core_a", seed=5101, M=560, D=96, ld_range=(0.45, 0.76), block_ld=False,
         r_pop=3, pop_strength=0.35, K_prog=6, prog_sd=0.75, sd_shared=0.30, sd_s0=0.15, sd_s1=0.15,
         sd_poly=0.12, sd_cell=0.58, q_nl_sd=0.30, outlier_rate=0.018, outlier_amp=7.0, count_mode="moderate",
         n_causal_probs=(0.45, 0.38, 0.17), class_probs=(0.46, 0.40, 0.14)),
    dict(name="R1_paired_ld_core_b", seed=5102, M=600, D=104, ld_range=(0.48, 0.78), block_ld=True,
         r_pop=4, pop_strength=0.38, K_prog=7, prog_sd=0.80, sd_shared=0.32, sd_s0=0.16, sd_s1=0.16,
         sd_poly=0.12, sd_cell=0.60, q_nl_sd=0.32, outlier_rate=0.020, outlier_amp=7.5, count_mode="moderate",
         n_causal_probs=(0.44, 0.38, 0.18), class_probs=(0.45, 0.41, 0.14)),

    # Regime 2: ancestry_program_confound (2 cohorts)
    dict(name="R2_ancestry_program_a", seed=5201, M=560, D=100, ld_range=(0.42, 0.74), clustered_pop=True,
         r_pop=5, pop_strength=0.55, K_prog=10, prog_sd=1.20, sd_shared=0.30, sd_s0=0.15, sd_s1=0.15,
         sd_poly=0.16, sd_cell=0.58, q_nl_sd=0.28, outlier_rate=0.018, outlier_amp=7.0, count_mode="moderate",
         n_causal_probs=(0.46, 0.38, 0.16), class_probs=(0.47, 0.39, 0.14)),
    dict(name="R2_ancestry_program_b", seed=5202, M=540, D=108, ld_range=(0.45, 0.75), clustered_pop=True,
         r_pop=6, pop_strength=0.60, K_prog=12, prog_sd=1.30, sd_shared=0.31, sd_s0=0.16, sd_s1=0.15,
         sd_poly=0.17, sd_cell=0.60, q_nl_sd=0.26, outlier_rate=0.015, outlier_amp=7.0, count_mode="wide",
         n_causal_probs=(0.47, 0.37, 0.16), class_probs=(0.46, 0.40, 0.14)),

    # Regime 3: imbalanced_asymmetric_recovery (2 cohorts)
    dict(name="R3_imbalanced_recovery_a", seed=5301, M=560, D=98, ld_range=(0.42, 0.72),
         r_pop=3, pop_strength=0.38, K_prog=7, prog_sd=0.85, sd_shared=0.31, sd_s0=0.18, sd_s1=0.12,
         sd_poly=0.12, sd_cell=0.58, q_nl_sd=0.30, outlier_rate=0.018, outlier_amp=7.0, count_mode="severe_imbalance",
         n_causal_probs=(0.46, 0.38, 0.16), class_probs=(0.45, 0.41, 0.14)),
    dict(name="R3_imbalanced_recovery_b", seed=5302, M=580, D=104, ld_range=(0.45, 0.74),
         r_pop=4, pop_strength=0.40, K_prog=8, prog_sd=0.90, sd_shared=0.32, sd_s0=0.12, sd_s1=0.19,
         sd_poly=0.12, sd_cell=0.60, q_nl_sd=0.32, outlier_rate=0.020, outlier_amp=7.5, count_mode="severe_imbalance",
         n_causal_probs=(0.45, 0.37, 0.18), class_probs=(0.46, 0.40, 0.14)),

    # Regime 4: nonlinear_quality_outliers (2 cohorts)
    dict(name="R4_nonlinear_outliers_a", seed=5401, M=560, D=96, ld_range=(0.42, 0.74),
         r_pop=3, pop_strength=0.35, K_prog=6, prog_sd=0.75, sd_shared=0.30, sd_s0=0.15, sd_s1=0.15,
         sd_poly=0.12, sd_cell=0.58, q_nl_sd=0.70, q_group_sd=0.55, outlier_rate=0.040, outlier_amp=10.0, count_mode="moderate",
         n_causal_probs=(0.45, 0.38, 0.17), class_probs=(0.46, 0.40, 0.14)),
    dict(name="R4_nonlinear_outliers_b", seed=5402, M=580, D=102, ld_range=(0.45, 0.75),
         r_pop=4, pop_strength=0.35, K_prog=7, prog_sd=0.80, sd_shared=0.31, sd_s0=0.15, sd_s1=0.15,
         sd_poly=0.12, sd_cell=0.60, q_nl_sd=0.80, q_group_sd=0.60, outlier_rate=0.048, outlier_amp=11.0, count_mode="wide",
         n_causal_probs=(0.46, 0.37, 0.17), class_probs=(0.45, 0.41, 0.14)),

    # Regime 5: reversal_and_restricted_stress (2 cohorts)
    dict(name="R5_reversal_stress_a", seed=5501, M=560, D=100, ld_range=(0.46, 0.76), block_ld=True,
         r_pop=3, pop_strength=0.35, K_prog=6, prog_sd=0.80, sd_shared=0.38, sd_s0=0.13, sd_s1=0.13,
         sd_poly=0.12, sd_cell=0.54, q_nl_sd=0.30, outlier_rate=0.018, outlier_amp=7.0, count_mode="moderate",
         n_causal_probs=(0.44, 0.37, 0.19), class_probs=(0.42, 0.40, 0.18)),
    dict(name="R5_reversal_stress_b", seed=5502, M=580, D=104, ld_range=(0.48, 0.78),
         r_pop=4, pop_strength=0.38, K_prog=7, prog_sd=0.85, sd_shared=0.40, sd_s0=0.13, sd_s1=0.14,
         sd_poly=0.12, sd_cell=0.56, q_nl_sd=0.30, outlier_rate=0.020, outlier_amp=7.5, count_mode="moderate",
         n_causal_probs=(0.44, 0.37, 0.19), class_probs=(0.42, 0.40, 0.18)),

    # Regime 6: heteroskedastic_collinear_shift (2 cohorts)
    dict(name="R6_het_collinear_a", seed=5601, M=560, D=100, ld_range=(0.45, 0.76), extra_collinear=True,
         r_pop=4, pop_strength=0.40, K_prog=8, prog_sd=0.85, sd_shared=0.30, sd_s0=0.15, sd_s1=0.15,
         sd_poly=0.12, sd_cell=0.56, gene_het_sd=0.34, mu_loc=-2.5, q_nl_sd=0.35, outlier_rate=0.024, outlier_amp=8.5,
         count_mode="wide", n_causal_probs=(0.45, 0.38, 0.17), class_probs=(0.46, 0.40, 0.14)),
    dict(name="R6_het_collinear_b", seed=5602, M=600, D=108, ld_range=(0.46, 0.77), extra_collinear=True, block_ld=True,
         r_pop=4, pop_strength=0.42, K_prog=9, prog_sd=0.90, sd_shared=0.31, sd_s0=0.15, sd_s1=0.15,
         sd_poly=0.13, sd_cell=0.58, gene_het_sd=0.36, mu_loc=-3.0, q_nl_sd=0.38, outlier_rate=0.026, outlier_amp=9.0,
         count_mode="severe_imbalance", n_causal_probs=(0.45, 0.37, 0.18), class_probs=(0.45, 0.41, 0.14)),
]


def run_eval_v2(label, prep, inf, verbose=False):
    t0 = time.time()
    metrics = {k: [] for k in LIMITS}
    for cfg in COHORTS_V2:
        y, g, cnt, q, bt, tc = generate_cohort(cfg)
        bh = bridge_engine(y, g, cnt, q, prep, inf)
        sc = score_cohort(bh, bt, tc)
        for k in LIMITS:
            metrics[k].append(sc[k])
        if verbose:
            print(f"    {cfg['name']:26s} sh={sc['shared']:.4f} re={sc['restricted']:.4f} rv={sc['reversed']:.4f} nu={sc['null']:.4f} sp={sc['spurious']:.4f}")
    elapsed = time.time() - t0
    print(f"\n=== {label} (elapsed={elapsed:.2f}s) ===")
    all_pass = True
    for k, lim in LIMITS.items():
        arr = np.array(metrics[k])
        pool = float(arr.mean())
        worst = float(arr.max())
        p_ok = pool <= lim["pool"]
        w_ok = worst <= lim["worst"]
        p_hr = 100.0 * (1.0 - pool / lim["pool"])
        w_hr = 100.0 * (1.0 - worst / lim["worst"])
        all_pass = all_pass and p_ok and w_ok
        print(f"  {k:12s}: pool={pool:.4f} (lim {lim['pool']:.4f}, hr {p_hr:+5.1f}%) | "
              f"worst={worst:.4f} (lim {lim['worst']:.4f}, hr {w_hr:+5.1f}%) | {'PASS' if (p_ok and w_ok) else 'FAIL'}")
    print(f"  OVERALL: {'PASS' if all_pass else 'FAIL'}")


if __name__ == "__main__":
    run_eval_v2("BLIND_INDEPENDENT_SOLVER", blind_prepare, blind_infer, verbose=True)
    run_eval_v2("STRONG_1_JOINT12D_UNSTRUCTURED_EB", blind_prepare, joint_12d_unstructured_eb_infer)
    run_eval_v2("STRONG_2_JOINT12D_LASSO_BIC", blind_prepare, joint_12d_lasso_bic_infer)
    run_eval_v2("STRONG_3_CLASSICAL_STAGE1_GOOD_S2", classical_stage1_prepare, blind_infer)
