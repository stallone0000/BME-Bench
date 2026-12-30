"""Calibrate 12 independent hidden adversarial regimes for Role B (v2)."""
import time
import math
import numpy as np
import torch
import sys
sys.path.insert(0, '/workspace')
sys.path.insert(0, '/controls')
import transfer
import edges
from calibrate import (
    PERMS, CAPS_POOLED, CAPS_HIGH_AMB, CAPS_OTHER, HIGH_AMB_REGIMES, A_STAB,
    exact_shapley_from_params, get_candidates, penalty_quad_matrix,
    exact_posterior, infer_bayes_mean, infer_bayes_map,
)
from sim_regimes import (
    make_paired_profiles, make_hmm, make_cov, forward_np,
    generate_gene, compute_readouts,
    infer_no_hmm, infer_no_burst, infer_no_prior, infer_indep_triplets,
    infer_strong_competent_baseline,
)


def infer_no_cov_offdiag(case):
    c2 = dict(case)
    cov = case['cov'].copy()
    for g in range(cov.shape[0]):
        cov[g] = np.diag(np.diag(cov[g]))
    c2['cov'] = cov
    return infer_bayes_mean(c2)


def infer_no_motif(case):
    c2 = dict(case)
    c2['smooth'] = 0.0
    return infer_bayes_mean(c2)


# Stronger signal scales so B_binding ~ 0.1-0.4, B_tf/B_re ~ 0.1-0.5, B_expr ~ 1-5
BASE = dict(w_scale=0.28, b_scale=0.14, v_scale=0.28, c_scale=0.14, u_scale=0.55, prec_scale=0.35)

def rc(**kw):
    d = dict(BASE)
    d.update(kw)
    return d


REGIMES = [
    # 1: Baseline balanced multiome
    rc(id=1, name='balanced_multiome', d=6, k=2, n=6, n_act=6,
       dir_scale=0.48, sigma=0.22, rho_cov=0.35, burst=0.14, smooth=2.5,
       hmm_mode='sticky', rho_tf=0.35, rho_cross=0.50, dropout_obs=0.15, motif_mode='sparse'),
    # 2: Strong sticky scrambled registration
    rc(id=2, name='sticky_scrambled', d=7, k=2, n=7, n_act=6,
       dir_scale=0.48, sigma=0.24, rho_cov=0.35, burst=0.15, smooth=2.5,
       hmm_mode='strong_sticky_scrambled', rho_tf=0.40, rho_cross=0.55, dropout_obs=0.15, motif_mode='sparse'),
    # 3 [HIGH AMB]: Near-uniform HMM + high collinearity
    rc(id=3, name='high_amb_collinear', d=8, k=3, n=5, n_act=7,
       dir_scale=0.46, sigma=0.30, rho_cov=0.40, burst=0.18, smooth=3.5,
       hmm_mode='near_uniform', rho_tf=0.55, rho_cross=0.70, dropout_obs=0.25, motif_mode='dense', dir_aligned=True),
    # 4: Severe library damage bursts
    rc(id=4, name='severe_burst_damage', d=6, k=2, n=8, n_act=6,
       dir_scale=0.48, sigma=0.20, rho_cov=0.55, burst=0.36, smooth=2.2,
       hmm_mode='sticky', rho_tf=0.35, rho_cross=0.50, dropout_obs=0.15, motif_mode='sparse'),
    # 5: Isolated motif nodes & heterogeneous EWC precision
    rc(id=5, name='isolated_motif_ewc', d=8, k=2, n=6, n_act=6,
       dir_scale=0.48, sigma=0.22, rho_cov=0.30, burst=0.15, smooth=3.0,
       hmm_mode='block_zero', rho_tf=0.35, rho_cross=0.50, dropout_obs=0.15, motif_mode='isolated', prec_hetero=True),
    # 6 [HIGH AMB]: Heavy ATAC dropout & low sample count
    rc(id=6, name='high_amb_dropout_low_n', d=7, k=3, n=3, n_act=6,
       dir_scale=0.48, sigma=0.26, rho_cov=0.35, burst=0.18, smooth=3.5,
       hmm_mode='strong_sticky_scrambled', rho_tf=0.45, rho_cross=0.60, dropout_obs=0.45, motif_mode='block', dir_aligned=True),
    # 7 [HIGH AMB]: Max combinatorial dimension d=11, k=4
    rc(id=7, name='high_amb_max_dim', d=11, k=4, n=7, n_act=8,
       dir_scale=0.46, sigma=0.28, rho_cov=0.35, burst=0.18, smooth=3.5,
       hmm_mode='sticky', rho_tf=0.45, rho_cross=0.60, dropout_obs=0.25, motif_mode='sparse', dir_aligned=True),
    # 8: Strongly correlated trivariate error covariance
    rc(id=8, name='strong_cov_cyclic', d=7, k=2, n=6, n_act=6,
       dir_scale=0.48, sigma=0.26, rho_cov=0.86, cov_hetero=True, burst=0.18, smooth=2.5,
       hmm_mode='cyclic_drift', rho_tf=0.35, rho_cross=0.50, dropout_obs=0.15, motif_mode='block'),
    # 9: Dense motif coupling & sign antagonism
    rc(id=9, name='dense_motif_antagonism', d=9, k=3, n=9, n_act=7,
       dir_scale=0.48, sigma=0.26, rho_cov=0.35, burst=0.16, smooth=5.5,
       hmm_mode='sticky', rho_tf=0.40, rho_cross=0.55, dropout_obs=0.20, motif_mode='dense', dir_aligned=True, dir_mixed_sign=True),
    # 10: Ultra-short panel n=2 with anti-diagonal switching
    rc(id=10, name='short_panel_switch', d=5, k=2, n=2, n_act=5,
       dir_scale=0.50, sigma=0.17, rho_cov=0.30, burst=0.12, smooth=3.0,
       hmm_mode='antidiag_switch', rho_tf=0.35, rho_cross=0.50, dropout_obs=0.15, motif_mode='sparse', dir_aligned=True),
    # 11: Minimal dimension d=4, k=1 strong ReLU gating
    rc(id=11, name='min_dim_relu_gating', d=4, k=1, n=4, n_act=5,
       dir_scale=0.52, b_scale=0.30, c_scale=0.22, sigma=0.20, rho_cov=0.40, burst=0.22, smooth=3.0,
       hmm_mode='strong_sticky_scrambled', rho_tf=0.35, rho_cross=0.55, dropout_obs=0.20, motif_mode='dense'),
    # 12: Max length n=10 nonstationary HMM
    rc(id=12, name='long_nonstationary', d=10, k=3, n=10, n_act=8,
       dir_scale=0.46, sigma=0.26, rho_cov=0.45, cov_hetero=True, burst=0.25, smooth=3.0,
       hmm_mode='nonstationary', rho_tf=0.40, rho_cross=0.55, dropout_obs=0.30, motif_mode='sparse', dir_aligned=True),
]


def score_regime_and_B(genes, infer_fn):
    num = np.zeros(5, dtype=np.float64)
    den = np.zeros(5, dtype=np.float64)
    Bs = []
    for case, truth in genes:
        z_hat = infer_fn(case)
        R_hat = compute_readouts(case, z_hat, truth['probes'])
        R_star = truth['R_star']
        R_zero = truth['R_zero']
        b_row = []
        for i in range(5):
            E = float(np.sum((R_hat[i] - R_star[i]) ** 2))
            B = float(np.sum((R_zero[i] - R_star[i]) ** 2))
            w_denom = B + A_STAB[i]
            num[i] += E / w_denom
            den[i] += B / w_denom
            b_row.append(B)
        Bs.append(b_row)
    return num / den, np.median(Bs, axis=0)


def main():
    n_genes = 48
    t0 = time.perf_counter()
    all_regimes = []
    for cfg in REGIMES:
        rng = np.random.default_rng(202600 + cfg['id'] * 97)
        genes = []
        for _ in range(n_genes):
            case, truth = generate_gene(rng, cfg)
            truth['R_star'] = compute_readouts(case, truth['z_star'], truth['probes'])
            truth['R_zero'] = compute_readouts(case, np.zeros(cfg['d']), truth['probes'])
            genes.append((case, truth))
        all_regimes.append((cfg, genes))
    print(f"Generated {len(REGIMES)}x{n_genes} genes in {time.perf_counter()-t0:.2f}s")

    solvers = [
        ('exact_bayes_mean', infer_bayes_mean),
        ('exact_bayes_map', infer_bayes_map),
        ('no_hmm_identity', infer_no_hmm),
        ('indep_triplets', infer_indep_triplets),
        ('no_burst', infer_no_burst),
        ('no_cov_offdiag', infer_no_cov_offdiag),
        ('no_motif', infer_no_motif),
        ('no_prior', infer_no_prior),
        ('strong_competent', infer_strong_competent_baseline),
    ]

    for sname, sfn in solvers:
        ts = time.perf_counter()
        mat = np.zeros((12, 5), dtype=np.float64)
        b_meds = np.zeros((12, 5), dtype=np.float64)
        fails = []
        for idx, (cfg, genes) in enumerate(all_regimes):
            rid = cfg['id']
            L, bm = score_regime_and_B(genes, sfn)
            mat[idx] = L
            b_meds[idx] = bm
            caps = CAPS_HIGH_AMB if rid in HIGH_AMB_REGIMES else CAPS_OTHER
            if np.any(L > caps):
                fails.append((rid, [i for i in range(5) if L[i] > caps[i]]))
        pooled = mat.mean(axis=0)
        p_fails = [i for i in range(5) if pooled[i] > CAPS_POOLED[i]]
        dt = time.perf_counter() - ts
        headroom = (CAPS_POOLED - pooled) / CAPS_POOLED * 100.0
        print(f"\n=== {sname} ({dt:.2f}s) ===")
        print(f"  Pooled : {np.round(pooled, 3)}  (caps: {CAPS_POOLED})")
        print(f"  Headrm%: {np.round(headroom, 1)}  pooled_fails={p_fails}  regime_fails={len(fails)}")
        if sname == 'exact_bayes_mean':
            print(f"  Median B across regimes: {np.round(b_meds.mean(axis=0), 3)} (a={A_STAB})")
            for idx, (cfg, _) in enumerate(all_regimes):
                rid = cfg['id']
                caps = CAPS_HIGH_AMB if rid in HIGH_AMB_REGIMES else CAPS_OTHER
                hr = (caps - mat[idx]) / caps * 100.0
                flag = "FAIL" if np.any(mat[idx] > caps) else "ok"
                print(f"    R{rid:02d} ({cfg['name']:22s}): {np.round(mat[idx], 3)}  min_hr={np.min(hr):+5.1f}% [{flag}]")
        else:
            print(f"  Regime fails detail: {fails}")


if __name__ == '__main__':
    main()
