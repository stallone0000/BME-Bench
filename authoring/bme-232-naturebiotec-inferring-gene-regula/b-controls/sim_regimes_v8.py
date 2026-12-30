"""Calibration v8: lock in >=17% headroom on ALL 5 pooled + ALL 60 regime caps, all 9 controls FAIL."""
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
    compute_readouts,
    infer_no_hmm, infer_no_burst, infer_no_prior, infer_indep_triplets,
    infer_strong_competent_baseline,
)
from sim_regimes_v2 import infer_no_cov_offdiag, infer_no_motif, score_regime_and_B
from sim_regimes_v4 import infer_strong_soft_em
from sim_regimes_v6 import generate_gene_calibrated


BASE = dict(w_col_norm=1.8, dir_col_norm=0.95, b_scale=0.12, b_shift=0.15,
            v_row_norm=1.6, c_scale=0.12, c_shift=0.15, u_norm=2.0,
            prec_scale=1.1, prec_hetero=True)

def rc(**kw):
    d = dict(BASE)
    d.update(kw)
    if 'dropout_eval' not in d:
        d['dropout_eval'] = d.get('dropout_obs', 0.15)
    return d


REGIMES = [
    # 1: Balanced multiome atlas
    rc(id=1, name='balanced_multiome', d=6, k=2, n=6, n_act=6,
       sigma=0.20, rho_cov=0.50, burst=0.16, smooth=4.0,
       hmm_mode='sticky', rho_tf=0.35, rho_cross=0.52, dropout_obs=0.15, motif_mode='sparse', dir_aligned=True),
    # 2: Strong sticky scrambled registration
    rc(id=2, name='sticky_scrambled', d=7, k=2, n=7, n_act=6,
       sigma=0.21, rho_cov=0.45, burst=0.16, smooth=4.0,
       hmm_mode='strong_sticky_scrambled', rho_tf=0.40, rho_cross=0.55, dropout_obs=0.15, motif_mode='sparse', dir_aligned=True),
    # 3 [HIGH AMB]: Near-uniform HMM + high TF-RE collinearity
    rc(id=3, name='high_amb_collinear', d=8, k=3, n=5, n_act=7,
       sigma=0.175, rho_cov=0.45, burst=0.18, smooth=5.5,
       hmm_mode='near_uniform', rho_tf=0.52, rho_cross=0.68, dropout_obs=0.20, motif_mode='dense', dir_aligned=True),
    # 4: Severe library damage bursts
    rc(id=4, name='severe_burst_damage', d=6, k=2, n=8, n_act=6,
       sigma=0.21, rho_cov=0.65, burst=0.38, smooth=3.8,
       hmm_mode='sticky', rho_tf=0.35, rho_cross=0.50, dropout_obs=0.15, motif_mode='sparse', dir_aligned=True),
    # 5: Isolated motif nodes, zero-transition HMM blocks & heterogeneous EWC
    rc(id=5, name='isolated_motif_ewc', d=8, k=2, n=6, n_act=6,
       sigma=0.19, rho_cov=0.40, burst=0.16, smooth=4.5, prec_scale=1.6,
       hmm_mode='block_zero', rho_tf=0.35, rho_cross=0.50, dropout_obs=0.15, motif_mode='isolated', dir_aligned=True),
    # 6 [HIGH AMB]: Heavy ATAC dropout & low sample count n=3
    rc(id=6, name='high_amb_dropout_low_n', d=7, k=3, n=3, n_act=6,
       sigma=0.135, rho_cov=0.45, burst=0.18, smooth=5.5,
       hmm_mode='strong_sticky_scrambled', rho_tf=0.45, rho_cross=0.60, dropout_obs=0.35, motif_mode='block', dir_aligned=True),
    # 7 [HIGH AMB]: Max combinatorial dimension d=11, k=4 (5,280 candidates)
    rc(id=7, name='high_amb_max_dim', d=11, k=4, n=7, n_act=8,
       sigma=0.205, rho_cov=0.45, burst=0.20, smooth=5.5,
       hmm_mode='sticky', rho_tf=0.45, rho_cross=0.60, dropout_obs=0.20, motif_mode='sparse', dir_aligned=True),
    # 8: Strongly correlated trivariate error covariance + cyclic drift
    rc(id=8, name='strong_cov_cyclic', d=7, k=2, n=6, n_act=6,
       sigma=0.24, rho_cov=0.92, cov_hetero=True, burst=0.18, smooth=4.0,
       hmm_mode='cyclic_drift', rho_tf=0.35, rho_cross=0.50, dropout_obs=0.15, motif_mode='block', dir_aligned=True),
    # 9: Dense motif coupling & sign antagonism
    rc(id=9, name='dense_motif_antagonism', d=9, k=3, n=9, n_act=7,
       sigma=0.25, rho_cov=0.45, burst=0.18, smooth=8.5,
       hmm_mode='sticky', rho_tf=0.40, rho_cross=0.55, dropout_obs=0.18, motif_mode='dense', dir_aligned=True, dir_mixed_sign=True),
    # 10: Ultra-short panel n=2 with anti-diagonal switching
    rc(id=10, name='short_panel_switch', d=5, k=2, n=2, n_act=5,
       sigma=0.088, rho_cov=0.40, burst=0.12, smooth=4.5,
       hmm_mode='antidiag_switch', rho_tf=0.35, rho_cross=0.50, dropout_obs=0.15, motif_mode='sparse', dir_aligned=True),
    # 11: Minimal dimension d=4, k=1 with strong ReLU gating
    rc(id=11, name='min_dim_relu_gating', d=4, k=1, n=4, n_act=6,
       b_scale=0.16, b_shift=0.12, c_scale=0.16, c_shift=0.12, sigma=0.085, rho_cov=0.50, burst=0.22, smooth=4.5,
       hmm_mode='strong_sticky_scrambled', rho_tf=0.35, rho_cross=0.55, dropout_obs=0.15, motif_mode='dense', dir_aligned=True),
    # 12: Max length n=10 nonstationary HMM
    rc(id=12, name='long_nonstationary', d=10, k=3, n=10, n_act=8,
       sigma=0.22, rho_cov=0.55, cov_hetero=True, burst=0.26, smooth=5.0,
       hmm_mode='nonstationary', rho_tf=0.40, rho_cross=0.55, dropout_obs=0.20, motif_mode='sparse', dir_aligned=True),
]


def main():
    n_genes = 128
    t0 = time.perf_counter()
    all_regimes = []
    for cfg in REGIMES:
        rng = np.random.default_rng(882000 + cfg['id'] * 1009)
        genes = []
        for _ in range(n_genes):
            case, truth = generate_gene_calibrated(rng, cfg)
            truth['R_star'] = compute_readouts(case, truth['z_star'], truth['probes'])
            truth['R_zero'] = compute_readouts(case, np.zeros(cfg['d']), truth['probes'])
            genes.append((case, truth))
        all_regimes.append((cfg, genes))
    print(f"Generated {len(REGIMES)}x{n_genes} = {len(REGIMES)*n_genes} genes in {time.perf_counter()-t0:.2f}s")

    solvers = [
        ('exact_bayes_mean', infer_bayes_mean),
        ('exact_bayes_map', infer_bayes_map),
        ('no_hmm_identity', infer_no_hmm),
        ('indep_triplets', infer_indep_triplets),
        ('no_burst', infer_no_burst),
        ('no_cov_offdiag', infer_no_cov_offdiag),
        ('no_motif', infer_no_motif),
        ('no_prior', infer_no_prior),
        ('strong_viterbi_em', infer_strong_competent_baseline),
        ('strong_soft_em', infer_strong_soft_em),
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
        status = "PASS" if (not p_fails and not fails) else "FAIL"
        print(f"\n=== {sname} [{status}] ({dt:.2f}s) ===")
        print(f"  Pooled : {np.round(pooled, 3)}  (caps: {CAPS_POOLED})")
        print(f"  Headrm%: {np.round(headroom, 1)}  pooled_fails={p_fails}  regime_fails={len(fails)}")
        if sname == 'exact_bayes_mean':
            print(f"  Median B: {np.round(b_meds.mean(axis=0), 3)} (a={A_STAB})")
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
