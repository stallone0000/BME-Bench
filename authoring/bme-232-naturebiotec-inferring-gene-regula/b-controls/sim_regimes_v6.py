"""Calibration v6: properly calibrated unit-amplitude direction & atlas norms (12x128)."""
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


def generate_gene_calibrated(rng, cfg):
    d = cfg['d']
    t = d // 2
    r = d - t
    k = cfg['k']
    n = cfg['n']
    n_act = cfg.get('n_act', 6)

    # Calibrated atlas weights: controlled column/row norms (no 3-Gaussian tail blowup)
    w = rng.standard_normal((64, d))
    w_norms = np.linalg.norm(w, axis=0, keepdims=True)
    w = w / np.maximum(w_norms, 1e-12) * (cfg.get('w_col_norm', 1.8) * rng.uniform(0.88, 1.12, size=(1, d)))

    b = rng.standard_normal(64) * cfg.get('b_scale', 0.12) + cfg.get('b_shift', 0.10)

    v = rng.standard_normal((16, 64))
    v = v / np.maximum(np.linalg.norm(v, axis=1, keepdims=True), 1e-12) * cfg.get('v_row_norm', 1.8)

    c = rng.standard_normal(16) * cfg.get('c_scale', 0.12) + cfg.get('c_shift', 0.10)

    u = rng.standard_normal((1, 16))
    u = u / np.maximum(np.linalg.norm(u), 1e-12) * cfg.get('u_norm', 2.2)

    h = rng.standard_normal(1) * 0.1

    # Calibrated unit-amplitude direction nonzero in at most 8 hidden rows
    act_rows = rng.choice(64, size=n_act, replace=False)
    direction = np.zeros((64, d), dtype=np.float64)
    dir_col_norm = cfg.get('dir_col_norm', 0.95)
    if cfg.get('dir_aligned', False):
        base_vec = rng.standard_normal((n_act, 1))
        signs = rng.choice([-1.0, 1.0], size=(1, d)) if cfg.get('dir_mixed_sign', False) else np.ones((1, d))
        raw = 0.72 * (base_vec * signs) + 0.69 * rng.standard_normal((n_act, d))
    else:
        base_vec = rng.standard_normal((n_act, 1))
        raw = 0.45 * base_vec + 0.89 * rng.standard_normal((n_act, d))
    # Calibrate each column to exact unit-amplitude norm dir_col_norm
    raw = raw / np.maximum(np.linalg.norm(raw, axis=0, keepdims=True), 1e-12) * dir_col_norm
    direction[act_rows] = raw

    # Positive diagonal retention precision
    if cfg.get('prec_hetero', False):
        col_prec = np.exp(rng.uniform(-0.9, 1.1, size=(1, d)))
        precision = col_prec * rng.uniform(0.75, 1.25, size=(64, d)) * cfg.get('prec_scale', 0.60)
    else:
        precision = rng.uniform(0.7, 1.3, size=(64, d)) * cfg.get('prec_scale', 0.55)

    # Motif
    motif_mode = cfg.get('motif_mode', 'sparse')
    if motif_mode == 'sparse':
        motif = np.abs(rng.standard_normal((r, t))) * (rng.random((r, t)) < 0.55)
        if np.all(motif == 0):
            motif[0, 0] = 1.0
    elif motif_mode == 'isolated':
        motif = np.abs(rng.standard_normal((r, t))) * (rng.random((r, t)) < 0.65)
        motif[0, :] = 0.0
        motif[:, 0] = 0.0
    elif motif_mode == 'dense':
        motif = np.abs(rng.standard_normal((r, t))) + 0.3
    elif motif_mode == 'block':
        motif = np.zeros((r, t), dtype=np.float64)
        for i in range(r):
            motif[i, i % t] = rng.uniform(0.8, 2.0)
            if t > 1 and rng.random() < 0.4:
                motif[i, (i + 1) % t] = rng.uniform(0.3, 1.0)
    else:
        motif = np.abs(rng.standard_normal((r, t)))

    smooth = float(cfg.get('smooth', 2.5))

    case = dict(
        w=w, b=b, v=v, c=c, u=u, h=h,
        direction=direction, precision=precision,
        motif=motif, smooth=smooth,
        k=np.array(k, dtype=np.int64),
    )

    # Sample z* EXACTLY from P(z*) \propto exp(-0.5 * penalty(case, z*))
    Z = get_candidates(d, k)
    Q = penalty_quad_matrix(case)
    log_p = -0.5 * np.einsum('mi,ij,mj->m', Z, Q, Z)
    log_p -= np.max(log_p)
    probs = np.exp(log_p)
    probs /= probs.sum()
    z_idx = int(rng.choice(len(Z), p=probs))
    z_star = Z[z_idx].copy()

    # Paired profiles for triplets, query (4), and hidden probes (20)
    rho_tf = cfg.get('rho_tf', 0.35)
    rho_cross = cfg.get('rho_cross', 0.50)
    dropout_obs = cfg.get('dropout_obs', 0.15)
    dropout_eval = cfg.get('dropout_eval', 0.10)

    tf_true, re_true = make_paired_profiles(rng, n * 3, t, r, motif, rho_tf, rho_cross, dropout_obs)
    tf_true = tf_true.reshape(n, 3, t)
    re_true = re_true.reshape(n, 3, r)

    q_tf, q_re = make_paired_profiles(rng, 4, t, r, motif, rho_tf, rho_cross, dropout_eval)
    query = np.concatenate([q_tf, q_re], axis=1)

    p_tf, p_re = make_paired_profiles(rng, 20, t, r, motif, rho_tf, rho_cross, dropout_eval)
    probes = np.concatenate([p_tf, p_re], axis=1)

    # Registration HMM
    start, move = make_hmm(rng, n, cfg.get('hmm_mode', 'sticky'))
    states = np.empty(n, dtype=np.int64)
    states[0] = int(rng.choice(6, p=start))
    for g in range(n - 1):
        states[g + 1] = int(rng.choice(6, p=move[g, states[g]]))

    tf_rec = tf_true.copy()
    re_rec = np.empty_like(re_true)
    for g in range(n):
        perm = PERMS[states[g]]
        for a in range(3):
            re_rec[g, perm[a]] = re_true[g, a]

    w_star = w + direction * z_star[None, :]
    X_true = np.concatenate([tf_true, re_true], axis=-1).reshape(n * 3, d)
    y_clean = forward_np(w_star, b, v, c, u, h, X_true).reshape(n, 3)

    cov = make_cov(rng, n, cfg['sigma'], cfg.get('rho_cov', 0.4), cfg.get('cov_hetero', False))
    burst = float(cfg.get('burst', 0.15))
    y = np.empty((n, 3), dtype=np.float64)
    for g in range(n):
        damaged = rng.random() < burst
        c_g = cov[g] * (16.0 if damaged else 1.0)
        eps = rng.multivariate_normal(np.zeros(3), c_g)
        y[g] = y_clean[g] + eps

    case.update(
        tf=tf_rec, re=re_rec, y=y, cov=cov,
        burst=np.array(burst, dtype=np.float64),
        start=start, move=move, query=query,
    )
    truth = dict(z_star=z_star, probes=probes, states=states)
    return case, truth


BASE = dict(w_col_norm=1.8, dir_col_norm=0.95, b_scale=0.12, b_shift=0.15,
            v_row_norm=1.6, c_scale=0.12, c_shift=0.15, u_norm=2.0, prec_scale=0.60)

def rc(**kw):
    d = dict(BASE)
    d.update(kw)
    return d


REGIMES = [
    # 1: Balanced multiome atlas
    rc(id=1, name='balanced_multiome', d=6, k=2, n=6, n_act=6,
       sigma=0.38, rho_cov=0.45, burst=0.16, smooth=2.8,
       hmm_mode='sticky', rho_tf=0.35, rho_cross=0.52, dropout_obs=0.18, motif_mode='sparse'),
    # 2: Strong sticky scrambled registration
    rc(id=2, name='sticky_scrambled', d=7, k=2, n=7, n_act=6,
       sigma=0.42, rho_cov=0.40, burst=0.16, smooth=2.8,
       hmm_mode='strong_sticky_scrambled', rho_tf=0.40, rho_cross=0.55, dropout_obs=0.16, motif_mode='sparse'),
    # 3 [HIGH AMB]: Near-uniform HMM + high TF-RE collinearity
    rc(id=3, name='high_amb_collinear', d=8, k=3, n=5, n_act=7,
       sigma=0.44, rho_cov=0.45, burst=0.18, smooth=4.0,
       hmm_mode='near_uniform', rho_tf=0.55, rho_cross=0.72, dropout_obs=0.22, motif_mode='dense', dir_aligned=True),
    # 4: Severe library damage bursts
    rc(id=4, name='severe_burst_damage', d=6, k=2, n=8, n_act=6,
       sigma=0.40, rho_cov=0.60, burst=0.38, smooth=2.6,
       hmm_mode='sticky', rho_tf=0.35, rho_cross=0.50, dropout_obs=0.18, motif_mode='sparse'),
    # 5: Isolated motif nodes, zero-transition HMM blocks & heterogeneous EWC
    rc(id=5, name='isolated_motif_ewc', d=8, k=2, n=6, n_act=6,
       sigma=0.40, rho_cov=0.35, burst=0.16, smooth=3.2,
       hmm_mode='block_zero', rho_tf=0.35, rho_cross=0.50, dropout_obs=0.18, motif_mode='isolated', prec_hetero=True),
    # 6 [HIGH AMB]: Heavy ATAC dropout & low sample count n=3
    rc(id=6, name='high_amb_dropout_low_n', d=7, k=3, n=3, n_act=6,
       sigma=0.34, rho_cov=0.40, burst=0.18, smooth=4.2,
       hmm_mode='strong_sticky_scrambled', rho_tf=0.45, rho_cross=0.60, dropout_obs=0.42, motif_mode='block', dir_aligned=True),
    # 7 [HIGH AMB]: Max combinatorial dimension d=11, k=4 (5,280 candidates)
    rc(id=7, name='high_amb_max_dim', d=11, k=4, n=7, n_act=8,
       sigma=0.56, rho_cov=0.40, burst=0.20, smooth=4.0,
       hmm_mode='sticky', rho_tf=0.45, rho_cross=0.60, dropout_obs=0.25, motif_mode='sparse', dir_aligned=True),
    # 8: Strongly correlated trivariate error covariance + cyclic drift
    rc(id=8, name='strong_cov_cyclic', d=7, k=2, n=6, n_act=6,
       sigma=0.48, rho_cov=0.92, cov_hetero=True, burst=0.18, smooth=2.8,
       hmm_mode='cyclic_drift', rho_tf=0.35, rho_cross=0.50, dropout_obs=0.18, motif_mode='block'),
    # 9: Dense motif coupling & sign antagonism
    rc(id=9, name='dense_motif_antagonism', d=9, k=3, n=9, n_act=7,
       sigma=0.54, rho_cov=0.40, burst=0.18, smooth=7.0,
       hmm_mode='sticky', rho_tf=0.40, rho_cross=0.55, dropout_obs=0.20, motif_mode='dense', dir_aligned=True, dir_mixed_sign=True),
    # 10: Ultra-short panel n=2 with anti-diagonal switching
    rc(id=10, name='short_panel_switch', d=5, k=2, n=2, n_act=5,
       sigma=0.22, rho_cov=0.35, burst=0.12, smooth=3.2,
       hmm_mode='antidiag_switch', rho_tf=0.35, rho_cross=0.50, dropout_obs=0.15, motif_mode='sparse', dir_aligned=True),
    # 11: Minimal dimension d=4, k=1 with strong ReLU gating
    rc(id=11, name='min_dim_relu_gating', d=4, k=1, n=4, n_act=6,
       b_scale=0.18, b_shift=0.05, c_scale=0.18, c_shift=0.05, sigma=0.30, rho_cov=0.45, burst=0.22, smooth=3.0,
       hmm_mode='strong_sticky_scrambled', rho_tf=0.35, rho_cross=0.55, dropout_obs=0.18, motif_mode='dense'),
    # 12: Max length n=10 nonstationary HMM
    rc(id=12, name='long_nonstationary', d=10, k=3, n=10, n_act=8,
       sigma=0.50, rho_cov=0.50, cov_hetero=True, burst=0.26, smooth=3.6,
       hmm_mode='nonstationary', rho_tf=0.40, rho_cross=0.55, dropout_obs=0.22, motif_mode='sparse', dir_aligned=True),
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
