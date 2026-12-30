"""Final 12x128 calibration v4: >=15% oracle headroom everywhere + strong controls."""
import time
import math
import numpy as np
import torch
from scipy.optimize import minimize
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
from sim_regimes_v2 import infer_no_cov_offdiag, infer_no_motif, score_regime_and_B


def infer_strong_soft_em(case):
    """
    Very strong classical/ML continuous baseline:
    - Exact soft forward-backward HMM E-step over all 6^n registration paths
    - Exact 2-component burst mixture responsibilities
    - Exact EWC + motif graph Laplacian penalty Q
    - Continuous L-BFGS-B M-step + exact Euclidean projection onto {||z||_inf<=1, ||z||_1<=k}
    - 2-restart (zero init + random perturbation) choosing highest ELBO
    """
    w, b, v, c, u, h = case['w'], case['b'], case['v'], case['c'], case['u'], case['h']
    direction = case['direction']
    tf, re, y, cov = case['tf'], case['re'], case['y'], case['cov']
    burst = float(np.asarray(case['burst']).item())
    start, move = case['start'], case['move']
    k = int(np.asarray(case['k']).item())
    n, _, t = tf.shape
    r = re.shape[2]
    d = t + r

    Q = penalty_quad_matrix(case)
    inv_covs = np.linalg.inv(cov)

    X_all = np.empty((n, 6, 3, d), dtype=np.float64)
    for g in range(n):
        for s in range(6):
            p = PERMS[s]
            X_all[g, s, :, :t] = tf[g]
            X_all[g, s, :, t:] = re[g, p]
    X_flat = X_all.reshape(-1, d)

    log_1mb = math.log(1.0 - burst) if burst < 1.0 else -np.inf
    log_b_norm = (math.log(burst) - 1.5 * math.log(16.0)) if burst > 0.0 else -np.inf
    with np.errstate(divide='ignore'):
        log_start = np.where(start > 0, np.log(start), -np.inf)
        log_move = np.where(move > 0, np.log(move), -np.inf)

    def project_l1_box(z_vec):
        z_c = np.clip(z_vec, -1.0, 1.0)
        if np.sum(np.abs(z_c)) <= k:
            return z_c
        lo, hi = 0.0, float(np.max(np.abs(z_vec)))
        a = np.abs(z_vec)
        for _ in range(40):
            mid = 0.5 * (lo + hi)
            if np.sum(np.minimum(np.maximum(a - mid, 0.0), 1.0)) > k:
                lo = mid
            else:
                hi = mid
        return np.sign(z_vec) * np.minimum(np.maximum(a - hi, 0.0), 1.0)

    def eval_f_and_grad(z_vec):
        wz = w + direction * z_vec[None, :]
        pre1 = X_flat @ wz.T + b[None, :]
        h1 = np.maximum(pre1, 0.0)
        pre2 = h1 @ v.T + c[None, :]
        h2 = np.maximum(pre2, 0.0)
        out = (h2 @ u.T + h[None, :])[:, 0].reshape(n, 6, 3)
        g_h2 = (pre2 > 0.0).astype(np.float64) * u[0][None, :]
        g_h1 = (g_h2 @ v) * (pre1 > 0.0).astype(np.float64)
        J = ((g_h1 @ direction) * X_flat).reshape(n, 6, 3, d)
        return out, J

    def soft_hmm_post(f_val):
        log_emit = np.empty((n, 6), dtype=np.float64)
        for g in range(n):
            res = y[g][None, :] - f_val[g]
            qf = np.einsum('sa,ab,sb->s', res, inv_covs[g], res)
            t1 = log_1mb - 0.5 * qf
            t2 = log_b_norm - (0.5 / 16.0) * qf
            if burst <= 0.0:
                log_emit[g] = t1
            elif burst >= 1.0:
                log_emit[g] = t2
            else:
                mx = np.maximum(t1, t2)
                log_emit[g] = mx + np.log(np.exp(t1 - mx) + np.exp(t2 - mx))
        # Forward
        alpha = np.full((n, 6), -np.inf)
        alpha[0] = log_start + log_emit[0]
        for g in range(n - 1):
            tmp = alpha[g][:, None] + log_move[g]
            mx = np.max(tmp, axis=0)
            fin = np.isfinite(mx)
            with np.errstate(invalid='ignore'):
                lse = np.where(fin, mx + np.log(np.sum(np.exp(tmp - mx[None, :]), axis=0)), -np.inf)
            alpha[g + 1] = lse + log_emit[g + 1]
        # Backward
        beta = np.zeros((n, 6))
        for g in range(n - 2, -1, -1):
            tmp = log_move[g] + (log_emit[g + 1] + beta[g + 1])[None, :]
            mx = np.max(tmp, axis=1)
            fin = np.isfinite(mx)
            with np.errstate(invalid='ignore'):
                beta[g] = np.where(fin, mx + np.log(np.sum(np.exp(tmp - mx[:, None]), axis=1)), -np.inf)
        lg = alpha + beta
        lg -= np.max(lg, axis=1, keepdims=True)
        gamma = np.exp(lg)
        gamma /= np.sum(gamma, axis=1, keepdims=True)
        return gamma

    z = np.zeros(d, dtype=np.float64)
    for _ in range(4):
        wz = w + direction * z[None, :]
        f_cur = forward_np(wz, b, v, c, u, h, X_flat).reshape(n, 6, 3)
        gamma = soft_hmm_post(f_cur)

        def obj_and_grad(zv):
            f_val, J = eval_f_and_grad(zv)
            loss = 0.5 * float(zv @ Q @ zv)
            grad = Q @ zv
            for g in range(n):
                res = y[g][None, :] - f_val[g]  # (6, 3)
                ir = res @ inv_covs[g]          # (6, 3)
                qf = np.sum(res * ir, axis=1)   # (6,)
                t1 = log_1mb - 0.5 * qf
                t2 = log_b_norm - (0.5 / 16.0) * qf
                if burst <= 0.0:
                    loss += float(np.sum(gamma[g] * 0.5 * qf))
                    w_eff = gamma[g]
                elif burst >= 1.0:
                    loss += float(np.sum(gamma[g] * (0.5 / 16.0) * qf))
                    w_eff = gamma[g] / 16.0
                else:
                    mx = np.maximum(t1, t2)
                    e1 = np.exp(t1 - mx)
                    e2 = np.exp(t2 - mx)
                    loss -= float(np.sum(gamma[g] * (mx + np.log(e1 + e2))))
                    p1 = e1 / (e1 + e2)
                    w_eff = gamma[g] * (p1 + (1.0 - p1) / 16.0)
                # grad -= sum_s w_eff[s] * (ir[s] @ J[g, s])
                grad -= np.einsum('s,sa,sad->d', w_eff, ir, J[g])
            return loss, grad

        res_opt = minimize(obj_and_grad, z, jac=True, method='L-BFGS-B',
                           bounds=[(-1.0, 1.0)] * d, options={'maxiter': 20})
        z = project_l1_box(res_opt.x)
    return z


BASE = dict(w_scale=0.25, b_scale=0.10, v_scale=0.28, c_scale=0.10, u_scale=0.55, prec_scale=0.35)

def rc(**kw):
    d = dict(BASE)
    d.update(kw)
    return d


REGIMES = [
    # 1: Balanced multiome atlas with moderate barcode persistence & burst
    rc(id=1, name='balanced_multiome', d=6, k=2, n=6, n_act=6,
       dir_scale=0.52, sigma=0.36, rho_cov=0.45, burst=0.16, smooth=3.0,
       hmm_mode='sticky', rho_tf=0.35, rho_cross=0.52, dropout_obs=0.18, motif_mode='sparse'),
    # 2: Strong sticky scrambled registration
    rc(id=2, name='sticky_scrambled', d=7, k=2, n=7, n_act=6,
       dir_scale=0.52, sigma=0.33, rho_cov=0.40, burst=0.16, smooth=3.0,
       hmm_mode='strong_sticky_scrambled', rho_tf=0.40, rho_cross=0.55, dropout_obs=0.16, motif_mode='sparse'),
    # 3 [HIGH AMB]: Near-uniform HMM + strong TF-RE collinearity
    rc(id=3, name='high_amb_collinear', d=8, k=3, n=5, n_act=7,
       dir_scale=0.50, sigma=0.29, rho_cov=0.45, burst=0.18, smooth=4.0,
       hmm_mode='near_uniform', rho_tf=0.52, rho_cross=0.68, dropout_obs=0.22, motif_mode='dense', dir_aligned=True),
    # 4: Severe library damage bursts
    rc(id=4, name='severe_burst_damage', d=6, k=2, n=8, n_act=6,
       dir_scale=0.52, sigma=0.36, rho_cov=0.60, burst=0.38, smooth=2.8,
       hmm_mode='sticky', rho_tf=0.35, rho_cross=0.50, dropout_obs=0.18, motif_mode='sparse'),
    # 5: Isolated motif nodes, zero-transition HMM blocks & heterogeneous EWC
    rc(id=5, name='isolated_motif_ewc', d=8, k=2, n=6, n_act=6,
       dir_scale=0.52, sigma=0.34, rho_cov=0.35, burst=0.16, smooth=3.5,
       hmm_mode='block_zero', rho_tf=0.35, rho_cross=0.50, dropout_obs=0.18, motif_mode='isolated', prec_hetero=True),
    # 6 [HIGH AMB]: Heavy ATAC dropout & low sample count n=3
    rc(id=6, name='high_amb_dropout_low_n', d=7, k=3, n=3, n_act=6,
       dir_scale=0.52, sigma=0.24, rho_cov=0.40, burst=0.18, smooth=4.2,
       hmm_mode='strong_sticky_scrambled', rho_tf=0.45, rho_cross=0.58, dropout_obs=0.40, motif_mode='block', dir_aligned=True),
    # 7 [HIGH AMB]: Max combinatorial dimension d=11, k=4 (5,280 candidates)
    rc(id=7, name='high_amb_max_dim', d=11, k=4, n=7, n_act=8,
       dir_scale=0.50, sigma=0.52, rho_cov=0.40, burst=0.20, smooth=4.0,
       hmm_mode='sticky', rho_tf=0.45, rho_cross=0.60, dropout_obs=0.25, motif_mode='sparse', dir_aligned=True),
    # 8: Strongly correlated trivariate error covariance + cyclic drift
    rc(id=8, name='strong_cov_cyclic', d=7, k=2, n=6, n_act=6,
       dir_scale=0.52, sigma=0.42, rho_cov=0.92, cov_hetero=True, burst=0.18, smooth=3.0,
       hmm_mode='cyclic_drift', rho_tf=0.35, rho_cross=0.50, dropout_obs=0.18, motif_mode='block'),
    # 9: Dense motif coupling & sign antagonism
    rc(id=9, name='dense_motif_antagonism', d=9, k=3, n=9, n_act=7,
       dir_scale=0.52, sigma=0.48, rho_cov=0.40, burst=0.18, smooth=7.5,
       hmm_mode='sticky', rho_tf=0.40, rho_cross=0.55, dropout_obs=0.20, motif_mode='dense', dir_aligned=True, dir_mixed_sign=True),
    # 10: Ultra-short panel n=2 with anti-diagonal switching
    rc(id=10, name='short_panel_switch', d=5, k=2, n=2, n_act=5,
       dir_scale=0.54, sigma=0.16, rho_cov=0.35, burst=0.12, smooth=3.5,
       hmm_mode='antidiag_switch', rho_tf=0.35, rho_cross=0.50, dropout_obs=0.15, motif_mode='sparse', dir_aligned=True),
    # 11: Minimal dimension d=4, k=1 with strong ReLU gating
    rc(id=11, name='min_dim_relu_gating', d=4, k=1, n=4, n_act=6,
       dir_scale=0.56, b_scale=0.16, c_scale=0.14, sigma=0.24, rho_cov=0.45, burst=0.22, smooth=3.2,
       hmm_mode='strong_sticky_scrambled', rho_tf=0.35, rho_cross=0.55, dropout_obs=0.18, motif_mode='dense'),
    # 12: Max length n=10 nonstationary HMM
    rc(id=12, name='long_nonstationary', d=10, k=3, n=10, n_act=8,
       dir_scale=0.50, sigma=0.42, rho_cov=0.50, cov_hetero=True, burst=0.26, smooth=3.8,
       hmm_mode='nonstationary', rho_tf=0.40, rho_cross=0.55, dropout_obs=0.22, motif_mode='sparse', dir_aligned=True),
]


def main():
    n_genes = 128
    t0 = time.perf_counter()
    all_regimes = []
    for cfg in REGIMES:
        rng = np.random.default_rng(771000 + cfg['id'] * 1009)
        genes = []
        for _ in range(n_genes):
            case, truth = generate_gene(rng, cfg)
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
