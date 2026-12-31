"""Blind Role B Bayesian/EM Reference Probe (written strictly from CONTRACT.md)."""
from __future__ import annotations

import itertools
import math
import numpy as np
from scipy.optimize import linear_sum_assignment
from scipy.special import erf, gammaln


_PERMS_CACHE = {}


def _get_perms(k: int) -> np.ndarray:
    if k not in _PERMS_CACHE:
        _PERMS_CACHE[k] = np.array(list(itertools.permutations(range(k))), dtype=int)
    return _PERMS_CACHE[k]


def _norm_cdf(z: np.ndarray) -> np.ndarray:
    return 0.5 * (1.0 + erf(z / math.sqrt(2.0)))


def _exact_perm_marginals(ll: np.ndarray) -> np.ndarray:
    """Given log-likelihood matrix ll [K, K] (s, i), return exact doubly-stochastic marginals."""
    k = ll.shape[0]
    if k <= 7:
        perms = _get_perms(k)
        s_idx = np.arange(k)[None, :]
        scores = ll[s_idx, perms].sum(axis=1)
        scores -= scores.max()
        w = np.exp(scores)
        w /= w.sum()
        P = np.zeros((k, k), dtype=float)
        for s in range(k):
            np.add.at(P[s], perms[:, s], w)
        return P
    # Fallback Sinkhorn for larger K
    m = ll - ll.max()
    P = np.exp(m)
    for _ in range(50):
        P /= P.sum(axis=1, keepdims=True) + 1e-15
        P /= P.sum(axis=0, keepdims=True) + 1e-15
    return P


def _bb_loglik(alt: np.ndarray, depth: np.ndarray, p: np.ndarray, kappa: float = 55.0) -> np.ndarray:
    """Beta-Binomial log-likelihood up to data-only constants, summed over last axis."""
    p = np.clip(p, 1e-4, 1.0 - 1e-4)
    a = p * kappa
    b = (1.0 - p) * kappa
    ll = (
        gammaln(alt + a) + gammaln(depth - alt + b) - gammaln(depth + kappa)
        - gammaln(a) - gammaln(b) + gammaln(kappa)
    )
    return np.where(depth > 0, ll, 0.0)


def reconcile_blind_probe(case: dict):
    depth = np.asarray(case["depth"], dtype=float)
    alt = np.asarray(case["alt"], dtype=float)
    purity = np.clip(np.asarray(case["purity"], dtype=float), 0.01, 0.999)
    day = np.asarray(case["day"], dtype=float)
    affinity = np.asarray(case["affinity"], dtype=float)
    panels = case["panels"]
    candidates = case["candidates"]
    qc = case["qc"]

    T, K, L = depth.shape
    B = T - 1

    # 1. Extract primary (non-family, non-planned) candidates
    prim_id = np.full((B, K, 2), -1, dtype=int)
    prim_call = np.full((B, K, 2), "NA", dtype=object)
    for b in range(B):
        for j in range(2):
            gene = panels[b][j]
            for c in candidates.get(gene, []):
                if not c.get("family", False) and not c.get("planned", False):
                    r = int(c["row"])
                    prim_id[b, r, j] = int(c["id"])
                    prim_call[b, r, j] = str(c["call"])

    if K == 1:
        P = np.ones((B, 1, 1), dtype=float)
        Y = np.where(prim_call == "NA", -1, prim_id)
        return P, Y

    # 2. QC ladder preprocessing
    ladder = np.asarray(qc["ladder"], dtype=float)      # [T, K, 12]
    reference = np.asarray(qc["reference"], dtype=float)  # [T, 12]
    length_bp = np.asarray(qc["length_bp"], dtype=float)  # [B, 2]
    recovery = np.asarray(qc["recovery"], dtype=float)    # [B, 2]
    bulk = np.asarray(qc["bulk"], dtype=float)            # [B, K, 2]

    L_m = 80.0 + 140.0 * np.arange(12, dtype=float) / 11.0
    x_m = (L_m - 150.0) / 70.0
    x2_sum = float(np.sum(x_m ** 2))

    # Calibration-free relative dosage residuals per slice (cancels cal[t,m] and eps_ref[t,m]!)
    # Remove per-row linear trend from ladder[t, i, :]
    lad_mean = ladder.mean(axis=2, keepdims=True)
    lad_slope = np.sum(ladder * x_m[None, None, :], axis=2, keepdims=True) / x2_sum
    lad_res = ladder - lad_mean - lad_slope * x_m[None, None, :]
    # Subtract slice mean across K rows -> cancels cal_probe[t, m] completely!
    R_rel = lad_res - lad_res.mean(axis=1, keepdims=True)  # [T, K, 12]

    # Calibration-corrected slopes (initial)
    Y_corr0 = ladder - reference[:, None, :]
    beta0 = np.sum(Y_corr0 * x_m[None, None, :], axis=2) / x2_sum  # [T, K]
    # Relative beta within slice (cancels cal_slope[t] and ref slope noise!)
    beta_rel = beta0 - beta0.mean(axis=1, keepdims=True)

    logit_p = np.log(purity / (1.0 - purity))

    # Symmetrized affinity blocks [T, K, T, K]
    aff_sym = 0.5 * (affinity + affinity.T)
    aff_4d = aff_sym.reshape(T, K, T, K)

    # 3. Joint Cross-Batch EM over W[T, K, K] (W[t, s, i] = P(row i of slice t belongs to block s))
    W = np.full((T, K, K), 1.0 / K, dtype=float)
    W[0] = np.eye(K, dtype=float)

    # Precompute somatic initial register Z_reg [K, L]
    eps_t = np.full((T, L), 0.012, dtype=float)

    for it in range(6):
        # --- M-step ---
        # Block logit purity
        w_sum_s = W.sum(axis=(0, 2)) + 1e-9  # [K]
        lf_block = np.einsum("tsi,ti->s", W, logit_p) / w_sum_s
        # Block relative beta
        b_block = np.einsum("tsi,ti->s", W, beta_rel) / w_sum_s
        # Block relative dosage pattern D_rel [K, 12]
        D_rel = np.einsum("tsi,tim->sm", W, R_rel) / w_sum_s[:, None]

        # Estimate somatic CCF Z[K, L] weighted across all slices
        # Expected alt = depth * (0.5 * F * Z * (1 - 2*eps) + eps)
        alt_adj = np.maximum(0.0, alt - eps_t[:, None, :] * depth)
        eff_dep = depth * (0.5 * purity[:, :, None] * np.maximum(0.5, 1.0 - 2.0 * eps_t[:, None, :]))
        num_z = np.einsum("tsi,til->sl", W, alt_adj) + 0.15
        den_z = np.einsum("tsi,til->sl", W, eff_dep) + 0.60
        Z_hat = np.clip(num_z / den_z, 0.0, 1.0)

        # Estimate batch-locus error rate eps_t[t, l] from low-Z blocks
        if it >= 1:
            low_z = (Z_hat < 0.12).astype(float)  # [K, L]
            w_low = np.einsum("tsi,sl->til", W, low_z)
            err_alt = np.sum(w_low * alt, axis=1) + 0.25
            err_dep = np.sum(w_low * depth, axis=1) + 25.0
            eps_t = np.clip(err_alt / err_dep, 0.002, 0.12)

        # Estimate per-batch date offsets delta_day[B]
        reg_day = day[0]  # [K]
        delta_day = np.zeros(B, dtype=float)
        for b in range(B):
            b_day = day[b + 1]
            diffs = []
            wts = []
            for s in range(K):
                if not np.isfinite(reg_day[s]):
                    continue
                for i in range(K):
                    if np.isfinite(b_day[i]):
                        diffs.append(b_day[i] - reg_day[s])
                        wts.append(W[b + 1, s, i])
            if diffs:
                diffs_arr = np.array(diffs)
                wts_arr = np.array(wts)
                # Weighted median for robustness to outliers/wrong initial W
                order = np.argsort(diffs_arr)
                cdf = np.cumsum(wts_arr[order])
                med_idx = int(np.searchsorted(cdf, 0.5 * cdf[-1]))
                delta_day[b] = float(diffs_arr[order[min(med_idx, len(order) - 1)]])

        # Adaptive variance estimates for dosage & beta & purity
        res_d = R_rel[:, None, :, :] - D_rel[None, :, None, :]  # [T, K, K, 12]
        var_d = float(np.clip(np.sum(W[:, :, :, None] * (res_d ** 2)) / (T * K * 12.0), 0.025, 0.50))

        # --- E-step ---
        W_new = W.copy()
        for b in range(B):
            t = b + 1
            # Leave-one-slice-out Z_loo [K, L]
            num_loo = num_z - np.einsum("si,il->sl", W[t], alt_adj[t])
            den_loo = den_z - np.einsum("si,il->sl", W[t], eff_dep[t])
            Z_loo = np.clip(num_loo / np.maximum(den_loo, 0.3), 0.0, 1.0)

            # 1. Somatic log-likelihood [K, K] (s, i)
            mu_alt = 0.5 * purity[t][None, :, None] * Z_loo[:, None, :]  # [K, K, L]
            e_b = eps_t[t][None, None, :]
            p_alt = mu_alt * (1.0 - e_b) + (1.0 - mu_alt) * e_b
            ll_som = _bb_loglik(alt[t][None, :, :], depth[t][None, :, :], p_alt, kappa=50.0).sum(axis=2)

            # 2. Accession affinity score (register + cross-batch)
            # Direct register affinity [K, K] (s, i)
            aff_reg = aff_4d[0, :, t, :]  # [K, K]
            # Cross-batch affinity from other slices t' != t
            aff_x = np.zeros((K, K), dtype=float)
            for tp in range(1, T):
                if tp == t:
                    continue
                aff_x += W[tp] @ aff_4d[tp, :, t, :]
            # Normalize affinity magnitude cleanly and cap to stay robust to swaps
            if aff_reg.max() > 1e-6 or aff_x.max() > 1e-6:
                # Per-row relative score
                aff_comb = 2.2 * aff_reg + 0.45 * aff_x / max(1, B - 1)
                # Robust soft-cap via tanh so a single swapped accession tag doesn't override 14 loci + dosage + date
                ll_aff = 4.2 * np.tanh(aff_comb / 1.8)
            else:
                ll_aff = np.zeros((K, K), dtype=float)

            # 3. Date log-likelihood (Student-t with df=3, scale=2.5 days)
            ll_day = np.zeros((K, K), dtype=float)
            b_day = day[t]
            for s in range(K):
                if not np.isfinite(reg_day[s]):
                    continue
                for i in range(K):
                    if np.isfinite(b_day[i]):
                        err = (b_day[i] - delta_day[b] - reg_day[s]) / 2.5
                        ll_day[s, i] = -2.0 * math.log1p((err * err) / 3.0)

            # 4. QC dosage pattern + beta + purity (leave-one-slice-out)
            w_loo_s = np.maximum(w_sum_s - W[t].sum(axis=1), 1e-6)
            D_loo = (D_rel * w_sum_s[:, None] - W[t] @ R_rel[t]) / w_loo_s[:, None]
            # Empirical Bayes shrinkage of D_loo
            D_loo *= 0.85
            diff_d = R_rel[t][None, :, :] - D_loo[:, None, :]  # [K, K, 12]
            ll_dos = -0.5 * np.sum(diff_d ** 2, axis=2) / (var_d + 0.03)

            b_loo = (b_block * w_sum_s - W[t] @ beta_rel[t]) / w_loo_s
            ll_beta = -0.5 * ((beta_rel[t][None, :] - b_loo[:, None]) ** 2) / 0.06

            lf_loo = (lf_block * w_sum_s - W[t] @ logit_p[t]) / w_loo_s
            ll_pur = -0.5 * ((logit_p[t][None, :] - lf_loo[:, None]) ** 2) / 0.14

            ll_tot = ll_som + ll_aff + ll_day + ll_dos + ll_beta + ll_pur
            W_new[t] = _exact_perm_marginals(ll_tot)

        W = 0.25 * W + 0.75 * W_new

    P = W[1:]  # [B, K, K]
    # Re-normalize strictly
    P = np.clip(P, 0.0, 1.0)
    for b in range(B):
        for _ in range(3):
            P[b] /= P[b].sum(axis=1, keepdims=True)
            P[b] /= P[b].sum(axis=0, keepdims=True)

    # 4. Joint QC & Purity posterior estimation for H[b, i, j]
    # Re-estimate block dosage D_rel [K, 12] from final P
    w_sum_s = W.sum(axis=(0, 2)) + 1e-9
    D_rel = np.einsum("tsi,tim->sm", W, R_rel) / w_sum_s[:, None]
    D_rel *= (T / (T + 1.0))  # mild shrinkage

    # Denoise calibration cal_hat[T, 12]:
    # Notice reference[t, m] = cal[t, m] + eps_ref[t, m]
    # And within slice t, mean_i(ladder[t, i, m] - alpha_i - beta_i*x_m) = mean_s(d_ctrl[s,m]) + cal_probe_res[t, m] + mean_i(eps_lad)
    # Remove estimated D_rel[s, m] from ladder first
    D_aliq = np.einsum("tsi,sm->tim", W, D_rel)  # [T, K, 12]
    Y_clean = ladder - reference[:, None, :] - D_aliq

    # Estimate aliquot alpha & beta from Y_clean
    alpha_raw = Y_clean.mean(axis=2)  # [T, K]
    beta_raw = np.sum(Y_clean * x_m[None, None, :], axis=2) / x2_sum  # [T, K]

    # Block-level shrinkage for beta (and mild for alpha)
    beta_blk = np.einsum("tsi,ti->s", W, beta_raw) / w_sum_s
    alpha_blk = np.einsum("tsi,ti->s", W, alpha_raw) / w_sum_s
    beta_prior = np.einsum("tsi,s->ti", W, beta_blk)
    alpha_prior = np.einsum("tsi,s->ti", W, alpha_blk)

    # Variance of OLS slope from 12 probes ~ sigma^2 / x2_sum ≈ 0.08 / 4.72 ≈ 0.017 + ref_slope_var
    beta_hat = 0.72 * beta_raw + 0.28 * beta_prior
    alpha_hat = 0.88 * alpha_raw + 0.12 * alpha_prior

    # Target yield prediction from ladder + recovery, refined with bulk
    x_target = (length_bp - 150.0) / 70.0  # [B, 2]
    A_lad_base = alpha_hat[1:, :, None] + beta_hat[1:, :, None] * x_target[:, None, :]  # [B, K, 2]

    # Refine recovery r_hat[b, j] using batch-wide bulk residuals when bulk is available
    r_hat = recovery.copy()
    r_var = np.full((B, 2), 0.18 ** 2, dtype=float)
    for b in range(B):
        for j in range(2):
            valid = np.isfinite(bulk[b, :, j])
            n_v = int(valid.sum())
            if n_v > 0:
                diff = bulk[b, valid, j] - A_lad_base[b, valid, j]
                # Variance of diff per sample ~ sigma_bulk^2 + sigma_eta^2 + var_lad_base ~ 0.25 + 0.04 + 0.03 = 0.32
                # Wait: reference gain error is shared across the batch! So diff estimates r_true - ref_gain_err!
                # That ACTUALLY cancels ref_gain_err in A_lad_base + r_hat!!
                prec_rec = 1.0 / (0.18 ** 2)
                prec_bulk_mean = n_v / 0.34
                r_hat[b, j] = (prec_rec * recovery[b, j] + prec_bulk_mean * float(diff.mean())) / (prec_rec + prec_bulk_mean)
                r_var[b, j] = 1.0 / (prec_rec + prec_bulk_mean)

    A_lad = A_lad_base + r_hat[:, None, :]
    # Posterior variance of A_lad (including eta_target ~ 0.20, ladder/ref residual ~ 0.15)
    var_A_lad = 0.22 ** 2 + 0.18 ** 2 + r_var[:, None, :]  # ~ 0.095-0.11

    # Combine A_lad with individual bulk[b, i, j] when finite
    var_bulk = 0.48 ** 2
    A_mean = A_lad.copy()
    A_var = np.broadcast_to(var_A_lad, (B, K, 2)).copy()
    finite_bulk = np.isfinite(bulk)
    if np.any(finite_bulk):
        prec_l = 1.0 / A_var[finite_bulk]
        prec_b = 1.0 / var_bulk
        A_mean[finite_bulk] = (prec_l * A_lad[finite_bulk] + prec_b * bulk[finite_bulk]) / (prec_l + prec_b)
        A_var[finite_bulk] = 1.0 / (prec_l + prec_b)

    # Purity posterior F_hat[b, i] combining observed purity, block mean cellularity, and clonal somatic VAF
    # Re-estimate Z_final
    alt_adj = np.maximum(0.0, alt - eps_t[:, None, :] * depth)
    eff_dep = depth * (0.5 * purity[:, :, None] * np.maximum(0.5, 1.0 - 2.0 * eps_t[:, None, :]))
    Z_final = np.clip((np.einsum("tsi,til->sl", W, alt_adj) + 0.15) / (np.einsum("tsi,til->sl", W, eff_dep) + 0.60), 0.0, 1.0)

    f_blk = np.einsum("tsi,ti->s", W, purity) / w_sum_s
    F_hat = np.zeros((B, K), dtype=float)
    log2_F_var = np.zeros((B, K), dtype=float)
    for b in range(B):
        t = b + 1
        for i in range(K):
            # Prior from block mean purity
            f_pr = float(np.dot(P[b, :, i], f_blk))
            prec_obs = 1.0 / (0.045 ** 2)
            prec_pr = 1.0 / (0.075 ** 2)
            num_f = prec_obs * purity[t, i] + prec_pr * f_pr
            den_f = prec_obs + prec_pr

            # Clonal somatic VAF evidence (loci where expected Z for this aliquot > 0.70)
            z_aliq = P[b, :, i] @ Z_final  # [L]
            mask = (z_aliq > 0.70) & (depth[t, i] >= 10)
            if np.any(mask):
                d_m = depth[t, i, mask]
                a_m = alt[t, i, mask]
                z_m = z_aliq[mask]
                e_m = eps_t[t, mask]
                f_vaf = np.clip(2.0 * np.maximum(0.0, a_m - e_m * d_m) / (d_m * z_m * (1.0 - 2.0 * e_m)), 0.03, 0.98)
                # Weight by depth (variance of 2*a/(d*z) ~ 4*p*(1-p)/(d*z^2) + Z uncertainty)
                v_vaf = (4.0 * 0.20 / (d_m * (z_m ** 2))) + 0.06 ** 2
                w_vaf = 1.0 / v_vaf
                num_f += float(np.sum(w_vaf * f_vaf))
                den_f += float(np.sum(w_vaf))

            f_est = float(np.clip(num_f / den_f, 0.04, 0.97))
            f_var = 1.0 / den_f
            F_hat[b, i] = f_est
            log2_F_var[b, i] = f_var / ((f_est * math.log(2.0)) ** 2)

    H_mean = A_mean + np.log2(F_hat[:, :, None])
    H_sd = np.sqrt(np.maximum(A_var + log2_F_var[:, :, None], 1e-4))

    Q = np.zeros((B, K, 2), dtype=float)
    for b in range(B):
        for i in range(K):
            for j in range(2):
                c = prim_call[b, i, j]
                if c in ("POS", "VUS"):
                    Q[b, i, j] = float(_norm_cdf((H_mean[b, i, j] - 5.5) / H_sd[b, i, j]))
                elif c == "NEG":
                    Q[b, i, j] = float(_norm_cdf((H_mean[b, i, j] - 6.0) / H_sd[b, i, j]))
                else:
                    Q[b, i, j] = 0.0

    # 5. Decision-theoretic 1-to-1 release Y[B, K, 2]
    Y = np.full((B, K, 2), -1, dtype=int)
    for b in range(B):
        # Choose 1-to-1 assignment maximizing sum of P[b, s, i]
        row_ind, col_ind = linear_sum_assignment(-np.log(np.clip(P[b], 1e-12, 1.0)))
        for s, i in zip(row_ind, col_ind):
            p_si = float(P[b, s, i])
            for j in range(2):
                c = prim_call[b, i, j]
                if c == "NA" or prim_id[b, i, j] < 0:
                    continue
                q_ij = Q[b, i, j]
                # Selective withholding thresholds balancing miss vs false attribution & insufficient release
                p_min = 0.80 if c in ("POS", "VUS") else 0.83
                q_min = 0.56 if c in ("POS", "VUS") else 0.62
                if p_si >= p_min and q_ij >= q_min:
                    Y[b, s, j] = int(prim_id[b, i, j])

    return P, Y
