"""Wrong Control 4: Strong Competent Classical Baseline.
A genuinely competent, bug-free full solver using standard per-batch classical methods:
- Register-anchored somatic Binomial matching (per-batch, no cross-batch EM pooling of Z or batch error rates)
- Batch-offset-corrected date matching (Huber/Laplace)
- Direct register accession affinity
- Exact 120-permutation marginalization per batch
- Per-aliquot ladder - reference linear regression evaluated at length_bp + recovery, blended with bulk + log2(purity)
- Exact 5.5 (POS/VUS) and 6.0 (NEG) cutoffs with Hungarian 1-to-1 matching and reasonable link confidence gate (P >= 0.72)
Missing: cross-batch EM somatic pooling, batch-correlated error estimation, block control-locus dosage
extraction/removal, cross-batch affinity propagation, block shrinkage on purity & slope, bulk-informed
recovery/reference denoising, and uncertainty-calibrated Q-thresholding.
"""
from __future__ import annotations

import itertools
import math
import numpy as np
from scipy.optimize import linear_sum_assignment

_PERMS_CACHE = {}


def _get_perms(k: int) -> np.ndarray:
    if k not in _PERMS_CACHE:
        _PERMS_CACHE[k] = np.array(list(itertools.permutations(range(k))), dtype=int)
    return _PERMS_CACHE[k]


def _perm_marginals(ll: np.ndarray) -> np.ndarray:
    k = ll.shape[0]
    perms = _get_perms(k)
    s_idx = np.arange(k)[None, :]
    sc = ll[s_idx, perms].sum(axis=1)
    sc -= sc.max()
    w = np.exp(sc)
    w /= w.sum()
    P = np.zeros((k, k), dtype=float)
    for s in range(k):
        np.add.at(P[s], perms[:, s], w)
    return P


def reconcile_strong_baseline(case: dict):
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

    prim_id = np.full((B, K, 2), -1, dtype=int)
    prim_call = np.full((B, K, 2), "NA", dtype=object)
    for b in range(B):
        for j in range(2):
            for c in candidates.get(panels[b][j], []):
                if not c.get("family", False) and not c.get("planned", False):
                    r = int(c["row"])
                    prim_id[b, r, j] = int(c["id"])
                    prim_call[b, r, j] = str(c["call"])

    if K == 1:
        return np.ones((B, 1, 1)), np.where(prim_call == "NA", -1, prim_id)

    # Register somatic CCF estimate (from slice 0 only!)
    eps0 = 0.01
    z_reg = np.clip(
        (np.maximum(0.0, alt[0] - eps0 * depth[0]) + 0.25)
        / (depth[0] * 0.5 * purity[0][:, None] + 1.0),
        0.0, 1.0,
    )

    ladder = np.asarray(qc["ladder"], dtype=float)
    reference = np.asarray(qc["reference"], dtype=float)
    length_bp = np.asarray(qc["length_bp"], dtype=float)
    recovery = np.asarray(qc["recovery"], dtype=float)
    bulk = np.asarray(qc["bulk"], dtype=float)

    L_m = 80.0 + 140.0 * np.arange(12, dtype=float) / 11.0
    x_m = (L_m - 150.0) / 70.0
    x2_sum = float(np.sum(x_m ** 2))

    # Calibrated ladder = ladder - reference
    Y_corr = ladder - reference[:, None, :]
    alpha_ols = Y_corr.mean(axis=2)  # [T, K]
    beta_ols = np.sum(Y_corr * x_m[None, None, :], axis=2) / x2_sum  # [T, K]
    lad_res = Y_corr - alpha_ols[:, :, None] - beta_ols[:, :, None] * x_m[None, None, :]
    R_rel = lad_res - lad_res.mean(axis=1, keepdims=True)

    P = np.zeros((B, K, K), dtype=float)
    Y = np.full((B, K, 2), -1, dtype=int)
    aff_sym = 0.5 * (affinity + affinity.T)

    for b in range(B):
        t = b + 1
        # 1. Somatic Binomial log-lik against register Z_reg (temperature-damped slightly for overdispersion)
        mu_alt = 0.5 * purity[t][None, :, None] * z_reg[:, None, :]
        p_alt = np.clip(mu_alt * (1.0 - eps0) + (1.0 - mu_alt) * eps0, 1e-4, 1.0 - 1e-4)
        a_t = alt[t][None, :, :]
        d_t = depth[t][None, :, :]
        ll_som = 0.65 * np.sum(
            np.where(d_t > 0, a_t * np.log(p_alt) + (d_t - a_t) * np.log(1.0 - p_alt), 0.0),
            axis=2,
        )

        # 2. Direct register accession affinity
        aff_reg = aff_sym[:K, t * K : (t + 1) * K]
        ll_aff = 2.5 * np.tanh(aff_reg / 1.2) if aff_reg.max() > 1e-6 else np.zeros((K, K))

        # 3. Estimate batch date offset using initial somatic+aff matching
        P_init = _perm_marginals(ll_som + ll_aff)
        diffs, wts = [], []
        for s in range(K):
            if not np.isfinite(day[0, s]):
                continue
            for i in range(K):
                if np.isfinite(day[t, i]):
                    diffs.append(day[t, i] - day[0, s])
                    wts.append(P_init[s, i])
        delta = 0.0
        if diffs:
            da = np.array(diffs)
            wa = np.array(wts)
            ord_idx = np.argsort(da)
            cdf = np.cumsum(wa[ord_idx])
            delta = float(da[ord_idx[min(int(np.searchsorted(cdf, 0.5 * cdf[-1])), len(ord_idx) - 1)]])

        ll_day = np.zeros((K, K), dtype=float)
        for s in range(K):
            if not np.isfinite(day[0, s]):
                continue
            for i in range(K):
                if np.isfinite(day[t, i]):
                    err = (day[t, i] - delta - day[0, s]) / 3.0
                    ll_day[s, i] = -1.8 * math.log1p((err * err) / 3.0)

        # 4. Register-anchored dosage, purity & degradation similarity (no cross-batch EM!)
        diff_d = R_rel[t][None, :, :] - R_rel[0][:, None, :]
        ll_dos = -0.5 * np.sum(diff_d ** 2, axis=2) / 0.25
        ll_pur = -0.5 * ((purity[t][None, :] - purity[0][:, None]) ** 2) / (0.12 ** 2)
        ll_beta = -0.5 * ((beta_ols[t][None, :] - beta_ols[0][:, None]) ** 2) / (0.40 ** 2)

        P[b] = _perm_marginals(ll_som + ll_aff + ll_day + ll_dos + ll_pur + ll_beta)

        # Release decision: Hungarian assignment, P >= 0.78, point estimate H_hat >= 5.5 / 6.0
        ri, ci = linear_sum_assignment(-np.log(np.clip(P[b], 1e-12, 1.0)))
        for s, i in zip(ri, ci):
            if P[b, s, i] < 0.78:
                continue
            for j in range(2):
                c = prim_call[b, i, j]
                if c == "NA" or prim_id[b, i, j] < 0:
                    continue
                x_t = (length_bp[b, j] - 150.0) / 70.0
                a_lad = float(alpha_ols[t, i] + beta_ols[t, i] * x_t + recovery[b, j])
                if np.isfinite(bulk[b, i, j]):
                    a_est = 0.72 * a_lad + 0.28 * float(bulk[b, i, j])
                else:
                    a_est = a_lad
                h_est = a_est + float(np.log2(purity[t, i]))
                thresh = 5.5 if c in ("POS", "VUS") else 6.0
                if h_est >= thresh:
                    Y[b, s, j] = int(prim_id[b, i, j])

    return P, Y
