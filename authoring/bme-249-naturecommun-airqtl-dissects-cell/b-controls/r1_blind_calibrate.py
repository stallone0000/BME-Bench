"""Blind principled reference solver and control harness for Role B calibration (strictly from CONTRACT.md)."""
from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

TASK_DIR = Path("/data/shared/benchmarks/bme-bench/tasks/bme-249-naturecommun-airqtl-dissects-cell")
ENV_DIR = TASK_DIR / "environment"
TESTS_DIR = TASK_DIR / "tests"
CONTROLS_DIR = Path("/data/shared/benchmarks/bme-bench/authoring/bme-249-naturecommun-airqtl-dissects-cell/b-controls")
IMAGE = "bmebench-b-bme-249-naturecommun-airqtl-dissects-cell:verify"

KINSHIP_PREFIX = (ENV_DIR / "kinship.py").read_text().split("# --- extension ---")[0] + "# --- extension ---\n"
HERITABILITY_PREFIX = (ENV_DIR / "heritability.py").read_text().split("# --- extension ---")[0] + "# --- extension ---\n"


BLIND_REF_KINSHIP_EXT = r'''
import numpy as np
from scipy.optimize import linear_sum_assignment


def _quality_basis(q):
    """Smooth 6-column basis for continuous quality score."""
    q = np.asarray(q, dtype=np.float64)
    qs = np.clip(q, -5.0, 5.0)
    # Standardize within state
    mu = qs.mean()
    sd = qs.std()
    if sd < 1e-6:
        return np.zeros((len(q), 6), dtype=np.float64)
    z = (qs - mu) / sd
    cols = [
        z,
        z * z - 1.0,
        z * z * z - 3.0 * z,
        np.tanh(0.8 * z),
        np.sin(0.9 * z),
        np.cos(0.9 * z),
    ]
    B = np.column_stack(cols)
    # Orthogonalize via SVD for numerical stability
    u, s, _ = np.linalg.svd(B, full_matrices=False)
    keep = s > s[0] * 1e-6
    out = np.zeros_like(B)
    out[:, : int(keep.sum())] = u[:, keep] * np.sqrt(len(q))
    return out


def _robust_state_summarize(y_state, counts_state, q_state):
    """
    Robustly remove gene-specific smooth quality response and estimate per-library
    location and relative library noise variance in a single state.
    Uses chunked vectorized Huber IRLS to stay fast and low-memory.
    """
    m, n = y_state.shape
    d = len(counts_state)
    group_id = np.repeat(np.arange(d, dtype=np.int64), counts_state)
    starts = np.zeros(d + 1, dtype=np.int64)
    np.cumsum(counts_state, out=starts[1:])

    B = _quality_basis(q_state)  # (N, K)
    k_q = B.shape[1]

    # Step 0: Detect whole-cell burst outliers using standardized within-group deviations
    # Compute quick group medians across a subsample of genes (or all genes in chunks)
    med = np.empty((m, d), dtype=np.float64)
    for r in range(d):
        sl = slice(starts[r], starts[r + 1])
        med[:, r] = np.median(y_state[:, sl], axis=1)

    # Compute per-cell outlier score across genes
    cell_abs = np.zeros(n, dtype=np.float64)
    gene_mad = np.empty(m, dtype=np.float64)
    chunk = 512
    for s0 in range(0, m, chunk):
        s1 = min(m, s0 + chunk)
        resid0 = y_state[s0:s1].astype(np.float64) - med[s0:s1, group_id]
        mad = np.median(np.abs(resid0), axis=1) * 1.4826
        mad = np.maximum(mad, 0.15)
        gene_mad[s0:s1] = mad
        norm_abs = np.abs(resid0) / mad[:, None]
        # Fraction of genes exceeding 3.2 MAD in each cell
        cell_abs += (norm_abs > 3.2).sum(axis=0)
    cell_outlier_frac = cell_abs / max(m, 1)
    # Downweight cells with abnormally high fraction of >3.2 MAD genes (whole-cell bursts)
    # Baseline Gaussian tail P(|Z|>3.2) ~ 0.0014; burst cells have > 0.15
    cell_base_w = np.where(cell_outlier_frac > 0.12, 0.05, 1.0)
    # Never zero out all cells in tiny groups
    for r in range(d):
        sl = slice(starts[r], starts[r + 1])
        if cell_base_w[sl].sum() < 0.5:
            # Keep the cleanest cell(s)
            best = np.argmin(cell_outlier_frac[sl])
            cell_base_w[starts[r] + best] = 1.0

    # Group indicator matrix (D, N) for fast matrix-multiply aggregation
    G_ind = np.zeros((d, n), dtype=np.float64)
    G_ind[group_id, np.arange(n)] = 1.0

    z_loc = np.empty((m, d), dtype=np.float64)
    # Track per-library normalized squared residual sum for heteroscedasticity
    lib_var_accum = np.zeros(d, dtype=np.float64)
    lib_dof_accum = np.zeros(d, dtype=np.float64)
    gene_cell_var = np.empty(m, dtype=np.float64)

    # Vectorized chunked alternating Huber IRLS for (group location + smooth quality curve)
    ridge_q = 2.0 * np.eye(k_q, dtype=np.float64)
    for s0 in range(0, m, chunk):
        s1 = min(m, s0 + chunk)
        bs = s1 - s0
        yc = y_state[s0:s1].astype(np.float64)  # (bs, N)
        mu = med[s0:s1].copy()  # (bs, D)
        scale = gene_mad[s0:s1].copy()  # (bs,)
        w = np.broadcast_to(cell_base_w[None, :], (bs, n)).copy()
        theta = np.zeros((bs, k_q), dtype=np.float64)

        for it in range(3):
            # 1. Fit quality curve on within-group centered residuals: yc - mu[:, group_id]
            r_in = yc - mu[:, group_id]
            # Weighted normal equations per gene: (B^T diag(w_i) B + ridge) theta_i = B^T (w_i r_i)
            # Compute group-weighted mean of B per gene approximately using global weights
            # Even cleaner: project out group weighted mean from r_in and B using cell_base_w
            if it == 0:
                # Precompute group-centered B with base weights
                gw0 = G_ind @ cell_base_w  # (D,)
                B_gmean = (G_ind @ (B * cell_base_w[:, None])) / np.maximum(gw0[:, None], 1e-8)
                B_cent = B - B_gmean[group_id]  # (N, K)
            # Weighted cross terms per gene
            w_r = w * r_in  # (bs, N)
            rhs = w_r @ B_cent  # (bs, K)
            # Gram per gene: einsum('bn,nk,nl->bkl', w, B_cent, B_cent)
            # Fast outer product via reshaping
            BB = (B_cent[:, :, None] * B_cent[:, None, :]).reshape(n, k_q * k_q)
            gram_q = (w @ BB).reshape(bs, k_q, k_q) + ridge_q[None, :, :]
            theta = np.linalg.solve(gram_q, rhs[..., None])[..., 0]  # (bs, K)

            # 2. Subtract quality response and update Huber group means
            y_adj = yc - theta @ B.T  # (bs, N)
            w_sum = w @ G_ind.T  # (bs, D)
            mu = (w * y_adj) @ G_ind.T / np.maximum(w_sum, 1e-8)

            # 3. Update Huber weights & scale
            resid = y_adj - mu[:, group_id]
            if it < 2:
                mad_new = np.median(np.abs(resid), axis=1) * 1.4826
                scale = np.maximum(mad_new, 0.12)
                abs_u = np.abs(resid) / (1.345 * scale[:, None])
                w_huber = np.where(abs_u <= 1.0, 1.0, 1.0 / abs_u)
                # Stronger downweighting for extreme entrywise bursts (> 4.5 sigma)
                w_huber = np.where(abs_u > 3.5, 0.02 / abs_u, w_huber)
                w = w_huber * cell_base_w[None, :]

        z_loc[s0:s1] = mu
        # Robust per-gene cell variance and per-library relative variance
        y_adj = yc - theta @ B.T
        resid = y_adj - mu[:, group_id]
        # Clip extreme burst residuals before variance estimation
        clip_lim = 3.5 * scale[:, None]
        resid_c = np.clip(resid, -clip_lim, clip_lim)
        # Mask out burst cells
        clean_cell = (cell_base_w > 0.5).astype(np.float64)
        g_var = np.maximum((scale**2), 0.05)
        gene_cell_var[s0:s1] = g_var
        norm_sq = (resid_c**2) / g_var[:, None] * clean_cell[None, :]
        # Sum per library across chunk genes
        lib_var_accum += norm_sq.sum(axis=0) @ G_ind.T
        # Effective dof per library: (n_clean - 1) if n_clean >= 2 else 0
        n_clean = G_ind @ clean_cell
        lib_dof_accum += bs * np.maximum(n_clean - 1.0, 0.0)

    lib_rel_var = np.ones(d, dtype=np.float64)
    valid_lib = lib_dof_accum > 10.0
    lib_rel_var[valid_lib] = lib_var_accum[valid_lib] / lib_dof_accum[valid_lib]
    # Normalize median library relative variance to 1.0 and clip cleanly
    med_lv = float(np.median(lib_rel_var))
    if med_lv > 1e-6:
        lib_rel_var = lib_rel_var / med_lv
    lib_rel_var = np.clip(lib_rel_var, 0.35, 16.0)
    return z_loc, lib_rel_var, gene_cell_var


def _standardize_rows(mat):
    mu = mat.mean(axis=1, keepdims=True)
    c = mat - mu
    sd = np.sqrt(np.mean(c * c, axis=1, keepdims=True)) + 1e-8
    return c / sd


def _residualize_pcs(z_mat, n_pcs):
    """Remove top n_pcs column-space PCs from (M, D) matrix after row centering."""
    zc = z_mat - z_mat.mean(axis=1, keepdims=True)
    if n_pcs <= 0:
        return zc
    # Gram (D, D) eigendecomposition is fast when D <= 128
    gram = zc.T @ zc
    vals, vecs = np.linalg.eigh(gram)
    v = vecs[:, -n_pcs:]  # (D, n_pcs)
    return zc - (zc @ v) @ v.T


def _genotype_match_iteration(z0_pair, z1_pair, dosage, perm_curr):
    """
    Given paired state libraries (z0_pair[:, r], z1_pair[:, r]) for pair index r = 0..D-1,
    and current map perm_curr[r] = donor d, estimate cis-eQTLs (plus ancestry signal)
    and return updated permutation + fit score.
    """
    m, p, d = dosage.shape
    # Put paired expression in current donor order
    inv_perm = np.argsort(perm_curr)
    z0_d = z0_pair[:, inv_perm]
    z1_d = z1_pair[:, inv_perm]

    # Remove top 12 PCs across concatenated (2*M, D) to isolate clean cis-eQTLs
    z_both = np.vstack([z0_d, z1_d])
    z_both_res = _residualize_pcs(z_both, min(12, d // 4))
    r0 = z_both_res[:m]
    r1 = z_both_res[m:]

    # Also compute un-permuted residualized paired profiles for matching
    z_pair_both = np.vstack([z0_pair, z1_pair])
    z_pair_res = _residualize_pcs(z_pair_both, min(12, d // 4))
    p0 = z_pair_res[:m]
    p1 = z_pair_res[m:]

    # Standardize dosage per (gene, variant) across donors
    g = dosage.astype(np.float64)
    g_c = g - g.mean(axis=2, keepdims=True)
    g_ss = np.sum(g_c * g_c, axis=2)  # (M, P)
    valid_g = g_ss > 1e-4

    # Compute average and difference across states for sharper reversed/shared detection
    r_avg = 0.5 * (r0 + r1)
    r_dif = 0.5 * (r0 - r1)
    p_avg = 0.5 * (p0 + p1)
    p_dif = 0.5 * (p0 - p1)

    # Marginal slopes for avg and dif across all (M, P)
    b_avg = np.einsum("md,mpd->mp", r_avg, g_c) / np.where(valid_g, g_ss, 1.0)
    b_dif = np.einsum("md,mpd->mp", r_dif, g_c) / np.where(valid_g, g_ss, 1.0)
    b_avg = np.where(valid_g, b_avg, 0.0)
    b_dif = np.where(valid_g, b_dif, 0.0)

    # Compute marginal R^2 / t^2 for selecting best variant per gene
    v_avg = np.sum(r_avg * r_avg, axis=1) + 1e-8  # (M,)
    v_dif = np.sum(r_dif * r_dif, axis=1) + 1e-8  # (M,)
    r2_avg = (b_avg * b_avg * g_ss) / v_avg[:, None]
    r2_dif = (b_dif * b_dif * g_ss) / v_dif[:, None]

    # Pick strongest variant per gene for avg and dif separately
    j_avg = np.argmax(r2_avg, axis=1)
    j_dif = np.argmax(r2_dif, axis=1)
    idx_m = np.arange(m)
    top_r2_avg = r2_avg[idx_m, j_avg]
    top_r2_dif = r2_dif[idx_m, j_dif]

    # Select informative eQTL genes (top genes above moderate R^2 threshold)
    thr_avg = max(float(np.quantile(top_r2_avg, 0.72)), 4.5 / d)
    thr_dif = max(float(np.quantile(top_r2_dif, 0.72)), 4.5 / d)
    sel_avg = np.flatnonzero(top_r2_avg >= thr_avg)
    sel_dif = np.flatnonzero(top_r2_dif >= thr_dif)

    score = np.zeros((d, d), dtype=np.float64)
    total_fit = 0.0

    # Score[pair_r, donor_d] = -sum_i (obs[i, r] - pred[i, d])^2 / (2 * var_i)
    # Using inner-product expansion: 2 * obs^T pred - ||pred||^2 (obs norm is row constant!)
    if len(sel_avg) > 0:
        js = j_avg[sel_avg]
        gs = g_c[sel_avg, js, :]  # (K, D)
        bs = b_avg[sel_avg, js]  # (K,)
        pred = bs[:, None] * gs  # (K, D)
        obs = p_avg[sel_avg]  # (K, D)
        # Residual variance per selected gene
        resid_var = np.maximum(v_avg[sel_avg] / d * (1.0 - top_r2_avg[sel_avg]), 0.04)
        inv_v = 1.0 / resid_var  # (K,)
        score += (obs * inv_v[:, None]).T @ pred - 0.5 * np.sum((pred * pred) * inv_v[:, None], axis=0)[None, :]
        total_fit += float(np.sum(top_r2_avg[sel_avg]))

    if len(sel_dif) > 0:
        js = j_dif[sel_dif]
        gs = g_c[sel_dif, js, :]  # (K, D)
        bs = b_dif[sel_dif, js]  # (K,)
        pred = bs[:, None] * gs  # (K, D)
        obs = p_dif[sel_dif]  # (K, D)
        resid_var = np.maximum(v_dif[sel_dif] / d * (1.0 - top_r2_dif[sel_dif]), 0.02)
        inv_v = 1.0 / resid_var
        score += (obs * inv_v[:, None]).T @ pred - 0.5 * np.sum((pred * pred) * inv_v[:, None], axis=0)[None, :]
        total_fit += float(np.sum(top_r2_dif[sel_dif]))

    # Solve LAP: maximize score[pair_r, donor_d]
    row_ind, col_ind = linear_sum_assignment(-score)
    new_perm = np.empty(d, dtype=np.int64)
    new_perm[row_ind] = col_ind
    return new_perm, score, total_fit


def _reconcile_permutations(z0, z1, dosage, lib_var0, lib_var1):
    """
    Jointly reconcile donor permutations pi_0 and pi_1 using:
    1) High-SNR cross-state library pairing (state 0 <-> state 1)
    2) Two-branch iterative cis-eQTL anchoring (trying state 0 anchor and state 1 anchor)
    3) Individual state refinement combining cross-state + cis-eQTL likelihoods
    """
    m, _, d = dosage.shape
    ident = np.arange(d, dtype=np.int64)
    if m < 160:
        # Small shape / invariance probes
        return ident, ident

    # Step 1: Cross-state matching (state 0 slot r0 <-> state 1 slot r1)
    # Remove top shared expression PCs within each state so strong ancestry clusters
    # don't drown out unique donor-specific persistent variation u_donor!
    z0_res = _residualize_pcs(z0, min(10, d // 6))
    z1_res = _residualize_pcs(z1, min(10, d // 6))
    z0_s = _standardize_rows(z0_res)
    z1_s = _standardize_rows(z1_res)
    c01 = (z0_s.T @ z1_s) / m  # (D, D)
    # Also blend mild raw standardized correlation so ancestry cluster matching helps
    c01_raw = (_standardize_rows(z0).T @ _standardize_rows(z1)) / m
    c01_tot = c01 + 0.15 * c01_raw
    r_ind, c_ind = linear_sum_assignment(-c01_tot)
    p1_for_0 = np.empty(d, dtype=np.int64)
    p1_for_0[r_ind] = c_ind  # state-0 slot r0 pairs with state-1 slot p1_for_0[r0]

    # Paired arrays indexed by r0 = 0..D-1
    z0_pair = z0
    z1_pair = z1[:, p1_for_0]

    # Step 2: Try anchoring from state 0 labels AND from state 1 labels
    init_a = ident.copy()        # pair r0 initially labeled as donor r0
    init_b = p1_for_0.copy()     # pair r0 initially labeled as donor p1_for_0[r0]

    best_perm = ident.copy()
    best_fit = -1.0
    best_score = None

    for init_perm in (init_a, init_b):
        perm = init_perm.copy()
        fit_val = -1.0
        sc_mat = None
        for _ in range(7):
            new_perm, sc_mat, fit_val = _genotype_match_iteration(z0_pair, z1_pair, dosage, perm)
            if np.array_equal(new_perm, perm):
                break
            perm = new_perm
        # Evaluate final fit on converged perm
        _, sc_mat, fit_val = _genotype_match_iteration(z0_pair, z1_pair, dosage, perm)
        if fit_val > best_fit:
            best_fit = fit_val
            best_perm = perm.copy()
            best_score = sc_mat

    # Step 3: Individual refinement for state 0 and state 1 in case 1-2 cross-state pairs were noisy
    # Map converged paired donor assignment back to each state's slots
    pi0 = best_perm.copy()  # slot r0 -> donor pi0[r0]
    pi1 = np.empty(d, dtype=np.int64)
    pi1[p1_for_0] = best_perm  # slot r1 -> donor pi1[r1]

    # One final coupled refinement per state using cis-eQTLs + cross-state match
    inv0 = np.argsort(pi0)
    inv1 = np.argsort(pi1)
    z0_d = z0[:, inv0]
    z1_d = z1[:, inv1]

    # Re-estimate per-state cis-eQTLs on aligned data
    z_both_res = _residualize_pcs(np.vstack([z0_d, z1_d]), min(12, d // 4))
    r0_d, r1_d = z_both_res[:m], z_both_res[m:]
    p0_res = _residualize_pcs(z0, min(12, d // 4))
    p1_res = _residualize_pcs(z1, min(12, d // 4))

    g = dosage.astype(np.float64)
    g_c = g - g.mean(axis=2, keepdims=True)
    g_ss = np.sum(g_c * g_c, axis=2)
    valid_g = g_ss > 1e-4
    idx_m = np.arange(m)

    for state_idx, (r_d, p_s, z_other_d, z_self_s) in enumerate(
        [(r0_d, p0_res, z1_d, z0), (r1_d, p1_res, z0_d, z1)]
    ):
        b_s = np.einsum("md,mpd->mp", r_d, g_c) / np.where(valid_g, g_ss, 1.0)
        b_s = np.where(valid_g, b_s, 0.0)
        v_s = np.sum(r_d * r_d, axis=1) + 1e-8
        r2_s = (b_s * b_s * g_ss) / v_s[:, None]
        j_s = np.argmax(r2_s, axis=1)
        top_r2 = r2_s[idx_m, j_s]
        sel = np.flatnonzero(top_r2 >= max(float(np.quantile(top_r2, 0.72)), 5.0 / d))

        sc = np.zeros((d, d), dtype=np.float64)
        if len(sel) > 0:
            js = j_s[sel]
            gs = g_c[sel, js, :]
            pred = b_s[sel, js][:, None] * gs
            obs = p_s[sel]
            rv = np.maximum(v_s[sel] / d * (1.0 - top_r2[sel]), 0.05)
            inv_v = 1.0 / rv
            sc += (obs * inv_v[:, None]).T @ pred - 0.5 * np.sum((pred * pred) * inv_v[:, None], axis=0)[None, :]

        # Add cross-state log-likelihood against the OTHER state (already aligned to donor d!)
        # Use residualized standardized correlation so ancestry clusters don't swamp donor identity
        zs_norm = _standardize_rows(_residualize_pcs(z_self_s, min(10, d // 6)))
        zo_norm = _standardize_rows(_residualize_pcs(z_other_d, min(10, d // 6)))
        sc += 0.35 * (zs_norm.T @ zo_norm)

        ri, ci = linear_sum_assignment(-sc)
        pi_new = np.empty(d, dtype=np.int64)
        pi_new[ri] = ci
        if state_idx == 0:
            pi0 = pi_new
        else:
            pi1 = pi_new

    return pi0, pi1


def prepare(y, dosage, counts, quality):
    m, p, d = dosage.shape
    h = 2 * d
    counts = np.asarray(counts, dtype=np.int64)
    quality = np.asarray(quality, dtype=np.float64)

    n0 = int(counts[:d].sum())
    y0 = y[:, :n0]
    y1 = y[:, n0:]
    q0 = quality[:n0]
    q1 = quality[n0:]

    # 1. Robust smooth quality adjustment + per-library location and noise scale
    z0_slot, lv0_slot, gcv0 = _robust_state_summarize(y0, counts[:d], q0)
    z1_slot, lv1_slot, gcv1 = _robust_state_summarize(y1, counts[d:], q1)

    # 2. Joint donor permutation reconciliation
    pi0, pi1 = _reconcile_permutations(z0_slot, z1_slot, dosage, lv0_slot, lv1_slot)

    # Reorder into true genotype donor order: inv_pi[d] = slot r holding donor d
    inv0 = np.argsort(pi0)
    inv1 = np.argsort(pi1)

    z = np.empty((m, h), dtype=np.float64)
    z[:, :d] = z0_slot[:, inv0]
    z[:, d:] = z1_slot[:, inv1]
    z = np.clip(z, -99.0, 99.0)

    counts_true = np.empty(h, dtype=np.float64)
    counts_true[:d] = counts[:d][inv0]
    counts_true[d:] = counts[d:][inv1]

    lv_true = np.empty(h, dtype=np.float64)
    lv_true[:d] = lv0_slot[inv0]
    lv_true[d:] = lv1_slot[inv1]

    # 3. Shared nuisance covariates c (H, 20)
    # Include log true cell counts (shared + state-differential) and top expression PCs
    c = np.zeros((h, 20), dtype=np.float64)
    lc0 = np.log(counts_true[:d])
    lc0 = (lc0 - lc0.mean()) / (lc0.std() + 1e-8)
    lc1 = np.log(counts_true[d:])
    lc1 = (lc1 - lc1.mean()) / (lc1.std() + 1e-8)
    c[:d, 0] = lc0
    c[d:, 1] = lc1

    # Center each state separately before extracting broad expression programs
    zc = z.copy()
    zc[:, :d] -= zc[:, :d].mean(axis=1, keepdims=True)
    zc[:, d:] -= zc[:, d:].mean(axis=1, keepdims=True)

    # Project out depth columns before PCA so PCs capture orthogonal programs (ancestry + bio)
    dep = c[:, :2]
    q_dep, _ = np.linalg.qr(dep)
    zc_p = zc - (zc @ q_dep) @ q_dep.T

    # Top PCs of zc_p (H, H) Gram
    n_pcs = min(14, max(2, d // 8))
    if m >= 160:
        n_pcs = min(14, d // 4)
    gram_h = zc_p.T @ zc_p
    eigvals, eigvecs = np.linalg.eigh(gram_h)
    top_v = eigvecs[:, -n_pcs:][:, ::-1]  # (H, n_pcs)
    # Scale to O(1)
    top_v = top_v * np.sqrt(h)
    c[:, 2 : 2 + n_pcs] = np.clip(top_v, -99.0, 99.0)

    # 4. Working covariance k (H, H) in nominal cell noise units
    # Residualize z on [state intercepts, c]
    nuis = np.column_stack([np.repeat(np.eye(2), d, axis=0), c[:, : 2 + n_pcs]])
    u_n, s_n, _ = np.linalg.svd(nuis, full_matrices=False)
    u_n = u_n[:, s_n > s_n[0] * 1e-9]
    z_res = z - (z @ u_n) @ u_n.T

    # Scale factor: median per-gene cell variance across states
    sigma2_cell_med = float(np.median(0.5 * (gcv0 + gcv1)))
    sigma2_cell_med = max(sigma2_cell_med, 0.05)

    # Estimate persistent donor variance & state-specific donor variance from residuals
    r0 = z_res[:, :d]
    r1 = z_res[:, d:]
    dof_scale = h / max(h - u_n.shape[1], 1)
    cov_cross = float(np.mean(r0 * r1)) * dof_scale
    var_tot = float(0.5 * (np.mean(r0 * r0) + np.mean(r1 * r1))) * dof_scale
    mean_cell_var = float(np.mean(lv_true / counts_true)) * sigma2_cell_med

    sig2_donor = max(cov_cross, 0.02 * sigma2_cell_med)
    sig2_state = max(var_tot - sig2_donor - mean_cell_var, 0.02 * sigma2_cell_med)

    # Convert to nominal cell noise units (engine adds diag(1 / counts_input))
    d_rel = sig2_donor / sigma2_cell_med
    s_rel = sig2_state / sigma2_cell_med

    # Build K = d_rel * ([[1,1],[1,1]] kron I_D) + s_rel * I_H + diag(true_cell_var_rel - 1/counts_input)
    diag_adj = (lv_true / counts_true) - (1.0 / counts.astype(np.float64))
    k = np.zeros((h, h), dtype=np.float64)
    idx_d = np.arange(d)
    k[idx_d, idx_d] = d_rel + s_rel + diag_adj[:d]
    k[d + idx_d, d + idx_d] = d_rel + s_rel + diag_adj[d:]
    k[idx_d, d + idx_d] = d_rel
    k[d + idx_d, idx_d] = d_rel

    # Symmetrize and clamp eigenvalues strictly inside [1e-4, 45.0]
    k = 0.5 * (k + k.T)
    ev, evec = np.linalg.eigh(k)
    ev_c = np.clip(ev, 1e-4, 45.0)
    k = (evec * ev_c[None, :]) @ evec.T
    k = 0.5 * (k + k.T)

    return z, c, k
'''


BLIND_REF_HERITABILITY_EXT = r'''
import numpy as np
from scipy.special import logsumexp


def _build_pattern_templates(p):
    """
    Build structured 1-variant and 2-variant contrast templates for P variants across 2 states.
    4 classes per variant:
      0: shared       (1, 1)
      1: restricted_0 (1, 0)
      2: restricted_1 (0, 1)
      3: reversed     (1, -1)
    """
    # 1-variant templates: (4*P, 2*P)
    # Use unit-effect parameterization where theta directly equals beta_0 (or beta_1 for restricted_1)
    c1 = np.zeros((4 * p, 2 * p), dtype=np.float64)
    class1 = np.empty(4 * p, dtype=np.int64)
    for j in range(p):
        b = 4 * j
        c1[b + 0, j] = 1.0
        c1[b + 0, p + j] = 1.0
        class1[b + 0] = 0
        c1[b + 1, j] = 1.0
        c1[b + 1, p + j] = 0.0
        class1[b + 1] = 1
        c1[b + 2, j] = 0.0
        c1[b + 2, p + j] = 1.0
        class1[b + 2] = 2
        c1[b + 3, j] = 1.0
        c1[b + 3, p + j] = -1.0
        class1[b + 3] = 3

    # 2-variant pairs (j1 < j2): 15 * 16 = 240 models
    pairs = []
    for j1 in range(p):
        for j2 in range(j1 + 1, p):
            for k1 in range(4):
                for k2 in range(4):
                    pairs.append((4 * j1 + k1, 4 * j2 + k2, k1, k2))
    pairs = np.array(pairs, dtype=np.int64)
    return c1, class1, pairs


def infer(gram, cross, energy, df):
    gram = np.asarray(gram, dtype=np.float64)
    cross = np.asarray(cross, dtype=np.float64)
    energy = np.asarray(energy, dtype=np.float64)
    nu = float(np.asarray(df).item())
    nu = max(nu, 4.0)

    m, q = cross.shape
    p = q // 2
    c1, class1, pairs = _build_pattern_templates(p)
    n1 = c1.shape[0]      # 24
    n2 = pairs.shape[0]   # 240

    # Symmetrize gram and guard energy
    gram = 0.5 * (gram + gram.transpose(0, 2, 1))
    energy_safe = np.maximum(energy, 1e-12)
    sigma2_0 = energy_safe / nu  # (M,)

    # Prior effect variance tau^2 (effects in [0.2, 0.6] -> E[b^2] ~ 0.173)
    tau2 = 0.17
    lam = np.clip(sigma2_0 / tau2, 1e-4, 1e6)  # (M,)

    # Project Gram and cross onto all 24 single-variant contrast directions:
    # G_proj[m, a, b] = c1[a]^T gram[m] c1[b] -> (M, 24, 24)
    gc = np.einsum("mqr,ar->mqa", gram, c1)  # (M, 12, 24)
    G24 = np.einsum("aq,mqb->mab", c1, gc)   # (M, 24, 24)
    b24 = np.einsum("aq,mq->ma", c1, cross)  # (M, 24)

    # Prior probabilities over 0, 1, 2 active variants and 4 classes
    # Initial balanced prior matching contract description
    p_k = np.array([0.50, 0.38, 0.12], dtype=np.float64)
    p_cls = np.array([0.42, 0.21, 0.21, 0.16], dtype=np.float64)

    # Precompute 1-variant model quantities (M, 24)
    g11 = np.maximum(np.diagonal(G24, axis1=1, axis2=2), 0.0)  # (M, 24)
    a1 = g11 + lam[:, None]                                    # (M, 24)
    th1 = b24 / a1                                             # (M, 24)
    q1 = (b24 * b24) / a1                                      # (M, 24)
    # Mark zero-information directions so they don't get spurious BF
    valid1 = g11 > 1e-8
    frac1 = np.clip(q1 / energy_safe[:, None], 0.0, 1.0 - 1e-9)
    log_bf1 = np.where(
        valid1,
        0.5 * (np.log(lam[:, None]) - np.log(a1)) - 0.5 * nu * np.log1p(-frac1),
        -1e6,
    )

    # Precompute 2-variant model quantities (M, 240) via closed-form 2x2 solve
    idx_a = pairs[:, 0]
    idx_b = pairs[:, 1]
    k_a = pairs[:, 2]
    k_b = pairs[:, 3]

    d11 = g11[:, idx_a] + lam[:, None]      # (M, 240)
    d22 = g11[:, idx_b] + lam[:, None]      # (M, 240)
    d12 = G24[:, idx_a, idx_b]              # (M, 240)
    r1 = b24[:, idx_a]                      # (M, 240)
    r2 = b24[:, idx_b]                      # (M, 240)

    det2 = d11 * d22 - d12 * d12
    valid2 = (g11[:, idx_a] > 1e-8) & (g11[:, idx_b] > 1e-8) & (det2 > 1e-12 * d11 * d22)
    det_safe = np.where(valid2, det2, 1.0)

    t1 = np.where(valid2, (d22 * r1 - d12 * r2) / det_safe, 0.0)
    t2 = np.where(valid2, (d11 * r2 - d12 * r1) / det_safe, 0.0)
    q2 = np.where(valid2, r1 * t1 + r2 * t2, 0.0)
    frac2 = np.clip(q2 / energy_safe[:, None], 0.0, 1.0 - 1e-9)
    log_bf2 = np.where(
        valid2,
        0.5 * (2.0 * np.log(lam[:, None]) - np.log(det_safe)) - 0.5 * nu * np.log1p(-frac2),
        -1e6,
    )

    # Empirical Bayes refinement of (p_k, p_cls) over cohort (2 EM steps if M >= 128)
    n_em = 2 if m >= 128 else 0
    for em_step in range(n_em + 1):
        lp0 = np.full((m, 1), np.log(max(p_k[0], 1e-4)), dtype=np.float64)
        lp1 = np.log(max(p_k[1], 1e-4) / p) + np.log(np.maximum(p_cls[class1], 1e-4))[None, :] + log_bf1
        n_pairs_var = p * (p - 1) // 2
        lp2 = (
            np.log(max(p_k[2], 1e-4) / n_pairs_var)
            + np.log(np.maximum(p_cls[k_a], 1e-4))[None, :]
            + np.log(np.maximum(p_cls[k_b], 1e-4))[None, :]
            + log_bf2
        )

        all_lp = np.concatenate([lp0, lp1, lp2], axis=1)  # (M, 265)
        lse = logsumexp(all_lp, axis=1, keepdims=True)
        post = np.exp(all_lp - lse)

        if em_step < n_em:
            w0 = float(post[:, 0].mean())
            w1 = float(post[:, 1 : 1 + n1].sum(axis=1).mean())
            w2 = float(post[:, 1 + n1 :].sum(axis=1).mean())
            # Mild smoothing toward prior to prevent collapse
            p_k = np.clip(0.85 * np.array([w0, w1, w2]) + 0.15 * np.array([0.50, 0.38, 0.12]), 0.02, 0.90)
            p_k /= p_k.sum()

            cls_cnt = np.zeros(4, dtype=np.float64)
            p1_post = post[:, 1 : 1 + n1]
            p2_post = post[:, 1 + n1 :]
            for k_c in range(4):
                cls_cnt[k_c] = p1_post[:, class1 == k_c].sum() + p2_post[:, k_a == k_c].sum() + p2_post[:, k_b == k_c].sum()
            if cls_cnt.sum() > 1e-6:
                cls_hat = cls_cnt / cls_cnt.sum()
                p_cls = np.clip(0.85 * cls_hat + 0.15 * np.array([0.42, 0.21, 0.21, 0.16]), 0.03, 0.80)
                p_cls /= p_cls.sum()

    # Posterior mean beta in (M, 2*P)
    p1_post = post[:, 1 : 1 + n1]  # (M, 24)
    p2_post = post[:, 1 + n1 :]    # (M, 240)

    # Accumulate weights onto each of the 24 single-variant directions
    coef24 = p1_post * th1  # (M, 24)
    # Add contributions from 2-variant models via np.add.at on axis 1
    w2_t1 = p2_post * t1  # (M, 240)
    w2_t2 = p2_post * t2  # (M, 240)
    for k_idx in range(n2):
        coef24[:, idx_a[k_idx]] += w2_t1[:, k_idx]
        coef24[:, idx_b[k_idx]] += w2_t2[:, k_idx]

    beta_flat = coef24 @ c1  # (M, 2*P)
    beta = beta_flat.reshape(m, 2, p)
    beta = np.clip(beta, -1.5, 1.5)
    return beta
'''


def run_candidate(name: str, kinship_code: str, heritability_code: str, bridge_override: str | None = None):
    tmp = Path(tempfile.mkdtemp(prefix=f"bme249_ctrl_{name}_"))
    log_dir = tmp / "logs"
    ws_dir = tmp / "ws"
    log_dir.mkdir()
    ws_dir.mkdir()
    try:
        shutil.copyfile(ENV_DIR / "CONTRACT.md", ws_dir / "CONTRACT.md")
        shutil.copyfile(ENV_DIR / "smoke.py", ws_dir / "smoke.py")
        if bridge_override is not None:
            (ws_dir / "bridge.py").write_text(bridge_override)
        else:
            shutil.copyfile(ENV_DIR / "bridge.py", ws_dir / "bridge.py")
        (ws_dir / "kinship.py").write_text(kinship_code)
        (ws_dir / "heritability.py").write_text(heritability_code)

        cmd = [
            "docker", "run", "--rm", "--cpus=2", "--memory=4g",
            "-e", "OPENBLAS_NUM_THREADS=2",
            "-e", "OMP_NUM_THREADS=2",
            "-e", "MKL_NUM_THREADS=2",
            "-e", "TORCH_NUM_THREADS=2",
            "-v", f"{ws_dir}:/workspace:ro",
            "-v", f"{TESTS_DIR}:/tests:ro",
            "-v", f"{log_dir}:/logs/verifier",
            IMAGE,
            "bash", "/tests/test.sh",
        ]
        subprocess.run(cmd, check=True)
        res = json.loads((log_dir / "results.json").read_text())
        reward = float((log_dir / "reward.txt").read_text().strip())
        out_path = CONTROLS_DIR / f"r1_result_{name}.json"
        out_path.write_text(json.dumps(res, indent=2) + "\n")
        print(f"=== {name}: reward={reward:.1f} pass={res['counts']['pass']}/{res['counts']['total']} fail={res['counts']['fail']} ===")
        for c in res["cases"]:
            if c["family"] in ("accuracy_aggregate_gates", "resource_budget", "mathematical_invariances") or not c["pass"]:
                status = "PASS" if c["pass"] else "FAIL"
                print(f"  [{status}] {c['family']}/{c['name']}: {c['detail']}")
        return reward, res
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


if __name__ == "__main__":
    run_candidate(
        "blind_ref",
        KINSHIP_PREFIX + BLIND_REF_KINSHIP_EXT,
        HERITABILITY_PREFIX + BLIND_REF_HERITABILITY_EXT,
    )
