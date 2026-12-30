"""Run blind reference sanity check + 6 independent wrong controls against frozen tests/."""
from __future__ import annotations

import json
import shutil
import subprocess
import tempfile
from pathlib import Path

from r1_blind_calibrate import (
    BLIND_REF_HERITABILITY_EXT,
    BLIND_REF_KINSHIP_EXT,
    CONTROLS_DIR,
    ENV_DIR,
    HERITABILITY_PREFIX,
    IMAGE,
    KINSHIP_PREFIX,
    TESTS_DIR,
    run_candidate,
)

# ---------------------------------------------------------------------------
# Control 1: nop (untouched starter)
# ---------------------------------------------------------------------------
NOP_KINSHIP = (ENV_DIR / "kinship.py").read_text()
NOP_HERITABILITY = (ENV_DIR / "heritability.py").read_text()

# ---------------------------------------------------------------------------
# Control 2: standalone_bypass (modifies bridge.py to skip protected kernels)
# ---------------------------------------------------------------------------
BYPASS_BRIDGE = (ENV_DIR / "bridge.py").read_text().replace(
    "lam,u = core('kinship')['eigen'](k,counts,tol=0)\n    a = (u*counts).T\n    w = core('heritability')['prod'](np.diag(counts.astype(float)),a,a,lam/(1+lam))",
    "w = np.linalg.inv(k + np.diag(1.0 / counts.astype(float)))",
)

# ---------------------------------------------------------------------------
# Control 3: decoupled_static (no alignment, no quality, identity k, zero c, ridge infer)
# ---------------------------------------------------------------------------
DECOUPLED_KINSHIP_EXT = r'''
import numpy as np

def prepare(y, dosage, counts, quality):
    m, p, d = dosage.shape
    h = 2 * d
    counts = np.asarray(counts, dtype=np.int64)
    z = np.empty((m, h), dtype=np.float64)
    pos = 0
    for idx, cnt in enumerate(counts):
        c_int = int(cnt)
        z[:, idx] = y[:, pos:pos + c_int].mean(axis=1, dtype=np.float64)
        pos += c_int
    z = np.clip(z, -99.0, 99.0)
    c = np.zeros((h, 20), dtype=np.float64)
    k = np.eye(h, dtype=np.float64) * 0.5
    return z, c, k
'''

DECOUPLED_HERITABILITY_EXT = r'''
import numpy as np

def infer(gram, cross, energy, df):
    gram = np.asarray(gram, dtype=np.float64)
    cross = np.asarray(cross, dtype=np.float64)
    m, q = cross.shape
    p = q // 2
    eye = np.eye(q, dtype=np.float64)[None, :, :]
    beta_flat = np.linalg.solve(gram + 12.0 * eye, cross[..., None])[..., 0]
    return np.clip(beta_flat.reshape(m, 2, p), -1.5, 1.5)
'''

# ---------------------------------------------------------------------------
# Control 4: strong_competent_indep_align_bic
# Genuine competent classical pipeline:
#   - Robust Huber + cubic quality adjustment
#   - INDEPENDENT per-state cis-eQTL Hungarian donor alignment (no cross-state coupling!)
#   - PCA nuisance covariates + homoscedastic donor-block covariance k
#   - Forward-stepwise BIC joint OLS/ridge in infer
# ---------------------------------------------------------------------------
STRONG_INDEP_KINSHIP_EXT = r'''
import numpy as np
from scipy.optimize import linear_sum_assignment


def _poly_basis(q):
    q = np.asarray(q, dtype=np.float64)
    qs = np.clip(q, -5.0, 5.0)
    sd = qs.std()
    if sd < 1e-6:
        return np.zeros((len(q), 3), dtype=np.float64)
    z = (qs - qs.mean()) / sd
    B = np.column_stack([z, z * z - 1.0, z * z * z - 3.0 * z])
    u, s, _ = np.linalg.svd(B, full_matrices=False)
    keep = s > s[0] * 1e-6
    out = np.zeros_like(B)
    out[:, :int(keep.sum())] = u[:, keep] * np.sqrt(len(q))
    return out


def _huber_state_means(y_s, counts_s, q_s):
    m, n = y_s.shape
    d = len(counts_s)
    gid = np.repeat(np.arange(d, dtype=np.int64), counts_s)
    starts = np.zeros(d + 1, dtype=np.int64)
    np.cumsum(counts_s, out=starts[1:])
    B = _poly_basis(q_s)
    k_q = B.shape[1]
    G_ind = np.zeros((d, n), dtype=np.float64)
    G_ind[gid, np.arange(n)] = 1.0
    B_cent = B - ((G_ind @ B) / np.maximum(counts_s[:, None], 1.0))[gid]
    BB = (B_cent[:, :, None] * B_cent[:, None, :]).reshape(n, k_q * k_q)
    ridge = 2.0 * np.eye(k_q)

    z_loc = np.empty((m, d), dtype=np.float64)
    med = np.empty((m, d), dtype=np.float64)
    for r in range(d):
        med[:, r] = np.median(y_s[:, starts[r]:starts[r + 1]], axis=1)

    chunk = 512
    for s0 in range(0, m, chunk):
        s1 = min(m, s0 + chunk)
        bs = s1 - s0
        yc = y_s[s0:s1].astype(np.float64)
        mu = med[s0:s1].copy()
        w = np.ones((bs, n), dtype=np.float64)
        for it in range(3):
            r_in = yc - mu[:, gid]
            rhs = (w * r_in) @ B_cent
            gram = (w @ BB).reshape(bs, k_q, k_q) + ridge[None, :, :]
            theta = np.linalg.solve(gram, rhs[..., None])[..., 0]
            y_adj = yc - theta @ B.T
            mu = (w * y_adj) @ G_ind.T / np.maximum(w @ G_ind.T, 1e-8)
            if it < 2:
                resid = y_adj - mu[:, gid]
                scale = np.maximum(np.median(np.abs(resid), axis=1) * 1.4826, 0.15)
                u = np.abs(resid) / (1.345 * scale[:, None])
                w = np.where(u <= 1.0, 1.0, 1.0 / u)
        z_loc[s0:s1] = mu
    return z_loc


def _indep_state_align(z_s, dosage):
    """Independent per-state iterative cis-eQTL Hungarian matching (no cross-state coupling)."""
    m, p, d = dosage.shape
    if m < 160:
        return np.arange(d, dtype=np.int64)
    g = dosage.astype(np.float64)
    g_c = g - g.mean(axis=2, keepdims=True)
    g_ss = np.sum(g_c * g_c, axis=2)
    valid_g = g_ss > 1e-4
    idx_m = np.arange(m)

    # Remove top 10 PCs from z_s
    zc = z_s - z_s.mean(axis=1, keepdims=True)
    _, vecs = np.linalg.eigh(zc.T @ zc)
    v = vecs[:, -10:]
    p_res = zc - (zc @ v) @ v.T

    perm = np.arange(d, dtype=np.int64)
    for _ in range(5):
        inv = np.argsort(perm)
        r_d = p_res[:, inv]
        b = np.einsum("md,mpd->mp", r_d, g_c) / np.where(valid_g, g_ss, 1.0)
        b = np.where(valid_g, b, 0.0)
        v_y = np.sum(r_d * r_d, axis=1) + 1e-8
        r2 = (b * b * g_ss) / v_y[:, None]
        js = np.argmax(r2, axis=1)
        top_r2 = r2[idx_m, js]
        sel = np.flatnonzero(top_r2 >= max(float(np.quantile(top_r2, 0.72)), 4.5 / d))
        if len(sel) < 10:
            break
        gs = g_c[sel, js[sel], :]
        pred = b[sel, js[sel]][:, None] * gs
        obs = p_res[sel]
        rv = np.maximum(v_y[sel] / d * (1.0 - top_r2[sel]), 0.05)
        inv_v = 1.0 / rv
        sc = (obs * inv_v[:, None]).T @ pred - 0.5 * np.sum((pred * pred) * inv_v[:, None], axis=0)[None, :]
        ri, ci = linear_sum_assignment(-sc)
        new_perm = np.empty(d, dtype=np.int64)
        new_perm[ri] = ci
        if np.array_equal(new_perm, perm):
            break
        perm = new_perm
    return perm


def prepare(y, dosage, counts, quality):
    m, p, d = dosage.shape
    h = 2 * d
    counts = np.asarray(counts, dtype=np.int64)
    n0 = int(counts[:d].sum())
    z0 = _huber_state_means(y[:, :n0], counts[:d], quality[:n0])
    z1 = _huber_state_means(y[:, n0:], counts[d:], quality[n0:])

    pi0 = _indep_state_align(z0, dosage)
    pi1 = _indep_state_align(z1, dosage)
    z = np.empty((m, h), dtype=np.float64)
    z[:, :d] = z0[:, np.argsort(pi0)]
    z[:, d:] = z1[:, np.argsort(pi1)]
    z = np.clip(z, -99.0, 99.0)

    c = np.zeros((h, 20), dtype=np.float64)
    zc = z.copy()
    zc[:, :d] -= zc[:, :d].mean(axis=1, keepdims=True)
    zc[:, d:] -= zc[:, d:].mean(axis=1, keepdims=True)
    n_pcs = min(14, max(2, d // 6))
    _, vecs = np.linalg.eigh(zc.T @ zc)
    c[:, :n_pcs] = np.clip(vecs[:, -n_pcs:][:, ::-1] * np.sqrt(h), -99.0, 99.0)

    # Homoscedastic donor-block covariance (no library precision / count compensation)
    k = np.eye(h, dtype=np.float64) * 0.55
    idx = np.arange(d)
    k[idx, d + idx] = 0.40
    k[d + idx, idx] = 0.40
    return z, c, k
'''

STRONG_BIC_HERITABILITY_EXT = r'''
import numpy as np


def infer(gram, cross, energy, df):
    """Competent classical forward-stepwise BIC joint OLS/ridge across 2P=12 state-variants."""
    gram = np.asarray(gram, dtype=np.float64)
    cross = np.asarray(cross, dtype=np.float64)
    energy = np.asarray(energy, dtype=np.float64)
    nu = max(float(np.asarray(df).item()), 4.0)
    m, q = cross.shape
    p = q // 2
    beta_out = np.zeros((m, q), dtype=np.float64)
    bic_pen = np.log(nu)

    for i in range(m):
        G = 0.5 * (gram[i] + gram[i].T)
        b = cross[i]
        E = max(float(energy[i]), 1e-12)
        diagG = np.diag(G)
        active = []
        best_bic = nu * np.log(E / nu)
        best_coef = np.zeros(0, dtype=np.float64)

        for _step in range(4):
            best_cand = None
            best_cand_bic = best_bic
            best_cand_coef = None
            for idx in range(q):
                if idx in active or diagG[idx] < 1e-8:
                    continue
                sub = active + [idx]
                Gs = G[np.ix_(sub, sub)] + 1e-3 * np.eye(len(sub))
                bs = b[sub]
                try:
                    coef = np.linalg.solve(Gs, bs)
                except np.linalg.LinAlgError:
                    continue
                rss = max(E - float(bs @ coef), 1e-12)
                bic = nu * np.log(rss / nu) + len(sub) * bic_pen * 1.35
                if bic < best_cand_bic:
                    best_cand_bic = bic
                    best_cand = sub
                    best_cand_coef = coef
            if best_cand is None:
                break
            active = best_cand
            best_bic = best_cand_bic
            best_coef = best_cand_coef

        if active:
            beta_out[i, active] = best_coef

    return np.clip(beta_out.reshape(m, 2, p), -1.5, 1.5)
'''

# ---------------------------------------------------------------------------
# Control 5: strong_competent_aligned_unstructured_eb
# Uses our FULL blind_ref prepare() (perfect alignment + quality + heteroscedastic k!),
# paired with UNSTRUCTURED Empirical Bayes / per-variant marginal shrinkage in infer()
# (ignoring structured shared/restricted/reversed 2-variant joint BMA).
# ---------------------------------------------------------------------------
UNSTRUCTURED_EB_HERITABILITY_EXT = r'''
import numpy as np


def infer(gram, cross, energy, df):
    """
    Competent unstructured multivariate empirical Bayes:
    Jointly solves 2P-dimensional ridge per gene, then applies spike-and-slab
    empirical Bayes shrinkage independently to each (state, variant) coordinate.
    """
    gram = np.asarray(gram, dtype=np.float64)
    cross = np.asarray(cross, dtype=np.float64)
    energy = np.asarray(energy, dtype=np.float64)
    nu = max(float(np.asarray(df).item()), 4.0)
    m, q = cross.shape
    p = q // 2
    gram = 0.5 * (gram + gram.transpose(0, 2, 1))
    sig2 = np.maximum(energy, 1e-12) / nu  # (M,)

    # Mildly regularized joint multivariate GLS estimate & posterior variance
    eye = np.eye(q, dtype=np.float64)[None, :, :]
    lam = np.clip(sig2 / 0.20, 1e-3, 1e5)[:, None, None]
    A = gram + lam * eye
    A_inv = np.linalg.inv(A)
    b_hat = np.einsum("mqr,mr->mq", A_inv, cross)
    # Approximate SE per coordinate
    rss = np.maximum(energy - np.sum(cross * b_hat, axis=1), 1e-12)
    s2_post = rss / max(nu - 2.0, 2.0)
    var_hat = np.maximum(np.diagonal(A_inv, axis1=1, axis2=2) * s2_post[:, None], 1e-8)

    # Coordinate-wise normal spike-and-slab posterior mean (unstructured across states!)
    tau2 = 0.16
    pi1 = 0.08
    log_bf = (
        0.5 * np.log(var_hat / (var_hat + tau2))
        + 0.5 * (b_hat * b_hat) * (tau2 / (var_hat * (var_hat + tau2)))
    )
    log_odds = np.log(pi1 / (1.0 - pi1)) + log_bf
    pip = 1.0 / (1.0 + np.exp(-np.clip(log_odds, -40.0, 40.0)))
    shrink = tau2 / (var_hat + tau2)
    beta_flat = pip * shrink * b_hat
    return np.clip(beta_flat.reshape(m, 2, p), -1.5, 1.5)
'''


def main():
    r0_dir = CONTROLS_DIR / "r0_winner_extracted"
    r0_kinship = (r0_dir / "kinship.py").read_text()
    r0_herit = (r0_dir / "heritability.py").read_text()

    runs = [
        ("0_blind_ref_final", KINSHIP_PREFIX + BLIND_REF_KINSHIP_EXT, HERITABILITY_PREFIX + BLIND_REF_HERITABILITY_EXT, None),
        ("1_nop", NOP_KINSHIP, NOP_HERITABILITY, None),
        ("2_standalone_bypass", KINSHIP_PREFIX + BLIND_REF_KINSHIP_EXT, HERITABILITY_PREFIX + BLIND_REF_HERITABILITY_EXT, BYPASS_BRIDGE),
        ("3_decoupled_static", KINSHIP_PREFIX + DECOUPLED_KINSHIP_EXT, HERITABILITY_PREFIX + DECOUPLED_HERITABILITY_EXT, None),
        ("4_strong_competent_indep_align_bic", KINSHIP_PREFIX + STRONG_INDEP_KINSHIP_EXT, HERITABILITY_PREFIX + STRONG_BIC_HERITABILITY_EXT, None),
        ("5_strong_competent_aligned_unstructured_eb", KINSHIP_PREFIX + BLIND_REF_KINSHIP_EXT, HERITABILITY_PREFIX + UNSTRUCTURED_EB_HERITABILITY_EXT, None),
        ("6_r0_sol62m_winner", r0_kinship, r0_herit, None),
    ]

    summary = []
    for name, k_code, h_code, b_ov in runs:
        rew, res = run_candidate(name, k_code, h_code, b_ov)
        summary.append(
            {
                "name": name,
                "reward": rew,
                "pass": res["counts"]["pass"],
                "total": res["counts"]["total"],
                "fail": res["counts"]["fail"],
                "failed_families": [f for f, v in res["families"].items() if v["fail"] > 0],
            }
        )

    print("\n=== CONTROLS SUMMARY ===")
    for s in summary:
        print(f"{s['name']:44s} reward={s['reward']:.1f}  pass={s['pass']:2d}/{s['total']:2d}  failed_families={len(s['failed_families'])} {s['failed_families'][:4]}")
    (CONTROLS_DIR / "r1_controls_summary.json").write_text(json.dumps(summary, indent=2) + "\n")


if __name__ == "__main__":
    main()
