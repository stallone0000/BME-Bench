"""Blind calibration of 12-cohort hidden generator vs independent solver & strong controls.
Built strictly from environment/CONTRACT.md without inspecting solution/ or existing tests/.
"""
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


def generate_cohort(cfg):
    """Generate one synthetic paired-state cis-eQTL cohort strictly per CONTRACT.md."""
    rng = np.random.default_rng(cfg["seed"])
    M = cfg["M"]
    D = cfg["D"]
    P = 6
    H = 2 * D

    # 1. Population structure (ancestry coordinates for D donors)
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
    ld_lo, ld_hi = cfg.get("ld_range", (0.40, 0.74))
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
            g_copy[flip_mask] = np.clip(g_copy[flip_mask] + rng.choice([-1, 1], size=flip_mask.sum()), 0, 2)
            g_tot[j2] = g_copy
        dosage[i] = g_tot

    # 3. True genetic effects: 0, 1, or 2 active variants per gene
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
                st = rng.integers(0, 2)
                beta_true[i, st, j] = b
                truth_cls[i, j] = 2
            else:
                beta_true[i, 0, j] = b
                beta_true[i, 1, j] = -b
                truth_cls[i, j] = 3

    # 4. Group cell counts (imbalanced recovery in [2, 32])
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
    quality = q_group_shift[group_of_cell] + rng.normal(0, 1.0, size=N)

    # 6. Low-dimensional expression programs spanning many genes
    K_prog = cfg.get("K_prog", 6)
    prog_sd = cfg.get("prog_sd", 0.75)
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

    # 7. Gene-dependent baseline & noise scales
    mu0 = rng.normal(cfg.get("mu_loc", 0.0), 1.2, size=M)
    mu1 = mu0 + rng.normal(0.0, 0.7, size=M)
    gene_scale = np.exp(rng.normal(0, cfg.get("gene_het_sd", 0.22), size=M))
    gene_scale = np.clip(gene_scale, 0.50, 2.1)

    # 8. Group-level genetic + program + donor random effects
    g_eff = np.zeros((M, H), dtype=np.float64)
    g_eff[:, :D] = np.einsum("mp,mpd->md", beta_true[:, 0, :], dosage)
    g_eff[:, D:] = np.einsum("mp,mpd->md", beta_true[:, 1, :], dosage)

    sd_shared = cfg.get("sd_shared", 0.34)
    sd_s0 = cfg.get("sd_s0", 0.11)
    sd_s1 = cfg.get("sd_s1", 0.11)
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
    sd_cell = cfg.get("sd_cell", 0.52)
    y = group_mean[:, group_of_cell]

    q_nl = cfg.get("q_nl_sd", 0.30)
    q1 = quality
    q2 = (quality ** 2 - 1.0) / np.sqrt(2.0)
    q3 = np.tanh(1.2 * quality)
    q4 = np.sin(0.8 * quality)
    Q_basis = np.vstack([q1, q2, q3, q4])
    q_coef = rng.normal(0, q_nl, size=(M, 4))
    y += q_coef @ Q_basis

    y += rng.normal(0, sd_cell, size=(M, N)) * gene_scale[:, None]

    out_rate = cfg.get("outlier_rate", 0.018)
    out_amp = cfg.get("outlier_amp", 7.0)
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
    e0 = beta_hat[:, 0, :] - beta_true[:, 0, :]
    e1 = beta_hat[:, 1, :] - beta_true[:, 1, :]
    sq_avg = 0.5 * (e0 ** 2 + e1 ** 2)
    res = {}
    for name, code in [("null", 0), ("shared", 1), ("restricted", 2), ("reversed", 3)]:
        m = (truth_cls == code)
        res[name] = float(np.sqrt(np.mean(sq_avg[m])))
    m_sp = (truth_cls == 0) | (truth_cls == 1)
    res["spurious"] = float(np.sqrt(np.mean((e1[m_sp] - e0[m_sp]) ** 2)))
    return res


def bridge_engine(y, dosage, counts, quality, prepare_fn, infer_fn):
    from kinship import eigen
    from heritability import prod
    m, p, d = dosage.shape
    h = 2 * d
    z, c, k = prepare_fn(y, dosage, counts, quality)
    lam, u = eigen(k, counts, tol=0)
    a = (u * counts).T
    w = prod(np.diag(counts.astype(float)), a, a, lam / (1 + lam))
    c_full = np.column_stack((np.repeat(np.eye(2), d, axis=0), c))
    b, s, _ = np.linalg.svd(c_full, full_matrices=False)
    b = b[:, s > s[0] * 1e-9]
    wc = w @ b
    w = w - wc @ np.linalg.solve(b.T @ wc, wc.T)
    w = 0.5 * (w + w.T)
    x = np.zeros((m, 2 * p, h))
    x[:, :p, :d] = x[:, p:, d:] = dosage
    xw = (x.reshape(-1, h) @ w).reshape(x.shape)
    gram = xw @ x.transpose(0, 2, 1)
    cross = (xw @ z[..., None])[..., 0]
    energy = ((z @ w) * z).sum(1)
    return infer_fn(gram, cross, energy, np.array(h - b.shape[1], dtype=np.int64))


# --- Blind Independent Full Solver ---
def blind_prepare(y, dosage, counts, quality):
    M, N = y.shape
    H = len(counts)
    D = H // 2
    y64 = y.astype(np.float64)
    starts = np.concatenate([[0], np.cumsum(counts[:-1])])
    ends = np.cumsum(counts)
    grp = np.repeat(np.arange(H), counts)

    q_med = np.median(quality)
    q_mad = np.median(np.abs(quality - q_med)) * 1.4826 + 1e-6
    qn = np.clip((quality - q_med) / q_mad, -4.5, 4.5)
    B = np.column_stack([
        qn, qn ** 2, qn ** 3, np.tanh(qn), np.sin(0.8 * qn),
        np.maximum(0.0, qn - 0.7), np.maximum(0.0, -qn - 0.7),
    ])
    z0 = np.empty((M, H), dtype=np.float64)
    for h in range(H):
        z0[:, h] = np.median(y64[:, starts[h]:ends[h]], axis=1)
    y_within = y64 - z0[:, grp]

    B_grp = np.empty((H, B.shape[1]), dtype=np.float64)
    for h in range(H):
        B_grp[h] = B[starts[h]:ends[h]].mean(axis=0)
    B_within = B - B_grp[grp]

    mad_g = np.median(np.abs(y_within), axis=1, keepdims=True) * 1.4826 + 1e-3
    y_clip = np.clip(y_within, -2.5 * mad_g, 2.5 * mad_g)
    BtB = B_within.T @ B_within + 1e-2 * np.eye(B.shape[1])
    coef = np.linalg.solve(BtB, B_within.T @ y_clip.T).T
    for _ in range(2):
        r = y_within - coef @ B_within.T
        mad_r = np.median(np.abs(r), axis=1, keepdims=True) * 1.4826 + 1e-3
        r_clip = np.clip(r, -2.2 * mad_r, 2.2 * mad_r)
        coef += np.linalg.solve(BtB, B_within.T @ r_clip.T).T

    y_adj = y64 - coef @ B.T
    s_g = np.median(np.abs(y_adj - z0[:, grp]), axis=1) * 1.4826 + 1e-3

    z = np.empty((M, H), dtype=np.float64)
    for h in range(H):
        blk = y_adj[:, starts[h]:ends[h]]
        med = np.median(blk, axis=1)
        if counts[h] <= 2:
            z[:, h] = med
        else:
            loc = med.copy()
            thresh = 1.6 * s_g[:, None]
            for _ in range(3):
                diff = blk - loc[:, None]
                ad = np.abs(diff)
                w_h = np.where(ad <= thresh, 1.0, thresh / (ad + 1e-12))
                loc = (w_h * blk).sum(axis=1) / (w_h.sum(axis=1) + 1e-12)
            z[:, h] = loc

    res_cell = y_adj - z[:, grp]
    sig_cell_g = np.median(np.abs(res_cell), axis=1) * 1.4826 + 1e-3

    z_std = z / sig_cell_g[:, None]
    z_cent = z_std.copy()
    z_cent[:, :D] -= z_cent[:, :D].mean(axis=1, keepdims=True)
    z_cent[:, D:] -= z_cent[:, D:].mean(axis=1, keepdims=True)

    G = dosage.reshape(M * 6, D).astype(np.float64)
    G = G - G.mean(axis=1, keepdims=True)
    g_sd = G.std(axis=1, keepdims=True)
    G = G[g_sd[:, 0] > 1e-4]
    if len(G) > 0:
        G /= (G.std(axis=1, keepdims=True) + 1e-8)
        _, sg, vtg = np.linalg.svd(G, full_matrices=False)
        n_gpc = min(4, D - 2)
        g_pcs = vtg[:n_gpc].T
    else:
        g_pcs = np.zeros((D, 0))

    _, sv, vt = np.linalg.svd(z_cent, full_matrices=False)
    eig = (sv ** 2) / M
    med_eig = np.median(eig[min(20, len(eig)//2):]) if len(eig) > 25 else np.median(eig)
    gamma = H / max(M, 1)
    thresh_eig = med_eig * (1.8 + 2.5 * np.sqrt(gamma))
    n_epc = min(max(int(np.sum(eig[:16] > thresh_eig)), 2), 16)
    epcs = vt[:n_epc].T

    cols = [epcs]
    rem = 20 - epcs.shape[1]
    if rem > 0 and g_pcs.shape[1] > 0:
        take = min(rem, g_pcs.shape[1])
        cols.append(np.vstack([g_pcs[:, :take], g_pcs[:, :take]]))
    C_raw = np.hstack(cols)
    S_int = np.repeat(np.eye(2), D, axis=0)
    C_raw = C_raw - S_int @ np.linalg.lstsq(S_int, C_raw, rcond=None)[0]
    Q, _ = np.linalg.qr(C_raw)
    c = np.zeros((H, 20), dtype=np.float64)
    k_c = min(20, Q.shape[1])
    c[:, :k_c] = Q[:, :k_c] * np.sqrt(H)

    X_nuis = np.column_stack([S_int, c[:, :k_c]])
    P_nuis = X_nuis @ np.linalg.pinv(X_nuis)
    R = z_std - z_std @ P_nuis.T
    df_factor = H / max(H - X_nuis.shape[1], 1.0)
    R0, R1 = R[:, :D], R[:, D:]
    v0 = float(np.clip(np.median(np.mean(R0 ** 2, axis=0) * df_factor - 1.0 / counts[:D]), 0.02, 15.0))
    v1 = float(np.clip(np.median(np.mean(R1 ** 2, axis=0) * df_factor - 1.0 / counts[D:]), 0.02, 15.0))
    v01 = float(np.clip(np.median(np.mean(R0 * R1, axis=0) * df_factor), -0.95 * np.sqrt(v0 * v1), 0.95 * np.sqrt(v0 * v1)))
    cov2 = np.array([[v0, v01], [v01, v1]])
    ev2, evec2 = np.linalg.eigh(cov2)
    cov2 = (evec2 * np.clip(ev2, 0.01, 20.0)) @ evec2.T

    K = np.kron(cov2, np.eye(D))
    if len(G) > 0:
        K_gen = 0.5 * ((G.T @ G) / len(G) + ((G.T @ G) / len(G)).T)
        emp_cov = (R.T @ R) / M * df_factor
        off = ~np.eye(D, dtype=bool)
        kg_off = K_gen[off]
        if np.var(kg_off) > 1e-6:
            emp_avg = (emp_cov[:D, :D][off] + emp_cov[D:, D:][off] + emp_cov[:D, D:][off]) / 3.0
            vg = float(np.clip(np.dot(kg_off, emp_avg) / (np.dot(kg_off, kg_off) + 1e-8), 0.0, 2.0))
            if vg > 0.005:
                K += vg * np.block([[K_gen, K_gen], [K_gen, K_gen]])

    K = 0.5 * (K + K.T)
    evk, eveck = np.linalg.eigh(K)
    K = (eveck * np.clip(evk, 1e-4, 45.0)) @ eveck.T
    K = 0.5 * (K + K.T)
    return np.clip(z, -100.0, 100.0), np.clip(c, -100.0, 100.0), K


def blind_infer(gram, cross, energy, df):
    M, Q, _ = gram.shape
    P = Q // 2
    df_val = float(df)
    U_pat = np.array([[1.0, 1.0], [1.0, 0.0], [0.0, 1.0], [1.0, -1.0]], dtype=np.float64)

    single_V = np.zeros((P * 4, Q), dtype=np.float64)
    single_pat = np.zeros(P * 4, dtype=np.int32)
    idx = 0
    for j in range(P):
        for p_id in range(4):
            single_V[idx, j] = U_pat[p_id, 0]
            single_V[idx, P + j] = U_pat[p_id, 1]
            single_pat[idx] = p_id
            idx += 1

    pair_V, pair_pat1, pair_pat2 = [], [], []
    for j1 in range(P):
        for j2 in range(j1 + 1, P):
            for p1 in range(4):
                for p2 in range(4):
                    v = np.zeros((Q, 2), dtype=np.float64)
                    v[j1, 0], v[P + j1, 0] = U_pat[p1, 0], U_pat[p1, 1]
                    v[j2, 1], v[P + j2, 1] = U_pat[p2, 0], U_pat[p2, 1]
                    pair_V.append(v)
                    pair_pat1.append(p1)
                    pair_pat2.append(p2)
    pair_V = np.array(pair_V, dtype=np.float64)
    pair_pat1 = np.array(pair_pat1, dtype=np.int32)
    pair_pat2 = np.array(pair_pat2, dtype=np.int32)

    eyeQ = np.eye(Q)
    s2 = np.empty(M, dtype=np.float64)
    for i in range(M):
        Gi, ci = gram[i], cross[i]
        tr_g = np.trace(Gi) / Q + 1e-6
        b_tmp = np.linalg.solve(Gi + 0.05 * tr_g * eyeQ, ci)
        rss = max(energy[i] - float(ci @ b_tmp), 0.05 * energy[i])
        s2[i] = max(rss / max(df_val - 4.0, 1.0), 1e-6)

    g1 = np.einsum("ma,iab,mb->im", single_V, gram, single_V)
    c1 = np.einsum("ma,ia->im", single_V, cross)
    GV2 = np.einsum("iab,mbc->imac", gram, pair_V)
    G2 = np.einsum("mad,imac->imdc", pair_V, GV2)
    c2 = np.einsum("mac,ia->imc", pair_V, cross)

    pi_k = np.array([0.45, 0.40, 0.15], dtype=np.float64)
    pi_pat = np.array([0.45, 0.21, 0.21, 0.13], dtype=np.float64)
    tau2_grid = np.array([0.08, 0.20], dtype=np.float64)

    for _ in range(5):
        inv_s2 = 1.0 / s2
        lp0 = np.full((M, 1), np.log(pi_k[0] + 1e-12))
        lp1 = np.log(pi_k[1] / P + 1e-12) + np.log(pi_pat[single_pat] + 1e-12)
        lp2 = (np.log(pi_k[2] / (P * (P - 1) / 2) + 1e-12)
               + np.log(pi_pat[pair_pat1] + 1e-12) + np.log(pi_pat[pair_pat2] + 1e-12))

        lbf1_list, mu1_list, lbf2_list, mu2_list = [], [], [], []
        for tau2 in tau2_grid:
            lam = tau2 * inv_s2[:, None]
            denom1 = 1.0 + lam * np.maximum(g1, 0.0)
            prec1 = g1 * inv_s2[:, None] + 1.0 / tau2
            m1 = (c1 * inv_s2[:, None]) / prec1
            lbf1_list.append(0.5 * (c1 * inv_s2[:, None]) * m1 - 0.5 * np.log(denom1))
            mu1_list.append(m1)

            a00 = G2[:, :, 0, 0] * inv_s2[:, None] + 1.0 / tau2
            a11 = G2[:, :, 1, 1] * inv_s2[:, None] + 1.0 / tau2
            a01 = G2[:, :, 0, 1] * inv_s2[:, None]
            detA = np.maximum(a00 * a11 - a01 * a01, 1e-12)
            logdet = np.log(np.maximum((tau2 ** 2) * detA, 1e-12))
            rhs0 = c2[:, :, 0] * inv_s2[:, None]
            rhs1 = c2[:, :, 1] * inv_s2[:, None]
            m2_0 = (a11 * rhs0 - a01 * rhs1) / detA
            m2_1 = (-a01 * rhs0 + a00 * rhs1) / detA
            lbf2_list.append(0.5 * (rhs0 * m2_0 + rhs1 * m2_1) - 0.5 * logdet)
            mu2_list.append(np.stack([m2_0, m2_1], axis=-1))

        lbf1_arr = np.stack(lbf1_list, axis=0)
        mx1 = lbf1_arr.max(axis=0)
        w1 = np.exp(lbf1_arr - mx1[None])
        lbf1_mix = mx1 + np.log(w1.mean(axis=0) + 1e-30)
        mu1_mix = ((w1 / (w1.sum(axis=0, keepdims=True) + 1e-30)) * np.stack(mu1_list, axis=0)).sum(axis=0)

        lbf2_arr = np.stack(lbf2_list, axis=0)
        mx2 = lbf2_arr.max(axis=0)
        w2 = np.exp(lbf2_arr - mx2[None])
        lbf2_mix = mx2 + np.log(w2.mean(axis=0) + 1e-30)
        mu2_mix = (((w2 / (w2.sum(axis=0, keepdims=True) + 1e-30))[:, :, :, None]) * np.stack(mu2_list, axis=0)).sum(axis=0)

        lp_all = np.concatenate([lp0, lp1[None] + lbf1_mix, lp2[None] + lbf2_mix], axis=1)
        lp_all -= lp_all.max(axis=1, keepdims=True)
        post = np.exp(lp_all)
        post /= post.sum(axis=1, keepdims=True)

        p0_post, p1_post, p2_post = post[:, 0], post[:, 1:25], post[:, 25:]
        beta_vec = (p1_post * mu1_mix) @ single_V + np.einsum("im,imc,mac->ia", p2_post, mu2_mix, pair_V)

        pi_k = np.array([p0_post.sum() + 2.0, p1_post.sum() + 2.0, p2_post.sum() + 1.0])
        pi_k /= pi_k.sum()
        pat_cnt = np.full(4, 1.0)
        for pid in range(4):
            pat_cnt[pid] += p1_post[:, single_pat == pid].sum() + p2_post[:, pair_pat1 == pid].sum() + p2_post[:, pair_pat2 == pid].sum()
        pi_pat = pat_cnt / pat_cnt.sum()

        quad_b = np.einsum("ia,iab,ib->i", beta_vec, gram, beta_vec)
        cb = np.einsum("ia,ia->i", cross, beta_vec)
        rss_post = np.maximum(energy - 2.0 * cb + quad_b, 0.05 * energy)
        s2 = np.maximum(rss_post / max(df_val - 2.0, 1.0), 1e-6)

    return np.clip(beta_vec.reshape(M, 2, P), -1.5, 1.5)


# --- Strong Competent Baseline A: Good Stage 1 + Independent Per-State Exact 0/1/2-Variant BMA (no cross-state prior!) ---
def decoupled_state_bma_infer(gram, cross, energy, df):
    """Very strong per-state fine-mapping (exact 0/1/2-var BMA separately for state 0 and state 1, ignoring shared/reversed structure)."""
    M, Q, _ = gram.shape
    P = Q // 2
    df_val = float(df)
    eyeQ = np.eye(Q)
    s2 = np.empty(M, dtype=np.float64)
    for i in range(M):
        Gi, ci = gram[i], cross[i]
        tr_g = np.trace(Gi) / Q + 1e-6
        b_tmp = np.linalg.solve(Gi + 0.05 * tr_g * eyeQ, ci)
        rss = max(energy[i] - float(ci @ b_tmp), 0.05 * energy[i])
        s2[i] = max(rss / max(df_val - 4.0, 1.0), 1e-6)

    beta = np.zeros((M, 2, P), dtype=np.float64)
    tau2 = 0.16
    pairs = [(j1, j2) for j1 in range(P) for j2 in range(j1 + 1, P)]
    for s in range(2):
        Gs = gram[:, s*P:(s+1)*P, s*P:(s+1)*P]
        cs = cross[:, s*P:(s+1)*P]
        inv_s2 = 1.0 / s2
        # 0-var, 6 1-var, 15 2-var
        lp0 = np.full((M, 1), np.log(0.55))
        g1 = np.diagonal(Gs, axis1=1, axis2=2)  # (M, P)
        prec1 = g1 * inv_s2[:, None] + 1.0 / tau2
        m1 = (cs * inv_s2[:, None]) / prec1
        lbf1 = 0.5 * (cs * inv_s2[:, None]) * m1 - 0.5 * np.log(1.0 + tau2 * inv_s2[:, None] * np.maximum(g1, 0.0))
        lp1 = np.log(0.35 / P) + lbf1

        lbf2 = np.empty((M, len(pairs)))
        m2 = np.empty((M, len(pairs), 2))
        for k_idx, (j1, j2) in enumerate(pairs):
            a00 = Gs[:, j1, j1] * inv_s2 + 1.0 / tau2
            a11 = Gs[:, j2, j2] * inv_s2 + 1.0 / tau2
            a01 = Gs[:, j1, j2] * inv_s2
            detA = np.maximum(a00 * a11 - a01 * a01, 1e-12)
            r0, r1 = cs[:, j1] * inv_s2, cs[:, j2] * inv_s2
            b0 = (a11 * r0 - a01 * r1) / detA
            b1 = (-a01 * r0 + a00 * r1) / detA
            m2[:, k_idx, 0], m2[:, k_idx, 1] = b0, b1
            lbf2[:, k_idx] = 0.5 * (r0 * b0 + r1 * b1) - 0.5 * np.log(np.maximum(tau2**2 * detA, 1e-12))
        lp2 = np.log(0.10 / len(pairs)) + lbf2

        lp_all = np.concatenate([lp0, lp1, lp2], axis=1)
        lp_all -= lp_all.max(axis=1, keepdims=True)
        post = np.exp(lp_all)
        post /= post.sum(axis=1, keepdims=True)
        out = post[:, 1:1+P] * m1
        for k_idx, (j1, j2) in enumerate(pairs):
            out[:, j1] += post[:, 1+P+k_idx] * m2[:, k_idx, 0]
            out[:, j2] += post[:, 1+P+k_idx] * m2[:, k_idx, 1]
        beta[:, s] = out
    return np.clip(beta, -1.5, 1.5)


# --- Strong Competent Baseline B: Classical Stage 1 (linear quality + mean + PCA + block-diag K) + Full Stage 2 ---
def classical_stage1_prepare(y, dosage, counts, quality):
    M, N = y.shape
    H = len(counts)
    D = H // 2
    y64 = y.astype(np.float64)
    q = quality - quality.mean()
    slope = (y64 @ q) / (np.dot(q, q) + 1e-8)
    y_adj = y64 - np.outer(slope, q)
    starts = np.concatenate([[0], np.cumsum(counts[:-1])])
    ends = np.cumsum(counts)
    z = np.empty((M, H), dtype=np.float64)
    for h in range(H):
        z[:, h] = y_adj[:, starts[h]:ends[h]].mean(axis=1)
    zc = z - z.mean(axis=1, keepdims=True)
    _, _, vt = np.linalg.svd(zc, full_matrices=False)
    c = np.zeros((H, 20), dtype=np.float64)
    c[:, :8] = vt[:8].T * np.sqrt(H)
    K = 0.25 * np.eye(H)
    return np.clip(z, -100, 100), np.clip(c, -100, 100), K


COHORTS = [
    # Regime 1: paired_ld_core (2 cohorts)
    dict(name="R1_paired_ld_core_a", seed=4101, M=560, D=96, ld_range=(0.45, 0.76), block_ld=False,
         r_pop=3, pop_strength=0.35, K_prog=6, prog_sd=0.75, sd_shared=0.34, sd_s0=0.11, sd_s1=0.11,
         sd_poly=0.12, sd_cell=0.52, q_nl_sd=0.30, outlier_rate=0.018, outlier_amp=7.0, count_mode="moderate",
         n_causal_probs=(0.45, 0.38, 0.17), class_probs=(0.46, 0.40, 0.14)),
    dict(name="R1_paired_ld_core_b", seed=4102, M=600, D=104, ld_range=(0.48, 0.78), block_ld=True,
         r_pop=4, pop_strength=0.38, K_prog=7, prog_sd=0.80, sd_shared=0.36, sd_s0=0.11, sd_s1=0.11,
         sd_poly=0.13, sd_cell=0.54, q_nl_sd=0.32, outlier_rate=0.020, outlier_amp=7.5, count_mode="moderate",
         n_causal_probs=(0.44, 0.38, 0.18), class_probs=(0.45, 0.41, 0.14)),

    # Regime 2: ancestry_program_confound (2 cohorts)
    dict(name="R2_ancestry_program_a", seed=4201, M=560, D=100, ld_range=(0.42, 0.74), clustered_pop=True,
         r_pop=5, pop_strength=0.55, K_prog=10, prog_sd=1.20, sd_shared=0.34, sd_s0=0.11, sd_s1=0.11,
         sd_poly=0.18, sd_cell=0.52, q_nl_sd=0.28, outlier_rate=0.018, outlier_amp=7.0, count_mode="moderate",
         n_causal_probs=(0.46, 0.38, 0.16), class_probs=(0.47, 0.39, 0.14)),
    dict(name="R2_ancestry_program_b", seed=4202, M=540, D=108, ld_range=(0.45, 0.75), clustered_pop=True,
         r_pop=6, pop_strength=0.60, K_prog=12, prog_sd=1.30, sd_shared=0.35, sd_s0=0.12, sd_s1=0.11,
         sd_poly=0.20, sd_cell=0.54, q_nl_sd=0.25, outlier_rate=0.015, outlier_amp=7.0, count_mode="wide",
         n_causal_probs=(0.47, 0.37, 0.16), class_probs=(0.46, 0.40, 0.14)),

    # Regime 3: imbalanced_asymmetric_recovery (2 cohorts)
    dict(name="R3_imbalanced_recovery_a", seed=4301, M=560, D=98, ld_range=(0.42, 0.72),
         r_pop=3, pop_strength=0.38, K_prog=7, prog_sd=0.85, sd_shared=0.35, sd_s0=0.15, sd_s1=0.09,
         sd_poly=0.12, sd_cell=0.52, q_nl_sd=0.30, outlier_rate=0.018, outlier_amp=7.0, count_mode="severe_imbalance",
         n_causal_probs=(0.46, 0.38, 0.16), class_probs=(0.45, 0.41, 0.14)),
    dict(name="R3_imbalanced_recovery_b", seed=4302, M=580, D=104, ld_range=(0.45, 0.74),
         r_pop=4, pop_strength=0.40, K_prog=8, prog_sd=0.90, sd_shared=0.36, sd_s0=0.09, sd_s1=0.15,
         sd_poly=0.13, sd_cell=0.54, q_nl_sd=0.32, outlier_rate=0.020, outlier_amp=7.5, count_mode="severe_imbalance",
         n_causal_probs=(0.45, 0.37, 0.18), class_probs=(0.46, 0.40, 0.14)),

    # Regime 4: nonlinear_quality_outliers (2 cohorts)
    dict(name="R4_nonlinear_outliers_a", seed=4401, M=560, D=96, ld_range=(0.42, 0.74),
         r_pop=3, pop_strength=0.35, K_prog=6, prog_sd=0.75, sd_shared=0.34, sd_s0=0.11, sd_s1=0.11,
         sd_poly=0.12, sd_cell=0.52, q_nl_sd=0.70, q_group_sd=0.55, outlier_rate=0.040, outlier_amp=10.0, count_mode="moderate",
         n_causal_probs=(0.45, 0.38, 0.17), class_probs=(0.46, 0.40, 0.14)),
    dict(name="R4_nonlinear_outliers_b", seed=4402, M=580, D=102, ld_range=(0.45, 0.75),
         r_pop=4, pop_strength=0.35, K_prog=7, prog_sd=0.80, sd_shared=0.35, sd_s0=0.11, sd_s1=0.11,
         sd_poly=0.12, sd_cell=0.54, q_nl_sd=0.80, q_group_sd=0.60, outlier_rate=0.048, outlier_amp=11.0, count_mode="wide",
         n_causal_probs=(0.46, 0.37, 0.17), class_probs=(0.45, 0.41, 0.14)),

    # Regime 5: reversal_and_restricted_stress (2 cohorts)
    dict(name="R5_reversal_stress_a", seed=4501, M=560, D=100, ld_range=(0.46, 0.76), block_ld=True,
         r_pop=3, pop_strength=0.35, K_prog=6, prog_sd=0.80, sd_shared=0.45, sd_s0=0.09, sd_s1=0.09,
         sd_poly=0.13, sd_cell=0.48, q_nl_sd=0.30, outlier_rate=0.018, outlier_amp=7.0, count_mode="moderate",
         n_causal_probs=(0.43, 0.37, 0.20), class_probs=(0.42, 0.40, 0.18)),
    dict(name="R5_reversal_stress_b", seed=4502, M=580, D=104, ld_range=(0.48, 0.78),
         r_pop=4, pop_strength=0.38, K_prog=7, prog_sd=0.85, sd_shared=0.48, sd_s0=0.09, sd_s1=0.10,
         sd_poly=0.13, sd_cell=0.50, q_nl_sd=0.30, outlier_rate=0.020, outlier_amp=7.5, count_mode="moderate",
         n_causal_probs=(0.43, 0.37, 0.20), class_probs=(0.42, 0.40, 0.18)),

    # Regime 6: heteroskedastic_collinear_shift (2 cohorts)
    dict(name="R6_het_collinear_a", seed=4601, M=560, D=100, ld_range=(0.45, 0.78), extra_collinear=True,
         r_pop=4, pop_strength=0.40, K_prog=8, prog_sd=0.85, sd_shared=0.34, sd_s0=0.11, sd_s1=0.11,
         sd_poly=0.13, sd_cell=0.52, gene_het_sd=0.36, mu_loc=-2.5, q_nl_sd=0.35, outlier_rate=0.024, outlier_amp=8.5,
         count_mode="wide", n_causal_probs=(0.45, 0.38, 0.17), class_probs=(0.46, 0.40, 0.14)),
    dict(name="R6_het_collinear_b", seed=4602, M=600, D=108, ld_range=(0.48, 0.79), extra_collinear=True, block_ld=True,
         r_pop=4, pop_strength=0.42, K_prog=9, prog_sd=0.90, sd_shared=0.36, sd_s0=0.11, sd_s1=0.11,
         sd_poly=0.14, sd_cell=0.54, gene_het_sd=0.38, mu_loc=-3.0, q_nl_sd=0.38, outlier_rate=0.026, outlier_amp=9.0,
         count_mode="severe_imbalance", n_causal_probs=(0.45, 0.37, 0.18), class_probs=(0.45, 0.41, 0.14)),
]


def run_eval(label, prep, inf, verbose=False):
    t0 = time.time()
    metrics = {k: [] for k in LIMITS}
    for cfg in COHORTS:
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
    run_eval("BLIND_INDEPENDENT_SOLVER", blind_prepare, blind_infer, verbose=True)
    run_eval("STRONG_BASELINE_A_DECOUPLED_BMA", blind_prepare, decoupled_state_bma_infer)
    run_eval("STRONG_BASELINE_B_CLASSICAL_STAGE1", classical_stage1_prepare, blind_infer)
