"""Control 4: strong competent classical baseline (Huber RT+window IRLS + ridge/SVD + EB shrinkage)."""
import pathlib

cov_path = pathlib.Path("/workspace/coverage_qc.py")
cov_text = cov_path.read_text(encoding="utf-8")
cov_idx = cov_text.index("def calibrate(")
cov_impl = '''def calibrate(adata):
    """Competent classical alternating Huber RT+window regression with log-linear bio baseline."""
    Y = np.asarray(adata.X, dtype=np.float64)
    n, p = Y.shape
    obs_mask = np.isfinite(Y)

    rt = adata.var["RT"].to_numpy(dtype=np.float64)
    u = 2.0 * rt - 1.0
    p1 = u
    p2 = 0.5 * (3.0 * u * u - 1.0)
    p3 = 0.5 * (5.0 * u**3 - 3.0 * u)
    p4 = 0.125 * (35.0 * u**4 - 30.0 * u * u + 3.0)
    wins = adata.var["Protein.Names"].astype(str).to_numpy()
    uniq_w = sorted(set(wins.tolist()))
    W_cols = [(wins == w).astype(np.float64) for w in uniq_w[1:]]
    T = np.column_stack([np.ones(p), p1, p2, p3, p4, *W_cols])
    d_t = T.shape[1]
    reg_t = np.diag([0.0] + [0.05] * (d_t - 1))

    # Biological design: 6 slide*niche indicators + tumor/immune fractions (log-linear)
    slide = adata.obs["slide"].to_numpy(dtype=np.int64)
    niche = adata.obs["niche"].to_numpy(dtype=np.int64)
    f_tum = adata.obs["tumor"].to_numpy(dtype=np.float64) / 100.0
    f_imm = adata.obs["immune"].to_numpy(dtype=np.float64) / 100.0
    B_cols = []
    for s in (0, 1):
        for k in (0, 1, 2):
            B_cols.append(((slide == s) & (niche == k)).astype(np.float64))
    B_cols.append(f_tum - f_tum.mean())
    B_cols.append(f_imm - f_imm.mean())
    Z_bio = np.column_stack(B_cols)
    reg_b = np.diag([1e-3] * 6 + [0.5, 0.5])

    # Initialize biological baseline with protein medians
    prot_med = np.nanmedian(Y, axis=0)
    prot_med = np.where(np.isfinite(prot_med), prot_med, 20.0)
    X_hat = np.broadcast_to(prot_med[None, :], (n, p)).copy()
    A = np.zeros((n, p), dtype=np.float64)

    for it in range(4):
        R = np.where(obs_mask, Y - X_hat, 0.0)
        # Fit per-run technical coefficients via Huber IRLS
        A_new = np.zeros((n, p), dtype=np.float64)
        for i in range(n):
            m = obs_mask[i]
            if m.sum() < d_t + 2:
                continue
            Ti = T[m]
            ri = R[i, m]
            w = np.ones(ri.shape[0], dtype=np.float64)
            theta = np.zeros(d_t, dtype=np.float64)
            for _ in range(4):
                Tw = Ti * w[:, None]
                lhs = Tw.T @ Ti + reg_t
                rhs = Tw.T @ ri
                theta = np.linalg.solve(lhs, rhs)
                e = ri - Ti @ theta
                # Asymmetric downweighting for positive interference
                scale = max(float(np.median(np.abs(e))) * 1.4826, 0.15)
                delta_pos = 1.0 * scale
                delta_neg = 1.5 * scale
                w = np.where(e > delta_pos, delta_pos / np.maximum(e, 1e-6),
                    np.where(e < -delta_neg, delta_neg / np.maximum(-e, 1e-6), 1.0))
            A_new[i] = T @ theta

        # Center columns of A
        A_new -= A_new.mean(axis=0, keepdims=True)
        A = A_new

        # Refit simple log-linear biological baseline on Y - A
        Yc = np.where(obs_mask, Y - A, np.nan)
        X_new = np.empty_like(X_hat)
        for j in range(p):
            m = obs_mask[:, j]
            if m.sum() < 10:
                X_new[:, j] = prot_med[j]
                continue
            Zj = Z_bio[m]
            yj = Yc[m, j]
            beta = np.linalg.solve(Zj.T @ Zj + reg_b, Zj.T @ yj)
            # 1 Huber step
            e = yj - Zj @ beta
            w = np.where(e > 0.6, 0.6 / np.maximum(e, 1e-6),
                np.where(e < -0.9, 0.9 / np.maximum(-e, 1e-6), 1.0))
            beta = np.linalg.solve((Zj * w[:, None]).T @ Zj + reg_b, (Zj * w[:, None]).T @ yj)
            X_new[:, j] = Z_bio @ beta
        X_hat = X_new

    A = np.clip(A, -8.0, 8.0)
    A -= A.mean(axis=0, keepdims=True)
    return np.asarray(A, dtype=np.float64)
'''
cov_path.write_text(cov_text[:cov_idx] + cov_impl, encoding="utf-8")

rec_path = pathlib.Path("/workspace/recovery.py")
rec_text = rec_path.read_text(encoding="utf-8")
rec_idx = rec_text.index("def recover(")
rec_impl = '''def recover(adata):
    """Competent classical baseline: log-linear ridge + iterative SVD + EB shrinkage."""
    Y = np.asarray(adata.X, dtype=np.float64)
    n, p = Y.shape
    obs_mask = np.isfinite(Y)

    slide = adata.obs["slide"].to_numpy(dtype=np.int64)
    niche = adata.obs["niche"].to_numpy(dtype=np.int64)
    f_tum = adata.obs["tumor"].to_numpy(dtype=np.float64) / 100.0
    f_imm = adata.obs["immune"].to_numpy(dtype=np.float64) / 100.0
    f_str = adata.obs["stroma"].to_numpy(dtype=np.float64) / 100.0

    # Design matrix: slide*niche + cell proportions
    B_cols = []
    for s in (0, 1):
        for k in (0, 1, 2):
            B_cols.append(((slide == s) & (niche == k)).astype(np.float64))
    B_cols.extend([f_tum - f_tum.mean(), f_imm - f_imm.mean(), f_str - f_str.mean()])
    Z = np.column_stack(B_cols)
    reg_z = np.diag([1e-3] * 6 + [0.2, 0.2, 0.2])

    # Initial ridge fit per protein (robust to positive spikes)
    prot_med = np.nanmedian(Y, axis=0)
    prot_med = np.where(np.isfinite(prot_med), prot_med, 20.0)
    B_hat = np.empty((n, p), dtype=np.float64)
    for j in range(p):
        m = obs_mask[:, j]
        if m.sum() < 10:
            B_hat[:, j] = prot_med[j]
            continue
        Zj = Z[m]
        yj = Y[m, j]
        beta = np.linalg.solve(Zj.T @ Zj + reg_z, Zj.T @ yj)
        for _ in range(2):
            e = yj - Zj @ beta
            w = np.where(e > 0.55, 0.55 / np.maximum(e, 1e-6),
                np.where(e < -0.90, 0.90 / np.maximum(-e, 1e-6), 1.0))
            Zw = Zj * w[:, None]
            beta = np.linalg.solve(Zw.T @ Zj + reg_z, Zw.T @ yj)
        B_hat[:, j] = Z @ beta

    # Iterative rank-8 SVD on residuals with positive-interference flagging
    R_obs = np.where(obs_mask, Y - B_hat, 0.0)
    M_resid = np.zeros((n, p), dtype=np.float64)
    rank = 8
    for _ in range(6):
        e = R_obs - M_resid
        # Downweight likely positive interference outliers
        clean = obs_mask & (e < 0.65)
        filled = np.where(clean, R_obs, M_resid)
        U, s, Vt = np.linalg.svd(filled, full_matrices=False)
        s_shrunk = np.maximum(s[:rank] - 0.8, 0.0)
        M_resid = (U[:, :rank] * s_shrunk[None, :]) @ Vt[:rank, :]

    M = B_hat + M_resid

    # Empirical-Bayes shrinkage on clean detections; replace missing & interference with M
    e_all = np.where(obs_mask, Y - M, 0.0)
    is_interf = obs_mask & (e_all > 0.65)
    is_clean = obs_mask & (~is_interf)

    # Estimate noise variance globally and shrink clean detections
    clean_e = e_all[is_clean]
    mad_sigma = max(float(np.median(np.abs(clean_e))) * 1.4826, 0.12)
    # Fixed classical shrinkage factor toward prior M
    var_site_est = 0.085 ** 2
    shrink_w = var_site_est / (var_site_est + mad_sigma ** 2)

    X_est = M.copy()
    X_est[is_clean] = M[is_clean] + shrink_w * (Y[is_clean] - M[is_clean])
    return np.clip(X_est, 0.0, 40.0).astype(np.float64)
'''
rec_path.write_text(rec_text[:rec_idx] + rec_impl, encoding="utf-8")
