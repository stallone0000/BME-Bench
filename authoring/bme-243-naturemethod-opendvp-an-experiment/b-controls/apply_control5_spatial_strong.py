"""Control 5: very strong classical spatial baseline (Huber RT+window IRLS + spatial KNN/SVD + per-protein EB)."""
import pathlib

cov_path = pathlib.Path("/workspace/coverage_qc.py")
cov_text = cov_path.read_text(encoding="utf-8")
cov_idx = cov_text.index("def calibrate(")
cov_impl = '''def calibrate(adata):
    """Alternating Huber RT+window IRLS with spatially smoothed biological baseline."""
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
    reg_t = np.diag([0.0] + [0.02] * (d_t - 1))

    slide = adata.obs["slide"].to_numpy(dtype=np.int64)
    niche = adata.obs["niche"].to_numpy(dtype=np.int64)
    f_tum = adata.obs["tumor"].to_numpy(dtype=np.float64) / 100.0
    f_imm = adata.obs["immune"].to_numpy(dtype=np.float64) / 100.0
    f_str = adata.obs["stroma"].to_numpy(dtype=np.float64) / 100.0
    B_cols = [((slide == s) & (niche == k)).astype(np.float64) for s in (0, 1) for k in (0, 1, 2)]
    B_cols.extend([f_tum - f_tum.mean(), f_imm - f_imm.mean(), f_str - f_str.mean()])
    Z_bio = np.column_stack(B_cols)
    reg_b = np.diag([1e-3] * 6 + [0.2, 0.2, 0.2])

    # Within-slide spatial RBF smoothing matrix
    x = adata.obs["x"].to_numpy(dtype=np.float64)
    y = adata.obs["y"].to_numpy(dtype=np.float64)
    S_mat = np.zeros((n, n), dtype=np.float64)
    for s in (0, 1):
        idx = np.where(slide == s)[0]
        d2 = (x[idx][:, None] - x[idx][None, :]) ** 2 + (y[idx][:, None] - y[idx][None, :]) ** 2
        K = np.exp(-0.5 * d2 / (450.0 ** 2))
        K /= K.sum(axis=1, keepdims=True)
        S_mat[np.ix_(idx, idx)] = K

    prot_med = np.nanmedian(Y, axis=0)
    prot_med = np.where(np.isfinite(prot_med), prot_med, 20.0)
    X_hat = np.broadcast_to(prot_med[None, :], (n, p)).copy()
    A = np.zeros((n, p), dtype=np.float64)

    for _ in range(6):
        R = np.where(obs_mask, Y - X_hat, 0.0)
        A_new = np.zeros((n, p), dtype=np.float64)
        for i in range(n):
            m = obs_mask[i]
            if m.sum() < d_t + 2:
                continue
            Ti = T[m]
            ri = R[i, m]
            w = np.ones(ri.shape[0], dtype=np.float64)
            theta = np.zeros(d_t, dtype=np.float64)
            for _ in range(5):
                Tw = Ti * w[:, None]
                theta = np.linalg.solve(Tw.T @ Ti + reg_t, Tw.T @ ri)
                e = ri - Ti @ theta
                sc = max(float(np.median(np.abs(e))) * 1.4826, 0.14)
                w = np.where(e > 0.9 * sc, 0.9 * sc / np.maximum(e, 1e-6),
                    np.where(e < -1.5 * sc, 1.5 * sc / np.maximum(-e, 1e-6), 1.0))
            A_new[i] = T @ theta

        A_new -= A_new.mean(axis=0, keepdims=True)
        A = A_new

        Yc = np.where(obs_mask, Y - A, np.nan)
        B_hat = np.empty_like(X_hat)
        for j in range(p):
            m = obs_mask[:, j]
            if m.sum() < 10:
                B_hat[:, j] = prot_med[j]
                continue
            Zj = Z_bio[m]
            yj = Yc[m, j]
            beta = np.linalg.solve(Zj.T @ Zj + reg_b, Zj.T @ yj)
            e = yj - Zj @ beta
            w = np.where(e > 0.55, 0.55 / np.maximum(e, 1e-6),
                np.where(e < -0.9, 0.9 / np.maximum(-e, 1e-6), 1.0))
            beta = np.linalg.solve((Zj * w[:, None]).T @ Zj + reg_b, (Zj * w[:, None]).T @ yj)
            B_hat[:, j] = Z_bio @ beta
        # Add lightly smoothed residual
        res = np.where(obs_mask, np.clip(Yc - B_hat, -1.5, 0.7), 0.0)
        X_hat = B_hat + 0.5 * (S_mat @ res)

    A = np.clip(A, -8.0, 8.0)
    A -= A.mean(axis=0, keepdims=True)
    return np.asarray(A, dtype=np.float64)
'''
cov_path.write_text(cov_text[:cov_idx] + cov_impl, encoding="utf-8")

rec_path = pathlib.Path("/workspace/recovery.py")
rec_text = rec_path.read_text(encoding="utf-8")
rec_idx = rec_text.index("def recover(")
rec_impl = '''def recover(adata):
    """Strong classical spatial baseline: log-linear ridge + spatially smoothed SVD + per-protein EB."""
    Y = np.asarray(adata.X, dtype=np.float64)
    n, p = Y.shape
    obs_mask = np.isfinite(Y)

    slide = adata.obs["slide"].to_numpy(dtype=np.int64)
    niche = adata.obs["niche"].to_numpy(dtype=np.int64)
    f_tum = adata.obs["tumor"].to_numpy(dtype=np.float64) / 100.0
    f_imm = adata.obs["immune"].to_numpy(dtype=np.float64) / 100.0
    f_str = adata.obs["stroma"].to_numpy(dtype=np.float64) / 100.0
    x = adata.obs["x"].to_numpy(dtype=np.float64)
    y = adata.obs["y"].to_numpy(dtype=np.float64)

    # Spatial smoothing operator per slide
    S_mat = np.zeros((n, n), dtype=np.float64)
    for s in (0, 1):
        idx = np.where(slide == s)[0]
        d2 = (x[idx][:, None] - x[idx][None, :]) ** 2 + (y[idx][:, None] - y[idx][None, :]) ** 2
        K = np.exp(-0.5 * d2 / (450.0 ** 2))
        K /= K.sum(axis=1, keepdims=True)
        S_mat[np.ix_(idx, idx)] = K

    B_cols = [((slide == s) & (niche == k)).astype(np.float64) for s in (0, 1) for k in (0, 1, 2)]
    B_cols.extend([f_tum - f_tum.mean(), f_imm - f_imm.mean(), f_str - f_str.mean()])
    Z = np.column_stack(B_cols)
    reg_z = np.diag([1e-3] * 6 + [0.15, 0.15, 0.15])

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

    R_obs = np.where(obs_mask, Y - B_hat, 0.0)
    M_resid = np.zeros((n, p), dtype=np.float64)
    rank = 8
    for _ in range(6):
        e = R_obs - M_resid
        clean = obs_mask & (e < 0.65)
        filled = np.where(clean, R_obs, M_resid)
        sm = S_mat @ filled
        U, s_val, Vt = np.linalg.svd(sm, full_matrices=False)
        s_shrunk = np.maximum(s_val[:rank] - 0.5, 0.0)
        M_resid = (U[:, :rank] * s_shrunk[None, :]) @ Vt[:rank, :]

    # Per-protein EB shrinkage of smooth signal to avoid overfitting flat proteins
    M_raw = B_hat + M_resid
    e_all = np.where(obs_mask, Y - M_raw, 0.0)
    is_interf = obs_mask & (e_all > 0.62)
    is_clean = obs_mask & (~is_interf)
    sigma2 = max(float(np.median(np.abs(e_all[is_clean]))) * 1.4826, 0.12) ** 2

    # Shrink M_raw within-slide variance toward slide mean when variance is small
    M = M_raw.copy()
    for s in (0, 1):
        idx = np.where(slide == s)[0]
        Ms = M_raw[idx]
        mu_s = Ms.mean(axis=0, keepdims=True)
        dev = Ms - mu_s
        var_dev = np.mean(dev ** 2, axis=0)
        noise_floor = (14.0 / len(idx)) * sigma2
        eb = np.clip((var_dev - noise_floor) / np.maximum(var_dev, 1e-8), 0.0, 1.0)
        M[idx] = mu_s + dev * eb[None, :]

    var_site = 0.07 ** 2
    shrink_w = var_site / (var_site + sigma2)
    X_est = M.copy()
    X_est[is_clean] = M[is_clean] + shrink_w * (Y[is_clean] - M[is_clean])
    return np.clip(X_est, 0.0, 40.0).astype(np.float64)
'''
rec_path.write_text(rec_text[:rec_idx] + rec_impl, encoding="utf-8")
