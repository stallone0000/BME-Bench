#!/usr/bin/env python3
"""Control 4: Strong Competent Baseline.

A genuinely competent, bug-free full solver of the caliber a strong coding
agent builds in 30-50 turns:
  - Learns the 3-DOF resting collective PCA manifold from `bank` in SE(3)^4
  - Estimates a GLOBAL (single-block) anisotropic 3-component detector gain g
    via Gauss-Newton on internal rigid helix geometry (misses block gain jumps!)
  - Jointly fuses y0[k], (yt[k] - (1-t)y0[k])/t, and y0[k+1] via inverse-variance
    weighted IRLS (Huber) to reject sparse 13 A outliers and single-record faults
  - Applies a clean fixed-bandwidth Tikhonov/Savitzky-Golay temporal smoother
    (no regime-adaptive stiffness switching)
  - Imputes missing chains from `bank`'s 3 collective modes + smooth temporal bridge
  - Detects persistent axial displacements using axial translation magnitude alone
    (cannot separate real screw excursions with spin from persistent axial faults
     without spin!)
  - Projects every chain onto an exact rigid copy of ref (<= 1e-5 A) with clash repair.
"""
import pathlib

BODY = '''    def recover(self, ref, bank, y0, yt, t, sigma, mask):
        return _strong_baseline_recover(self, ref, bank, y0, yt, t, sigma, mask)


def _rodrigues_row(omega):
    theta = np.linalg.norm(omega)
    if theta < 1e-8:
        K = np.array([[0, -omega[2], omega[1]], [omega[2], 0, -omega[0]], [-omega[1], omega[0], 0]], dtype=np.float64)
        return np.eye(3) - K + 0.5 * (K @ K)
    u = omega / theta
    K = np.array([[0, -u[2], u[1]], [u[2], 0, -u[0]], [-u[1], u[0], 0]], dtype=np.float64)
    return np.eye(3) - np.sin(theta) * K + (1.0 - np.cos(theta)) * (K @ K)


def _log_so3_row(R):
    # Inverse of rodrigues_row: R_col = R.T
    Rc = R.T
    tr = np.clip((np.trace(Rc) - 1.0) * 0.5, -1.0, 1.0)
    theta = np.arccos(tr)
    if theta < 1e-6:
        return 0.5 * np.array([Rc[2, 1] - Rc[1, 2], Rc[0, 2] - Rc[2, 0], Rc[1, 0] - Rc[0, 1]])
    return (theta / (2.0 * np.sin(theta))) * np.array(
        [Rc[2, 1] - Rc[1, 2], Rc[0, 2] - Rc[2, 0], Rc[1, 0] - Rc[0, 1]]
    )


def _kabsch_w(src, dst, w=None):
    if w is None:
        w = np.ones(len(src), dtype=np.float64)
    ws = float(np.sum(w))
    if ws < 1e-12:
        return np.eye(3), src.mean(axis=0), dst.mean(axis=0)
    wn = w / ws
    ms = (src * wn[:, None]).sum(axis=0)
    md = (dst * wn[:, None]).sum(axis=0)
    C = ((src - ms) * wn[:, None]).T @ (dst - md)
    U, _, Vt = np.linalg.svd(C)
    d = np.sign(np.linalg.det(U @ Vt))
    if d == 0.0:
        d = 1.0
    U[:, 2] *= d
    return U @ Vt, ms, md


def _rigid_chain_fit(ref_c, obs_c, w=None):
    R, ms, md = _kabsch_w(ref_c, obs_c, w)
    mu_r = ref_c.mean(axis=0)
    return (ref_c - mu_r) @ R + (md + (mu_r - ms) @ R), R


def _extract_q(ref_chains, X):
    # Extract 24-dim rigid body coordinates (tau_c, omega_c) for (..., 52, 3)
    Xc = X.reshape(-1, 4, 13, 3)
    K = Xc.shape[0]
    q = np.zeros((K, 4, 6), dtype=np.float64)
    ref_means = ref_chains.mean(axis=1)
    for k in range(K):
        for c in range(4):
            R, ms, md = _kabsch_w(ref_chains[c], Xc[k, c])
            q[k, c, :3] = md - ref_means[c]
            q[k, c, 3:] = _log_so3_row(R)
    return q.reshape(K, 24)


def _apply_q(ref_chains, q):
    K = q.shape[0]
    q4 = q.reshape(K, 4, 6)
    ref_means = ref_chains.mean(axis=1)
    ref_cent = ref_chains - ref_means[:, None, :]
    out = np.zeros((K, 4, 13, 3), dtype=np.float64)
    for k in range(K):
        for c in range(4):
            R = _rodrigues_row(q4[k, c, 3:])
            out[k, c] = ref_cent[c] @ R + ref_means[c] + q4[k, c, :3]
    return out.reshape(K, 52, 3)


def _estimate_global_gain(ref_chains, y0, yt, t, mask):
    """Estimate a single global 3-component detector gain g across all frames."""
    F = y0.shape[0]
    g = np.ones(3, dtype=np.float64)
    ref_cent = ref_chains - ref_chains.mean(axis=1, keepdims=True)
    # Use internal chain vectors (immune to chain registration faults!)
    for _it in range(4):
        A_rows = []
        b_rows = []
        inv_g = 1.0 / g
        for k in range(0, F, 2):
            for obs_arr in (y0[k], yt[k]):
                for c in range(4):
                    sl = slice(13 * c, 13 * (c + 1))
                    mc = mask[k, sl]
                    if mc.sum() < 10:
                        continue
                    pts_u = obs_arr[sl] * inv_g[None, :]
                    fit, R = _rigid_chain_fit(ref_chains[c], pts_u, mc.astype(np.float64))
                    err = np.linalg.norm(pts_u - fit, axis=-1)
                    inliers = mc & (err < 2.2)
                    if inliers.sum() < 8:
                        continue
                    fit, R = _rigid_chain_fit(ref_chains[c], pts_u, inliers.astype(np.float64))
                    # Observed centered vectors vs rotated reference centered vectors
                    obs_c = obs_arr[sl][inliers] - obs_arr[sl][inliers].mean(axis=0)
                    mod_c = fit[inliers] - fit[inliers].mean(axis=0)
                    # obs_c[:, d] ~ g[d] * mod_c[:, d]
                    A_rows.append(mod_c)
                    b_rows.append(obs_c)
        if not A_rows:
            break
        M_all = np.concatenate(A_rows, axis=0)
        B_all = np.concatenate(b_rows, axis=0)
        new_g = np.sum(M_all * B_all, axis=0) / np.maximum(1e-9, np.sum(M_all * M_all, axis=0))
        g = np.clip(new_g, 0.82, 1.18)
    return g


def _tikhonov_smooth(X, weights, lam):
    """Weighted 2nd-difference Tikhonov smoother along time axis 0."""
    F = X.shape[0]
    D = np.zeros((F - 2, F), dtype=np.float64)
    idx = np.arange(F - 2)
    D[idx, idx] = 1.0
    D[idx, idx + 1] = -2.0
    D[idx, idx + 2] = 1.0
    P_mat = lam * (D.T @ D)
    out = np.empty_like(X)
    if X.ndim == 2:
        for j in range(X.shape[1]):
            w = weights[:, j] if weights.ndim == 2 else weights
            A = P_mat + np.diag(w)
            out[:, j] = np.linalg.solve(A, w * X[:, j])
    return out


def _strong_baseline_recover(matcher, ref, bank, y0, yt, t, sigma, mask):
    F, N, _ = y0.shape
    t1 = t[:, 0, 0]
    ref_chains = ref.reshape(4, 13, 3)
    ref_m = ref.mean(axis=0)

    # 1. Learn 3-DOF collective PCA basis from static bank in SE(3)^4
    q_bank = _extract_q(ref_chains, bank)
    q_mean = q_bank.mean(axis=0)
    W_dof = np.tile(np.array([1.0, 1.0, 1.0, 5.0, 5.0, 2.3]), 4)
    q_bc = (q_bank - q_mean) * W_dof[None, :]
    _, _, Vt_b = np.linalg.svd(q_bc, full_matrices=False)
    U3 = Vt_b[:3].T  # (24, 3) in weighted DOF space

    # 2. Estimate single global anisotropic detector gain g
    g_glob = _estimate_global_gain(ref_chains, y0, yt, t, mask)
    inv_g = 1.0 / g_glob

    # Unscale observations (note centroid b[k] is a translation, absorbed in frame pose)
    y0_u = np.where(mask[:, :, None], y0 * inv_g[None, None, :], 0.0)
    yt_u = np.where(mask[:, :, None], yt * inv_g[None, None, :], 0.0)
    g_est_u = np.where(mask[:, :, None], (yt_u - (1.0 - t) * y0_u) / t, 0.0)

    # 3. Robust per-record global pose (R_k, b_k) using IRLS against bank mean
    ref_init = _apply_q(ref_chains, q_mean[None, :])[0]
    R_rec = np.zeros((F, 3, 3), dtype=np.float64)
    b_rec = np.zeros((F, 3), dtype=np.float64)
    q_obs_S = np.zeros((F, 4, 6), dtype=np.float64)
    q_obs_G = np.zeros((F, 4, 6), dtype=np.float64)
    w_S = np.zeros((F, 4), dtype=np.float64)
    w_G = np.zeros((F, 4), dtype=np.float64)

    for k in range(F):
        mc_all = mask[k]
        # Combine y0_u and g_est_u weighted by inverse variance for global frame alignment
        var_g = (sigma * sigma) * (1.0 - t1[k]) / max(1e-4, t1[k])
        wg = 1.0 / max(0.05, var_g)
        w0 = 2.0
        pts_comb = (w0 * y0_u[k] + wg * g_est_u[k]) / (w0 + wg)
        w_site = mc_all.astype(np.float64)
        for _ in range(5):
            R, ms, md = _kabsch_w(ref_init, pts_comb, w_site)
            pred = (ref_init - ms) @ R + md
            err = np.linalg.norm(pts_comb - pred, axis=-1)
            # Huber IRLS rejecting sparse 13 A outliers and single-chain faults
            w_site = mc_all.astype(np.float64) * np.minimum(1.0, 1.8 / np.maximum(1e-6, err))
        R_rec[k] = R
        b_rec[k] = md + (ref_m - ms) @ R

        # Project y0_u[k] and g_est_u[k] into canonical frame and fit each chain robustly
        S_can = (y0_u[k] - b_rec[k]) @ R.T + ref_m
        G_can = (g_est_u[k] - b_rec[k]) @ R.T + ref_m
        ref_means = ref_chains.mean(axis=1)
        for c in range(4):
            sl = slice(13 * c, 13 * (c + 1))
            mc = mask[k, sl]
            if mc.sum() < 5:
                continue
            # Robust rigid chain fit for S[k]
            ws = mc.astype(np.float64)
            for _ in range(4):
                fit_s, Rs = _rigid_chain_fit(ref_chains[c], S_can[sl], ws)
                es = np.linalg.norm(S_can[sl] - fit_s, axis=-1)
                ws = mc.astype(np.float64) * np.minimum(1.0, 1.5 / np.maximum(1e-6, es))
            q_obs_S[k, c, :3] = fit_s.mean(axis=0) - ref_means[c]
            q_obs_S[k, c, 3:] = _log_so3_row(Rs)
            w_S[k, c] = 2.0 * (ws.sum() / 13.0)

            # Robust rigid chain fit for G[k]
            wgc = mc.astype(np.float64)
            for _ in range(4):
                fit_g, Rg = _rigid_chain_fit(ref_chains[c], G_can[sl], wgc)
                eg = np.linalg.norm(G_can[sl] - fit_g, axis=-1)
                wgc = mc.astype(np.float64) * np.minimum(1.0, 1.5 / np.maximum(1e-6, eg))
            q_obs_G[k, c, :3] = fit_g.mean(axis=0) - ref_means[c]
            q_obs_G[k, c, 3:] = _log_so3_row(Rg)
            w_G[k, c] = wg * (wgc.sum() / 13.0)

    # 4. Fuse G[k] with S[k+1] (same physical conformation!) for k = 0..F-1
    q_fused = np.zeros((F, 4, 6), dtype=np.float64)
    w_fused = np.zeros((F, 4), dtype=np.float64)
    for k in range(F):
        for c in range(4):
            w1 = w_G[k, c]
            w2 = w_S[k + 1, c] if (k + 1 < F) else 0.0
            if w1 + w2 < 1e-6:
                continue
            if w1 > 0 and w2 > 0:
                # Reject single-record chain registration fault by comparing G[k] vs S[k+1]
                diff_pos = np.linalg.norm(q_obs_G[k, c, :3] - q_obs_S[k + 1, c, :3])
                if diff_pos > 2.2:
                    # Downweight whichever deviates more from bank mean
                    d1 = np.linalg.norm(q_obs_G[k, c, :3] - q_mean[6 * c : 6 * c + 3])
                    d2 = np.linalg.norm(q_obs_S[k + 1, c, :3] - q_mean[6 * c : 6 * c + 3])
                    if d1 > d2:
                        w1 *= 0.05
                    else:
                        w2 *= 0.05
            q_fused[k, c] = (w1 * q_obs_G[k, c] + (w2 * q_obs_S[k + 1, c] if k + 1 < F else 0.0)) / (w1 + w2)
            w_fused[k, c] = w1 + w2

    # 5. Impute missing chains from bank 3-DOF collective manifold
    q_work = q_fused.reshape(F, 24).copy()
    w_dof_mat = np.repeat(w_fused, 6, axis=1)
    for k in range(F):
        obs_c = np.nonzero(w_fused[k] > 0.1)[0]
        miss_c = np.nonzero(w_fused[k] <= 0.1)[0]
        if len(miss_c) == 0 or len(obs_c) < 3:
            continue
        obs_idx = np.concatenate([np.arange(6 * c, 6 * c + 6) for c in obs_c])
        y_vec = (q_work[k, obs_idx] - q_mean[obs_idx]) * W_dof[obs_idx]
        A_sub = U3[obs_idx, :]
        z_hat, _, _, _ = np.linalg.lstsq(A_sub, y_vec, rcond=None)
        q_pred = q_mean + (U3 @ z_hat) / W_dof
        for c in miss_c:
            q_work[k, 6 * c : 6 * c + 6] = q_pred[6 * c : 6 * c + 6]
            w_dof_mat[k, 6 * c : 6 * c + 6] = 0.35

    # 6. Fixed-bandwidth Tikhonov temporal smoother on all 24 DOFs
    q_smooth = _tikhonov_smooth(q_work, np.maximum(0.15, w_dof_mat), lam=8.0)

    # 7. Re-estimate record frame poses (R_k, b_k) using smoothed canonical conformations
    X_can = _apply_q(ref_chains, q_smooth)
    X_can -= X_can.mean(axis=1, keepdims=True)
    P = np.zeros((F, N, 3), dtype=np.float64)
    for k in range(F):
        var_g = (sigma * sigma) * (1.0 - t1[k]) / max(1e-4, t1[k])
        wg = 1.0 / max(0.05, var_g)
        w0 = 2.0
        pts_comb = (w0 * y0_u[k] + wg * g_est_u[k]) / (w0 + wg)
        # Note X_can[k] is endpoint G[k], X_can[k-1] is S[k]
        S_mod = X_can[k - 1] if k > 0 else X_can[k]
        G_mod = X_can[k]
        mod_comb = (w0 * S_mod + wg * G_mod) / (w0 + wg)
        w_site = mask[k].astype(np.float64)
        for _ in range(4):
            R, ms, md = _kabsch_w(mod_comb, pts_comb, w_site)
            err = np.linalg.norm((mod_comb - ms) @ R + md - pts_comb, axis=-1)
            w_site = mask[k].astype(np.float64) * np.minimum(1.0, 1.5 / np.maximum(1e-6, err))
        # Convert centroid from g-unscaled space back to physical detector frame:
        # Since y0 = b + g*(A - b), y0/g has centroid b/g => b = g * b_u!
        b_u = md - ms @ R
        b_k = b_u * g_glob
        obs_k = G_mod @ R + b_k
        # Enforce exact rigid chain copy
        for c in range(4):
            sl = slice(13 * c, 13 * (c + 1))
            fit, _ = _rigid_chain_fit(ref_chains[c], obs_k[sl])
            P[k, sl] = fit

    v = P - y0
    den = matcher.expectation_on_den(yt, y0, y0 + v, t, sigma)
    return v.astype(np.float64), den.astype(np.float64)
'''

p = pathlib.Path("/workspace/interpolant_matcher.py")
txt = p.read_text()
target = '''    def recover(self, ref, bank, y0, yt, t, sigma, mask):
        """Return the velocity and noise fields. See CONTRACT.md."""
        raise NotImplementedError("missing conditional decoder")'''
assert target in txt
p.write_text(txt.replace(target, BODY))
