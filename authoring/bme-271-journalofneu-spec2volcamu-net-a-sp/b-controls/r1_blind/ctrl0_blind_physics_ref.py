import numpy as np
import torch.nn as nn
from instrument import features, maps, volumes


class SpectrogramEncoder(nn.Module):
    def restore(self, power, lead, spectra):
        # Independent Blind Physics Reference (Stage 1), written strictly from CONTRACT.md:
        # Per-run joint estimation of broadband offsets, cap displacement d in [-1, 1],
        # spectral shifts delta_r in [-1.25, 1.25], rank-K nonstationary coherent interference
        # (with rank-1 outer product u_c x v_c structure), heteroscedastic weights, and Huber IRLS.
        from scipy.optimize import minimize_scalar

        P = np.asarray(power, dtype=np.float64)
        L0 = np.asarray(lead, dtype=np.float64)
        S0 = np.asarray(spectra, dtype=np.float64)
        N, E, F, T = P.shape
        n_per_run = N // 3
        f_grid = np.arange(F, dtype=np.float64)

        # Recover exact Gaussian centers mu_r and widths sigma_r from nominal spectra
        mus = np.zeros(6, dtype=np.float64)
        sigmas = np.ones(6, dtype=np.float64)
        X_poly = np.stack([f_grid ** 2, f_grid, np.ones(F)], axis=1)
        for r in range(6):
            y_log = np.log(np.maximum(S0[r], 1e-12))
            # Use bins where S0 > 1e-4 to avoid float32 underflow noise
            sel = S0[r] > 1e-4
            if int(np.sum(sel)) < 3:
                sel = np.ones(F, dtype=bool)
            a2, a1, _ = np.linalg.lstsq(X_poly[sel], y_log[sel], rcond=None)[0]
            sig2 = max(0.05, -1.0 / (2.0 * min(a2, -1e-4)))
            sigmas[r] = np.sqrt(sig2)
            mus[r] = a1 * sig2

        def shifted_lead(d: float) -> np.ndarray:
            ad = abs(d)
            if ad == 0.0:
                return L0
            step = 1 if d > 0.0 else -1
            idx = (np.arange(E) - step) % E
            return (1.0 - ad) * L0 + ad * L0[idx]

        def shifted_spec(deltas: np.ndarray) -> np.ndarray:
            return np.exp(-0.5 * ((f_grid[None, :] - (mus[:, None] + deltas[:, None])) / sigmas[:, None]) ** 2)

        def build_atoms(L: np.ndarray, S: np.ndarray) -> np.ndarray:
            return (L[:, None, :] * S.T[None, :, :]).reshape(E * F, 6)

        # Broadband basis (16 columns, each electrode constant across frequency)
        B_bb = np.zeros((E * F, E), dtype=np.float64)
        for e in range(E):
            B_bb[e * F : (e + 1) * F, e] = 1.0 / np.sqrt(F)

        A_out = np.zeros((N, 6, T), dtype=np.float64)

        for run_idx in range(3):
            s0 = run_idx * n_per_run
            s1 = s0 + n_per_run
            Pr = P[s0:s1]  # (Nr, E, F, T)
            Nr = s1 - s0
            M_tot = Nr * T

            # Reshape to (E*F, Nr*T)
            Y_raw = Pr.transpose(1, 2, 0, 3).reshape(E * F, M_tot)
            fin = np.isfinite(Y_raw)

            # Robust initial broadband offset per electrode
            bb = np.zeros(E, dtype=np.float64)
            for e in range(E):
                vals = Pr[:, e, :, :]
                f_e = np.isfinite(vals)
                if np.any(f_e):
                    bb[e] = float(np.median(vals[f_e]))

            Y_c = Y_raw - np.repeat(bb, F)[:, None]
            # Robust transient mask using per-entry MAD
            med_scale = float(np.nanmedian(np.abs(Y_c))) * 1.4826 + 1e-3
            Y_work = np.where(fin, np.clip(Y_c, -6.0 * med_scale, 6.0 * med_scale), 0.0)

            # Alternating refinement of (d, deltas, coherent interference U_int, bb, weights)
            d_cur = 0.0
            deltas = np.zeros(6, dtype=np.float64)
            U_int = np.zeros((E * F, 0), dtype=np.float64)
            inv_var = np.ones(E * F, dtype=np.float64)

            for outer in range(3):
                # Project out current interference basis when searching for (d, deltas)
                w_sqrt = np.sqrt(inv_var)
                Yw = Y_work * w_sqrt[:, None]

                if U_int.shape[1] > 0:
                    Uw = U_int * w_sqrt[:, None]
                    Qu, _ = np.linalg.qr(Uw)
                    Yw_orth = Yw - Qu @ (Qu.T @ Yw)
                else:
                    Qu = np.zeros((E * F, 0), dtype=np.float64)
                    Yw_orth = Yw

                def subspace_energy(L_mat, S_mat):
                    Mw = build_atoms(L_mat, S_mat) * w_sqrt[:, None]
                    if Qu.shape[1] > 0:
                        Mw = Mw - Qu @ (Qu.T @ Mw)
                    Qm, _ = np.linalg.qr(Mw)
                    proj = Qm.T @ Yw_orth
                    return float(np.sum(proj * proj))

                # Search cap displacement d (coarse grid then golden refinement)
                S_cur = shifted_spec(deltas)
                d_grid = np.linspace(-1.0, 1.0, 21) if outer == 0 else np.linspace(max(-1.0, d_cur - 0.25), min(1.0, d_cur + 0.25), 15)
                best_d = d_cur
                best_e = -1.0
                for dc in d_grid:
                    en = subspace_energy(shifted_lead(float(dc)), S_cur)
                    if en > best_e:
                        best_e = en
                        best_d = float(dc)
                res_d = minimize_scalar(
                    lambda x: -subspace_energy(shifted_lead(float(x)), S_cur),
                    bounds=(max(-1.0, best_d - 0.12), min(1.0, best_d + 0.12)),
                    method="bounded",
                    options={"xatol": 1e-3, "maxiter": 18},
                )
                d_cur = float(res_d.x)
                L_cur = shifted_lead(d_cur)

                # Coordinate search for delta_r
                for r in range(6):
                    grid_r = (
                        np.linspace(-1.25, 1.25, 21)
                        if outer == 0
                        else np.linspace(max(-1.25, deltas[r] - 0.35), min(1.25, deltas[r] + 0.35), 13)
                    )
                    best_del = deltas[r]
                    best_er = -1.0
                    for dc in grid_r:
                        dt = deltas.copy()
                        dt[r] = float(dc)
                        en = subspace_energy(L_cur, shifted_spec(dt))
                        if en > best_er:
                            best_er = en
                            best_del = float(dc)

                    def neg_en_r(x):
                        dt = deltas.copy()
                        dt[r] = float(x)
                        return -subspace_energy(L_cur, shifted_spec(dt))

                    res_r = minimize_scalar(
                        neg_en_r,
                        bounds=(max(-1.25, best_del - 0.18), min(1.25, best_del + 0.18)),
                        method="bounded",
                        options={"xatol": 2e-3, "maxiter": 14},
                    )
                    deltas[r] = float(res_r.x)

                S_cur = shifted_spec(deltas)
                M_neu = build_atoms(L_cur, S_cur)

                # Estimate coherent interference from orthogonal complement of neural subspace
                # Weight each time slice gently by inverse norm to avoid one huge transient dominating SVD
                Mw = M_neu * w_sqrt[:, None]
                Qm, _ = np.linalg.qr(Mw)
                Res_w = Yw - Qm @ (Qm.T @ Yw)

                # Trim extreme single-element spikes in residual before SVD
                r_mad = float(np.median(np.abs(Res_w[fin]))) * 1.4826 + 1e-4
                Res_trim = np.where(fin, np.clip(Res_w, -6.0 * r_mad, 6.0 * r_mad), 0.0)
                U_s, s_vals, Vt_s = np.linalg.svd(Res_trim, full_matrices=False)

                # Determine significant interference rank (0..4) using bulk singular value floor
                bulk_med = float(np.median(s_vals[6:min(40, len(s_vals))])) + 1e-6
                k_int = 0
                for c in range(min(4, len(s_vals))):
                    if s_vals[c] > 2.3 * bulk_med:
                        k_int += 1
                    else:
                        break

                # Enforce rank-1 spatial-spectral outer product u_c x v_c on each interference atom
                int_cols = []
                if k_int > 0:
                    # Reconstruct interference component in unweighted space and refine rank-1 (u x v)
                    # Note: SVD in orthogonal complement misses the projection onto M_neu!
                    # Recover full atom by regressing Y_work onto temporal envelope Vt_s[c] after removing neural fit
                    A_rough = np.linalg.lstsq(
                        np.concatenate([M_neu, U_s[:, :k_int] / w_sqrt[:, None]], axis=1),
                        Y_work,
                        rcond=None,
                    )[0]
                    Y_no_neu = Y_work - M_neu @ A_rough[:6]
                    # Also remove broadband mean
                    for e in range(E):
                        sl = slice(e * F, (e + 1) * F)
                        f_sl = fin[sl]
                        if np.any(f_sl):
                            bb_delta = float(np.median(Y_no_neu[sl][f_sl]))
                            Y_no_neu[sl] -= bb_delta

                    Y_nn_trim = np.where(fin, np.clip(Y_no_neu, -8.0 * r_mad, 8.0 * r_mad), 0.0)
                    U_full, s_full, _ = np.linalg.svd(Y_nn_trim, full_matrices=False)
                    for c in range(k_int):
                        # Best rank-1 (E x F) approximation of U_full[:, c]
                        mat = U_full[:, c].reshape(E, F)
                        u1, _, vt1 = np.linalg.svd(mat, full_matrices=False)
                        atom = np.outer(u1[:, 0], vt1[0, :]).ravel()
                        atom /= (np.linalg.norm(atom) + 1e-12)
                        int_cols.append(atom)

                U_int = np.column_stack(int_cols) if int_cols else np.zeros((E * F, 0), dtype=np.float64)

                # Jointly re-estimate broadband offsets and heteroscedastic noise variance
                D_all = np.concatenate([M_neu, U_int], axis=1)
                K_all = D_all.shape[1]
                # Quick Huber fit across observed slices to refine bb and noise variance
                res_accum = np.full_like(Y_raw, np.nan)
                D_ef = D_all.reshape(E, F, K_all)
                for n_loc in range(Nr):
                    valid_e = np.all(np.isfinite(Pr[n_loc]), axis=(1, 2))
                    if int(np.sum(valid_e)) < 6:
                        continue
                    X = D_ef[valid_e].reshape(-1, K_all)
                    Y_obs = (Pr[n_loc, valid_e] - bb[valid_e, None, None]).reshape(-1, T)
                    w_obs = inv_var.reshape(E, F)[valid_e].ravel()
                    Xw = X * w_obs[:, None]
                    reg = np.diag([1e-4] * 6 + [1e-5] * (K_all - 6))
                    coef = np.linalg.solve(Xw.T @ X + reg, Xw.T @ Y_obs)
                    res_loc = Y_obs - X @ coef
                    res_accum_n = np.full((E, F, T), np.nan)
                    res_accum_n[valid_e] = res_loc.reshape(-1, F, T)
                    res_accum[:, n_loc * T : (n_loc + 1) * T] = res_accum_n.reshape(E * F, T)

                # Update broadband offset from robust median of residuals per electrode
                res_4d = res_accum.reshape(E, F, Nr, T)
                for e in range(E):
                    vals = res_4d[e]
                    fe = np.isfinite(vals)
                    if np.any(fe):
                        bb[e] += float(np.median(vals[fe]))
                Y_c = Y_raw - np.repeat(bb, F)[:, None]

                # Update robust heteroscedastic variance per (e, f) via MAD
                res_ef = (res_accum - np.repeat(np.zeros(E), F)[:, None])
                sigma_ef = np.zeros(E * F, dtype=np.float64)
                for idx_ef in range(E * F):
                    vals = res_ef[idx_ef]
                    fv = np.isfinite(vals)
                    if int(np.sum(fv)) >= 10:
                        sigma_ef[idx_ef] = float(np.median(np.abs(vals[fv]))) * 1.4826
                    else:
                        sigma_ef[idx_ef] = med_scale
                med_sig = float(np.median(sigma_ef)) + 1e-4
                sigma_ef = np.clip(sigma_ef, 0.25 * med_sig, 4.0 * med_sig)
                inv_var = (med_sig / sigma_ef) ** 2

                # Update Y_work with transient clipping around current prediction
                Y_work = np.where(fin, np.clip(Y_c, -10.0 * med_scale, 10.0 * med_scale), 0.0)

            # Final per-epoch heteroscedastic Huber IRLS for A
            D_all = np.concatenate([M_neu, U_int], axis=1)
            K_all = D_all.shape[1]
            D_ef = D_all.reshape(E, F, K_all)
            iv_ef = inv_var.reshape(E, F)
            reg_final = np.diag([1e-4] * 6 + [1e-5] * (K_all - 6))

            for n_loc in range(Nr):
                valid_e = np.all(np.isfinite(Pr[n_loc]), axis=(1, 2))
                if int(np.sum(valid_e)) < 6:
                    continue
                X = D_ef[valid_e].reshape(-1, K_all)
                Y_obs = (Pr[n_loc, valid_e] - bb[valid_e, None, None]).reshape(-1, T)
                base_w = iv_ef[valid_e].ravel()
                Xw = X * base_w[:, None]
                coef = np.linalg.solve(Xw.T @ X + reg_final, Xw.T @ Y_obs)
                for _irls in range(5):
                    res = Y_obs - X @ coef
                    std_res = np.abs(res) * np.sqrt(base_w[:, None])
                    sc = float(np.median(std_res)) * 1.4826 + 1e-4
                    thresh = 1.8 * sc
                    rw = np.where(std_res <= thresh, 1.0, thresh / (std_res + 1e-12))
                    for t in range(T):
                        wt = base_w * rw[:, t]
                        Xwt = X * wt[:, None]
                        coef[:, t] = np.linalg.solve(Xwt.T @ X + reg_final, Xwt.T @ Y_obs[:, t])
                A_out[s0 + n_loc] = np.clip(coef[:6], -2.0, 2.0)

        return A_out.astype(np.float64)

    def forward(self, power, lead, spectra):
        a = self.restore(power, lead, spectra)
        return a, features(a, spectra)


class VolumeDecoder(nn.Module):
    def calibrate(self, response, basis, paired):
        # Independent Blind Physics Reference (Stage 2), written strictly from CONTRACT.md:
        # 1. Unmix paired volumes using [basis, 1_mask] to remove per-epoch common tissue offsets.
        # 2. Jointly fit (H in {3..8}, k in [0.25, 0.52], double-Gaussian HRF W[r],
        #    directed drainage p[r] in [0.21, 0.41], j[r] in {(r-1)%6, (r+1)%6})
        #    under a Huber-robust loss to reject individual regional map corruptions.
        from scipy.optimize import least_squares

        R = np.asarray(response, dtype=np.float64)
        B_map = np.asarray(basis, dtype=np.float64).reshape(6, -1)
        Y_vol = np.asarray(paired, dtype=np.float64).reshape(paired.shape[0], -1)
        M = paired.shape[0]
        N = R.shape[0]

        mask_flat = np.any(B_map > 0.0, axis=0)
        Bm = B_map[:, mask_flat].T  # (Vm, 6)
        Bm_aug = np.concatenate([Bm, np.ones((Bm.shape[0], 1), dtype=np.float64)], axis=1)
        Ym = Y_vol[:, mask_flat].T  # (Vm, M)
        B_paired = np.linalg.lstsq(Bm_aug, Ym, rcond=None)[0][:6].T  # (M, 6)

        R_tr = R[:M]  # (M, 6, 10)
        R_q = R[M:]   # (N-M, 6, 10)
        tau = 25.0 - 2.0 * np.arange(10, dtype=np.float64)

        def build_W(c_pos, w_pos, c_reb, w_reb, h_reb, reg_gain):
            W = np.empty((6, 10), dtype=np.float64)
            for r in range(6):
                gp = np.exp(-0.5 * ((tau - c_pos[r]) / w_pos[r]) ** 2)
                pp = gp / np.sum(gp)
                gr = (h_reb[r] * np.max(pp)) * np.exp(-0.5 * ((tau - c_reb[r]) / w_reb[r]) ** 2)
                W[r] = reg_gain[r] * (pp - gr)
            return W

        def build_T(p_vec, j_vec):
            Tm = np.diag(1.0 - p_vec)
            for i in range(6):
                Tm[j_vec[i], i] += p_vec[i]
            return Tm

        # Precompute loads for H in {3,4,5,6,7,8}
        loads_tr = {H: np.sqrt(np.mean(R_tr[:, :, :H] ** 2, axis=(1, 2))) for H in range(3, 9)}
        loads_q = {H: np.sqrt(np.mean(R_q[:, :, :H] ** 2, axis=(1, 2))) for H in range(3, 9)}

        # Precompute all 64 directed drainage topologies j in {-1, +1}^6
        all_j = []
        for bits in range(64):
            j_vec = np.array([(r + (1 if (bits >> r) & 1 else -1)) % 6 for r in range(6)], dtype=np.int64)
            all_j.append(j_vec)

        # Stage 2a: Fast coarse screening over (H, k) using Huber-robust unconstrained linear W_eff
        # to narrow down (H, k) and get an initial estimate of D and drainage topology j.
        best_coarse = (np.inf, 5, 0.38, None)
        # Smoothness regularizer for 10-tap HRF
        D2 = np.diff(np.eye(10), n=2, axis=0)
        Reg_W = 0.08 * (D2.T @ D2) + 0.02 * np.eye(10)

        for H in range(3, 9):
            ld = loads_tr[H]
            for k_cand in np.linspace(0.26, 0.51, 9):
                g = 0.28 + 0.72 / (1.0 + np.exp((ld - k_cand) / 0.035))
                # Fit smooth HRF per region directly to B_paired (diagonal approx) to score (H, k)
                loss_hk = 0.0
                D_approx = np.empty((M, 6), dtype=np.float64)
                for r in range(6):
                    Xr = R_tr[:, r, :] * g[:, None]
                    y = B_paired[:, r]
                    w = np.linalg.solve(Xr.T @ Xr + Reg_W, Xr.T @ y)
                    for _ in range(3):
                        res = y - Xr @ w
                        wt = np.where(np.abs(res) <= 0.25, 1.0, 0.25 / (np.abs(res) + 1e-12))
                        Xw = Xr * wt[:, None]
                        w = np.linalg.solve(Xw.T @ Xr + Reg_W, Xw.T @ y)
                    D_approx[:, r] = Xr @ w
                # Test quick neighbor mixing with total-sum conservation
                # Notice row sum of B_paired ≈ row sum of D!
                # Even better: fit 3-column (self, prev, next) Huber regression on D_approx
                res_all = []
                for r in range(6):
                    rp, rn = (r - 1) % 6, (r + 1) % 6
                    Z = np.column_stack([D_approx[:, r], D_approx[:, rp], D_approx[:, rn]])
                    y = B_paired[:, r]
                    coef = np.linalg.lstsq(Z, y, rcond=None)[0]
                    for _ in range(3):
                        res = y - Z @ coef
                        wt = np.where(np.abs(res) <= 0.18, 1.0, 0.18 / (np.abs(res) + 1e-12))
                        coef = np.linalg.lstsq(Z * wt[:, None], y * wt, rcond=None)[0]
                    res_all.append(y - Z @ coef)
                r_flat = np.concatenate(res_all)
                # Huber loss with delta=0.15
                a_r = np.abs(r_flat)
                loss_hk = float(np.sum(np.where(a_r <= 0.15, 0.5 * a_r * a_r, 0.15 * (a_r - 0.075))))
                if loss_hk < best_coarse[0]:
                    best_coarse = (loss_hk, H, float(k_cand), D_approx)

        # Keep top 3 H values and screen all 64 drainage topologies j with alternating W + p
        H_scores = []
        for H in range(3, 9):
            ld = loads_tr[H]
            best_h_loss = np.inf
            best_k_h = 0.38
            for k_cand in np.linspace(0.25, 0.52, 10):
                g = 0.28 + 0.72 / (1.0 + np.exp((ld - k_cand) / 0.035))
                D_ap = np.empty((M, 6), dtype=np.float64)
                for r in range(6):
                    Xr = R_tr[:, r, :] * g[:, None]
                    y = B_paired[:, r]
                    w = np.linalg.solve(Xr.T @ Xr + Reg_W, Xr.T @ y)
                    for _ in range(2):
                        res = y - Xr @ w
                        wt = np.where(np.abs(res) <= 0.22, 1.0, 0.22 / (np.abs(res) + 1e-12))
                        Xw = Xr * wt[:, None]
                        w = np.linalg.solve(Xw.T @ Xr + Reg_W, Xw.T @ y)
                    D_ap[:, r] = Xr @ w
                r_list = []
                for r in range(6):
                    rp, rn = (r - 1) % 6, (r + 1) % 6
                    Z = np.column_stack([D_ap[:, r], D_ap[:, rp], D_ap[:, rn]])
                    y = B_paired[:, r]
                    coef = np.linalg.lstsq(Z, y, rcond=None)[0]
                    for _ in range(2):
                        res = y - Z @ coef
                        wt = np.where(np.abs(res) <= 0.16, 1.0, 0.16 / (np.abs(res) + 1e-12))
                        coef = np.linalg.lstsq(Z * wt[:, None], y * wt, rcond=None)[0]
                    r_list.append(y - Z @ coef)
                rf = np.concatenate(r_list)
                ar = np.abs(rf)
                lh = float(np.sum(np.where(ar <= 0.12, 0.5 * ar * ar, 0.12 * (ar - 0.06))))
                if lh < best_h_loss:
                    best_h_loss = lh
                    best_k_h = float(k_cand)
            H_scores.append((best_h_loss, H, best_k_h))
        H_scores.sort(key=lambda x: x[0])

        # For top-3 H candidates, find best drainage topology j_vec across all 64 topologies!
        def fit_W_given_T_g(Tm, g, n_irls=3):
            # Solve B_paired[m, r] ≈ sum_i Tm[r, i] * g[m] * (R_tr[m, i] @ W[i])
            # Vectorize as linear system for 60 W parameters with Huber IRLS
            # Design matrix X_big: (6*M, 60)
            X_big = np.zeros((M * 6, 60), dtype=np.float64)
            Rg = R_tr * g[:, None, None]  # (M, 6, 10)
            for r in range(6):
                row_slice = slice(r * M, (r + 1) * M)
                for i in range(6):
                    if Tm[r, i] != 0.0:
                        X_big[row_slice, i * 10 : (i + 1) * 10] = Tm[r, i] * Rg[:, i, :]
            y_big = B_paired.T.ravel()  # (6*M,)
            Reg_big = np.kron(np.eye(6), Reg_W)
            w_vec = np.linalg.solve(X_big.T @ X_big + Reg_big, X_big.T @ y_big)
            for _ in range(n_irls):
                res = y_big - X_big @ w_vec
                wt = np.where(np.abs(res) <= 0.12, 1.0, 0.12 / (np.abs(res) + 1e-12))
                Xw = X_big * wt[:, None]
                w_vec = np.linalg.solve(Xw.T @ X_big + Reg_big, Xw.T @ y_big)
            res = y_big - X_big @ w_vec
            ar = np.abs(res)
            loss = float(np.sum(np.where(ar <= 0.10, 0.5 * ar * ar, 0.10 * (ar - 0.05))))
            return loss, w_vec.reshape(6, 10)

        # Screen topologies using best H, k with p=0.31 first (very fast!)
        cand_models = []
        for _, H_cand, k_init in H_scores[:3]:
            g_init = 0.28 + 0.72 / (1.0 + np.exp((loads_tr[H_cand] - k_init) / 0.035))
            p_mid = np.full(6, 0.31, dtype=np.float64)
            # Screen all 64 topologies quickly
            top_j = []
            for j_vec in all_j:
                Tm = build_T(p_mid, j_vec)
                loss_j, W_j = fit_W_given_T_g(Tm, g_init, n_irls=2)
                top_j.append((loss_j, j_vec, W_j))
            top_j.sort(key=lambda x: x[0])

            # Refine top-2 topologies for this H with parametric double-Gaussian HRF + (k, p)
            for _, j_vec, W_init in top_j[:2]:
                # Extract rough initial parametric HRF params from W_init
                c_pos0 = np.zeros(6)
                g_reg0 = np.ones(6)
                for r in range(6):
                    idx_max = int(np.argmax(W_init[r]))
                    c_pos0[r] = float(np.clip(tau[idx_max], 7.0, 13.0))
                    pos_sum = float(np.sum(np.maximum(W_init[r], 0.0)))
                    g_reg0[r] = float(np.clip(pos_sum, 0.4, 1.3))

                # Parameter vector x (43 vars):
                # k (1), p (6), c_pos (6), w_pos (6), c_reb (6), w_reb (6), h_reb (6), reg_gain (6)
                x0 = np.concatenate([
                    [np.clip(k_init, 0.25, 0.52)],
                    np.full(6, 0.31),
                    c_pos0,
                    np.full(6, 2.4),
                    np.full(6, 19.0),
                    np.full(6, 3.4),
                    np.full(6, 0.14),
                    g_reg0,
                ])
                lb = np.concatenate([
                    [0.25],
                    np.full(6, 0.21),
                    np.full(6, 6.5),
                    np.full(6, 1.5),
                    np.full(6, 14.5),
                    np.full(6, 2.5),
                    np.full(6, 0.06),
                    np.full(6, 0.25),  # allow for global scale = min(1, 3.8/max|C|)
                ])
                ub = np.concatenate([
                    [0.52],
                    np.full(6, 0.41),
                    np.full(6, 13.5),
                    np.full(6, 3.5),
                    np.full(6, 24.5),
                    np.full(6, 4.5),
                    np.full(6, 0.24),
                    np.full(6, 1.30),
                ])
                x0 = np.clip(x0, lb + 1e-4, ub - 1e-4)
                ld_H = loads_tr[H_cand]

                def residuals(x):
                    k_v = x[0]
                    p_v = x[1:7]
                    cp = x[7:13]
                    wp = x[13:19]
                    cr = x[19:25]
                    wr = x[25:31]
                    hr = x[31:37]
                    rg = x[37:43]
                    g_v = 0.28 + 0.72 / (1.0 + np.exp((ld_H - k_v) / 0.035))
                    W_v = build_W(cp, wp, cr, wr, hr, rg)
                    D_v = g_v[:, None] * np.einsum("mrt,rt->mr", R_tr, W_v)
                    C_v = (1.0 - p_v[None, :]) * D_v
                    for i in range(6):
                        C_v[:, j_vec[i]] += p_v[i] * D_v[:, i]
                    return (C_v - B_paired).ravel()

                opt = least_squares(
                    residuals,
                    x0,
                    bounds=(lb, ub),
                    loss="huber",
                    f_scale=0.10,
                    max_nfev=90,
                )
                cand_models.append((float(opt.cost), H_cand, j_vec, opt.x))

        cand_models.sort(key=lambda item: item[0])
        _, H_best, j_best, x_best = cand_models[0]

        k_b = x_best[0]
        p_b = x_best[1:7]
        W_b = build_W(
            x_best[7:13],
            x_best[13:19],
            x_best[19:25],
            x_best[25:31],
            x_best[31:37],
            x_best[37:43],
        )
        g_q = 0.28 + 0.72 / (1.0 + np.exp((loads_q[H_best] - k_b) / 0.035))
        D_q = g_q[:, None] * np.einsum("mrt,rt->mr", R_q, W_b)
        C_q = (1.0 - p_b[None, :]) * D_q
        for i in range(6):
            C_q[:, j_best[i]] += p_b[i] * D_q[:, i]

        return np.clip(C_q, -4.0, 4.0).astype(np.float64)

    def forward(self, response, atlas, mask, paired):
        basis = maps(atlas, mask)
        coeff = self.calibrate(response, basis, paired)
        return coeff, volumes(coeff, basis)


class Reconstruction(nn.Module):
    def __init__(self):
        super().__init__()
        self.encoder = SpectrogramEncoder()
        self.decoder = VolumeDecoder()

    def forward(self, power, lead, spectra, atlas, mask, paired):
        activity, response = self.encoder(power, lead, spectra)
        coeff, volume = self.decoder(response, atlas, mask, paired)
        return activity, coeff, volume
