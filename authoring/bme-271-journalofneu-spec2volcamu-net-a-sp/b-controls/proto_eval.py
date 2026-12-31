import time
import numpy as np
from scipy.optimize import minimize_scalar
from instrument import features, maps, volumes
from proto_workloads import REGIME_SPECS, POOLED_LIMITS, REGIME_LIMITS, generate_subject, score_subject


def _infer_gaussian_params(spectra):
    # spectra[r, f] = exp(-0.5 * ((f - mu_r) / sigma_r)^2)
    f = np.arange(spectra.shape[1], dtype=np.float64)
    mu = np.zeros(spectra.shape[0], dtype=np.float64)
    sigma = np.zeros(spectra.shape[0], dtype=np.float64)
    for r in range(spectra.shape[0]):
        s = np.clip(spectra[r].astype(np.float64), 1e-12, 1.0)
        # Weight by s^2 to avoid float32 tail rounding
        w = s * s
        y = -2.0 * np.log(s)
        X = np.column_stack([f * f, f, np.ones_like(f)])
        c = np.linalg.lstsq(X * w[:, None], y * w, rcond=None)[0]
        inv_s2 = max(c[0], 1e-6)
        sigma[r] = 1.0 / np.sqrt(inv_s2)
        mu[r] = -c[1] / (2.0 * inv_s2)
    return mu, sigma


def _eval_spectra(mu, sigma, deltas, F=12):
    f = np.arange(F, dtype=np.float64)
    return np.exp(-0.5 * ((f[None, :] - (mu + deltas)[:, None]) / sigma[:, None]) ** 2)


# ---------------------------------------------------------------------------
# 1. Independent Blind Reference Solver (built strictly from CONTRACT.md)
# ---------------------------------------------------------------------------
class BlindReferenceSolver:
    def restore(self, power, lead, spectra):
        P = np.asarray(power, dtype=np.float64)
        L = np.asarray(lead, dtype=np.float64)
        S_nom = np.asarray(spectra, dtype=np.float64)
        N, E, F, T = P.shape
        R = L.shape[1]
        mu_nom, sig_nom = _infer_gaussian_params(S_nom)

        # Valid electrode mask per (n, e) (and per entry for safety)
        valid = np.isfinite(P)
        # Step 1: Robustly remove per-(n, e, t) broadband offset using median across frequency?
        # Even better: linear projection removing mean over f (exact annihilator of broadband offset!)
        # Wait: transients affect mean! So use IRLS / trimmed mean in frequency for initial centering,
        # and exact orthogonal projection H_f = I - 11^T/F on clean/weighted data!
        P_clean = np.where(valid, P, 0.0)
        # Subtract median across f per (n, e, t) for initial transient detection
        with np.errstate(all="ignore"):
            P_med_f = np.nanmedian(P, axis=2, keepdims=True)
        P_med_f = np.where(np.isfinite(P_med_f), P_med_f, 0.0)
        P_c0 = np.where(valid, P - P_med_f, 0.0)

        # Reshape to (S_tot, E, F) where S_tot = N * T
        M_obs = np.transpose(valid, (0, 3, 1, 2)).reshape(N * T, E, F)
        Y0 = np.transpose(P_c0, (0, 3, 1, 2)).reshape(N * T, E, F)
        Y_raw = np.transpose(P_clean, (0, 3, 1, 2)).reshape(N * T, E, F)
        S_tot = N * T

        # Initial noise scale & Huber weights on Y0
        # Helper: given S (R, F), build broadband-centered dictionary D (E, F, R)
        def make_D(S_cur):
            S_dc = S_cur - np.mean(S_cur, axis=1, keepdims=True)
            return L[:, None, :] * S_dc.T[None, :, :]  # (E, F, R)

        # Iterative robust estimation of (A, weights, sigma_e, deltas, coherent subspace)
        deltas = np.zeros(R, dtype=np.float64)
        S_cur = S_nom.copy()

        # Estimate initial per-electrode noise scale via MAD of high-pass frequency differences
        diff_f = np.diff(Y0, axis=2)  # (S_tot, E, F-1)
        m_diff = M_obs[:, :, :-1] & M_obs[:, :, 1:]
        sig_e = np.ones(E, dtype=np.float64)
        for e in range(E):
            vals = diff_f[:, e, :][m_diff[:, e, :]]
            if vals.size > 10:
                sig_e[e] = max(np.median(np.abs(vals)) / (0.6745 * np.sqrt(2.0)), 0.05)

        # Per-(s, e, f) robustness weights (initialized to 1 on valid, 0 on NaN)
        W = M_obs.astype(np.float64)
        # Initial broadband removal using weighted mean over f
        def remove_broadband(Y_in, W_in):
            w_sum = np.sum(W_in, axis=2, keepdims=True)
            mu_f = np.divide(np.sum(W_in * Y_in, axis=2, keepdims=True), w_sum,
                             out=np.zeros_like(w_sum), where=w_sum > 1e-12)
            return np.where(W_in > 0, Y_in - mu_f, 0.0)

        def solve_A_weighted(Y_in, W_in, D_cur, extra_atoms=None, ridge=1e-4):
            # Solve min_x sum_{e,f} w_{s,e,f} (Y_{s,e,f} - o_{s,e} - sum_r D_{e,f,r} a_r - sum_k U_{e,f,k} c_k)^2
            # By projecting out weighted broadband mean per (s, e)
            # D_cur: (E, F, R), extra_atoms: (E, F, K) or None
            if extra_atoms is not None and extra_atoms.shape[2] > 0:
                Phi = np.concatenate([D_cur, extra_atoms], axis=2)
            else:
                Phi = D_cur
            Q = Phi.shape[2]
            # Fast vectorized solve per sample s:
            # First demean Y_in and Phi along f with weights W_in[s, e, :]
            # Note: since W_in varies per (s, e, f), use exact Schur complement for broadband offset o_{s,e}
            w_sum = np.sum(W_in, axis=2)  # (S_tot, E)
            inv_w = np.where(w_sum > 1e-12, 1.0 / np.maximum(w_sum, 1e-12), 0.0)  # (S_tot, E)

            # Weighted sums along f
            wy = W_in * Y_in  # (S_tot, E, F)
            wy_sum = np.sum(wy, axis=2)  # (S_tot, E)
            # RHS_q = sum_{e,f} w_{s,e,f} Phi_{e,f,q} Y_{s,e,f} - sum_e (1/w_sum_{s,e}) (sum_f w Phi) (sum_f w Y)
            wPhi_sum = np.einsum("sef,efq->seq", W_in, Phi)  # (S_tot, E, Q)
            rhs = np.einsum("sef,efq->sq", wy, Phi) - np.einsum("se,seq,se->sq", inv_w, wPhi_sum, wy_sum)

            # Gram_{s, p, q} = sum_{e,f} w_{s,e,f} Phi_{e,f,p} Phi_{e,f,q} - sum_e inv_w_{s,e} wPhi_sum_{s,e,p} wPhi_sum_{s,e,q}
            Phi2 = Phi[:, :, :, None] * Phi[:, :, None, :]  # (E, F, Q, Q)
            G = np.einsum("sef,efpq->spq", W_in, Phi2) - np.einsum("se,sep,seq->spq", inv_w, wPhi_sum, wPhi_sum)
            G[:, np.arange(Q), np.arange(Q)] += ridge
            sol = np.linalg.solve(G, rhs[:, :, None])[:, :, 0]  # (S_tot, Q)
            return sol

        # Stage A: 2 rounds of robust WLS + transient downweighting + spectral shift estimation
        inv_var_e = 1.0 / (sig_e ** 2)
        W_cur = M_obs * inv_var_e[None, :, None]
        for outer in range(3):
            D_cur = make_D(S_cur)
            sol = solve_A_weighted(Y_raw, W_cur, D_cur, ridge=1e-3)
            # Compute broadband-centered residuals
            pred = np.einsum("sr,efr->sef", sol, D_cur)
            resid_raw = Y_raw - pred
            resid = remove_broadband(resid_raw, W_cur)

            # Update per-electrode noise scale & Huber/Tukey weights
            for e in range(E):
                m_e = M_obs[:, e, :]
                if m_e.any():
                    r_e = resid[:, e, :][m_e]
                    sig_e[e] = max(np.median(np.abs(r_e)) / 0.6745, 0.05)
            inv_var_e = 1.0 / (sig_e ** 2)

            # Strong transient suppression: check both per-(s,e,f) and per-(s,e) RMS
            z_sef = np.abs(resid) / sig_e[None, :, None]
            # Per-(s, e) robust energy across f
            z_se = np.sqrt(np.mean(np.where(M_obs, z_sef ** 2, 0.0), axis=2, keepdims=True))
            # Tukey-like weight for severe outliers + Huber for mild
            huber = np.where(z_sef <= 2.5, 1.0, 2.5 / np.maximum(z_sef, 1e-6))
            huber = np.where(z_sef > 5.0, (2.5 / np.maximum(z_sef, 1e-6)) ** 2, huber)
            elec_wt = np.where(z_se <= 3.5, 1.0, (3.5 / np.maximum(z_se, 1e-6)) ** 2)
            W_cur = M_obs * inv_var_e[None, :, None] * huber * elec_wt

            # Estimate spectral shifts delta_r in [-1, 1] by coordinate search on robust weighted residual
            if outer >= 0:
                D_all = make_D(S_cur)
                for r in range(R):
                    # Partial residual removing other sources
                    other = np.einsum("sq,efq->sef", sol, D_all) - sol[:, r:r+1, None] * D_all[None, :, :, r]
                    Y_part = remove_broadband(Y_raw - other, W_cur)
                    a_r = sol[:, r]  # (S_tot,)
                    # Objective as function of delta in [-1, 1]
                    # Weighted projection onto L[:, r] * (S_r(delta) - mean)
                    # Precompute S_part(e, f) = sum_s W_cur[s,e,f] a_r[s] Y_part[s,e,f]
                    # and W_aa(e, f) = sum_s W_cur[s,e,f] a_r[s]^2
                    # Wait: keep broadband centering exact for speed via pre-centered Y_part!
                    W_aY = np.einsum("s,sef,sef->ef", a_r, W_cur, Y_part)
                    W_aa = np.einsum("s,sef->ef", a_r * a_r, W_cur)
                    f_grid = np.arange(F, dtype=np.float64)
                    lr = L[:, r]
                    def obj(d):
                        s_r = np.exp(-0.5 * ((f_grid - (mu_nom[r] + d)) / sig_nom[r]) ** 2)
                        s_dc = s_r - np.mean(s_r)
                        atom = lr[:, None] * s_dc[None, :]
                        return float(np.sum(W_aa * (atom * atom)) - 2.0 * np.sum(W_aY * atom))
                    res_opt = minimize_scalar(obj, bounds=(-1.0, 1.0), method="bounded", options={"xatol": 1e-3})
                    deltas[r] = float(np.clip(res_opt.x, -1.0, 1.0))
                    S_cur = _eval_spectra(mu_nom, sig_nom, deltas, F)
                    D_all = make_D(S_cur)

        # Stage B: Identify unobserved coherent emissions from residuals & nonstationary covariance!
        # Let's form the broadband-centered, transient-cleaned residual matrix R_mat (S_tot, E*F)
        D_cur = make_D(S_cur)
        sol = solve_A_weighted(Y_raw, W_cur, D_cur, ridge=1e-3)
        pred = np.einsum("sr,efr->sef", sol, D_cur)
        resid = remove_broadband(Y_raw - pred, W_cur)

        # Impute missing/transient entries in residual using weighted clipping for SVD
        z_sef = np.abs(resid) / sig_e[None, :, None]
        # Soft-clip severe transients (> 5 sigma) while preserving coherent bursts (which are spatially+spectrally structured!)
        # Wait: coherent bursts have high z_sef across MANY electrodes simultaneously, whereas transients hit 1 electrode!
        # Crucial distinction!! A coherent emission has correlated energy across >= 3 electrodes at the same (s),
        # while an electrode transient is isolated to 1 (or 2) electrodes at time s!
        # Re-compute transient mask specifically targeting isolated electrode spikes:
        # Compare each electrode's residual energy at sample s to the median across electrodes at sample s!
        e_rms = np.sqrt(np.mean(np.where(M_obs, (resid / sig_e[None, :, None]) ** 2, np.nan), axis=2))  # (S_tot, E)
        med_e_rms = np.nanmedian(e_rms, axis=1, keepdims=True)
        mad_e_rms = np.nanmedian(np.abs(e_rms - med_e_rms), axis=1, keepdims=True) + 0.5
        is_trans_se = (e_rms > med_e_rms + 4.5 * mad_e_rms) & (e_rms > 3.5)
        is_trans_se = np.where(np.isfinite(e_rms), is_trans_se, False)

        # Build clean weight matrix that downweights ONLY isolated electrode transients (NOT coherent bursts!)
        W_coh = M_obs * inv_var_e[None, :, None] * np.where(is_trans_se[:, :, None], 0.01, 1.0)
        # Re-solve A without downweighting coherent bursts yet, to get clean residual for SVD
        sol = solve_A_weighted(Y_raw, W_coh, D_cur, ridge=1e-3)
        pred = np.einsum("sr,efr->sef", sol, D_cur)
        resid = remove_broadband(Y_raw - pred, W_coh)

        # Whiten residual by 1/sig_e and zero out missing + transient electrodes
        R_white = np.where(M_obs & (~is_trans_se[:, :, None]), resid / sig_e[None, :, None], 0.0)
        R_flat = R_white.reshape(S_tot, E * F)

        # Compute SVD of R_flat to find significant coherent artifact components above Marchenko-Pastur noise floor!
        # Note: in whitened units, pure noise has singular values <= sqrt(S_tot) + sqrt(E*F) ~ 38 + 14 = 52
        # Let's check actual noise floor from median singular value (robust MP calibration!)
        U_svd, s_svd, Vt_svd = np.linalg.svd(R_flat, full_matrices=False)
        # Noise singular value bulk median (indices 15..80)
        s_bulk = np.median(s_svd[15:80])
        # Threshold: coherent emissions stand clearly above noise bulk
        # Also verify nonstationarity / excess variance across epochs!
        K_max = 7
        cand_idx = []
        for k in range(K_max):
            if s_svd[k] > 1.75 * s_bulk:
                # Check epoch-level variance variation (nonstationarity / intermittency)
                u_ep = U_svd[:, k].reshape(N, T)
                ep_var = np.mean(u_ep ** 2, axis=1)
                ratio = np.percentile(ep_var, 90) / (np.percentile(ep_var, 20) + 1e-12)
                if s_svd[k] > 2.2 * s_bulk or ratio > 2.5:
                    cand_idx.append(k)

        K_est = len(cand_idx)
        # Refine coherent atoms P_k in the FULL space (including their overlap with D_cur!)
        # HOW? The residual SVD gives Q_perp P_k and approximate envelopes c_hat[s, k] = U_svd[:, k] * s_svd[k]!
        # Because A is independent of C, regressing the FULL broadband-centered observation Y_bc onto c_hat
        # recovers the TRUE FULL atom P_k (including its projection onto D_cur)!!
        # Wait: let's iterate 3 steps of alternating least squares between (A, C) and P_k, plus spectral shift refinement!
        extra_atoms = None
        if K_est > 0:
            # Initialize envelopes C_hat (S_tot, K_est) from residual SVD
            C_hat = U_svd[:, cand_idx] * s_svd[cand_idx][None, :]
            # Normalize columns of C_hat
            c_norms = np.std(C_hat, axis=0, keepdims=True) + 1e-12
            C_hat = C_hat / c_norms

            # Estimate full atoms P_k (E, F, K_est) by regressing Y_bc (total data, NOT residual!) onto C_hat!
            # Wait: C_hat from residual has ZERO correlation with A (since residual is orthogonal to D_cur!),
            # so E[Y_bc * C_hat^T] = E[(D A + P C + eps) * (Q_perp P C + Q_perp eps)^T] = P * Cov(C) * (Q_perp P)^T!
            # Wait: in the noisy case, Q_perp eps correlates slightly with eps in the orthogonal complement,
            # NOT with D A! Even better: project onto top-K and use epoch-variance-weighted regression
            # (or block-covariance contrast between high-artifact and low-artifact epochs) to eliminate eps bias!
            Y_bc = remove_broadband(Y_raw, W_coh)
            # Regress Y_bc on C_hat using valid non-transient weights
            # Since C_hat is orthogonal to D A, regressing Y_bc on C_hat recovers span(P) directly!
            P_atoms = np.zeros((E, F, K_est), dtype=np.float64)
            # Weight high-energy C_hat samples more to suppress noise correlation
            c_energy = np.sum(C_hat ** 2, axis=1)
            wt_hi = np.clip(c_energy / (np.median(c_energy) + 1e-6), 0.2, 5.0)
            for e in range(E):
                m_e = M_obs[:, e, 0] & (~is_trans_se[:, e])
                if np.sum(m_e) > K_est + 5:
                    w_e = wt_hi[m_e]
                    Cw = C_hat[m_e] * np.sqrt(w_e)[:, None]
                    Yw = Y_bc[m_e, e, :] * np.sqrt(w_e)[:, None]
                    # Ridge least squares
                    G_c = Cw.T @ Cw + 1e-2 * np.eye(K_est)
                    P_atoms[e] = np.linalg.solve(G_c, Cw.T @ Yw).T  # (F, K_est)
            # Remove broadband from P_atoms and normalize
            P_atoms -= np.mean(P_atoms, axis=1, keepdims=True)
            for k in range(K_est):
                nrm = np.linalg.norm(P_atoms[:, :, k])
                if nrm > 1e-8:
                    P_atoms[:, :, k] /= nrm

            # Alternating refinement of (A, C), P_atoms (low-rank), spectral shifts deltas, and transient weights!
            for it in range(3):
                # Re-estimate joint (A, C)
                sol_ac = solve_A_weighted(Y_raw, W_coh, D_cur, extra_atoms=P_atoms, ridge=1e-4)
                A_est = sol_ac[:, :R]
                C_est = sol_ac[:, R:]

                # Re-compute residuals and update sig_e & transient mask accurately!
                pred_all = np.einsum("sr,efr->sef", A_est, D_cur) + np.einsum("sk,efk->sef", C_est, P_atoms)
                resid_all = remove_broadband(Y_raw - pred_all, W_coh)
                for e in range(E):
                    m_e = M_obs[:, e, :] & (~is_trans_se[:, e, None])
                    if m_e.any():
                        sig_e[e] = max(np.median(np.abs(resid_all[:, e, :][m_e])) / 0.6745, 0.04)
                inv_var_e = 1.0 / (sig_e ** 2)
                z_all = np.abs(resid_all) / sig_e[None, :, None]
                huber = np.where(z_all <= 2.5, 1.0, 2.5 / np.maximum(z_all, 1e-6))
                huber = np.where(z_all > 4.5, (2.5 / np.maximum(z_all, 1e-6)) ** 3, huber)
                W_coh = M_obs * inv_var_e[None, :, None] * huber

                # Refine spectral shifts deltas with coherent emissions subtracted!
                Y_no_coh = Y_raw - np.einsum("sk,efk->sef", C_est, P_atoms)
                D_all = make_D(S_cur)
                for r in range(R):
                    other = np.einsum("sq,efq->sef", A_est, D_all) - A_est[:, r:r+1, None] * D_all[None, :, :, r]
                    Y_part = remove_broadband(Y_no_coh - other, W_coh)
                    a_r = A_est[:, r]
                    W_aY = np.einsum("s,sef,sef->ef", a_r, W_coh, Y_part)
                    W_aa = np.einsum("s,sef->ef", a_r * a_r, W_coh)
                    f_grid = np.arange(F, dtype=np.float64)
                    lr = L[:, r]
                    def obj(d):
                        s_r = np.exp(-0.5 * ((f_grid - (mu_nom[r] + d)) / sig_nom[r]) ** 2)
                        s_dc = s_r - np.mean(s_r)
                        atom = lr[:, None] * s_dc[None, :]
                        return float(np.sum(W_aa * (atom * atom)) - 2.0 * np.sum(W_aY * atom))
                    res_opt = minimize_scalar(obj, bounds=(-1.0, 1.0), method="bounded", options={"xatol": 1e-3})
                    deltas[r] = float(np.clip(res_opt.x, -1.0, 1.0))
                    S_cur = _eval_spectra(mu_nom, sig_nom, deltas, F)
                    D_all = make_D(S_cur)
                D_cur = D_all

                # Refine P_atoms from Y_no_A = Y_raw - D A using C_est, keeping rank-1 spatial-spectral structure!
                Y_no_A = remove_broadband(Y_raw - np.einsum("sr,efr->sef", A_est, D_cur), W_coh)
                for e in range(E):
                    w_ef = W_coh[:, e, :]  # (S_tot, F)
                    # Solve per frequency bin
                    for f_i in range(F):
                        wf = w_ef[:, f_i]
                        if np.sum(wf) > 1e-6:
                            Cw = C_est * np.sqrt(wf)[:, None]
                            yw = Y_no_A[:, e, f_i] * np.sqrt(wf)
                            P_atoms[e, f_i] = np.linalg.solve(Cw.T @ Cw + 1e-2 * np.eye(K_est), Cw.T @ yw)
                P_atoms -= np.mean(P_atoms, axis=1, keepdims=True)
                for k in range(K_est):
                    nrm = np.linalg.norm(P_atoms[:, :, k])
                    if nrm > 1e-8:
                        P_atoms[:, :, k] /= nrm
            extra_atoms = P_atoms

        # Final solve for A with exact heteroscedastic + transient weights and coherent atoms
        sol_final = solve_A_weighted(Y_raw, W_coh, D_cur, extra_atoms=extra_atoms, ridge=1e-4)
        A_hat = sol_final[:, :R].reshape(N, T, R).transpose(0, 2, 1)
        return np.clip(A_hat, -2.0, 2.0).astype(np.float64)

    def calibrate(self, response, basis, paired):
        R_all = np.asarray(response, dtype=np.float64)  # (N, 6, 10)
        B_maps = np.asarray(basis, dtype=np.float64)    # (6, Z, Y, X)
        Y_vol = np.asarray(paired, dtype=np.float64)    # (M, Z, Y, X)
        N, R, T = R_all.shape
        M = Y_vol.shape[0]

        # Tissue mask: voxels where any basis map > 0 or paired != 0
        mask = (np.max(np.abs(B_maps), axis=0) > 0) | (np.max(np.abs(Y_vol), axis=0) > 0)
        # Design matrix on tissue voxels: 6 basis maps + 1 constant column for common offset!
        X_sp = np.column_stack([B_maps[r, mask] for r in range(R)] + [np.ones(int(mask.sum()), dtype=np.float64)])
        # Unmix paired volumes -> (M, R+1)
        Y_flat = Y_vol[:, mask]  # (M, n_vox)
        # OLS unmixing across ~900 tissue voxels removes common offset cleanly!
        theta = np.linalg.lstsq(X_sp, Y_flat.T, rcond=None)[0].T  # (M, R+1)
        B_obs = theta[:, :R]  # (M, R)

        # Fit smooth HRF weights w_r (length 10) per region using IRLS (Huber/Tukey) + 2nd-diff smoothness + ridge
        D2 = np.zeros((T - 2, T), dtype=np.float64)
        for i in range(T - 2):
            D2[i, i] = 1.0
            D2[i, i + 1] = -2.0
            D2[i, i + 2] = 1.0
        P_smooth = D2.T @ D2
        # Mild boundary penalty at earliest lag t=0 (lag 25s, near zero)
        P_edge = np.zeros((T, T), dtype=np.float64)
        P_edge[0, 0] = 1.0
        P_reg = 0.6 * P_smooth + 0.08 * np.eye(T) + 0.25 * P_edge

        B_query = np.zeros((N - M, R), dtype=np.float64)
        for r in range(R):
            Xr = R_all[:M, r, :]  # (M, 10)
            yr = B_obs[:, r]      # (M,)
            w_m = np.ones(M, dtype=np.float64)
            # IRLS for regional outliers in calibration volumes
            for it in range(12):
                Xw = Xr * np.sqrt(w_m)[:, None]
                yw = yr * np.sqrt(w_m)
                w_hrf = np.linalg.solve(Xw.T @ Xw + P_reg, Xw.T @ yw)
                res = yr - Xr @ w_hrf
                mad = max(np.median(np.abs(res)) / 0.6745, 0.04)
                z = np.abs(res) / mad
                # Tukey biweight / Huber hybrid
                c_tuk = 4.0
                w_m = np.where(z < c_tuk, (1.0 - (z / c_tuk) ** 2) ** 2, 1e-4)
            B_query[:, r] = R_all[M:, r, :] @ w_hrf

        return np.clip(B_query, -4.0, 4.0).astype(np.float64)


# ---------------------------------------------------------------------------
# 2. Strong Competent Baseline (clean classical solver: handles NaN, broadband,
#    heteroscedastic noise, Huber transients, tissue offset + smooth Huber HRF,
#    but NO spectral shift adaptation and NO coherent emission subspace unmixing)
# ---------------------------------------------------------------------------
class StrongCompetentBaseline:
    def restore(self, power, lead, spectra):
        P = np.asarray(power, dtype=np.float64)
        L = np.asarray(lead, dtype=np.float64)
        S = np.asarray(spectra, dtype=np.float64)
        N, E, F, T = P.shape
        R = L.shape[1]
        valid = np.isfinite(P)
        Y_raw = np.where(valid, P, 0.0).transpose(0, 3, 1, 2).reshape(N * T, E, F)
        M_obs = valid.transpose(0, 3, 1, 2).reshape(N * T, E, F)
        S_dc = S - np.mean(S, axis=1, keepdims=True)
        D = L[:, None, :] * S_dc.T[None, :, :]  # (E, F, R)

        sig_e = np.ones(E, dtype=np.float64)
        W_cur = M_obs.astype(np.float64)
        for _ in range(3):
            w_sum = np.sum(W_cur, axis=2)
            inv_w = np.where(w_sum > 1e-12, 1.0 / np.maximum(w_sum, 1e-12), 0.0)
            wy = W_cur * Y_raw
            wy_sum = np.sum(wy, axis=2)
            wD_sum = np.einsum("sef,efr->ser", W_cur, D)
            rhs = np.einsum("sef,efr->sr", wy, D) - np.einsum("se,ser,se->sr", inv_w, wD_sum, wy_sum)
            D2 = D[:, :, :, None] * D[:, :, None, :]
            G = np.einsum("sef,efpq->spq", W_cur, D2) - np.einsum("se,sep,seq->spq", inv_w, wD_sum, wD_sum)
            G[:, np.arange(R), np.arange(R)] += 1e-3
            sol = np.linalg.solve(G, rhs[:, :, None])[:, :, 0]
            pred = np.einsum("sr,efr->sef", sol, D)
            # Broadband centered residual
            mu_r = np.divide(np.sum(W_cur * (Y_raw - pred), axis=2, keepdims=True),
                             np.sum(W_cur, axis=2, keepdims=True),
                             out=np.zeros((N * T, E, 1)), where=np.sum(W_cur, axis=2, keepdims=True) > 1e-12)
            resid = np.where(M_obs, Y_raw - pred - mu_r, 0.0)
            for e in range(E):
                if M_obs[:, e, :].any():
                    sig_e[e] = max(np.median(np.abs(resid[:, e, :][M_obs[:, e, :]])) / 0.6745, 0.05)
            z = np.abs(resid) / sig_e[None, :, None]
            huber = np.where(z <= 2.5, 1.0, 2.5 / np.maximum(z, 1e-6))
            W_cur = M_obs * (1.0 / (sig_e ** 2))[None, :, None] * huber

        A_hat = sol.reshape(N, T, R).transpose(0, 2, 1)
        return np.clip(A_hat, -2.0, 2.0).astype(np.float64)

    def calibrate(self, response, basis, paired):
        R_all = np.asarray(response, dtype=np.float64)
        B_maps = np.asarray(basis, dtype=np.float64)
        Y_vol = np.asarray(paired, dtype=np.float64)
        N, R, T = R_all.shape
        M = Y_vol.shape[0]
        mask = (np.max(np.abs(B_maps), axis=0) > 0) | (np.max(np.abs(Y_vol), axis=0) > 0)
        X_sp = np.column_stack([B_maps[r, mask] for r in range(R)] + [np.ones(int(mask.sum()))])
        B_obs = np.linalg.lstsq(X_sp, Y_vol[:, mask].T, rcond=None)[0].T[:, :R]
        D2 = np.zeros((T - 2, T))
        for i in range(T - 2):
            D2[i, i:i+3] = [1.0, -2.0, 1.0]
        P_reg = 0.5 * (D2.T @ D2) + 0.1 * np.eye(T)
        B_q = np.zeros((N - M, R))
        for r in range(R):
            Xr, yr = R_all[:M, r, :], B_obs[:, r]
            w_m = np.ones(M)
            for _ in range(8):
                Xw = Xr * np.sqrt(w_m)[:, None]
                yw = yr * np.sqrt(w_m)
                w_hrf = np.linalg.solve(Xw.T @ Xw + P_reg, Xw.T @ yw)
                res = yr - Xr @ w_hrf
                mad = max(np.median(np.abs(res)) / 0.6745, 0.05)
                z = np.abs(res) / mad
                w_m = np.where(z <= 2.5, 1.0, 2.5 / np.maximum(z, 1e-6))
            B_q[:, r] = R_all[M:, r, :] @ w_hrf
        return np.clip(B_q, -4.0, 4.0).astype(np.float64)


# ---------------------------------------------------------------------------
# 3. Decoupled / Naive Baseline (ignores broadband, transients, shifts, coh, offsets)
# ---------------------------------------------------------------------------
class DecoupledNaiveBaseline:
    def restore(self, power, lead, spectra):
        P = np.nan_to_num(np.asarray(power, dtype=np.float64), nan=0.0)
        L = np.asarray(lead, dtype=np.float64)
        S = np.asarray(spectra, dtype=np.float64)
        N, E, F, T = P.shape
        R = L.shape[1]
        D = (L[:, None, :] * S.T[None, :, :]).reshape(E * F, R)
        Y = P.transpose(0, 3, 1, 2).reshape(N * T, E * F)
        sol = np.linalg.lstsq(D, Y.T, rcond=None)[0].T
        return np.clip(sol.reshape(N, T, R).transpose(0, 2, 1), -2.0, 2.0)

    def calibrate(self, response, basis, paired):
        R_all = np.asarray(response, dtype=np.float64)
        B_maps = np.asarray(basis, dtype=np.float64)
        Y_vol = np.asarray(paired, dtype=np.float64)
        N, R, T = R_all.shape
        M = Y_vol.shape[0]
        X_sp = B_maps.reshape(R, -1).T
        B_obs = np.linalg.lstsq(X_sp, Y_vol.reshape(M, -1).T, rcond=None)[0].T
        B_q = np.zeros((N - M, R))
        for r in range(R):
            Xr, yr = R_all[:M, r, :], B_obs[:, r]
            w_hrf = np.linalg.solve(Xr.T @ Xr + 0.1 * np.eye(T), Xr.T @ yr)
            B_q[:, r] = R_all[M:, r, :] @ w_hrf
        return np.clip(B_q, -4.0, 4.0)


def eval_solver(name, solver, n_subj=3):
    t0 = time.perf_counter()
    reg_scores = []
    for ri, spec in enumerate(REGIME_SPECS):
        sc_list = []
        for si in range(n_subj):
            subj = generate_subject(ri, si)
            A_hat = solver.restore(subj["power"], subj["lead"], subj["spectra"])
            resp = features(A_hat.astype(np.float32), subj["spectra"])
            B_hat = solver.calibrate(resp, subj["basis"].astype(np.float32), subj["paired"])
            V_hat = volumes(B_hat.astype(np.float64), subj["basis"].astype(np.float64))
            sc_list.append(score_subject(A_hat, B_hat, V_hat, subj))
        mean_reg = {k: float(np.mean([s[k] for s in sc_list])) for k in POOLED_LIMITS}
        reg_scores.append((spec["name"], mean_reg))
    dt = time.perf_counter() - t0
    pooled = {k: float(np.mean([r[1][k] for r in reg_scores])) for k in POOLED_LIMITS}
    max_reg = {k: float(np.max([r[1][k] for r in reg_scores])) for k in POOLED_LIMITS}
    print(f"\n=== {name} ({dt:.2f}s for {12*n_subj} subjects) ===")
    print("Metric      | Pooled (Lim)    [Headroom] | MaxReg (Lim)    [Headroom]")
    for k in ["source", "volume", "structure", "active", "quiet"]:
        pl, rl = POOLED_LIMITS[k], REGIME_LIMITS[k]
        pv, rv = pooled[k], max_reg[k]
        ph = (pl - pv) / pl * 100.0
        rh = (rl - rv) / rl * 100.0
        print(f"{k:11s} | {pv:.4f} ({pl:.4f}) [{ph:+5.1f}%] | {rv:.4f} ({rl:.4f}) [{rh:+5.1f}%]")
    for rname, m in reg_scores:
        flags = [k for k in POOLED_LIMITS if m[k] > REGIME_LIMITS[k]]
        flag_str = "FAIL:" + ",".join(flags) if flags else "PASS"
        print(f"  {rname:42s} src={m['source']:.3f} vol={m['volume']:.3f} str={m['structure']:.4f} act={m['active']:.3f} qui={m['quiet']:.3f} [{flag_str}]")


if __name__ == "__main__":
    eval_solver("BlindReferenceSolver", BlindReferenceSolver(), n_subj=3)
    eval_solver("StrongCompetentBaseline", StrongCompetentBaseline(), n_subj=3)
    eval_solver("DecoupledNaiveBaseline", DecoupledNaiveBaseline(), n_subj=3)
