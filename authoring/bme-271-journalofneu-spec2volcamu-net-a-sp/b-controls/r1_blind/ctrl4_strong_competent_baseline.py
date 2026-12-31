import numpy as np
import torch.nn as nn
from instrument import features, maps, volumes


class SpectrogramEncoder(nn.Module):
    def restore(self, power, lead, spectra):
        # Strong competent baseline (Stage 1):
        # Per-run cap shift grid search + spectral shift search + broadband offset +
        # residual SVD interference deflation + Huber IRLS, using standard classical heuristics.
        P = np.asarray(power, dtype=np.float64)
        L0 = np.asarray(lead, dtype=np.float64)
        S0 = np.asarray(spectra, dtype=np.float64)
        N, E, F, T = P.shape
        n_per_run = N // 3
        f_grid = np.arange(F, dtype=np.float64)

        # Recover nominal Gaussian parameters (mu, sigma) from log(spectra)
        mus = np.zeros(6, dtype=np.float64)
        sigmas = np.ones(6, dtype=np.float64)
        X_poly = np.stack([f_grid ** 2, f_grid, np.ones(F)], axis=1)
        for r in range(6):
            y_log = np.log(np.maximum(S0[r], 1e-12))
            a2, a1, _ = np.linalg.lstsq(X_poly, y_log, rcond=None)[0]
            sig2 = max(0.05, -1.0 / (2.0 * min(a2, -1e-4)))
            sigmas[r] = np.sqrt(sig2)
            mus[r] = a1 * sig2

        def shifted_lead(d):
            ad = abs(d)
            if ad == 0.0:
                return L0
            step = 1 if d > 0 else -1
            idx = (np.arange(E) - step) % E
            return (1.0 - ad) * L0 + ad * L0[idx]

        def shifted_spec(deltas):
            return np.exp(-0.5 * ((f_grid[None, :] - (mus[:, None] + deltas[:, None])) / sigmas[:, None]) ** 2)

        def build_atoms(L, S):
            # (E*F, 6)
            return (L[:, None, :] * S.T[None, :, :]).reshape(E * F, 6)

        A_out = np.zeros((N, 6, T), dtype=np.float64)

        for run_idx in range(3):
            s0 = run_idx * n_per_run
            s1 = s0 + n_per_run
            Pr = P[s0:s1]  # (Nr, E, F, T)
            Nr = s1 - s0

            # Robust median broadband offset per electrode
            bb = np.zeros(E, dtype=np.float64)
            for e in range(E):
                vals = Pr[:, e, :, :]
                fin = np.isfinite(vals)
                if np.any(fin):
                    bb[e] = float(np.median(vals[fin]))
            Pr_c = Pr - bb[None, :, None, None]

            # Reshape to (E*F, Nr*T) and fill NaN with 0 for coarse parameter search
            Y_flat = Pr_c.transpose(1, 2, 0, 3).reshape(E * F, Nr * T)
            fin_flat = np.isfinite(Y_flat)
            # Clip extreme transients for coarse search
            med_abs = np.nanmedian(np.abs(Y_flat)) + 1e-6
            Y_clip = np.where(fin_flat, np.clip(Y_flat, -6.0 * med_abs, 6.0 * med_abs), 0.0)

            # Coarse grid search for cap shift d
            best_d = 0.0
            best_score = -1.0
            S_cur = shifted_spec(np.zeros(6))
            for d_cand in np.linspace(-1.0, 1.0, 21):
                M = build_atoms(shifted_lead(d_cand), S_cur)
                Q, _ = np.linalg.qr(M)
                proj = Q.T @ Y_clip
                score = float(np.sum(proj * proj))
                if score > best_score:
                    best_score = score
                    best_d = float(d_cand)

            L_cur = shifted_lead(best_d)
            deltas = np.zeros(6, dtype=np.float64)
            # Coordinate search for spectral peak shifts delta_r
            for _it in range(2):
                for r in range(6):
                    best_del = deltas[r]
                    best_s = -1.0
                    for cand in np.linspace(-1.25, 1.25, 21):
                        dtmp = deltas.copy()
                        dtmp[r] = cand
                        M = build_atoms(L_cur, shifted_spec(dtmp))
                        Q, _ = np.linalg.qr(M)
                        proj = Q.T @ Y_clip
                        sc = float(np.sum(proj * proj))
                        if sc > best_s:
                            best_s = sc
                            best_del = float(cand)
                    deltas[r] = best_del

            S_cur = shifted_spec(deltas)
            M_neu = build_atoms(L_cur, S_cur)  # (192, 6)

            # Estimate top-3 coherent interference basis from residuals via SVD
            Q_neu, _ = np.linalg.qr(M_neu)
            Y_res = Y_clip - Q_neu @ (Q_neu.T @ Y_clip)
            U_svd, s_svd, _ = np.linalg.svd(Y_res, full_matrices=False)
            n_int = 3 if (len(s_svd) > 3 and s_svd[2] > 1.8 * np.median(s_svd[6:30])) else 2
            U_int = U_svd[:, :n_int]
            D_full = np.concatenate([M_neu, U_int], axis=1)  # (192, 6 + n_int)
            K_tot = D_full.shape[1]

            # Per-epoch Huber IRLS ignoring NaN electrodes
            D_ef = D_full.reshape(E, F, K_tot)
            for n_loc in range(Nr):
                valid_e = np.all(np.isfinite(Pr_c[n_loc]), axis=(1, 2))
                if int(np.sum(valid_e)) < 6:
                    continue
                X = D_ef[valid_e].reshape(-1, K_tot)
                Y = Pr_c[n_loc, valid_e].reshape(-1, T)
                reg = np.diag([1e-3] * 6 + [1e-4] * n_int)
                coef = np.linalg.solve(X.T @ X + reg, X.T @ Y)
                for _irls in range(3):
                    res = Y - X @ coef
                    mad = np.median(np.abs(res)) * 1.4826 + 1e-4
                    thresh = 2.0 * mad
                    abs_r = np.abs(res)
                    w = np.where(abs_r <= thresh, 1.0, thresh / (abs_r + 1e-12))
                    for t in range(T):
                        wt = w[:, t]
                        Xw = X * wt[:, None]
                        coef[:, t] = np.linalg.solve(Xw.T @ X + reg, Xw.T @ Y[:, t])
                A_out[s0 + n_loc] = np.clip(coef[:6], -2.0, 2.0)

        return A_out.astype(np.float64)

    def forward(self, power, lead, spectra):
        a = self.restore(power, lead, spectra)
        return a, features(a, spectra)


class VolumeDecoder(nn.Module):
    def calibrate(self, response, basis, paired):
        # Strong competent classical baseline (Stage 2):
        # Correctly unmixes paired volumes with tissue-offset nuisance column,
        # uses Huber-robust regression for outlier immunity, and fits a linear
        # spatiotemporal HRF + neighbor coupling (WITHOUT nonlinear vascular gain(H, k)).
        R = np.asarray(response, dtype=np.float64)
        B_map = np.asarray(basis, dtype=np.float64).reshape(6, -1)
        Y_vol = np.asarray(paired, dtype=np.float64).reshape(paired.shape[0], -1)
        M = paired.shape[0]

        mask_flat = np.any(B_map > 0.0, axis=0)
        Bm = B_map[:, mask_flat].T  # (Vm, 6)
        Bm_aug = np.concatenate([Bm, np.ones((Bm.shape[0], 1), dtype=np.float64)], axis=1)
        Ym = Y_vol[:, mask_flat].T  # (Vm, M)
        B_paired = np.linalg.lstsq(Bm_aug, Ym, rcond=None)[0][:6].T  # (M, 6)

        R_tr = R[:M]  # (M, 6, 10)
        R_q = R[M:]   # (N-M, 6, 10)
        B_pred = np.zeros((R_q.shape[0], 6), dtype=np.float64)

        # For each region r, fit Huber-robust ridge on own + two ring neighbors' responses
        for r in range(6):
            r_prev = (r - 1) % 6
            r_next = (r + 1) % 6
            X_tr = np.concatenate([R_tr[:, r, :], R_tr[:, r_prev, :], R_tr[:, r_next, :]], axis=1)
            X_q = np.concatenate([R_q[:, r, :], R_q[:, r_prev, :], R_q[:, r_next, :]], axis=1)
            y = B_paired[:, r]
            reg = np.diag([1.2] * 10 + [3.5] * 20)
            w = np.linalg.solve(X_tr.T @ X_tr + reg, X_tr.T @ y)
            for _it in range(8):
                res = y - X_tr @ w
                scale = np.median(np.abs(res)) * 1.4826 + 0.05
                c = 1.5 * scale
                wt = np.where(np.abs(res) <= c, 1.0, c / (np.abs(res) + 1e-12))
                Xw = X_tr * wt[:, None]
                w = np.linalg.solve(Xw.T @ X_tr + reg, Xw.T @ y)
            B_pred[:, r] = X_q @ w

        return np.clip(B_pred, -4.0, 4.0).astype(np.float64)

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
