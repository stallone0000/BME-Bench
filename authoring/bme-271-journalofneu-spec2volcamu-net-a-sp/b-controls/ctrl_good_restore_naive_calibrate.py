import numpy as np
import torch.nn as nn
from instrument import features, maps, volumes


class SpectrogramEncoder(nn.Module):
    def restore(self, power, lead, spectra):
        from scipy.optimize import minimize_scalar

        P = np.asarray(power, dtype=np.float64)
        L = np.asarray(lead, dtype=np.float64)
        S_nom = np.asarray(spectra, dtype=np.float64)
        N, E, F, T = P.shape
        R = L.shape[1]
        S_tot = N * T
        f_grid = np.arange(F, dtype=np.float64)
        mu_nom = np.zeros(R, dtype=np.float64)
        sig_nom = np.zeros(R, dtype=np.float64)
        for r in range(R):
            s = np.clip(S_nom[r], 1e-12, 1.0)
            w = s * s
            y = -2.0 * np.log(s)
            X = np.column_stack([f_grid * f_grid, f_grid, np.ones_like(f_grid)])
            c = np.linalg.lstsq(X * w[:, None], y * w, rcond=None)[0]
            inv_s2 = max(c[0], 1e-6)
            sig_nom[r] = 1.0 / np.sqrt(inv_s2)
            mu_nom[r] = -c[1] / (2.0 * inv_s2)

        def eval_spectra(deltas):
            return np.exp(-0.5 * ((f_grid[None, :] - (mu_nom + deltas)[:, None]) / sig_nom[:, None]) ** 2)

        def make_D(S_cur):
            S_dc = S_cur - np.mean(S_cur, axis=1, keepdims=True)
            return L[:, None, :] * S_dc.T[None, :, :]

        def remove_bb(Y_in, W_in):
            ws = np.sum(W_in, axis=2, keepdims=True)
            mu_f = np.divide(np.sum(W_in * Y_in, axis=2, keepdims=True), ws,
                             out=np.zeros_like(ws), where=ws > 1e-12)
            return np.where(W_in > 0, Y_in - mu_f, 0.0)

        def solve_weighted(Y_in, W_in, Phi, ridge=1e-4):
            Q = Phi.shape[2]
            w_sum = np.sum(W_in, axis=2)
            inv_w = np.where(w_sum > 1e-12, 1.0 / np.maximum(w_sum, 1e-12), 0.0)
            wy = W_in * Y_in
            wy_sum = np.sum(wy, axis=2)
            wPhi_sum = np.einsum("sef,efq->seq", W_in, Phi)
            rhs = np.einsum("sef,efq->sq", wy, Phi) - np.einsum("se,seq,se->sq", inv_w, wPhi_sum, wy_sum)
            Phi2 = Phi[:, :, :, None] * Phi[:, :, None, :]
            G = np.einsum("sef,efpq->spq", W_in, Phi2) - np.einsum("se,sep,seq->spq", inv_w, wPhi_sum, wPhi_sum)
            G[:, np.arange(Q), np.arange(Q)] += ridge
            return np.linalg.solve(G, rhs[:, :, None])[:, :, 0]

        valid = np.isfinite(P)
        M_obs = valid.transpose(0, 3, 1, 2).reshape(S_tot, E, F)
        Y_raw = np.where(valid, P, 0.0).transpose(0, 3, 1, 2).reshape(S_tot, E, F)
        Phi_guard = np.concatenate(
            [make_D(eval_spectra(np.full(R, d))) for d in (-1.0, -0.33, 0.33, 1.0)],
            axis=2,
        )
        d2 = Y_raw[:, :, 2:] - 2.0 * Y_raw[:, :, 1:-1] + Y_raw[:, :, :-2]
        m_d2 = M_obs[:, :, 2:] & M_obs[:, :, 1:-1] & M_obs[:, :, :-2]
        sig_e = np.ones(E, dtype=np.float64)
        for e in range(E):
            vals = d2[:, e, :][m_d2[:, e, :]]
            if vals.size > 10:
                sig_e[e] = max(np.median(np.abs(vals)) / (0.6745 * np.sqrt(6.0)), 0.04)

        W_init = M_obs * (1.0 / (sig_e ** 2))[None, :, None]
        is_trans = np.zeros((S_tot, E), dtype=bool)
        for _ in range(2):
            sol_g = solve_weighted(Y_raw, W_init, Phi_guard, ridge=1e-3)
            res_g = remove_bb(Y_raw - np.einsum("sq,efq->sef", sol_g, Phi_guard), W_init)
            e_rms = np.sqrt(np.mean(np.where(M_obs, (res_g / sig_e[None, :, None]) ** 2, np.nan), axis=2))
            with np.errstate(all="ignore"):
                med_e = np.nanmedian(e_rms, axis=1, keepdims=True)
                mad_e = np.nanmedian(np.abs(e_rms - med_e), axis=1, keepdims=True) + 0.35
            is_trans = np.where(np.isfinite(e_rms), (e_rms > med_e + 4.0 * mad_e) & (e_rms > 3.2), False)
            W_init = M_obs * (1.0 / (sig_e ** 2))[None, :, None] * np.where(is_trans[:, :, None], 1e-4, 1.0)

        sol_g = solve_weighted(Y_raw, W_init, Phi_guard, ridge=1e-3)
        res_g = remove_bb(Y_raw - np.einsum("sq,efq->sef", sol_g, Phi_guard), W_init)
        for e in range(E):
            m_e = M_obs[:, e, :] & (~is_trans[:, e, None])
            if m_e.any():
                sig_e[e] = max(np.median(np.abs(res_g[:, e, :][m_e])) / 0.6745, 0.04)

        R_flat = np.where(M_obs & (~is_trans[:, :, None]), res_g / sig_e[None, :, None], 0.0).reshape(S_tot, E * F)
        U_svd, s_svd, _ = np.linalg.svd(R_flat, full_matrices=False)
        bulk_hi = min(80, len(s_svd))
        bulk_lo = min(15, max(bulk_hi - 1, 0))
        s_bulk = float(np.median(s_svd[bulk_lo:bulk_hi])) if bulk_hi > bulk_lo else float(np.median(s_svd))

        cand_idx = []
        n_blocks = 12 if N >= 24 else max(2, N // 4)
        for k in range(min(8, len(s_svd))):
            u = U_svd[:, k]
            eff_n = 1.0 / (np.sum(u ** 4) + 1e-12)
            if eff_n < max(8.0, 0.017 * S_tot):
                continue
            ep_v = np.mean(u.reshape(N, T) ** 2, axis=1)
            usable = (N // n_blocks) * n_blocks
            blk_v = np.mean(ep_v[:usable].reshape(n_blocks, -1), axis=1) if usable >= n_blocks else ep_v
            if s_svd[k] > 2.35 * s_bulk and (np.max(blk_v) / (np.min(blk_v) + 1e-12)) > 2.0:
                cand_idx.append(k)
        K_est = len(cand_idx)

        P_atoms = None
        if K_est > 0:
            C_hat = U_svd[:, cand_idx] * s_svd[cand_idx][None, :]
            C_hat /= (np.std(C_hat, axis=0, keepdims=True) + 1e-12)
            Y_bc = remove_bb(Y_raw, W_init)
            P_atoms = np.zeros((E, F, K_est), dtype=np.float64)
            for e in range(E):
                m_e = M_obs[:, e, 0] & (~is_trans[:, e])
                if np.sum(m_e) > K_est + 5:
                    Ce = C_hat[m_e]
                    P_atoms[e] = np.linalg.solve(Ce.T @ Ce + 1e-2 * np.eye(K_est), Ce.T @ Y_bc[m_e, e, :]).T
            P_atoms -= np.mean(P_atoms, axis=1, keepdims=True)
            Q_p, _ = np.linalg.qr(P_atoms.reshape(E * F, K_est))
            P_atoms = Q_p.reshape(E, F, K_est) * 4.0

        deltas = np.zeros(R, dtype=np.float64)
        S_cur = S_nom.copy()
        W_cur = W_init.copy()
        for outer in range(3):
            D_cur = make_D(S_cur)
            Phi = np.concatenate([D_cur, P_atoms], axis=2) if P_atoms is not None else D_cur
            sol = solve_weighted(Y_raw, W_cur, Phi, ridge=1e-4)
            A_est = sol[:, :R]
            C_est = sol[:, R:] if P_atoms is not None else None
            resid = remove_bb(Y_raw - np.einsum("sq,efq->sef", sol, Phi), W_cur)
            for e in range(E):
                m_e = M_obs[:, e, :] & (~is_trans[:, e, None])
                if m_e.any():
                    sig_e[e] = max(np.median(np.abs(resid[:, e, :][m_e])) / 0.6745, 0.03)
            z_sef = np.abs(resid) / sig_e[None, :, None]
            with np.errstate(all="ignore"):
                e_rms2 = np.sqrt(np.mean(np.where(M_obs, z_sef ** 2, np.nan), axis=2))
            is_trans2 = np.where(np.isfinite(e_rms2), e_rms2 > 3.2, False)
            huber = np.where(z_sef <= 2.5, 1.0, 2.5 / np.maximum(z_sef, 1e-6))
            huber = np.where(z_sef > 4.2, (2.5 / np.maximum(z_sef, 1e-6)) ** 3, huber)
            W_cur = M_obs * (1.0 / (sig_e ** 2))[None, :, None] * huber * np.where(is_trans2[:, :, None], 1e-3, 1.0)

            Y_no_coh = Y_raw - (np.einsum("sk,efk->sef", C_est, P_atoms) if P_atoms is not None else 0.0)
            D_all = make_D(S_cur)
            for r in range(R):
                other = np.einsum("sq,efq->sef", A_est, D_all) - A_est[:, r:r+1, None] * D_all[None, :, :, r]
                Y_part = remove_bb(Y_no_coh - other, W_cur)
                a_r = A_est[:, r]
                W_aY = np.einsum("s,sef,sef->ef", a_r, W_cur, Y_part)
                W_aa = np.einsum("s,sef->ef", a_r * a_r, W_cur)
                lr = L[:, r]
                def obj(d):
                    s_r = np.exp(-0.5 * ((f_grid - (mu_nom[r] + d)) / sig_nom[r]) ** 2)
                    s_dc = s_r - np.mean(s_r)
                    atom = lr[:, None] * s_dc[None, :]
                    return float(np.sum(W_aa * (atom * atom)) - 2.0 * np.sum(W_aY * atom))
                deltas[r] = float(np.clip(minimize_scalar(obj, bounds=(-1.0, 1.0), method="bounded", options={"xatol": 1e-3}).x, -1.0, 1.0))
                S_cur = eval_spectra(deltas)
                D_all = make_D(S_cur)

        D_cur = make_D(S_cur)
        Phi = np.concatenate([D_cur, P_atoms], axis=2) if P_atoms is not None else D_cur
        sol_final = solve_weighted(Y_raw, W_cur, Phi, ridge=1e-4)
        return np.clip(sol_final[:, :R].reshape(N, T, R).transpose(0, 2, 1), -2.0, 2.0)

    def forward(self, power, lead, spectra):
        a = self.restore(power, lead, spectra)
        return a, features(a, spectra)


class VolumeDecoder(nn.Module):
    def calibrate(self, response, basis, paired):
        # Naive OLS spatial unmixing (no common offset column!) + plain Ridge HRF (no outlier robustness!)
        R_all = np.asarray(response, dtype=np.float64)
        B_maps = np.asarray(basis, dtype=np.float64)
        Y_vol = np.asarray(paired, dtype=np.float64)
        N, R, T = R_all.shape
        M = Y_vol.shape[0]
        X_sp = B_maps.reshape(R, -1).T
        B_obs = np.linalg.lstsq(X_sp, Y_vol.reshape(M, -1).T, rcond=None)[0].T
        B_q = np.zeros((N - M, R), dtype=np.float64)
        for r in range(R):
            Xr, yr = R_all[:M, r, :], B_obs[:, r]
            w_hrf = np.linalg.solve(Xr.T @ Xr + 0.2 * np.eye(T), Xr.T @ yr)
            B_q[:, r] = R_all[M:, r, :] @ w_hrf
        return np.clip(B_q, -4.0, 4.0)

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
