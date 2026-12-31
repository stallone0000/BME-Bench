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

        valid = np.isfinite(P)
        M_obs = valid.transpose(0, 3, 1, 2).reshape(S_tot, E, F)
        Y_raw = np.where(valid, P, 0.0).transpose(0, 3, 1, 2).reshape(S_tot, E, F)

        def make_D(S_cur):
            S_dc = S_cur - np.mean(S_cur, axis=1, keepdims=True)
            return L[:, None, :] * S_dc.T[None, :, :]

        def remove_bb(Y_in, W_in):
            ws = np.sum(W_in, axis=2, keepdims=True)
            mu_f = np.divide(np.sum(W_in * Y_in, axis=2, keepdims=True), ws,
                             out=np.zeros_like(ws), where=ws > 1e-12)
            return np.where(W_in > 0, Y_in - mu_f, 0.0)

        sig_e = np.ones(E, dtype=np.float64)
        deltas = np.zeros(R, dtype=np.float64)
        S_cur = S_nom.copy()
        W_cur = M_obs.astype(np.float64)
        sol = np.zeros((S_tot, R), dtype=np.float64)

        for _ in range(4):
            D = make_D(S_cur)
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
            resid = remove_bb(Y_raw - pred, W_cur)
            for e in range(E):
                if M_obs[:, e, :].any():
                    sig_e[e] = max(np.median(np.abs(resid[:, e, :][M_obs[:, e, :]])) / 0.6745, 0.05)
            z = np.abs(resid) / sig_e[None, :, None]
            huber = np.where(z <= 2.5, 1.0, 2.5 / np.maximum(z, 1e-6))
            W_cur = M_obs * (1.0 / (sig_e ** 2))[None, :, None] * huber

            D_all = make_D(S_cur)
            for r in range(R):
                other = np.einsum("sq,efq->sef", sol, D_all) - sol[:, r:r+1, None] * D_all[None, :, :, r]
                Y_part = remove_bb(Y_raw - other, W_cur)
                a_r = sol[:, r]
                W_aY = np.einsum("s,sef,sef->ef", a_r, W_cur, Y_part)
                W_aa = np.einsum("s,sef->ef", a_r * a_r, W_cur)
                lr = L[:, r]
                def obj(d):
                    s_r = np.exp(-0.5 * ((f_grid - (mu_nom[r] + d)) / sig_nom[r]) ** 2)
                    s_dc = s_r - np.mean(s_r)
                    atom = lr[:, None] * s_dc[None, :]
                    return float(np.sum(W_aa * (atom * atom)) - 2.0 * np.sum(W_aY * atom))
                deltas[r] = float(np.clip(minimize_scalar(obj, bounds=(-1.0, 1.0), method="bounded", options={"xatol": 1e-3}).x, -1.0, 1.0))
                S_cur = np.exp(-0.5 * ((f_grid[None, :] - (mu_nom + deltas)[:, None]) / sig_nom[:, None]) ** 2)
                D_all = make_D(S_cur)

        A_hat = sol.reshape(N, T, R).transpose(0, 2, 1)
        return np.clip(A_hat, -2.0, 2.0)

    def forward(self, power, lead, spectra):
        a = self.restore(power, lead, spectra)
        return a, features(a, spectra)


class VolumeDecoder(nn.Module):
    def calibrate(self, response, basis, paired):
        R_all = np.asarray(response, dtype=np.float64)
        B_maps = np.asarray(basis, dtype=np.float64)
        Y_vol = np.asarray(paired, dtype=np.float64)
        N, R, T = R_all.shape
        M = Y_vol.shape[0]
        mask = (np.max(np.abs(B_maps), axis=0) > 0) | (np.max(np.abs(Y_vol), axis=0) > 0)
        X_sp = np.column_stack([B_maps[r, mask] for r in range(R)] + [np.ones(int(mask.sum()), dtype=np.float64)])
        B_obs = np.linalg.lstsq(X_sp, Y_vol[:, mask].T, rcond=None)[0].T[:, :R]
        D2 = np.zeros((T - 2, T), dtype=np.float64)
        for i in range(T - 2):
            D2[i, i:i+3] = [1.0, -2.0, 1.0]
        P_edge = np.zeros((T, T), dtype=np.float64)
        P_edge[0, 0] = 1.0
        P_reg = 0.5 * (D2.T @ D2) + 0.06 * np.eye(T) + 0.2 * P_edge
        B_q = np.zeros((N - M, R), dtype=np.float64)
        for r in range(R):
            Xr, yr = R_all[:M, r, :], B_obs[:, r]
            w_m = np.ones(M, dtype=np.float64)
            for _ in range(12):
                Xw = Xr * np.sqrt(w_m)[:, None]
                yw = yr * np.sqrt(w_m)
                w_hrf = np.linalg.solve(Xw.T @ Xw + P_reg, Xw.T @ yw)
                res = yr - Xr @ w_hrf
                mad = max(np.median(np.abs(res)) / 0.6745, 0.04)
                z = np.abs(res) / mad
                c_tuk = 4.0
                w_m = np.where(z < c_tuk, (1.0 - (z / c_tuk) ** 2) ** 2, 1e-4)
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
