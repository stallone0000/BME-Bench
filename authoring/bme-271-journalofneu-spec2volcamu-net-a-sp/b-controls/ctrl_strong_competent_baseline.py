import numpy as np
import torch.nn as nn
from instrument import features, maps, volumes


class SpectrogramEncoder(nn.Module):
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
        D = L[:, None, :] * S_dc.T[None, :, :]

        sig_e = np.ones(E, dtype=np.float64)
        W_cur = M_obs.astype(np.float64)
        sol = np.zeros((N * T, R), dtype=np.float64)
        for _ in range(4):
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
            ws_k = np.sum(W_cur, axis=2, keepdims=True)
            mu_r = np.divide(np.sum(W_cur * (Y_raw - pred), axis=2, keepdims=True), ws_k,
                             out=np.zeros((N * T, E, 1)), where=ws_k > 1e-12)
            resid = np.where(M_obs, Y_raw - pred - mu_r, 0.0)
            for e in range(E):
                if M_obs[:, e, :].any():
                    sig_e[e] = max(np.median(np.abs(resid[:, e, :][M_obs[:, e, :]])) / 0.6745, 0.05)
            z = np.abs(resid) / sig_e[None, :, None]
            huber = np.where(z <= 2.5, 1.0, 2.5 / np.maximum(z, 1e-6))
            W_cur = M_obs * (1.0 / (sig_e ** 2))[None, :, None] * huber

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
        P_reg = 0.5 * (D2.T @ D2) + 0.08 * np.eye(T)
        B_q = np.zeros((N - M, R), dtype=np.float64)
        for r in range(R):
            Xr, yr = R_all[:M, r, :], B_obs[:, r]
            w_m = np.ones(M, dtype=np.float64)
            for _ in range(10):
                Xw = Xr * np.sqrt(w_m)[:, None]
                yw = yr * np.sqrt(w_m)
                w_hrf = np.linalg.solve(Xw.T @ Xw + P_reg, Xw.T @ yw)
                res = yr - Xr @ w_hrf
                mad = max(np.median(np.abs(res)) / 0.6745, 0.05)
                z = np.abs(res) / mad
                w_m = np.where(z <= 2.5, 1.0, 2.5 / np.maximum(z, 1e-6))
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
