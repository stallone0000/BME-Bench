import numpy as np
import torch.nn as nn
from instrument import features, maps, volumes


class SpectrogramEncoder(nn.Module):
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
        X_sp = B_maps.reshape(R, -1).T
        B_obs = np.linalg.lstsq(X_sp, Y_vol.reshape(M, -1).T, rcond=None)[0].T
        B_q = np.zeros((N - M, R), dtype=np.float64)
        for r in range(R):
            Xr, yr = R_all[:M, r, :], B_obs[:, r]
            w_hrf = np.linalg.solve(Xr.T @ Xr + 0.1 * np.eye(T), Xr.T @ yr)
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
