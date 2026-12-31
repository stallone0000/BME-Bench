import numpy as np
import torch.nn as nn
from instrument import features, maps, volumes


class SpectrogramEncoder(nn.Module):
    def restore(self, power, lead, spectra):
        # Decoupled naive: nominal lead/spectra ridge regression ignoring cap/spectral shifts,
        # recorder scale switching, coherent interference, and transients.
        N = power.shape[0]
        X = np.asarray(power, dtype=np.float64)
        L = np.asarray(lead, dtype=np.float64)
        S = np.asarray(spectra, dtype=np.float64)
        Phi = (L[:, None, :] * S.T[None, :, :]).reshape(192, 6)
        A = np.zeros((N, 6, 10), dtype=np.float64)
        for n in range(N):
            valid_e = np.isfinite(X[n, :, 0, 0])
            mm = np.repeat(valid_e, 12)
            Ph = Phi[mm]
            yn = X[n, valid_e].reshape(-1, 10)
            A[n] = np.linalg.solve(Ph.T @ Ph + 1e-2 * np.eye(6), Ph.T @ yn)
        return np.clip(A, -2.0, 2.0)

    def forward(self, power, lead, spectra):
        a = self.restore(power, lead, spectra)
        return a, features(a, spectra)


class VolumeDecoder(nn.Module):
    def calibrate(self, response, basis, paired):
        # Decoupled naive: OLS spatial projection without tissue offset & linear per-region ridge HRF
        # ignoring outliers, vigilance states, load saturation, and vascular drainage.
        R = np.asarray(response, dtype=np.float64)
        B = np.asarray(basis, dtype=np.float64)
        P = np.asarray(paired, dtype=np.float64)
        N = R.shape[0]
        M = P.shape[0]
        m_v = np.any(B > 0, axis=0)
        X_sp = np.column_stack([B[r][m_v] for r in range(6)])
        Y = P[:, m_v] @ np.linalg.pinv(X_sp).T
        out = np.zeros((N - M, 6), dtype=np.float64)
        for r in range(6):
            Xr = R[:M, r, :]
            w = np.linalg.solve(Xr.T @ Xr + 0.5 * np.eye(10), Xr.T @ Y[:, r])
            out[:, r] = R[M:, r, :] @ w
        return np.clip(out, -4.0, 4.0)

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
