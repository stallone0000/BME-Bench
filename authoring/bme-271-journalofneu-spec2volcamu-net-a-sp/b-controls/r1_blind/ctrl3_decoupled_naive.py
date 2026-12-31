import numpy as np
import torch.nn as nn
from instrument import features, maps, volumes


class SpectrogramEncoder(nn.Module):
    def restore(self, power, lead, spectra):
        # Naive decoupled baseline: nominal lead & spectra OLS per epoch/time,
        # ignoring cap shift, peak shift, coherent interference, broadband offsets, and outliers.
        p = np.asarray(power, dtype=np.float64)
        L = np.asarray(lead, dtype=np.float64)
        S = np.asarray(spectra, dtype=np.float64)
        N, E, F, T = p.shape
        atoms = np.stack([np.outer(L[:, r], S[r]) for r in range(6)], axis=-1)  # (16, 12, 6)
        out = np.zeros((N, 6, T), dtype=np.float64)
        for n in range(N):
            valid_e = np.all(np.isfinite(p[n]), axis=(1, 2))
            if not np.any(valid_e):
                continue
            X = atoms[valid_e].reshape(-1, 6)
            Y = p[n, valid_e].reshape(-1, T)
            XtX = X.T @ X + 1e-4 * np.eye(6)
            out[n] = np.linalg.solve(XtX, X.T @ Y)
        return np.clip(out, -2.0, 2.0).astype(np.float64)

    def forward(self, power, lead, spectra):
        a = self.restore(power, lead, spectra)
        return a, features(a, spectra)


class VolumeDecoder(nn.Module):
    def calibrate(self, response, basis, paired):
        # Naive decoupled baseline: OLS unmixing without tissue offset, independent per-region
        # ridge HRF without robust loss, nonlinear vascular gain, or directed drainage.
        R = np.asarray(response, dtype=np.float64)
        B_map = np.asarray(basis, dtype=np.float64).reshape(6, -1)  # (6, V)
        Y_vol = np.asarray(paired, dtype=np.float64).reshape(paired.shape[0], -1)  # (M, V)
        M = paired.shape[0]

        mask_flat = np.any(B_map > 0.0, axis=0)
        Bm = B_map[:, mask_flat].T  # (Vm, 6)
        Ym = Y_vol[:, mask_flat].T  # (Vm, M)
        B_paired = np.linalg.lstsq(Bm, Ym, rcond=None)[0].T  # (M, 6)

        R_train = R[:M]
        R_query = R[M:]
        B_pred = np.zeros((R.shape[0] - M, 6), dtype=np.float64)
        for r in range(6):
            Xr = R_train[:, r, :]  # (M, 10)
            yr = B_paired[:, r]
            w = np.linalg.solve(Xr.T @ Xr + 0.5 * np.eye(10), Xr.T @ yr)
            B_pred[:, r] = R_query[:, r, :] @ w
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
