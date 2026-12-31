"""Control 3: decoupled/static naive EEG adapter (CAR + pinv(M), no bridge/pilot/fault/f_b modeling)."""
import math
import numpy as np
import torch

REF_RMS = np.array([8.0, 8.0, 8.0, 5.0, 5.0, 5.0], dtype=np.float64)


def _band_basis(freqs):
    j = np.arange(200, dtype=np.float64)
    B = np.empty((2 * len(freqs), 200), dtype=np.float64)
    s = math.sqrt(2.0 / 200.0)
    for idx, k in enumerate(freqs):
        ang = (2.0 * np.pi * k / 200.0) * j
        B[2 * idx] = s * np.cos(ang)
        B[2 * idx + 1] = s * np.sin(ang)
    return B


B_LO = _band_basis((8, 9, 10, 11, 12))
B_HI = _band_basis((18, 19, 20, 21, 22))


def prepare_impl(eeg, maps, calibration):
    N = eeg.shape[0]
    Z = np.zeros((N, 16, 6), dtype=np.float64)
    for i in range(N):
        Y = eeg[i].astype(np.float64)
        # Simple common average reference (CAR) ignoring faults, bridging L, gains g, and bursts U
        Y_car = Y - np.mean(Y, axis=1, keepdims=True)
        Y_lo = np.einsum("wet,kt->wek", Y_car, B_LO)
        Y_hi = np.einsum("wet,kt->wek", Y_car, B_HI)
        M = maps[i].astype(np.float64)
        pinv_M = np.linalg.pinv(M)[:3]  # (3, 16)
        X_lo = np.einsum("ce,wek->wck", pinv_M, Y_lo)
        X_hi = np.einsum("ce,wek->wck", pinv_M, Y_hi)
        a_lo = np.sqrt(np.maximum(np.sum(X_lo ** 2, axis=-1) / 200.0, 0.25))
        a_hi = np.sqrt(np.maximum(np.sum(X_hi ** 2, axis=-1) / 200.0, 0.15))
        A = np.concatenate([a_lo, a_hi], axis=-1)
        Z[i] = np.log(A / REF_RMS)

    prior = np.mean(Z[:, [0, 1, 2, 14, 15], :], axis=1)
    grid = np.clip(Z[:, None, :, :], -5.0, 5.0).astype(np.float32)
    prior = np.clip(prior, -2.0, 2.0).astype(np.float32)
    logp = np.zeros((N, 16, 6), dtype=np.float32)
    return grid, prior, logp
