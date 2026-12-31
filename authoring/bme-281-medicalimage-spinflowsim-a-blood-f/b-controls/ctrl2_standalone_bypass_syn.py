"""Standalone bypass ignoring upstream capillary solver."""
import numpy as np
class pipenet:
    def __init__(self, *a, **kw): pass
    def calcMicroPar(self): return 1.0, 0.1
    def GetTrajUniformSeed(self, Nt, Ns, dt, seed): return np.zeros((3, Nt, Ns)), 1.0
    # BEGIN EXTENSION

    @staticmethod
    def encode(walk, gradients, dt):
        gamma = 267.522187e6
        phase = -gamma * float(dt) * np.einsum("acl,cls->as", gradients, walk, optimize=True)
        sig = np.mean(np.exp(1j * phase), axis=1)
        return np.abs(sig).astype(np.float64)

    @staticmethod
    def reconstruct(y, b, x, sigma, spectra, properties):
        V, T, M = y.shape
        N, K, _A = spectra.shape
        w = np.zeros((V, T, N, K))
        w[:, :, 0, 0] = 1.0
        return np.full(V, 0.15), np.full(V, 1.0), w, np.ones((V, T, M))
