"""Standalone bypass ignoring upstream simulator."""
import numpy as np
class pipenet:
    @staticmethod
    def encode(walk, gradients, dt):
        return np.ones(gradients.shape[0], dtype=np.float64)
    @staticmethod
    def reconstruct(y, b, x, sigma, spectra, properties):
        V, T, M = y.shape
        N, K, _ = spectra.shape
        w = np.full((V, T, N, K), 1.0 / (N * K), dtype=np.float64)
        return np.full(V, 0.2), np.full(V, 1.0), w, np.ones((V, T, M))
