"""Common-grid atlas extraction and temporal Pearson correlations."""

import numpy as np
from threadpoolctl import threadpool_limits
from torch import nn

from recovery import recover


class Conn_gen(nn.Module):
    def coff(self, signal, scan):
        return recover(signal, scan)

    def batch_corrcoef(self, x):
        x = np.asarray(x, dtype=np.float64)
        centered = x - x.mean(axis=1, keepdims=True)
        norms = np.linalg.norm(centered, axis=1, keepdims=True)
        normalized = np.divide(centered, norms, out=np.zeros_like(centered), where=norms > 0)
        with threadpool_limits(limits=1, user_api="blas"):
            return normalized.swapaxes(1, 2) @ normalized
