"""Recover regional BOLD responses and measure temporal connectivity."""
import numpy as np
import torch
from torch import nn
from threadpoolctl import threadpool_limits

from recovery import recover


class Conn_gen(nn.Module):
    def batch_corrcoef(self, x):
        """Return parcel correlations for each batch of time-by-parcel data."""
        if isinstance(x, torch.Tensor):
            x = x.to(dtype=torch.float64)
            centered = x - x.mean(dim=1, keepdim=True)
            normalized = centered / torch.linalg.vector_norm(centered, dim=1, keepdim=True)
            return normalized.transpose(1, 2) @ normalized

        x = np.asarray(x, dtype=np.float64)
        centered = x - x.mean(axis=1, keepdims=True)
        normalized = centered / np.linalg.norm(centered, axis=1, keepdims=True)
        with threadpool_limits(limits=2, user_api="blas"):
            return normalized.transpose(0, 2, 1) @ normalized

    def coff(self, signal, scan):
        with threadpool_limits(limits=2, user_api="blas"):
            return recover(signal, scan)
