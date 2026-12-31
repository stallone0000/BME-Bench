"""Spatial feature processing."""
import torch as th
import torch.nn as nn
import math


class QKVAttention(nn.Module):
    """
    A module which performs QKV attention. Matches legacy QKVAttention + input/ouput heads shaping
    """

    def __init__(self, n_heads):
        super().__init__()
        self.n_heads = n_heads

    def forward(self, qkv, encoder_kv=None):
        """
        Apply QKV attention.
        :param qkv: an [N x (H * 3 * C) x T] tensor of Qs, Ks, and Vs.
        :return: an [N x (H * C) x T] tensor after attention.
        """
        bs, width, length = qkv.shape
        assert width % (3 * self.n_heads) == 0
        ch = width // (3 * self.n_heads)
        q, k, v = qkv.reshape(bs * self.n_heads, ch * 3, length).split(ch, dim=1)
        if encoder_kv is not None:
            assert encoder_kv.shape[1] == self.n_heads * ch * 2
            ek, ev = encoder_kv.reshape(bs * self.n_heads, ch * 2, -1).split(ch, dim=1)
            k = th.cat([ek, k], dim=-1)
            v = th.cat([ev, v], dim=-1)
        scale = 1 / math.sqrt(math.sqrt(ch))
        weight = th.einsum("bct,bcs->bts", q * scale, k * scale)  # More stable with f16 than dividing afterwards
        weight = th.softmax(weight.float(), dim=-1).type(weight.dtype)
        a = th.einsum("bts,bcs->bct", weight, v)
        return a.reshape(bs, -1, length)



class SpatialBlock(nn.Module):
    # EDIT BELOW
    def forward(self, model, features):
        import numpy as np
        y = features["y"]
        noise = features["noise"]
        L0 = 0.5 * (model.fields[0] + model.fields[1])
        B, M = y.shape
        N = model.xyz.shape[0]
        Lf = L0.reshape(M, 3 * N)
        # Static Tikhonov MNE inverse
        gram = Lf @ Lf.T
        reg = 0.05 * np.trace(gram) / M
        W = Lf.T @ np.linalg.inv(gram + reg * np.eye(M))
        X = (y @ W.T).reshape(B, N, 3)
        # Clamp norms into [0.05, 4.0]
        fn = np.linalg.norm(X, axis=(1, 2), keepdims=True)
        scale = np.clip(fn, 0.2, 3.0) / np.maximum(fn, 1e-9)
        X = X * scale
        return model.vector_to_volume(th.from_numpy(X))
