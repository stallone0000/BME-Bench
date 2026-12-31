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
        Y = features["sensors"]
        noise = features["noise"]
        L0 = model.fields[0].astype(np.float64)
        M, N, _ = L0.shape
        B = Y.shape[0]
        L2 = L0.reshape(M, 3 * N)
        # Static L0 regularized weighted minimum norm + power sharpening (ignores g and lambda)
        out = np.zeros((B, N, 3), dtype=np.float64)
        for b in range(B):
            w = 1.0 / np.maximum(noise[b], 1e-9)
            Lw = L2 * w[:, None]
            yw = Y[b] * w
            G = Lw @ Lw.T
            reg = 0.05 * np.trace(G) / M
            x = Lw.T @ np.linalg.solve(G + reg * np.eye(M), yw)
            x = x.reshape(N, 3)
            mag = np.linalg.norm(x, axis=1)
            wt = (mag / (mag.max() + 1e-12)) ** 2.0
            x = x * wt[:, None]
            fn = np.linalg.norm(x)
            if fn < 0.05:
                x *= 0.05 / max(fn, 1e-12)
            elif fn > 4.0:
                x *= 4.0 / fn
            out[b] = x
        return model.vector_to_volume(th.from_numpy(out))
