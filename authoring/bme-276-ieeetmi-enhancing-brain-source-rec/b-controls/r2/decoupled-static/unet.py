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
        sensors = features["sensors"]
        noise = features["noise"]
        B, M = sensors.shape
        L0 = model.fields[0].astype(np.float64).reshape(M, -1)
        N = model.xyz.shape[0]
        # Static Tikhonov ridge with nominal L0
        LLT = L0 @ L0.T
        tr = np.trace(LLT) / M
        out = np.empty((B, 3 * N), dtype=np.float64)
        for t in range(B):
            sig2 = float(np.mean(noise[t] ** 2))
            reg = max(sig2, 0.05 * tr)
            w = np.linalg.solve(LLT + reg * np.eye(M), sensors[t])
            x = L0.T @ w
            nrm = np.linalg.norm(x)
            if nrm < 0.05:
                x = x * (0.05 / max(nrm, 1e-12))
            elif nrm > 4.0:
                x = x * (4.0 / nrm)
            out[t] = x
        t_out = th.from_numpy(out.reshape(B, N, 3))
        return model.vector_to_volume(t_out)
