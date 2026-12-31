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
        Y = features["Y"]
        sig = features["sig"]
        g = features["g"]
        weights = features["weights"]
        L_mid = features["L_mid"]
        D2 = features["D2"]

        B, M = Y.shape
        N = D2.shape[0]
        sigmas = np.linspace(10.0, 30.0, 11)
        W_list, G_list = [], []
        Lg = L_mid * g[:, None, None]
        for s in sigmas:
            W = np.exp(-D2 / (2.0 * s * s))
            W /= np.linalg.norm(W, axis=1, keepdims=True)
            W_list.append(W)
            G_list.append(np.einsum("ci,mik->cmk", W, Lg))

        tau2 = 0.43
        S = len(sigmas)
        out = np.zeros((B, N, 3), dtype=np.float64)

        for b in range(B):
            wb = weights[b].copy()
            for _pass in range(2):
                inv_v = wb / (sig[b] ** 2)
                logw = np.empty((S, N), dtype=np.float64)
                u_post = np.empty((S, N, 3), dtype=np.float64)
                for si in range(S):
                    Gm = G_list[si]
                    Gw = Gm * inv_v[None, :, None]
                    A = np.einsum("cmk,cml->ckl", Gw, Gm) + (1.0 / tau2) * np.eye(3)[None, :, :]
                    rhs = np.einsum("cmk,m->ck", Gw, Y[b])
                    _, logdet = np.linalg.slogdet(A * tau2)
                    u = np.linalg.solve(A, rhs[:, :, None])[..., 0]
                    logw[si] = -0.5 * logdet + 0.5 * np.sum(rhs * u, axis=1)
                    u_post[si] = u
                lw = logw - logw.max()
                pw = np.exp(lw)
                pw /= pw.sum()
                if _pass == 0:
                    si_m, c_m = np.unravel_index(int(np.argmax(logw)), (S, N))
                    pred = G_list[si_m][c_m] @ u_post[si_m, c_m]
                    r = np.abs(Y[b] - pred) / sig[b]
                    wb = np.where(r <= 2.5, 1.0, (2.5 / np.maximum(r, 1e-9)) ** 2)
                else:
                    acc = np.zeros((N, 3), dtype=np.float64)
                    for si in range(S):
                        acc += W_list[si].T @ (pw[si, :, None] * u_post[si])
                    fn = np.linalg.norm(acc)
                    if fn < 0.05:
                        acc *= 0.05 / max(fn, 1e-12)
                    elif fn > 4.0:
                        acc *= 4.0 / fn
                    out[b] = acc

        return model.vector_to_volume(th.from_numpy(out))
