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
        from scipy.spatial.distance import cdist

        y = features["y"]
        noise = features["noise"]
        split = int(features["split"])
        B, M = y.shape
        xyz = model.xyz
        N = xyz.shape[0]
        L0, L1 = model.fields[0], model.fields[1]
        D2 = cdist(xyz, xyz, metric="sqeuclidean")
        w_grid = np.linspace(10.0, 30.0, 6)
        tau2 = ((0.6**2 + 0.6*1.6 + 1.6**2) / 3.0) / 3.0
        H_list = []
        G0_list = []
        G1_list = []
        for w in w_grid:
            H = np.exp(-D2 / (2.0 * w ** 2))
            H /= np.linalg.norm(H, axis=1, keepdims=True)
            H_list.append(H)
            G0_list.append(np.einsum("ji,mic->jmc", H, L0))
            G1_list.append(np.einsum("ji,mic->jmc", H, L1))
        W = len(w_grid)
        lam = 0.5
        gains = np.ones((2, M), dtype=np.float64)
        fmasks = np.zeros((B, M), dtype=bool)
        eye3 = np.eye(3)[None, :, :]
        segs = [(0, split), (split, B)]

        # 3 EM iterations updating (X, g, lam, faults) WITHOUT cable pickup modeling
        for it in range(3):
            G_list = [(1.0 - lam) * g0 + lam * g1 for g0, g1 in zip(G0_list, G1_list)]
            V0_pred = np.empty((B, M), dtype=np.float64)
            V1_pred = np.empty((B, M), dtype=np.float64)
            V_pred = np.empty((B, M), dtype=np.float64)
            Y = np.empty((B, N, 3), dtype=np.float64)
            for t in range(B):
                seg = 0 if t < split else 1
                good = ~fmasks[t]
                if np.sum(good) < max(10, M - 8):
                    good = np.ones(M, dtype=bool)
                w_inv = 1.0 / np.maximum(noise[t, good], 1e-12)
                yw = y[t, good] * w_inv
                # Project out reference g_seg ONLY (no cable pickup k!)
                q = gains[seg, good] * w_inv
                q /= np.linalg.norm(q) + 1e-12
                yp = yw - q * np.dot(q, yw)
                gw = gains[seg, good] * w_inv
                log_ev = np.empty((W, N), dtype=np.float64)
                thetas = np.empty((W, N, 3), dtype=np.float64)
                for wi, G in enumerate(G_list):
                    A = G[:, good, :] * gw[None, :, None]
                    qa = np.einsum("m,nmc->nc", q, A)
                    Ap = A - q[None, :, None] * qa[:, None, :]
                    AtA = np.einsum("nma,nmb->nab", Ap, Ap)
                    P_mat = AtA + (1.0 / tau2) * eye3
                    Aty = np.einsum("nma,m->na", Ap, yp)
                    theta = np.linalg.solve(P_mat, Aty[:, :, None])[:, :, 0]
                    _, logdet = np.linalg.slogdet(P_mat)
                    log_ev[wi] = 0.5 * np.sum(theta * Aty, axis=1) - 0.5 * logdet
                    thetas[wi] = theta
                if it < 2:
                    idx_best = int(np.argmax(log_ev))
                    wi, j = divmod(idx_best, N)
                    th_b = thetas[wi, j]
                    V0_pred[t] = G0_list[wi][j] @ th_b
                    V1_pred[t] = G1_list[wi][j] @ th_b
                    V_pred[t] = (1.0 - lam) * V0_pred[t] + lam * V1_pred[t]
                else:
                    m_ev = log_ev.max()
                    weights = np.exp(log_ev - m_ev)
                    weights /= weights.sum()
                    Y_t = np.zeros((N, 3), dtype=np.float64)
                    for wi in range(W):
                        w_row = weights[wi]
                        mask = w_row > 1e-4
                        if np.any(mask):
                            Y_t += H_list[wi][mask].T @ (w_row[mask, None] * thetas[wi, mask])
                    fn = np.linalg.norm(Y_t)
                    if fn < 0.06 or fn > 3.9:
                        Y_t *= np.clip(fn, 0.06, 3.9) / max(fn, 1e-12)
                    Y[t] = Y_t
            if it < 2:
                # Update per-segment gains and faults
                for seg, (a, b) in enumerate(segs):
                    # Remove per-event reference offset on y/g - V_pred
                    yc = y[a:b] / gains[seg][None, :]
                    ref = np.median(yc - V_pred[a:b], axis=1, keepdims=True)
                    resid = y[a:b] - gains[seg][None, :] * (V_pred[a:b] + ref)
                    mad_r = 1.4826 * np.median(np.abs(resid / noise[a:b]), axis=1, keepdims=True) + 1.0
                    fmasks[a:b] = np.abs(resid / noise[a:b]) > np.maximum(4.0, 3.5 * mad_r)
                    # Robust gain update per channel
                    v_shifted = V_pred[a:b] + ref
                    w_m = (~fmasks[a:b]).astype(np.float64) / np.maximum(noise[a:b] ** 2, 1e-12)
                    num = np.sum(w_m * y[a:b] * v_shifted, axis=0)
                    den = np.sum(w_m * (v_shifted ** 2), axis=0) + 1e-12
                    g_new = np.clip(num / den, 0.35, 2.8)
                    gains[seg] = g_new / np.mean(g_new)
                # Update lambda
                num_l = 0.0
                den_l = 1e-12
                for seg, (a, b) in enumerate(segs):
                    yc = y[a:b] / gains[seg][None, :]
                    ref = np.median(yc - V_pred[a:b], axis=1, keepdims=True)
                    dV = V1_pred[a:b] - V0_pred[a:b]
                    tgt = yc - ref - V0_pred[a:b]
                    w_m = (~fmasks[a:b]).astype(np.float64) * (gains[seg][None, :] ** 2) / np.maximum(noise[a:b] ** 2, 1e-12)
                    num_l += float(np.sum(w_m * dV * tgt))
                    den_l += float(np.sum(w_m * (dV ** 2)))
                lam = float(np.clip(num_l / den_l, 0.0, 1.0))
        return model.vector_to_volume(th.from_numpy(Y))
