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
        L = 0.5 * (model.fields[0] + model.fields[1])  # fixed midpoint conductivity
        D2 = cdist(xyz, xyz, metric="sqeuclidean")
        w_grid = np.linspace(10.0, 30.0, 7)
        tau2 = ((0.6**2 + 0.6*1.6 + 1.6**2) / 3.0) / 3.0
        H_list = []
        G_list = []
        for w in w_grid:
            H = np.exp(-D2 / (2.0 * w ** 2))
            H /= np.linalg.norm(H, axis=1, keepdims=True)
            H_list.append(H)
            G_list.append(np.einsum("ji,mic->jmc", H, L))
        W = len(w_grid)
        lf_rms = np.sqrt(np.mean(np.sum(L ** 2, axis=2), axis=1))
        lf_rms /= np.mean(lf_rms)
        segs = [(0, split), (split, B)]
        ev_scale = np.mean(noise, axis=1, keepdims=True) + 1e-12
        gains = np.ones((2, M), dtype=np.float64)
        k_vecs = np.zeros((2, M), dtype=np.float64)
        fmasks = np.zeros((B, M), dtype=bool)
        for seg, (a, b) in enumerate(segs):
            yns = y[a:b] / ev_scale[a:b]
            yns_c = yns - np.median(yns, axis=1, keepdims=True)
            g0 = np.clip((np.median(np.abs(yns_c), axis=0) + 1e-9) / np.maximum(lf_rms, 1e-6), 0.35, 2.8)
            gains[seg] = g0 / np.mean(g0)
            gu = gains[seg] / np.linalg.norm(gains[seg])
            yp = yns - (yns @ gu)[:, None] * gu[None, :]
            _, _, vt = np.linalg.svd(yp, full_matrices=False)
            kv = vt[0] - np.mean(vt[0])
            k_vecs[seg] = kv / (np.std(kv) + 1e-12)

        eye3 = np.eye(3)[None, :, :]
        for it in range(3):
            V_pred = np.empty((B, M), dtype=np.float64)
            Y = np.empty((B, N, 3), dtype=np.float64)
            for t in range(B):
                seg = 0 if t < split else 1
                good = ~fmasks[t]
                if np.sum(good) < max(10, M - 8):
                    good = np.ones(M, dtype=bool)
                w_inv = 1.0 / np.maximum(noise[t, good], 1e-12)
                yw = y[t, good] * w_inv
                U = np.column_stack([gains[seg, good] * w_inv, k_vecs[seg, good] * w_inv])
                Q, _ = np.linalg.qr(U)
                yp = yw - Q @ (Q.T @ yw)
                gw = gains[seg, good] * w_inv
                log_ev = np.empty((W, N), dtype=np.float64)
                thetas = np.empty((W, N, 3), dtype=np.float64)
                for wi, G in enumerate(G_list):
                    A = G[:, good, :] * gw[None, :, None]
                    QtA = np.einsum("mk,nmc->knc", Q, A)
                    Ap = A - np.einsum("mk,knc->nmc", Q, QtA)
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
                    V_pred[t] = G_list[wi][j] @ thetas[wi, j]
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
                for seg, (a, b) in enumerate(segs):
                    # Estimate per-event (u, v) by weighted least squares on non-faulted channels
                    resid = np.empty((b - a, M), dtype=np.float64)
                    v_eff = np.empty((b - a, M), dtype=np.float64)
                    kv_eff = np.empty((b - a, M), dtype=np.float64)
                    for ii, t in enumerate(range(a, b)):
                        good = ~fmasks[t]
                        if np.sum(good) < 10:
                            good = np.ones(M, dtype=bool)
                        wi = 1.0 / np.maximum(noise[t, good], 1e-12)
                        r0 = y[t, good] - gains[seg, good] * V_pred[t, good]
                        Bmat = np.column_stack([gains[seg, good] * wi, k_vecs[seg, good] * wi])
                        coef, _, _, _ = np.linalg.lstsq(Bmat, r0 * wi, rcond=None)
                        u_hat, v_hat = coef[0], coef[1]
                        v_eff[ii] = V_pred[t] + u_hat
                        kv_eff[ii] = v_hat * k_vecs[seg]
                        resid[ii] = y[t] - gains[seg] * v_eff[ii] - kv_eff[ii]
                    z = np.abs(resid / np.maximum(noise[a:b], 1e-12))
                    fmasks[a:b] = z > 4.0
                    # Update g_seg
                    w_m = (~fmasks[a:b]).astype(np.float64) / np.maximum(noise[a:b] ** 2, 1e-12)
                    num = np.sum(w_m * (y[a:b] - kv_eff) * v_eff, axis=0)
                    den = np.sum(w_m * (v_eff ** 2), axis=0) + 1e-12
                    g_new = np.clip(num / den, 0.35, 2.8)
                    gains[seg] = g_new / np.mean(g_new)
                    # Update k_seg from trimmed residual after removing g*v_eff
                    r_k = np.where(fmasks[a:b], 0.0, (y[a:b] - gains[seg][None, :] * v_eff) / ev_scale[a:b])
                    _, _, vt = np.linalg.svd(r_k, full_matrices=False)
                    kv = vt[0] - np.mean(vt[0])
                    k_vecs[seg] = kv / (np.std(kv) + 1e-12)
        return model.vector_to_volume(th.from_numpy(Y))
