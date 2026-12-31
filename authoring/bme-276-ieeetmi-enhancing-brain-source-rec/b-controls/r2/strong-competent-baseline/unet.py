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
        V = features["V_evoked"]
        fw = features["fault_weights"]
        noise_eff = features["noise_eff"]
        B, M = V.shape
        xyz = model.xyz.astype(np.float64)
        N = xyz.shape[0]
        F0 = model.fields[0].astype(np.float64).reshape(M, 3 * N)
        F1 = model.fields[1].astype(np.float64).reshape(M, 3 * N)

        # Build Gaussian spatial prior covariance C_h on voxels (w = 18 mm)
        diff = xyz[:, None, :] - xyz[None, :, :]
        dist2 = np.sum(diff * diff, axis=2)
        K = np.exp(-dist2 / (2.0 * 18.0 * 18.0))
        # Normalize rows
        K = K / np.linalg.norm(K, axis=1, keepdims=True)
        C_vox = K @ K.T  # (N, N)

        # Select lambda in [0, 1] via subspace fit on high-weight channels
        best_lam = 0.5
        best_res = float("inf")
        sub_idx = np.arange(0, B, 4)
        V_sub = V[sub_idx]
        W_sub = fw[sub_idx]
        for lam in np.linspace(0.0, 1.0, 11):
            L = (1.0 - lam) * F0 + lam * F1
            L3 = L.reshape(M, N, 3)
            # Gram matrix G_L = L C_x L^T
            LC = np.einsum("mic,ij->mjc", L3, C_vox)
            G_L = np.einsum("mjc,njc->mn", LC, L3)
            tr_g = np.trace(G_L) / M
            # Evaluate GCV-like residual
            reg = 0.03 * tr_g
            inv_G = np.linalg.inv(G_L + reg * np.eye(M))
            # Predicted sensor field on clean subset
            pred = (G_L @ (inv_G @ V_sub.T)).T
            res = float(np.mean(W_sub * ((V_sub - pred) ** 2)))
            if res < best_res:
                best_res = res
                best_lam = float(lam)

        L = (1.0 - best_lam) * F0 + best_lam * F1
        L3 = L.reshape(M, N, 3)
        LC = np.einsum("mic,ij->mjc", L3, C_vox)  # (M, N, 3)
        G_L = np.einsum("mjc,njc->mn", LC, L3)
        LC_flat = LC.reshape(M, 3 * N)
        tr_g = np.trace(G_L) / M

        # Solve noise- & fault-weighted MAP inverse per event
        X_hat = np.empty((B, N, 3), dtype=np.float64)
        for t in range(B):
            # Effective noise variance per channel, inflated on faulted channels
            sig2 = (noise_eff[t] ** 2) / np.maximum(fw[t], 1e-4)
            # Scale prior variance to match event signal energy
            v_e = float(np.mean(fw[t] * (V[t] ** 2)))
            alpha = max(v_e / max(tr_g, 1e-12), 1e-6)
            A_mat = alpha * G_L + np.diag(sig2 + 0.015 * alpha * tr_g)
            w = np.linalg.solve(A_mat, V[t])
            x = (alpha * (LC_flat.T @ w)).reshape(N, 3)
            nrm = float(np.linalg.norm(x))
            if nrm < 0.05:
                x = x * (0.05 / max(nrm, 1e-12))
            elif nrm > 4.0:
                x = x * (4.0 / nrm)
            X_hat[t] = x

        return model.vector_to_volume(th.from_numpy(X_hat))
