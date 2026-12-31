"""Volumetric forward and inverse operators for one acquisition geometry."""
import numpy as np
import torch
from torch import nn
from unet import SpatialBlock


def inverse_filter(L, regu=0.05):
    # Batched version of the block weight iteration.
    nchan, ng, ndum = L.shape
    LL = L.reshape(nchan, ndum * ng)
    u0 = np.eye(nchan)
    W = np.tile(np.eye(ndum), (ng, 1, 1))
    blocks = L.transpose(1, 0, 2).copy()
    for _ in range(21):
        Winv = np.linalg.inv(W + W.trace(axis1=1, axis2=2)[:, None, None] / (ndum * 1e6))
        winvkt = (Winv @ blocks.transpose(0, 2, 1)).reshape(ng * ndum, nchan)
        kwinvkt = np.dot(LL, winvkt)
        alpha = regu * np.trace(kwinvkt) / nchan
        M = np.linalg.inv(kwinvkt + alpha * u0)
        Wold = W
        d, U = np.linalg.eigh(blocks.transpose(0, 2, 1) @ M @ blocks)
        W = (U * np.sqrt(d.clip(0))[:, None, :]) @ U.transpose(0, 2, 1)
        if np.linalg.norm(W - Wold) < 1e-6 * np.linalg.norm(Wold):
            break
    ktm = np.dot(LL.conj().T, M)
    return (Winv @ ktm.reshape(ng, ndum, nchan)).transpose(2, 0, 1)


class EEGforward(nn.Module):
    def __init__(self, fields, xyz, ijk):
        super().__init__()
        self.fields, self.xyz, self.ijk = fields, xyz, ijk
        self.Ngridvox_xyz = (15, 15, 15)
        self.Ngridvox = 15 ** 3
        self.source_inds = np.ravel_multi_index(ijk.T, self.Ngridvox_xyz)
        self.pad_size = (0, 1, 0, 1, 0, 1)
        self.forward_matrices = {0: {"L": torch.from_numpy(fields[0]),
                                     "P": torch.from_numpy(inverse_filter(fields[0]))}}

    def forward_specific(self, x, forward_index=0):
        if len(x.shape) == 5:
            x_flat = self.volume_to_vector(x).flatten(1)
        else:
            x_flat = x.flatten(1)
        forward_matrix = self.forward_matrices[forward_index]["L"].flatten(1)
        out_flat = torch.einsum("BD, MD -> BM", x_flat, forward_matrix)
        return out_flat

    def pseudo_inv_specific(self, x, forward_index=0, return_volume=True):
        pseudo_inv = self.forward_matrices[forward_index]["P"]
        out_flat = torch.einsum("BM, MDC -> BDC", x, pseudo_inv)
        if return_volume:
            return self.vector_to_volume(out_flat)
        return out_flat

    def vector_to_volume(self, x):
        x_channel = x.shape[2]
        out_volume = torch.zeros((x.shape[0], self.Ngridvox, x_channel), device=x.device, dtype=x.dtype)
        out_volume[:, self.source_inds] = x.reshape(x.shape[0], -1, x_channel)
        out_volume = torch.reshape(out_volume, (-1, *self.Ngridvox_xyz, x_channel))
        out_volume = out_volume.permute(0, -1, 1, 2, 3)
        return nn.functional.pad(out_volume, self.pad_size)

    def volume_to_vector(self, x):
        x = x[:, :, :self.Ngridvox_xyz[0], :self.Ngridvox_xyz[1], :self.Ngridvox_xyz[2]]
        n_channel = x.shape[1]
        x = x.permute(0, 2, 3, 4, 1)
        x = torch.reshape(x, (-1, self.Ngridvox, n_channel))
        return x[:, self.source_inds]

    def forward(self, sensors, noise):
        volume = self.pseudo_inv_specific(sensors)
        features = self.condition(volume, noise)
        refined = SpatialBlock()(self, features)
        return self.volume_to_vector(refined)

    # EDIT BELOW
    def condition(self, volume, noise):
        # Stage 1: Exact sensor recovery + robust 2-step gain estimation (fixed midpoint L_mid) + IRLS weights
        vec = self.volume_to_vector(volume).detach().to(torch.float64).numpy()
        P = self.forward_matrices[0]["P"].detach().to(torch.float64).numpy()
        B, N, _ = vec.shape
        M = P.shape[0]
        P2 = P.reshape(M, 3 * N)
        V2 = vec.reshape(B, 3 * N)
        Y = V2 @ np.linalg.pinv(P2)  # (B, M)
        sig = np.maximum(np.asarray(noise, dtype=np.float64), 1e-9)

        # Fixed midpoint lead field (does NOT jointly optimize conductivity lambda)
        L_mid = 0.5 * (self.fields[0].astype(np.float64) + self.fields[1].astype(np.float64))
        xyz = self.xyz.astype(np.float64)
        diff = xyz[:, None, :] - xyz[None, :, :]
        D2 = np.sum(diff * diff, axis=2)

        # Coarse 1-width (20 mm) dictionary for fast 2-step gain & outlier estimation
        W20 = np.exp(-D2 / (2.0 * 20.0 * 20.0))
        W20 /= np.linalg.norm(W20, axis=1, keepdims=True)
        G20 = np.einsum("ci,mik->cmk", W20, L_mid)  # (N, M, 3)

        # Initial gain estimate from robust per-channel RMS vs expected leadfield sensitivity
        ch_rms = np.sqrt(np.maximum(np.median(Y * Y, axis=0) - np.median(sig * sig, axis=0), 1e-6))
        lf_rms = np.linalg.norm(G20.reshape(N * 3, M), axis=0)
        g = ch_rms / np.maximum(lf_rms, 1e-9)
        g = np.clip(g / np.mean(g), np.exp(-0.5), np.exp(0.5))
        g /= np.mean(g)

        weights = np.ones((B, M), dtype=np.float64)
        tau2 = 0.43
        for _it in range(2):
            # Fit coarse dipole per event with current g and weights
            Gg = G20 * g[None, :, None]
            V_pred = np.zeros_like(Y)
            for b in range(B):
                inv_v = weights[b] / (sig[b] ** 2)
                Gw = Gg * inv_v[None, :, None]
                A = np.einsum("cmk,cml->ckl", Gw, Gg) + (1.0 / tau2) * np.eye(3)[None, :, :]
                rhs = np.einsum("cmk,m->ck", Gw, Y[b])
                u = np.linalg.solve(A, rhs[:, :, None])[..., 0]
                score = np.sum(rhs * u, axis=1)
                c_best = int(np.argmax(score))
                V_pred[b] = G20[c_best] @ u[c_best]
            # Robust Huber weights on residuals
            res = (Y - V_pred * g[None, :]) / sig
            abs_r = np.abs(res)
            weights = np.where(abs_r <= 2.5, 1.0, 2.5 / np.maximum(abs_r, 1e-9))
            # Update session gain g via robust weighted LS per channel
            num = np.sum(weights * V_pred * Y / (sig ** 2), axis=0)
            den = np.sum(weights * V_pred * V_pred / (sig ** 2), axis=0)
            g_new = np.where(den > 1e-12, num / den, g)
            g_new = np.clip(g_new, 0.4, 2.2)
            g = g_new / np.mean(g_new)

        return {
            "Y": Y,
            "sig": sig,
            "g": g,
            "weights": weights,
            "L_mid": L_mid,
            "D2": D2,
        }
