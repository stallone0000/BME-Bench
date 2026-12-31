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
        P = self.forward_matrices[0]["P"].detach().cpu().numpy().astype(np.float64)
        M = P.shape[0]
        Z = self.volume_to_vector(volume).detach().cpu().numpy().astype(np.float64)
        B = Z.shape[0]
        Pf = P.reshape(M, -1)
        y = np.linalg.solve(Pf @ Pf.T + 1e-12 * np.eye(M), Pf @ Z.reshape(B, -1).T).T
        noise_arr = np.asarray(noise, dtype=np.float64)
        ev_scale = np.mean(noise_arr, axis=1, keepdims=True) + 1e-12
        yn = y / ev_scale
        candidates = [c for c in (256, 288, 320, 352, 384) if 32 <= c <= B - 32]
        best_split = candidates[0] if candidates else B // 2
        best_score = -1.0
        for sp in candidates:
            s0 = np.median(np.abs(yn[:sp] - np.median(yn[:sp], axis=0, keepdims=True)), axis=0) + 1e-9
            s1 = np.median(np.abs(yn[sp:] - np.median(yn[sp:], axis=0, keepdims=True)), axis=0) + 1e-9
            score = float(np.sum((np.log(s0 / s0.mean()) - np.log(s1 / s1.mean())) ** 2))
            if score > best_score:
                best_score = score
                best_split = sp
        return {"y": y, "noise": noise_arr, "split": best_split}
