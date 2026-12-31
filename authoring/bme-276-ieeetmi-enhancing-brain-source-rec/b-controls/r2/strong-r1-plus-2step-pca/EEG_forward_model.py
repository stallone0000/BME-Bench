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
        from threadpoolctl import threadpool_limits

        torch.set_num_threads(2)
        with threadpool_limits(limits=2):
            inverse = self.forward_matrices[0]["P"].numpy().reshape(noise.shape[1], -1)
            image = self.volume_to_vector(volume).numpy().reshape(len(noise), -1)
            voltage = image @ np.linalg.pinv(inverse, rcond=1e-13)
            scales = noise.mean(axis=1)
            profile = np.mean(noise / scales[:, None], axis=0)
            data = voltage / noise

            # Separate the smooth sensor subspace from the rapidly varying cable
            # pattern. Estimate that pattern in the complementary subspace first.
            field = self.fields.mean(axis=0).reshape(len(profile), -1)
            field = field / profile[:, None]
            reference = 1 / profile
            reference /= np.linalg.norm(reference)
            field -= reference[:, None] * (reference @ field)
            _, modes = np.linalg.eigh(field @ field.T)
            basis = np.linalg.qr(np.column_stack((reference, modes[:, -min(13, len(profile)-1):])))[0]
            residual = data - (data @ basis) @ basis.T
            _, modes = np.linalg.eigh(np.clip(residual, -7, 7).T @ np.clip(residual, -7, 7))
            basis = np.linalg.qr(np.column_stack((basis, modes[:, -2:])))[0]
            filled = data.copy()
            for _ in range(7):
                prediction = (filled @ basis) @ basis.T
                filled = prediction + np.clip(data - prediction, -3.3, 3.3)
            clean = (filled @ basis) @ basis.T + np.clip(data - (filled @ basis) @ basis.T, -3, 3)
            high = clean - (clean @ basis[:, :-2]) @ basis[:, :-2].T
            boundaries = [i for i in (256, 288, 320, 352, 384) if i < len(data) - 200]

            def principal(block):
                value, vectors = np.linalg.eigh(block.T @ block)
                return value[-1], vectors[:, -1]

            if boundaries:
                split = max(boundaries, key=lambda i: principal(high[:i])[0] + principal(high[i:])[0])
                segments = (slice(None, split), slice(split, None))
            else:
                segments = (slice(None),)

            pickups = []
            weights = np.ones_like(data)
            for segment in segments:
                _, axis = principal(high[segment])
                score = high[segment] @ axis
                pickup = (score @ clean[segment]) * profile
                pickup -= pickup.mean()
                size = np.linalg.norm(pickup)
                if size < 1e-10:
                    pickup = axis * profile
                    pickup -= pickup.mean()
                    size = np.linalg.norm(pickup)
                pickups.append(pickup * np.sqrt(len(profile)) / max(size, 1e-10))
                segment_basis = np.linalg.qr(np.column_stack((basis[:, :-2], axis)))[0]
                observed = data[segment]
                filled = clean[segment].copy()
                for _ in range(8):
                    prediction = (filled @ segment_basis) @ segment_basis.T
                    filled = prediction + np.clip(observed - prediction, -3, 3)
                error = observed - (filled @ segment_basis) @ segment_basis.T
                weights[segment] = np.maximum(.04, np.minimum(1, (3.4 / np.maximum(abs(error), 1e-8))**2))
            # Classical 2-step per-train rank-1 PCA background subtraction on burst trials
            data_bg = data.copy()
            for tr in range(len(data) // 32):
                a, b = tr * 32, (tr + 1) * 32
                seg_idx = 0 if (len(segments) == 1 or a < segments[0].stop) else 1
                # Remove reference & pickup direction in whitened space first
                nuis = np.column_stack((1.0 / profile, pickups[seg_idx] / profile))
                Q, _ = np.linalg.qr(nuis)
                block = data[a:b] * np.sqrt(weights[a:b])
                block = block - (block @ Q) @ Q.T
                # Leading PC of clipped whitened train block = background H_tr
                bn = np.clip(block / (np.median(np.abs(block), axis=1, keepdims=True) + 1e-6), -4.0, 4.0)
                _, _, vh = np.linalg.svd(bn, full_matrices=False)
                h = vh[0]
                h = h - Q @ (Q.T @ h)
                hn = np.linalg.norm(h)
                if hn > 1e-9:
                    h = h / hn
                    proj = (data[a:b] * weights[a:b]) @ h / np.maximum(weights[a:b] @ (h ** 2), 1e-9)
                    tot_e = np.sum(weights[a:b] * (data[a:b] ** 2), axis=1) + 1e-9
                    frac_e = (proj ** 2) * (weights[a:b] @ (h ** 2)) / tot_e
                    # Top 20 trials in train treated as bursts -> orthogonal projection
                    order = np.argsort(frac_e)
                    for idx in order[-20:]:
                        data_bg[a + idx] = data[a + idx] - proj[idx] * h
            return data_bg, scales, profile, segments, pickups, weights
