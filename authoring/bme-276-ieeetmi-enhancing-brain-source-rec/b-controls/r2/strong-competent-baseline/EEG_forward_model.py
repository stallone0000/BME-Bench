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
        vec = self.volume_to_vector(volume).to(torch.float64).cpu().numpy()
        B, N, _ = vec.shape
        P = self.forward_matrices[0]["P"].to(torch.float64).cpu().numpy()
        M = P.shape[0]
        P_mat = P.reshape(M, 3 * N)
        # Exact recovery of measured voltages from volume = sensors @ P_mat
        y_flat = vec.reshape(B, 3 * N)
        G_p = P_mat @ P_mat.T
        Y = np.linalg.solve(G_p, P_mat @ y_flat.T).T  # (B, M)
        noise_arr = np.asarray(noise, dtype=np.float64)

        # Reference channel scale from average lead field
        L_avg = 0.5 * (self.fields[0] + self.fields[1]).astype(np.float64).reshape(M, -1)
        l_scale = np.linalg.norm(L_avg, axis=1)
        l_scale = l_scale / np.mean(l_scale)

        # Estimate per-event scale s_est from noise array (median across channels ~ s * frac)
        row_scale = np.median(np.abs(Y), axis=1, keepdims=True)
        row_scale = np.maximum(row_scale, 1e-6)
        Y_norm = Y / row_scale

        # Detect reconnection split among {256, 288, 320, 352, 384}
        candidates = [256, 288, 320, 352, 384]
        best_split = 320
        best_score = -1.0
        for sp in candidates:
            s1 = np.median(np.abs(Y_norm[:sp]), axis=0)
            s2 = np.median(np.abs(Y_norm[sp:]), axis=0)
            s1 = s1 / (np.mean(s1) + 1e-12)
            s2 = s2 / (np.mean(s2) + 1e-12)
            # Also compare robust correlation structure
            c1 = np.cov(np.clip(Y_norm[:sp], -3.0, 3.0), rowvar=False)
            c2 = np.cov(np.clip(Y_norm[sp:], -3.0, 3.0), rowvar=False)
            score = np.linalg.norm(np.log(s1 + 1e-6) - np.log(s2 + 1e-6)) + 0.15 * np.linalg.norm(c1 - c2)
            if score > best_score:
                best_score = score
                best_split = sp

        # Segment-wise gain, pickup, and contact fault conditioning
        V_clean = np.empty_like(Y)
        fault_weights = np.ones((B, M), dtype=np.float64)
        g_segs = []

        for seg_idx, (a, b) in enumerate([(0, best_split), (best_split, B)]):
            Ys = Y[a:b]  # (Bs, M)
            ns = noise_arr[a:b]
            Bs = b - a
            # Robust channel gain estimate relative to lead field norm
            # Use median across trials of |Ys_tm| / median_m(|Ys_tm|)
            med_row = np.median(np.abs(Ys), axis=1, keepdims=True) + 1e-9
            ch_med = np.median(np.abs(Ys) / med_row, axis=0)
            g_est = ch_med / (l_scale + 1e-9)
            g_est = np.clip(g_est / np.mean(g_est), np.exp(-0.55), np.exp(0.55))
            g_est = g_est / np.mean(g_est)
            g_segs.append(g_est)

            # Remove gains -> approximate (V + s*beta*H + s*R*u + s*C*v*(k/g) + (noise/g)*e + fault/g)
            Z = Ys / g_est[None, :]
            # Demean per trial to remove pre-amp common-mode reference s*R*u
            Z_dem = Z - np.mean(Z, axis=1, keepdims=True)

            # Robust PCA on normalized demeaned residuals to find pickup direction k_tilde = k/g
            # Subtract projection onto top-12 lead-field subspace to isolate non-brain pickup
            U_L, _, _ = np.linalg.svd(L_avg - np.mean(L_avg, axis=0, keepdims=True), full_matrices=False)
            U_top = U_L[:, :12]
            Z_res = Z_dem - (Z_dem @ U_top) @ U_top.T
            z_sc = np.median(np.abs(Z_res), axis=1, keepdims=True) + 1e-9
            Z_clip = np.clip(Z_res / z_sc, -3.5, 3.5)
            _, _, Vt = np.linalg.svd(Z_clip, full_matrices=False)
            k_tilde = Vt[0]
            k_tilde = k_tilde - np.mean(k_tilde)
            kn = np.linalg.norm(k_tilde)
            if kn > 1e-9:
                k_tilde = k_tilde / kn

            # Robust IRLS projection removing [1, k_tilde] and detecting sparse contact faults
            ones = np.ones(M, dtype=np.float64) / np.sqrt(M)
            B_int = np.column_stack([ones, k_tilde])  # (M, 2)
            # Basis of lead field for fault detection
            U_sig = U_L[:, :20]

            for i in range(Bs):
                z_i = Z[i]
                w_i = np.ones(M, dtype=np.float64)
                for _ in range(4):
                    W_half = np.sqrt(w_i)
                    Bw = B_int * W_half[:, None]
                    zw = z_i * W_half
                    coef, *_ = np.linalg.lstsq(Bw, zw, rcond=None)
                    z_rem = z_i - B_int @ coef
                    # Project onto top-20 brain subspace to spot single-channel contact spikes
                    z_proj = U_sig @ (U_sig.T @ (z_rem * w_i))
                    r = z_rem - z_proj
                    mad = 1.4826 * np.median(np.abs(r)) + 1e-9
                    # Huber/Tukey downweighting of outliers
                    ratio = np.abs(r) / (2.5 * mad)
                    w_i = np.where(ratio <= 1.0, 1.0, 1.0 / (ratio ** 2))
                # Final clean voltage after removing [1, k_tilde] with robust weights
                W_half = np.sqrt(w_i)
                coef, *_ = np.linalg.lstsq(B_int * W_half[:, None], z_i * W_half, rcond=None)
                V_clean[a + i] = z_i - B_int @ coef
                fault_weights[a + i] = w_i

        # Per-train intermittent background removal (20 trains of 32 events)
        V_evoked = V_clean.copy()
        for tr in range(B // 32):
            a = tr * 32
            b = a + 32
            Vt_block = V_clean[a:b]  # (32, M)
            Wt_block = fault_weights[a:b]
            # Weighted / clipped matrix to estimate leading PC = background H_tr
            row_n = np.sqrt(np.mean((Vt_block ** 2) * Wt_block, axis=1, keepdims=True)) + 1e-9
            Vn = np.clip((Vt_block * np.sqrt(Wt_block)) / row_n, -3.5, 3.5)
            _, sv, Vh = np.linalg.svd(Vn, full_matrices=False)
            h_dir = Vh[0]
            h_dir = h_dir / (np.linalg.norm(h_dir) + 1e-12)

            # Score each trial's alignment with h_dir
            proj = np.sum(Vt_block * Wt_block * h_dir[None, :], axis=1) / (np.sum(Wt_block * (h_dir[None, :] ** 2), axis=1) + 1e-12)
            # Energy ratio along h_dir
            tot_e = np.sum(Wt_block * (Vt_block ** 2), axis=1) + 1e-12
            par_e = (proj ** 2) * np.sum(Wt_block * (h_dir[None, :] ** 2), axis=1)
            frac_e = par_e / tot_e
            # Classical threshold: top 20 trials or frac_e > 0.35 -> subtract h_dir component
            thresh = np.quantile(frac_e, 12.0 / 32.0)
            for i in range(32):
                if frac_e[i] >= thresh:
                    V_evoked[a + i] = Vt_block[i] - proj[i] * h_dir

        return {
            "V_evoked": V_evoked,
            "fault_weights": fault_weights,
            "noise_eff": noise_arr / np.vstack([np.repeat(g_segs[0][None, :], best_split, axis=0),
                                                np.repeat(g_segs[1][None, :], B - best_split, axis=0)]),
            "split": best_split,
        }
