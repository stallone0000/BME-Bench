import torch
import torch.nn as nn
import torch.nn.functional as F
from einops import rearrange
import numpy as np


class SpatialLearner(nn.Module):
    """
    Extract coarse-to-fine spatial information from EEG
    """

    def __init__(self, C, R, K_fine, K_coarse, dim):
        super().__init__()
        self.fine_grade_spatial_filters = nn.Parameter(torch.FloatTensor(C, K_fine), requires_grad=True)
        nn.init.xavier_uniform_(self.fine_grade_spatial_filters)
        self.coarse_grade_spatial_filters = nn.Parameter(torch.FloatTensor(R, K_coarse), requires_grad=True)
        nn.init.xavier_uniform_(self.coarse_grade_spatial_filters)
        self.activation_fine = nn.Sequential(
            nn.GELU(),
            nn.GroupNorm(4, K_fine)
        )
        self.activation_coarse = nn.Sequential(
            nn.GELU(),
            nn.GroupNorm(4, K_coarse)
        )

    def coarse_grade_spatial_learning(self, features, region_idx):
        """
            features: (B, N, D) tensor of batch x N samples x D features
            region_idx: (N,)  tensor of integer region labels (any integers)
            returns:   (B, K_coarse, D) regional bank output
        """
        # remove the "Z" channels
        idx_keep = region_idx != 0
        features = features[:, idx_keep]
        region_idx = region_idx[idx_keep]

        # 1) remap arbitrary labels to [0..R-1]
        unique_region, inv = torch.unique(region_idx, return_inverse=True)
        #   unique_region.shape == (R,), inv.shape == (N,) with values in [0..R-1]

        # 2) make N×R one-hot
        one_hot = F.one_hot(inv, num_classes=unique_region.size(0)).to(features.dtype)  # -> (N, R)

        # 3) sum features into each region: (R, C) x (B, C, D) -> (B, R, D)
        sums = torch.matmul(one_hot.t(), features)

        # 4) counts per region: (N,R).sum(dim=0) -> (R,)
        counts = one_hot.sum(dim=0).unsqueeze(1)  # (R,1)

        # 5) means: (R,D)
        means = sums / counts

        # retrieval coarse-grade spatial kernels and do filtering: (K, R) X (B, R, D) -> (B, K, D)
        output = self.activation_coarse(torch.matmul(self.coarse_grade_spatial_filters[unique_region - 1].T, means))

        return output

    def fine_grade_spatial_learning(self, features, channel_idx):
        # retrieval fine-grade spatial kernels and do filtering: (K, C) X (B, C, D) -> (B, K, D)
        output = self.activation_fine(torch.matmul(self.fine_grade_spatial_filters[channel_idx - 1].T, features))
        return output

    def forward(self, x, channel_idx, region_idx, **kwargs):
        # x: B, K, C, T
        B, K, C, T = x.size()
        x = rearrange(x, 'B K C T -> B C (K T)')
        x_coarse = self.coarse_grade_spatial_learning(
            features=x, region_idx=region_idx
        )
        x_coarse = rearrange(x_coarse, 'B S (K T) -> B (S K) T', K=K, T=T)
        x_fine = self.fine_grade_spatial_learning(
            features=x, channel_idx=channel_idx
        )
        x_fine = rearrange(x_fine, 'B S (K T) -> B (S K) T', K=K, T=T)
        x = torch.cat((x_coarse, x_fine), dim=1)  # -> (B, 2*S*K, T)
        return x


    # Extension point
    def adjoint(self, channel_idx, region_idx):
        w_fine = self.fine_grade_spatial_filters.detach().cpu().numpy()
        w_coarse = self.coarse_grade_spatial_filters.detach().cpu().numpy()
        ch = channel_idx.detach().cpu().numpy()
        reg = region_idx.detach().cpu().numpy()
        fields = w_fine[ch - 1].copy()
        mask = reg != 0
        if np.any(mask):
            uniq, inv, counts = np.unique(reg[mask], return_inverse=True, return_counts=True)
            fields[mask] += w_coarse[uniq[inv] - 1] / counts[inv, None]
        return np.asarray(fields, dtype=np.float64)
    @staticmethod
    def _build_prior(dynamics):
        _, K, T = dynamics.shape
        ab = np.zeros((17, K * T), dtype=np.float64)
        a1 = dynamics[0]
        a2 = dynamics[1]
        inv_q2 = 1.0 / (dynamics[2] ** 2)
        diag = inv_q2.copy()
        diag[:, :-1] += (a1[:, 1:] ** 2) * inv_q2[:, 1:]
        diag[:, :-2] += (a2[:, 2:] ** 2) * inv_q2[:, 2:]
        ab[0] = diag.T.reshape(-1)
        off8 = np.zeros((K, T), dtype=np.float64)
        off8[:, :-1] = -a1[:, 1:] * inv_q2[:, 1:]
        off8[:, :-2] += a1[:, 2:] * a2[:, 2:] * inv_q2[:, 2:]
        ab[8] = off8.T.reshape(-1)
        off16 = np.zeros((K, T), dtype=np.float64)
        off16[:, :-2] = -a2[:, 2:] * inv_q2[:, 2:]
        ab[16] = off16.T.reshape(-1)
        return ab

    @staticmethod
    def _solve_z(eeg, fields, sigma, g, w_pkt, ab_prior):
        import scipy.linalg as la
        C, T = eeg.shape
        P = T // 20
        ab = ab_prior.copy()
        rhs = np.zeros((T, 8), dtype=np.float64)
        inv_sig2 = 1.0 / (sigma ** 2)
        for j in range(P):
            sl = slice(20 * j, 20 * j + 20)
            tau = w_pkt[:, j] * inv_sig2
            gj = g[:, j]
            tg = tau * gj
            denom = float(np.dot(tg, gj))
            if denom <= 1e-15:
                continue
            tg2 = tg * gj
            ft_d = fields.T * gj[None, :]
            H = (ft_d * tau[None, :]) @ ft_d.T - np.outer(fields.T @ tg2, fields.T @ tg2) / denom
            yj = eeg[:, sl]
            proj = (tg @ yj) / denom
            rhs[sl] = (yj.T * tg[None, :] - proj[:, None] * tg2[None, :]) @ fields
            base = 8 * (20 * j)
            for col in range(8):
                idx = base + col + 8 * np.arange(20)
                for row in range(col, 8):
                    ab[row - col, idx] += H[row, col]
        z_flat = la.solveh_banded(ab, rhs.reshape(-1), lower=True, overwrite_ab=True, overwrite_b=True)
        return z_flat.reshape(T, 8).T

    @staticmethod
    def _fit_gains(y_frames, pred_signal, wt, tau_j, do_affine=True):
        C, P, _ = y_frames.shape
        s2 = np.sum(pred_signal ** 2, axis=2) * wt
        sy = np.sum(pred_signal * (y_frames - pred_signal), axis=2) * wt
        if do_affine:
            A00 = np.sum(s2, axis=1) + 1e-6
            A01 = np.sum(s2 * tau_j[None, :], axis=1)
            A11 = np.sum(s2 * (tau_j[None, :] ** 2), axis=1) + 1e-6
            b0 = np.sum(sy, axis=1)
            b1 = np.sum(sy * tau_j[None, :], axis=1)
            det = A00 * A11 - A01 * A01
            i00, i01, i11 = A11 / det, -A01 / det, A00 / det
            u0 = i00 * b0 + i01 * b1
            v0 = i01 * b0 + i11 * b1
            M = np.array([[np.sum(i00), np.sum(i01)], [np.sum(i01), np.sum(i11)]])
            lam = np.linalg.solve(M, np.array([np.sum(u0), np.sum(v0)]))
            u = np.clip(u0 - i00 * lam[0] - i01 * lam[1], -0.49, 0.49)
            u -= u.mean()
            v = np.clip(v0 - i01 * lam[0] - i11 * lam[1], -0.49, 0.49)
            v -= v.mean()
            return np.maximum(0.12, 1.0 + u[:, None] + v[:, None] * tau_j[None, :])
        A00 = np.sum(s2, axis=1) + 1e-6
        b0 = np.sum(sy, axis=1)
        i00 = 1.0 / A00
        u0 = i00 * b0
        lam = np.sum(u0) / np.sum(i00)
        u = np.clip(u0 - i00 * lam, -0.49, 0.49)
        u -= u.mean()
        return np.broadcast_to(np.maximum(0.12, 1.0 + u[:, None]), (C, P)).copy()
    def recover(self, eeg, visible, fields, dynamics, sigma):
        C, T = eeg.shape
        P = T // 20
        tau_j = 2.0 * np.arange(P, dtype=np.float64) / max(1, P - 1) - 1.0
        inv_sig2 = 1.0 / (sigma ** 2)
        y_frames = eeg.reshape(C, P, 20)
        q2 = np.mean(dynamics[2] ** 2, axis=1)
        r_est = np.sqrt(np.clip(-np.mean(dynamics[1], axis=1), 0.01, 0.995))
        prior_var = np.maximum(10.0, q2 / np.maximum(0.02, (1.0 - r_est ** 2) ** 2))
        lam_reg = np.diag(1.0 / prior_var)
        g = np.ones((C, P), dtype=np.float64)
        w_pkt = visible.astype(np.float64).copy()
        r = np.zeros((P, 20), dtype=np.float64)
        Z = np.zeros((8, T), dtype=np.float64)
        for _ in range(3):
            for j in range(P):
                vm = visible[:, j]
                if vm.any():
                    r[j] = np.median(y_frames[vm, j] / g[vm, j, None], axis=0)
            resid0 = y_frames - g[:, :, None] * r[None, :, :]
            pkt_rms = np.sqrt(np.mean(resid0 ** 2, axis=2))
            med_r = float(np.median(pkt_rms[visible])) if visible.any() else 10.0
            w_init = np.where(visible, 1.0 / (1.0 + (pkt_rms / max(5.0, 1.6 * med_r)) ** 2), 0.0)
            g = self._fit_gains(y_frames, np.broadcast_to(r[None, :, :], (C, P, 20)), w_init, tau_j, do_affine=True)
        for _ in range(5):
            for j in range(P):
                sl = slice(20 * j, 20 * j + 20)
                tau = w_pkt[:, j] * inv_sig2
                gj = g[:, j]; tg = tau * gj; denom = float(np.dot(tg, gj))
                if denom <= 1e-12:
                    continue
                tg2 = tg * gj
                ft_d = fields.T * gj[None, :]
                H = (ft_d * tau[None, :]) @ ft_d.T - np.outer(fields.T @ tg2, fields.T @ tg2) / denom + lam_reg
                yj = eeg[:, sl]
                proj = (tg @ yj) / denom
                rhs = fields.T @ (yj * tg[:, None] - tg2[:, None] * proj[None, :])
                Z[:, sl] = np.linalg.solve(H, rhs)
            X = (fields @ Z).reshape(C, P, 20)
            for j in range(P):
                tau = w_pkt[:, j] * inv_sig2; gj = g[:, j]; tg = tau * gj; denom = float(np.dot(tg, gj))
                r[j] = (tg @ (y_frames[:, j] - gj[:, None] * X[:, j])) / denom if denom > 1e-12 else 0.0
            pred = X + r[None, :, :]
            pkt_mse = np.mean(((y_frames - g[:, :, None] * pred) / sigma[:, None, None]) ** 2, axis=2)
            med_mse = float(np.median(pkt_mse[visible])) if visible.any() else 1.0
            w_pkt = np.where((pkt_mse > max(2.4, 2.5 * med_mse)) & visible, 1e-4, visible.astype(np.float64))
            g = self._fit_gains(y_frames, pred, w_pkt * inv_sig2[:, None], tau_j, do_affine=True)
        return np.asarray(Z, dtype=np.float64)
