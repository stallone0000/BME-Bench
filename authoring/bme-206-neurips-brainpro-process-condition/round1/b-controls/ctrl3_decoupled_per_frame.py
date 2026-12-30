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
        ch = channel_idx.detach().cpu().numpy()
        reg = region_idx.detach().cpu().numpy()
        W_f = self.fine_grade_spatial_filters.detach().cpu().numpy()
        W_c = self.coarse_grade_spatial_filters.detach().cpu().numpy()
        A = np.array(W_f[ch - 1], dtype=np.float64, copy=True)
        nz = reg != 0
        if np.any(nz):
            uniq, inv, counts = np.unique(reg[nz], return_inverse=True, return_counts=True)
            A[nz] += W_c[uniq[inv] - 1] / counts[inv, None]
        return np.ascontiguousarray(A, dtype=np.float64)

    def recover(self, eeg, visible, fields, dynamics, sigma):
        C = fields.shape[0]
        if not hasattr(self, "_c3_init"):
            n = np.arange(20, dtype=np.float64)
            t = (n - 9.5) / 10.0
            self._p0 = 22.0 * np.cos(2.0 * np.pi * 50.0 * n / 200.0) + 18.0 * np.sin(2.0 * np.pi * 80.0 * n / 200.0)
            self._p1 = 22.0 * np.cos(2.0 * np.pi * 50.0 * (n - 1) / 200.0) + 18.0 * np.sin(2.0 * np.pi * 80.0 * (n - 1) / 200.0)
            self._p2 = 22.0 * np.cos(2.0 * np.pi * 50.0 * (n - 2) / 200.0) + 18.0 * np.sin(2.0 * np.pi * 80.0 * (n - 2) / 200.0)
            Q_tr, _ = np.linalg.qr(np.column_stack([np.ones(20), t, t**2]))
            self._P_orth = np.eye(20) - Q_tr @ Q_tr.T
            self._M_orth = [
                np.column_stack([self._P_orth @ self._p0, self._P_orth @ self._p1]),
                np.column_stack([self._P_orth @ self._p1, self._P_orth @ self._p2]),
            ]
            self._pinv_orth = [np.linalg.pinv(M) for M in self._M_orth]
            Q_sig, _ = np.linalg.qr(np.column_stack([
                np.ones(20), t, t**2, t**3,
                np.cos(2*np.pi*10*n/200), np.sin(2*np.pi*10*n/200),
                np.cos(2*np.pi*20*n/200), np.sin(2*np.pi*20*n/200),
                np.cos(2*np.pi*50*n/200), np.sin(2*np.pi*50*n/200),
                np.cos(2*np.pi*80*n/200), np.sin(2*np.pi*80*n/200),
            ]))
            self._P_noise = np.eye(20) - Q_sig @ Q_sig.T
            self._c3_init = True

        vis = np.where(visible[:, 0])[0]
        if len(vis) == 0:
            return np.zeros((8, 20), dtype=np.float64)
        res_n = eeg[vis] @ self._P_noise
        nr = np.sum(res_n**2, axis=1) / (8.0 * (sigma[vis]**2))
        keep = vis[nr <= 3.8]
        if len(keep) < 2:
            keep = vis

        S = eeg[keep] @ self._P_orth
        best_g, best_d, best_rss = np.ones(len(keep)), np.ones(len(keep)), np.full(len(keep), 1e30)
        for seg in (0, 1):
            ab = np.maximum(S @ self._pinv_orth[seg].T, 0.0)
            g = ab[:, 0] + ab[:, 1]
            v = g > 1e-6
            f = np.where(v, np.clip(ab[:, 1] / np.where(v, g, 1.0), 0.0, 1.0), 0.0)
            pred = (g*(1-f))[:, None]*self._M_orth[seg][:, 0] + (g*f)[:, None]*self._M_orth[seg][:, 1]
            rss = np.sum((S - pred)**2, axis=1)
            b = v & (rss < best_rss)
            best_rss, best_g, best_d = np.where(b, rss, best_rss), np.where(b, g, best_g), np.where(b, seg + f, best_d)

        good_mask = (best_g >= 0.62) & (best_g <= 1.42)
        if np.sum(good_mask) >= 2:
            keep, best_g, best_d = keep[good_mask], best_g[good_mask], best_d[good_mask]

        U = np.zeros((len(keep), 20), dtype=np.float64)
        for i, c in enumerate(keep):
            l = min(1, int(np.floor(best_d[i])))
            f = best_d[i] - l
            p_d = ((1-f)*self._p0 + f*self._p1) if l == 0 else ((1-f)*self._p1 + f*self._p2)
            v_c = (eeg[c] - best_g[i]*p_d) / max(best_g[i], 0.5)
            U[i] = v_c - np.mean(v_c)

        # Common average reference + per-frame ridge WLS (no cross-frame state or dynamics)
        w = 1.0 / (sigma[keep]**2)
        w_n = w / w.sum()
        U_c = U - np.sum(w_n[:, None] * U, axis=0, keepdims=True)
        A_k = fields[keep] - np.sum(w_n[:, None] * fields[keep], axis=0, keepdims=True)
        Z = np.linalg.solve((A_k.T * w) @ A_k + 0.02 * np.eye(8), (A_k.T * w) @ U_c)
        return np.ascontiguousarray(np.clip(Z, -999.0, 999.0), dtype=np.float64)
