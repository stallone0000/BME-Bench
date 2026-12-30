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
        if not hasattr(self, "_r0_init"):
            self._r0_g = np.ones(C, dtype=np.float64)
            self._r0_mu = np.zeros(18, dtype=np.float64)
            self._r0_P = np.eye(18, dtype=np.float64) * 1e-8
            self._r0_V = np.column_stack([fields, np.ones(C, dtype=np.float64)])
            self._r0_init = True

        # Demean each visible packet (Round-0 assumed no baseline drift / no pilot / zero delay)
        vis = np.where(visible[:, 0])[0]
        dim = 18 + 180
        Q = np.zeros((dim, dim), dtype=np.float64)
        rhs = np.zeros(dim, dtype=np.float64)
        L0 = np.linalg.cholesky(0.5*(self._r0_P + self._r0_P.T) + 1e-10*np.eye(18))
        P0_inv = np.linalg.solve(L0.T, np.linalg.solve(L0, np.eye(18)))
        Q[:18, :18] = P0_inv
        rhs[:18] = P0_inv @ self._r0_mu

        for k in range(8):
            i0 = np.array([18 + 8*i + k for i in range(20)])
            i1 = np.array([8 + k] + [18 + 8*(i - 1) + k for i in range(1, 20)])
            i2 = np.array([k, 8 + k] + [18 + 8*(i - 2) + k for i in range(2, 20)])
            a1, a2, iv = dynamics[0, k], dynamics[1, k], 1.0 / (dynamics[2, k]**2)
            Q[i0, i0] += iv; Q[i1, i1] += iv*a1*a1; Q[i2, i2] += iv*a2*a2
            Q[i0, i1] -= iv*a1; Q[i1, i0] -= iv*a1
            Q[i0, i2] -= iv*a2; Q[i2, i0] -= iv*a2
            Q[i1, i2] += iv*a1*a2; Q[i2, i1] += iv*a1*a2

        iv_r = 1.0 / (2.0**2)
        ri0 = np.array([18 + 160 + i for i in range(20)])
        ri1 = np.array([17] + [18 + 160 + i - 1 for i in range(1, 20)])
        ri2 = np.array([16, 17] + [18 + 160 + i - 2 for i in range(2, 20)])
        Q[ri0, ri0] += iv_r; Q[ri1, ri1] += iv_r*1.85**2; Q[ri2, ri2] += iv_r*0.855**2
        Q[ri0, ri1] -= iv_r*1.85; Q[ri1, ri0] -= iv_r*1.85
        Q[ri0, ri2] += iv_r*0.855; Q[ri2, ri0] += iv_r*0.855
        Q[ri1, ri2] -= iv_r*1.85*0.855; Q[ri2, ri1] -= iv_r*1.85*0.855

        w_ch = np.ones(len(vis), dtype=np.float64)
        Y_dm = eeg[vis] - np.mean(eeg[vis], axis=1, keepdims=True) if len(vis) > 0 else np.zeros((0, 20))
        theta = np.zeros(dim, dtype=np.float64)
        L = None
        for it in range(2):
            Qp, rhsp = Q.copy(), rhs.copy()
            if len(vis) > 0:
                iv = w_ch / (sigma[vis]**2 + 4.0)
                V_v = self._r0_V[vis] * self._r0_g[vis, None]
                G = (V_v.T * iv) @ V_v
                for n_i in range(20):
                    idx_s = np.concatenate([18 + 8*n_i + np.arange(8), [18 + 160 + n_i]])
                    Qp[np.ix_(idx_s, idx_s)] += G
                    rhsp[idx_s] += V_v.T @ (iv * Y_dm[:, n_i])
            L = np.linalg.cholesky(0.5*(Qp + Qp.T) + 1e-10*np.eye(dim))
            theta = np.linalg.solve(L.T, np.linalg.solve(L, rhsp))
            if it == 0 and len(vis) > 0:
                Z_f = theta[18:178].reshape(20, 8).T
                r_f = theta[178:198]
                pred = (fields[vis] @ Z_f + r_f[None, :])
                pred -= pred.mean(axis=1, keepdims=True)
                # Held-out / Huber weight update
                err = np.mean(((Y_dm - self._r0_g[vis, None]*pred) / np.maximum(sigma[vis, None], 1.0))**2, axis=1)
                w_ch = np.where(err > 9.0, 0.05, np.where(err > 3.0, 3.0 / err, 1.0))

        next_idx = np.concatenate([np.arange(18+8*18, 18+8*18+8), np.arange(18+8*19, 18+8*19+8), [18+178, 18+179]])
        E_next = np.zeros((dim, 18))
        E_next[next_idx, np.arange(18)] = 1.0
        Linv_E = np.linalg.solve(L, E_next)
        self._r0_mu = theta[next_idx].copy()
        self._r0_P = Linv_E.T @ Linv_E
        return np.ascontiguousarray(np.clip(theta[18:178].reshape(20, 8).T, -999.0, 999.0), dtype=np.float64)
