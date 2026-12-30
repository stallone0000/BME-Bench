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
        # Bypass: ignores coarse regional bank completely
        ch = channel_idx.detach().cpu().numpy()
        W_f = self.fine_grade_spatial_filters.detach().cpu().numpy()
        return np.ascontiguousarray(W_f[ch - 1], dtype=np.float64)

    def recover(self, eeg, visible, fields, dynamics, sigma):
        vis = np.where(visible[:, 0])[0]
        if len(vis) == 0:
            return np.zeros((8, 20), dtype=np.float64)
        A = fields[vis]
        Y = eeg[vis] - np.mean(eeg[vis], axis=1, keepdims=True)
        Z = np.linalg.solve(A.T @ A + 1.0 * np.eye(8), A.T @ Y)
        return np.ascontiguousarray(np.clip(Z, -999.0, 999.0), dtype=np.float64)
