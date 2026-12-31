"""Control 3a (Decoupled/Naive): Denoised wrapped harmonic tag features without unwrapping or marks."""
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from scipy.ndimage import gaussian_filter


class FeatureBank(nn.Module):
    def __init__(self):
        super().__init__()
        self.dummy = nn.Parameter(torch.zeros(1))

    def forward(self, scan):
        mask = scan["mask"].astype(np.float32)
        tags = scan["tags"].astype(np.float32)  # (2, 96, 96, 4)
        fix = tags[0].copy()
        mov = tags[1].copy()

        # Normalize fixed inside mask and moving everywhere, light smoothing
        out_fix = np.zeros_like(fix)
        out_mov = np.zeros_like(mov)
        for ch_pair in [(0, 1), (2, 3)]:
            a, b = ch_pair
            fr = gaussian_filter(fix[..., a] * mask, 0.8)
            fi = gaussian_filter(fix[..., b] * mask, 0.8)
            fn = np.hypot(fr, fi) + 1e-4
            out_fix[..., a] = (fr / fn) * mask
            out_fix[..., b] = (fi / fn) * mask

            mr = gaussian_filter(mov[..., a], 0.8)
            mi = gaussian_filter(mov[..., b], 0.8)
            mn = np.hypot(mr, mi) + 1e-4
            out_mov[..., a] = mr / mn
            out_mov[..., b] = mi / mn

        fine = np.stack([out_fix, out_mov], axis=0).transpose(0, 3, 1, 2)  # (2, 4, 96, 96)
        fine_t = torch.from_numpy(fine.astype(np.float32))
        coarse_t = F.avg_pool2d(fine_t, 2)
        return [coarse_t, fine_t]
