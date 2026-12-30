import torch
import torch.nn as nn
from einops import rearrange
from channels import (predefined_channels, build_channel_metadata,
                      group_channels_by_name_and_parity, align_eeg, channel_mask)
import numpy as np


class MaskedWindow(nn.Module):
    def __init__(self):
        super().__init__()
        self.mask_token = nn.Parameter(torch.zeros(1, 1, 20), requires_grad=False)

    def patchify_on_eeg(self, x, patch_size):
        """
        x: [N, C, T]
        Returns: [N, C * n_patch, patch_size]
        """
        N, C, T = x.shape
        assert T % patch_size == 0, "T must be divisible by patch_size"
        n_patch = T // patch_size
        # Split time into patches, then combine C and n_patch
        x_patch = rearrange(x, 'n c (np p) -> n (c np) p', np=n_patch, p=patch_size)
        return x_patch

    def unpatchify_on_eeg(self, x_patch, C, T):
        """
        x_patch: [N, C * n_patch, patch_size]
        Returns: [N, C, T]
        """
        N, cnp, patch_size = x_patch.shape
        n_patch = T // patch_size
        # Separate combined axis back to C and n_patch, then join time
        x = rearrange(x_patch, 'n (c np) p -> n c (np p)', c=C, np=n_patch, p=patch_size)
        return x

    def apply_maks(self, x, bool_masked_pos):
        # x: (B, C*N_patch, T/N_patch)
        batch_size, seq_len, _ = x.size()
        mask_token = self.mask_token.expand(batch_size, seq_len, -1)
        # replace the masked tokens by mask_token
        w = bool_masked_pos.unsqueeze(-1).type_as(mask_token)
        x = x * (1 - w) + mask_token * w
        return x


    def forward(self, eeg, bool_masked_pos):
        B, C, T = eeg.size()
        masked_eeg = self.patchify_on_eeg(eeg, 20)
        masked_eeg = self.apply_maks(masked_eeg, bool_masked_pos)
        return self.unpatchify_on_eeg(masked_eeg, C, T)


def brain_region_aware_reconstruction_loss(channel_importance, z_rec, z_target, T):
    m = channel_importance
    # Compute weights smoothly:
    weights = 0.5 + torch.sigmoid(T * (m - 0.5))

    # Repeat the mask to an entire sample
    _, C, T = z_target.size()
    weights = weights.unsqueeze(1).expand(C, T)

    loss = torch.mean(weights * (z_target - z_rec) ** 2)
    return loss


def layout(names, cue):
    ch = predefined_channels
    families, numbers, _ = build_channel_metadata(ch)
    groups = group_channels_by_name_and_parity(families, numbers, ch)
    ids = align_eeg(np.empty((len(names), 0)), names, ch, groups)
    importance = (channel_mask(ch, ['F', 'T', 'C']),
                  channel_mask(ch, ['C', 'P'], ['FP1', 'FPZ', 'FP2']),
                  np.ones(60))[cue]
    index, region = torch.from_numpy(ids.T)
    return index, region, torch.as_tensor(importance, dtype=torch.float64)[index-1]


def select(model, banks, index, region, cue):
    """Each bank contains four calibrated channel and regional patterns."""
    with torch.no_grad():
        for dst, pos in zip((model.fine_grade_spatial_filters,
                             model.coarse_grade_spatial_filters), (0, 1)):
            dst.copy_(torch.from_numpy(np.column_stack((banks[3][pos], banks[cue][pos]))))
    return model
