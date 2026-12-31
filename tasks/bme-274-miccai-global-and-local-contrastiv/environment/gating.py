import torch
import torch.nn.functional as F

from torch import nn


class Interpolate(nn.Module):
    """
    Interpolation module to resize tensors to a target size.
    """
    def __init__(self, size, mode='linear'):
        super().__init__()
        self.size = size
        self.mode = mode

    def forward(self, x):
        """
        Forward pass for interpolation.

        :param x: Input tensor to interpolate.
        :return: Interpolated tensor.
        """
        x = F.interpolate(x, size=self.size, mode=self.mode, align_corners=False)
        return x

class BeatWindows(nn.Module):
    """R-to-R path with one sample per patch and five complete intervals."""
    def __init__(self):
        super().__init__()
        self.time_patch_size = 1
        self.target_length = 160
        self.num_channel_patches = 12
        self.interpolation = Interpolate(size=self.target_length)

    def forward(self, ecg_embeddings, rpeaks):
        self.num_time_patches = ecg_embeddings.size(1)
        hidden_size = 1
        all_heartbeats = []
        for i in range(len(rpeaks)):
            current_rpeaks = rpeaks[i][rpeaks[i] > 0]
            current_rpeaks = torch.sort(current_rpeaks).values
            rpeak_indices = current_rpeaks.long()
            start_patch_idx = rpeak_indices[:-1] // self.time_patch_size
            end_patch_idx = (rpeak_indices[1:] // self.time_patch_size) + 1

            start_patch_idx = torch.clamp(start_patch_idx, 0, self.num_time_patches - 1)
            end_patch_idx = torch.clamp(end_patch_idx, 0, self.num_time_patches)
            heartbeats = []

            for s_idx, e_idx in zip(start_patch_idx, end_patch_idx):
                s_idx = s_idx.item()
                e_idx = e_idx.item()

                if s_idx >= e_idx:
                    continue

                segment = ecg_embeddings[i, s_idx:e_idx]

                if segment.shape[0] == 0:
                    continue

                seq_len = segment.size(0)
                segment = segment.view(seq_len, -1)
                segment = segment.permute(1, 0).unsqueeze(0).float()
                segment = self.interpolation(segment)
                segment = segment.squeeze(0).permute(1, 0)

                heartbeats.append(segment)

            if heartbeats:
                heartbeats_tensor = torch.stack(heartbeats, dim=0)
                all_heartbeats.append(heartbeats_tensor.view(
                    len(heartbeats), self.target_length, self.num_channel_patches))
        return torch.stack(all_heartbeats, dim=0)
