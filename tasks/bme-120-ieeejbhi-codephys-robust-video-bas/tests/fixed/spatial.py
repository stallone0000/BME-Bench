import torch
import torch.nn as nn


class WeightMapGenerator(nn.Module):
    def __init__(self):
        super(WeightMapGenerator, self).__init__()
        self.spatial_attention = nn.Conv2d(2, 1, 3, stride=1, padding=1)
        self.sigmoid = nn.Sigmoid()
        # Fixed center response for a single calibrated feature plane.
        with torch.no_grad():
            self.spatial_attention.weight.zero_()
            self.spatial_attention.weight[0, :, 1, 1] = 0.5
            self.spatial_attention.bias.zero_()

    def forward(self, x):

        spatial_map = x.flatten(1, 2)
        spatial_map_avg = torch.mean(spatial_map, dim=1, keepdim=True)  # [B, 1, 8, 8]
        spatial_map_max = torch.max(spatial_map, dim=1, keepdim=True)[0]  # [B, 1, 8, 8]
        spatial_map = torch.cat([spatial_map_avg, spatial_map_max], dim=1)  # [B, 2, 8, 8]
        spatial_map = self.spatial_attention(spatial_map).squeeze(1)  # [B, 8, 8]
        spatial_map = self.sigmoid(spatial_map)
        spatial_map = spatial_map.view(-1, 8, 8)  # x [B, 8, 8]

        return spatial_map

    def measure(self, rgb, reference, response, lag):
        # BEGIN SUBMISSION
        import numpy as np

        # Center the green channel per tile and fill missing frames at the mean.
        green = rgb[..., 1].astype(np.float64)
        traces = np.nan_to_num(np.nanmean(green, axis=0) - green)
        return traces, np.zeros(reference.shape)
        # END SUBMISSION
