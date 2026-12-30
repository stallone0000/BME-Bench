import torch
from torch import nn


class ChannelWiseLinear(nn.Module):
    def __init__(self, num_channels, in_features, out_features):
        super(ChannelWiseLinear, self).__init__()
        self.num_channels = num_channels
        self.in_features = in_features
        self.out_features = out_features
        self.weight = nn.Parameter(torch.Tensor(num_channels, in_features, out_features))
        self.bias = nn.Parameter(torch.Tensor(num_channels, out_features))
        self.reset_parameters()

    def reset_parameters(self):
        nn.init.kaiming_uniform_(self.weight, a=5 ** 0.5)
        nn.init.zeros_(self.bias)

    def forward(self, x, channel_indices):
        # x: [total_patches, in_features]
        # channel_indices: [total_patches]
        weight = self.weight[channel_indices]  # [total_patches, in_features, out_features]
        bias = self.bias[channel_indices]      # [total_patches, out_features]
        x = torch.bmm(x.unsqueeze(1), weight).squeeze(1) + bias
        return x


class DenseHead(ChannelWiseLinear):
    def __init__(self):
        super().__init__(13, 48, 25)

    def forward(self, tokens, ids, lost, calibration):
        b, c, n, _ = tokens.shape
        keys = ids[None, :, None].expand(b, c, n).reshape(-1)
        wearable = super().forward(tokens.flatten(0, 2), keys).view(b, c, n * 25)
        # Control 2: Standalone bypass ignoring wearable receiver signal completely.
        # Returns mean calibration waveform across patterns/efforts with exact limb identities.
        mean_cal = calibration[:, :, :12, :].mean(dim=(0, 1)).to(torch.float64)
        out = mean_cal.unsqueeze(0).expand(b, 12, 200).clone()
        out = torch.clamp(out, -4.0, 4.0)
        l1 = out[:, 0, :]
        l2 = out[:, 1, :]
        out[:, 2, :] = l2 - l1
        out[:, 3, :] = -0.5 * (l1 + l2)
        out[:, 4, :] = l1 - 0.5 * l2
        out[:, 5, :] = l2 - 0.5 * l1
        return torch.clamp(out, -4.0, 4.0).to(torch.float32)
