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
        # Control 3: decoupled static template matcher (no warp, no h_n lag, no rotation, holds last beat on outage)
        import numpy as np

        w = wearable[0].detach().to(torch.float64).numpy()  # [3, 200]
        ids_np = ids.detach().numpy()
        lost_np = lost[0].detach().numpy()  # [3, 8]
        cal = calibration.detach().to(torch.float64).numpy()  # [2, 9, 13, 200]

        ecg_pos = [i for i in range(3) if ids_np[i] != 12]
        ecg_pos.sort(key=lambda i: int(ids_np[i]))
        i1, i2 = ecg_pos[0], ecg_pos[1]
        id1, id2 = int(ids_np[i1]), int(ids_np[i2])

        m1 = np.repeat(~lost_np[i1], 25)
        m2 = np.repeat(~lost_np[i2], 25)

        if not (m1.any() or m2.any()):
            out = getattr(self, "_last_ecg", cal[0, 4, :12, :].copy())
        else:
            best_loss = float("inf")
            best_ecg = cal[0, 4, :12, :].copy()
            for pat in range(2):
                for k in range(9):
                    t1 = cal[pat, k, id1]
                    t2 = cal[pat, k, id2]
                    loss = 0.0
                    if m1.any():
                        r1 = w[i1, m1] - t1[m1]
                        r1 = r1 - np.mean(r1)
                        loss += float(np.mean(r1 * r1))
                    if m2.any():
                        r2 = w[i2, m2] - t2[m2]
                        r2 = r2 - np.mean(r2)
                        loss += float(np.mean(r2 * r2))
                    if loss < best_loss:
                        best_loss = loss
                        best_ecg = cal[pat, k, :12, :].copy()
            out = best_ecg
            self._last_ecg = out.copy()

        out[2] = out[1] - out[0]
        out[3] = -0.5 * (out[0] + out[1])
        out[4] = out[0] - 0.5 * out[1]
        out[5] = out[1] - 0.5 * out[0]
        return torch.from_numpy(np.clip(out, -4.0, 4.0)).unsqueeze(0)
