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
        # Control 3: Decoupled static linear/ridge spatial projection from received ECG leads
        # (ignores calibration effort/pattern manifold, PPG fusion, gain calibration, and nonlinear warps).
        cal = calibration.to(torch.float64)
        ids_list = ids.tolist()
        ecg_pos = [i for i, ch in enumerate(ids_list) if ch != 12]
        ecg_ids = [ch for ch in ids_list if ch != 12]
        if len(ecg_pos) == 0:
            return torch.zeros((b, 12, 200), dtype=torch.float32)

        # Fit ridge regression W: (C_ecg -> 12) on calibration waveforms
        X_cal = cal[:, :, ecg_ids, :].permute(2, 0, 1, 3).reshape(len(ecg_ids), -1)  # (Ce, 3600)
        Y_cal = cal[:, :, :12, :].permute(2, 0, 1, 3).reshape(12, -1)               # (12, 3600)
        gram = X_cal @ X_cal.T + 1e-2 * torch.eye(len(ecg_ids), dtype=torch.float64)
        W = (Y_cal @ X_cal.T) @ torch.linalg.inv(gram)  # (12, Ce)

        # Simple baseline subtraction on wearable ECG + linear interpolation of lost patches
        w_ecg = wearable[:, ecg_pos, :].to(torch.float64).clone()
        lost_ecg = lost[:, ecg_pos, :]
        t = torch.arange(200, dtype=torch.float64)
        for bi in range(b):
            for ci in range(len(ecg_pos)):
                valid = (~lost_ecg[bi, ci]).repeat_interleave(25)
                if valid.sum() >= 2:
                    idx_v = torch.where(valid)[0]
                    # Linear detrend on valid samples
                    yv = w_ecg[bi, ci, idx_v]
                    med = torch.median(yv)
                    w_ecg[bi, ci] = w_ecg[bi, ci] - med
                    if (~valid).any():
                        # Linearly fill lost segments from boundary valid values
                        idx_m = torch.where(~valid)[0]
                        pos = torch.searchsorted(idx_v, idx_m)
                        p0 = torch.clamp(pos - 1, 0, len(idx_v) - 1)
                        p1 = torch.clamp(pos, 0, len(idx_v) - 1)
                        x0, x1 = idx_v[p0].to(torch.float64), idx_v[p1].to(torch.float64)
                        y0, y1 = w_ecg[bi, ci, idx_v[p0]], w_ecg[bi, ci, idx_v[p1]]
                        alpha = torch.where(x1 > x0, (idx_m.to(torch.float64) - x0) / torch.clamp(x1 - x0, min=1.0), torch.zeros_like(x0))
                        w_ecg[bi, ci, idx_m] = y0 + alpha * (y1 - y0)

        out = torch.einsum("lc,bct->blt", W, w_ecg)
        out = torch.clamp(out, -3.9, 3.9)
        l1 = out[:, 0, :]
        l2 = out[:, 1, :]
        out[:, 2, :] = l2 - l1
        out[:, 3, :] = -0.5 * (l1 + l2)
        out[:, 4, :] = l1 - 0.5 * l2
        out[:, 5, :] = l2 - 0.5 * l1
        return torch.clamp(out, -4.0, 4.0).to(torch.float32)
