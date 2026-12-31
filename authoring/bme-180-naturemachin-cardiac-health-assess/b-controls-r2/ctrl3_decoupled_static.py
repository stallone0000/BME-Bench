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
        # Control 3: Decoupled static baseline.
        # Uses wearable readout properly, estimates static per-beat effort & pattern
        # with zero warp tracking, no rotation/gain tracking, no transient (a,d,w)
        # or optical coupling.
        cal = calibration.to(torch.float64)
        w = wearable[0].to(torch.float64)  # [3, 200]
        lost_np = lost[0]  # [3, 8]
        ids_list = ids.tolist()
        if float(cal.abs().max().item()) == 0.0:
            return torch.zeros((1, 12, 200), dtype=torch.float64)

        ecg_slots = sorted([(ids_list[i], i) for i in range(3) if ids_list[i] < 12])
        (e0, s0), (e1, s1) = ecg_slots
        mask0 = (~lost_np[s0]).repeat_interleave(25).to(torch.float64)
        mask1 = (~lost_np[s1]).repeat_interleave(25).to(torch.float64)

        if (mask0.sum() + mask1.sum()).item() < 10.0:
            out = getattr(self, "_last_out", cal[0, 4, :12, :].clone())
        else:
            best_loss = float("inf")
            best_pk = (0, 4)
            w0 = w[s0] - (w[s0] * mask0).sum() / (mask0.sum() + 1e-8)
            w1 = w[s1] - (w[s1] * mask1).sum() / (mask1.sum() + 1e-8)
            for p in (0, 1):
                for k in range(9):
                    c0 = cal[p, k, e0]
                    c1 = cal[p, k, e1]
                    loss = (mask0 * (w0 - c0).pow(2)).sum() + (mask1 * (w1 - c1).pow(2)).sum()
                    lv = float(loss.item())
                    if lv < best_loss:
                        best_loss = lv
                        best_pk = (p, k)
            out = cal[best_pk[0], best_pk[1], :12, :].clone()

        out = torch.clamp(out, -4.0, 4.0)
        lead_I = out[0]
        lead_II = out[1]
        out[2] = lead_II - lead_I
        out[3] = -0.5 * (lead_I + lead_II)
        out[4] = lead_I - 0.5 * lead_II
        out[5] = lead_II - 0.5 * lead_I
        self._last_out = out.clone()
        return out.unsqueeze(0)
