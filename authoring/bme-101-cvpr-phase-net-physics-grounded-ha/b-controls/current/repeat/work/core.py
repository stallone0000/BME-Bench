import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.nn.utils.parametrizations import weight_norm

class SpatialAttentionHead(nn.Module):
    def __init__(self, in_channels, kernel_size=3):
        super().__init__()
        self.attention_conv = nn.Sequential(
            nn.Conv2d(in_channels, in_channels // 2, kernel_size=kernel_size, padding=kernel_size // 2),
            nn.ReLU(inplace=True),
            nn.Conv2d(in_channels // 2, 1, kernel_size=kernel_size, padding=kernel_size // 2)
        )

    def forward(self, x):
        B, C, T, H, W = x.shape
        x_reshaped = x.permute(0, 2, 1, 3, 4).reshape(B * T, C, H, W)
        raw_attention = self.attention_conv(x_reshaped)
        raw_attention_flat = raw_attention.view(B * T, 1, H * W)
        attention_weights = F.softmax(raw_attention_flat, dim=2)
        attention_map = attention_weights.view(B * T, 1, H, W)
        final_attention_map = attention_map.view(B, T, 1, H, W).permute(0, 2, 1, 3, 4)
        return final_attention_map

class GatedTemporalBlock(nn.Module):
    def __init__(self, n_inputs, n_outputs, kernel_size, stride, dilation, padding, dropout=0.2):
        super(GatedTemporalBlock, self).__init__()
        self.conv_linear = weight_norm(nn.Conv1d(n_inputs, n_outputs, kernel_size, stride=stride, padding=padding, dilation=dilation))
        self.conv_gate = weight_norm(nn.Conv1d(n_inputs, n_outputs, kernel_size, stride=stride, padding=padding, dilation=dilation))
        self.dropout = nn.Dropout(dropout)
        self.downsample = nn.Conv1d(n_inputs, n_outputs, 1) if n_inputs != n_outputs else None
        self.relu = nn.ReLU()

    def forward(self, x):
        context = F.pad(x, (2, 0))
        linear = self.conv_linear(context)
        gate = self.conv_gate(context)
        out = torch.tanh(linear) * torch.sigmoid(gate)
        out = self.dropout(out)
        res = x if self.downsample is None else self.downsample(x)
        if res.size(1) != out.size(1):
            res = res[:, :out.size(1), :]
        return self.relu(out + res)



class Readout(nn.Module):
    """Fixed camera firmware. All time axes here are chronological."""
    def __init__(self):
        super().__init__()
        self.attention_head = SpatialAttentionHead(2)
        self.attention_head.attention_conv = nn.Identity()
        self.encoder_head = nn.Identity()
        self.temporal_model = GatedTemporalBlock(4, 2, 3, 1, 1, 0, 0)
        m = self.temporal_model
        for layer in (m.conv_linear, m.conv_gate):
            nn.utils.parametrize.remove_parametrizations(layer, 'weight')
        with torch.no_grad():
            for p in self.parameters():
                p.zero_()
            m.conv_linear.weight.zero_()
            m.conv_gate.weight.zero_()
            m.downsample.bias.fill_(2)
            m.downsample.weight[0, 0] = m.downsample.weight[1, 2] = 1
            m.conv_linear.weight[0, 0] = torch.tensor([.125, .25, -.375])
            m.conv_linear.weight[1, 2] = torch.tensor([.125, .25, -.375])
            m.conv_gate.bias.fill_(.5)
            m.conv_gate.weight[:, 1, 2] = 1.5
        self.eval()

    @torch.no_grad()
    def forward(self, frames, logits):
        # frames T,8,8,8 channels last. Log ratios are relative to calibration.
        rgb, dc = frames[..., :3], frames[..., 3:6]
        depth = -torch.log(rgb.clamp(min=1e-8) / dc)
        valid = rgb[..., 0] > 0
        live = valid.any(dim=(-2, -1))
        y = (depth[..., 1] - .5 * (depth[..., 0] + depth[..., 2])) / frames[..., 6]
        y = torch.where(valid, y, 0.)
        logits = logits.masked_fill(~valid, -torch.inf)
        logits[~live] = 0.
        x_feat = torch.stack((y, y.square()), dim=0).unsqueeze(0)
        attention_map = self.attention_head(logits[None, None])
        x_attended = x_feat * attention_map
        x = torch.sum(x_attended, dim=[-1, -2])
        x = x.permute(0, 2, 1)
        z_raw = self.encoder_head(x)
        v_raw = torch.zeros_like(z_raw)
        v_raw[:, 1:] = z_raw[:, 1:] - z_raw[:, :-1]
        dynamic_features = torch.cat([z_raw, v_raw], dim=-1)
        spread = (z_raw[..., 1] - z_raw[..., 0].square()).clamp_min(0).sqrt()
        dynamic_features[..., 1] = spread
        dynamic_features[..., 3] = 0.
        dynamic_features[..., [0, 2]] /= 16
        result = self.temporal_model(dynamic_features.transpose(1, 2))
        features = torch.cat(((result.transpose(1, 2) - 2) * 16, spread[..., None],
                              live[None, :, None]), dim=-1)
        return features[0], attention_map[0, 0] * live[:, None, None]
