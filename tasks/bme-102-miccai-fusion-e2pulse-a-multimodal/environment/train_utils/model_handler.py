import torch
import torch.nn as nn
import torch.nn.functional as F


class SelfAttention(nn.Module):
    def __init__(self, in_dim):
        super().__init__()
        self.query_conv = nn.Conv1d(in_channels=in_dim, out_channels=in_dim // 8, kernel_size=1)
        self.key_conv = nn.Conv1d(in_channels=in_dim, out_channels=in_dim // 8, kernel_size=1)
        self.value_conv = nn.Conv1d(in_channels=in_dim, out_channels=in_dim, kernel_size=1)
        self.gamma = nn.Parameter(torch.zeros(1))
        self.softmax = nn.Softmax(dim=-1)

    def forward(self, x):
        B, C, L = x.size()
        proj_query = self.query_conv(x).view(B, -1, L).permute(0, 2, 1)
        proj_key = self.key_conv(x).view(B, -1, L)
        energy = torch.bmm(proj_query, proj_key)
        attention = self.softmax(energy)
        proj_value = self.value_conv(x).view(B, -1, L)
        out = torch.bmm(proj_value, attention.permute(0, 2, 1)).view(B, C, L)
        return self.gamma * out + x


class SEBlock(nn.Module):
    """Squeeze-and-Excitation block for channel attention."""

    def __init__(self, channel, reduction=16):
        super().__init__()
        self.avg_pool = nn.AdaptiveAvgPool1d(1)
        self.fc = nn.Sequential(
            nn.Linear(channel, channel // reduction, bias=False),
            nn.ReLU(inplace=False),
            nn.Linear(channel // reduction, channel, bias=False),
            nn.Sigmoid(),
        )

    def forward(self, x):
        b, c, _ = x.size()
        y = self.fc(self.avg_pool(x).view(b, c)).view(b, c, 1)
        return x * y.expand_as(x)


class DoubleConv(nn.Module):
    def __init__(self, in_channels, out_channels, mid_channels=None):
        super().__init__()
        if not mid_channels:
            mid_channels = out_channels
        self.double_conv = nn.Sequential(
            nn.Conv1d(in_channels, mid_channels, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm1d(mid_channels),
            nn.ReLU(inplace=False),
            nn.Conv1d(mid_channels, out_channels, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm1d(out_channels),
            nn.ReLU(inplace=False),
        )

    def forward(self, x):
        return self.double_conv(x)


class Down(nn.Module):
    def __init__(self, in_channels, out_channels):
        super().__init__()
        self.maxpool_conv = nn.Sequential(
            nn.MaxPool1d(2),
            DoubleConv(in_channels, out_channels),
        )

    def forward(self, x):
        return self.maxpool_conv(x)


class Up(nn.Module):
    def __init__(self, in_channels, out_channels):
        super().__init__()
        self.up = nn.ConvTranspose1d(in_channels, in_channels // 2, kernel_size=2, stride=2)
        conv_in_channels = (in_channels // 2) + (out_channels * 2)
        self.conv = DoubleConv(conv_in_channels, out_channels)

    def forward(self, x1, x2):
        x1 = self.up(x1)
        diff = x2.size()[2] - x1.size()[2]
        x1 = F.pad(x1, [diff // 2, diff - diff // 2])
        return self.conv(torch.cat([x2, x1], dim=1))


class OutConv(nn.Module):
    def __init__(self, in_channels, out_channels):
        super().__init__()
        self.conv = nn.Conv1d(in_channels, out_channels, kernel_size=1)

    def forward(self, x):
        return self.conv(x)


class FusionGenerator(nn.Module):
    def __init__(self, in_channels=1, out_channels=1, bilinear=True, dropout_rate=0.2):
        super().__init__()
        self.event_inc = DoubleConv(in_channels, 8)
        self.event_down1 = Down(8, 16)
        self.event_down2 = Down(16, 32)
        self.event_down3 = Down(32, 64)

        self.rgb_inc = DoubleConv(in_channels, 8)
        self.rgb_down1 = Down(8, 16)
        self.rgb_down2 = Down(16, 32)
        self.rgb_down3 = Down(32, 64)

        bottleneck_channels = 64
        fused_channels = bottleneck_channels * 2
        self.se_block = SEBlock(fused_channels, reduction=16)
        self.attention = SelfAttention(in_dim=fused_channels)
        self.fusion_conv = nn.Sequential(
            nn.Conv1d(fused_channels, bottleneck_channels, kernel_size=1, bias=False),
            nn.BatchNorm1d(bottleneck_channels),
            nn.ReLU(inplace=False),
        )
        self.dropout = nn.Dropout(dropout_rate)

        self.up1 = Up(64, 32)
        self.up2 = Up(32, 16)
        self.up3 = Up(16, 8)
        self.outc = OutConv(8, out_channels)

    def forward(self, event_signal, rgb_signal, event_chunk_length=320):
        rgb_signal_upsampled = F.interpolate(
            rgb_signal,
            size=event_chunk_length,
            mode='linear',
            align_corners=False,
        )

        e1 = self.event_inc(event_signal)
        e2 = self.event_down1(e1)
        e3 = self.event_down2(e2)
        e4 = self.event_down3(e3)

        r1 = self.rgb_inc(rgb_signal_upsampled)
        r2 = self.rgb_down1(r1)
        r3 = self.rgb_down2(r2)
        r4 = self.rgb_down3(r3)

        bottleneck = self.fusion_conv(
            self.attention(self.se_block(torch.cat([e4, r4], dim=1)))
        )
        bottleneck = self.dropout(bottleneck)

        x = self.up1(bottleneck, torch.cat([e3, r3], dim=1))
        x = self.up2(x, torch.cat([e2, r2], dim=1))
        x = self.up3(x, torch.cat([e1, r1], dim=1))
        return self.outc(x)

    @staticmethod
    def condition(measurements):
        """Return the two synchronized sensor traces and five registration offsets."""
        raise NotImplementedError
