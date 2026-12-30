"""Fixed optical front end. Only for research purpose, and commercial use is not allowed.
MIT License
Copyright (c) 2019
"""
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from scipy.signal import butter, detrend, filtfilt


def diff_standardize_video(data):
    """Difference frames and normalization data"""
    n, h, w, c = data.shape
    diff_standardized_len = n - 1
    diff_standardized_data = np.zeros((diff_standardized_len, h, w, c), dtype=np.float32)
    diff_standardized_data_padding = np.zeros((1, h, w, c), dtype=np.float32)
    for j in range(diff_standardized_len):
        diff_standardized_data[j, :, :, :] = (data[j + 1, :, :, :] - data[j, :, :, :])

    diff_standardized_data = diff_standardized_data / max(1e-8, np.std(diff_standardized_data))
    diff_standardized_data = np.append(diff_standardized_data, diff_standardized_data_padding, axis=0)
    diff_standardized_data[np.isnan(diff_standardized_data)] = 0

    return diff_standardized_data

class ChannelPool(nn.Module):
    def forward(self, x):
        return torch.cat((torch.max(x, 1)[0].unsqueeze(1), torch.mean(x, 1).unsqueeze(1)), dim=1)


class BasicConv(nn.Module):
    def __init__(self, in_planes, out_planes, kernel_size, stride=1, padding=0, dilation=1, groups=1, relu=True, bn=True, bias=False):
        super(BasicConv, self).__init__()
        self.out_channels = out_planes
        self.conv = nn.Conv2d(in_planes, out_planes, kernel_size=kernel_size, stride=stride, padding=padding, dilation=dilation, groups=groups, bias=bias)
        self.bn = nn.BatchNorm2d(out_planes, eps=1e-5, momentum=0.01, affine=True) if bn else None
        self.relu = nn.ReLU() if relu else None

    def forward(self, x):
        x = self.conv(x)
        if self.bn is not None:
            x = self.bn(x)
        if self.relu is not None:
            x = self.relu(x)
        return x


class SpatialAttentionGate(nn.Module):
    def __init__(self):
        super(SpatialAttentionGate, self).__init__()
        self.compress = ChannelPool()
        kernel_size = 7
        self.spatial = BasicConv(2, 1, kernel_size, stride=1, padding=(kernel_size - 1) // 2, relu=False)

    def forward(self, x):
        x_compress = self.compress(x)
        x_out = self.spatial(x_compress)
        scale = F.sigmoid(x_out)
        return scale * x


class Encoding(nn.Module):
    def forward(self, x):
        # A short-range time code shared between both streams.
        t = torch.arange(x.size(1), dtype=x.dtype)
        z = x.new_zeros((*x.shape[:2], 4))
        z[..., :2] = x[..., :2]
        z[..., 2] = 16 * torch.cos(t * .047)
        z[..., 3] = 16 * torch.sin(t * .047)
        return z


class Motion(nn.Module):
    def forward(self, x):
        return torch.cat((x.clamp(0, 5), torch.ones_like(x)), -1)


class Optical(nn.Module):
    def forward(self, frames):
        r = frames.abs().flatten(1).median(dim=1).values
        r = (r / r.median().clamp_min(1e-6)).clamp(0, 6)
        return F.pad(torch.stack((r, r.square()), -1), (0, 2))


class Fusion(nn.Module):
    def __init__(self):
        super().__init__()
        self.embedding_dim = 4
        self.imu_embedding = Motion()
        self.image_feature_extractor = Optical()
        self.imu_positional_encoding = Encoding()
        self.img_positional_encoding = Encoding()
        self.cross_attention = nn.MultiheadAttention(4, 1, bias=False)
        self.output_layer = nn.Linear(4, 1, bias=False)
        self.cross_attention.in_proj_weight.copy_(torch.eye(4).repeat(3, 1))
        self.cross_attention.in_proj_weight[0, 0] = 2.
        self.cross_attention.in_proj_weight[1, 1] = -1.
        self.cross_attention.out_proj.weight.copy_(torch.eye(4))
        self.output_layer.weight.copy_(torch.tensor([[1., 0., 0., 0.]]))

    def forward(self, imu_data, rppg_frames):
        batch_size, channel_len, seq_len, h, w = rppg_frames.shape

        if imu_data.dim() == 2:
            imu_data = imu_data.unsqueeze(-1)
        imu_embedded = self.imu_embedding(imu_data)
        imu_embedded = self.imu_positional_encoding(imu_embedded)
        imu_embedded = imu_embedded.permute(1, 0, 2)

        rppg_frames = rppg_frames.permute(0, 2, 1, 3, 4)
        rppg_frames = rppg_frames.reshape(batch_size * seq_len, channel_len, h, w)
        img_features = self.image_feature_extractor(rppg_frames)
        img_features = img_features.view(batch_size, seq_len, self.embedding_dim)
        img_features = self.img_positional_encoding(img_features)

        img_features = img_features.permute(1, 0, 2)

        attn_output, attn_weights = self.cross_attention(imu_embedded, img_features, img_features)

        attended_features = attn_output.permute(1, 0, 2)
        output = self.output_layer(attended_features)

        return output


@torch.no_grad()
def acquire(video, imu):
    torch.manual_seed(0)
    n, h, w = video.shape
    data = video.astype(np.float32)
    dc = data.mean(0) / max(np.std(np.diff(data,axis=0)), 1e-8)
    diff = diff_standardize_video(data[..., None])[..., 0]
    d = torch.from_numpy(diff)
    norm = np.linalg.norm(np.diff(imu, axis=0, append=imu[-1:]), axis=1)
    motion = torch.from_numpy((norm / max(np.median(norm), 1e-6)).astype('f'))
    b = 128
    pad = -n % b
    q = Fusion().eval()(F.pad(motion, (0, pad), mode='constant', value=1).view(-1, b),
                        F.pad(d, (0, 0, 0, 0, 0, pad)).view(-1, 1, b, h, w))
    quality = (1 / (.65 + .35*q.flatten()[:n].square())).clamp(.08, 1.)

    power = d.square().mean(0).sqrt()
    typical = d.abs().median(0).values
    feat = torch.stack([power / power.median().clamp_min(1e-6),
                        typical / typical.median().clamp_min(1e-6)]).clamp(.05, 8)
    gate = SpatialAttentionGate().eval()
    kernel = gate.spatial.conv.weight
    kernel.fill_(-.15 / 49)
    kernel[:, :, 3, 3] -= 1.2
    gate.spatial.bn.bias.fill_(5.)
    support = (gate(feat[None])[0, 0] / feat[0]).clamp_min(.015)
    weighted = d * support * quality[:, None, None]
    return dc, weighted.numpy(), support.numpy(), quality.numpy()


def integrate(increments, fs):
    predictions = detrend(np.cumsum(np.r_[0., increments[:-1]]))
    predictions = np.max(predictions) - predictions
    low_pass, high_pass = 0.5, 2.8
    [b, a] = butter(4, [low_pass / fs * 2, high_pass / fs * 2], btype='bandpass')
    return filtfilt(b, a, np.double(predictions))
