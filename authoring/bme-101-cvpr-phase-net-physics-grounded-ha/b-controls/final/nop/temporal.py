import torch
import torch.nn as nn
import torch.nn.functional as F

class PulseTracker(nn.Module):
    def __init__(
        self,
        hidden_dim,
        fs=30.0,
        low_bpm=45.0,
        high_bpm=150.0,
        num_freq_bins=96,
        dropout=0.1,
    ):
        super().__init__()
        self.fs = float(fs)
        self.low_bpm = float(low_bpm)
        self.high_bpm = float(high_bpm)
        self.num_freq_bins = int(num_freq_bins)
    def _band_power_and_hz(self, x):
        frames = x.shape[1]
        centered = x - torch.mean(x, dim=1, keepdim=True)
        time = torch.arange(frames, device=x.device, dtype=x.dtype) / self.fs
        bpm = torch.linspace(
            self.low_bpm,
            self.high_bpm,
            self.num_freq_bins,
            device=x.device,
            dtype=x.dtype,
        )
        angles = 2.0 * torch.pi * (bpm[:, None] / 60.0) * time[None, :]
        basis_scale = torch.sqrt(torch.clamp(time.new_tensor(frames / 2.0), min=1.0))
        sin_basis = torch.sin(angles) / basis_scale
        cos_basis = torch.cos(angles) / basis_scale
        sin_score = torch.einsum("bth,kt->bhk", centered, sin_basis)
        cos_score = torch.einsum("bth,kt->bhk", centered, cos_basis)
        power = (sin_score.square() + cos_score.square()).mean(dim=1) + 1e-6
        weights = torch.softmax(torch.log(power), dim=1)
        hz = torch.sum(weights * (bpm / 60.0).unsqueeze(0), dim=1)
        return power, hz

    def forward(self, features):
        """One length-4 numpy vector in, (pulse, bpm) out."""
        raise NotImplementedError
