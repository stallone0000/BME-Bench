"""Calibrated ECG conditioning. Implement recover inside the encoder."""
import math
import torch
from torch import nn
import torch.nn.functional as F


class Encoder(nn.Module):
    def __init__(self):
        super().__init__()
        self.max_level, self.n_leads = 3, 12
        self.ref_lead, self.tau_max = 1, 50
        self.register_buffer('beta_raw', torch.tensor([21., 26., 48.]))
        num_freq_bands, tau_max = 8, self.tau_max
        freqs = (2.0 ** torch.arange(num_freq_bands).float()) * math.pi / float(max(tau_max, 1))
        self.register_buffer('delay_freqs', freqs)                # (F,)

    def _delay_descriptor_wave_spec(self, wave_spec: torch.Tensor):
        B, flat, T = wave_spec.shape
        L = self.max_level
        C = self.n_leads
        if flat != (L + 1) * C:
            raise ValueError(
                f'wave_spec shape {wave_spec.shape} incompatible with '
                f'max_level={L}, n_leads={C}'
            )
        W = wave_spec.reshape(B, L + 1, C, T)
        W_det = W[:, :L].float()

        F_det = torch.fft.rfft(W_det, dim=-1)
        F_ref = F_det[:, :, self.ref_lead:self.ref_lead + 1, :]
        S = F_det * F_ref.conj()
        R = torch.fft.irfft(S, n=T, dim=-1)

        eps = 1e-6
        norm_c = W_det.pow(2).sum(-1, keepdim=True).clamp(min=eps).sqrt()
        norm_r = norm_c[:, :, self.ref_lead:self.ref_lead + 1, :]
        R = R / (norm_c * norm_r + eps)

        R_shift = torch.fft.fftshift(R, dim=-1)
        center = T // 2
        tau_max = min(self.tau_max, center - 1)
        s, e = center - tau_max, center + tau_max + 1
        Rw = R_shift[..., s:e]
        W_len = Rw.shape[-1]

        beta = (F.softplus(self.beta_raw) + 1e-3).view(1, L, 1, 1)
        Rb = Rw * beta
        logp = F.log_softmax(Rb, dim=-1)
        p = logp.exp()
        pos = torch.arange(
            -tau_max, tau_max + 1,
            device=wave_spec.device, dtype=wave_spec.dtype,
        ).view(1, 1, 1, W_len)
        tau = (p * pos).sum(-1)
        ent = -(p * logp).sum(-1)

        tau = tau.transpose(1, 2).contiguous()
        ent = ent.transpose(1, 2).contiguous()
        delta = tau - tau[:, self.ref_lead:self.ref_lead + 1, :]
        return delta, ent

    def _fourier_features(self, delta: torch.Tensor) -> torch.Tensor:
        """delta: (B, C, L) → (B, C, L, 2*F) sin/cos features."""
        phi = delta.unsqueeze(-1) * self.delay_freqs                # (B, C, L, F)
        return torch.cat([phi.sin(), phi.cos()], dim=-1)            # (B, C, L, 2F)

    def condition(self, clean, polarities):
        # Three phase-localized detail bands of the canonical beat.
        z = (clean - clean.mean(-1, keepdim=True)) / (clean.std(-1, keepdim=True) + 1e-8)
        z = z * polarities[..., None]
        t = torch.arange(600)
        q = torch.minimum(t, 600 - t) <= 60
        rep = (t >= 70) & (t < 340)
        bands = []
        for scale, gate in zip((2.5, 6., 15.), (q, q, rep)):
            w = 2 * math.pi * torch.fft.rfftfreq(600) * scale
            filt = torch.exp(-.5*w.square()) - torch.exp(-2*w.square())
            bands.append(torch.fft.irfft(torch.fft.rfft(z) * filt) * gate)
        spec = torch.cat([*bands, z], 1)
        lag, _ = self._delay_descriptor_wave_spec(spec)
        return lag, self._fourier_features(lag)

    def recover(self, location, uncertainty, study):
        """Return the five spatial fields as (beats, 5, 5) coefficients."""
        from ventricular_filter import recover

        return recover(self, location, uncertainty, study)
