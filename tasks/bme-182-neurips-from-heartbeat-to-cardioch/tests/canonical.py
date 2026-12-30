"""Canonical frozen forward model and calibration reference for blind grading.

Kept inside /tests so grading never relies on untrusted code in /workspace.
"""
import math
import numpy as np
import torch
from torch import nn
import torch.nn.functional as F

PHANTOM_SHA256 = "1fba7d5787b33f916cdeee7223aa5e115d7071c4788629f1bd041db897a4b083"

RESERVED_WORKSPACE_PATHS = (
    "torch",
    "numpy",
    "scipy",
    "phantom",
    "torch.py",
    "numpy.py",
    "scipy.py",
)

ECG_MESH_PREFIX_LINES = [
    '"""Calibrated ECG conditioning. Implement recover inside the encoder."""',
    'import math',
    'import torch',
    'from torch import nn',
    'import torch.nn.functional as F',
    '',
    '',
    'class Encoder(nn.Module):',
    '    def __init__(self):',
    '        super().__init__()',
    '        self.max_level, self.n_leads = 3, 12',
    '        self.ref_lead, self.tau_max = 1, 50',
    "        self.register_buffer('beta_raw', torch.tensor([21., 26., 48.]))",
    '        num_freq_bands, tau_max = 8, self.tau_max',
    '        freqs = (2.0 ** torch.arange(num_freq_bands).float()) * math.pi / float(max(tau_max, 1))',
    "        self.register_buffer('delay_freqs', freqs)                # (F,)",
    '',
    '    def _delay_descriptor_wave_spec(self, wave_spec: torch.Tensor):',
    '        B, flat, T = wave_spec.shape',
    '        L = self.max_level',
    '        C = self.n_leads',
    '        if flat != (L + 1) * C:',
    '            raise ValueError(',
    "                f'wave_spec shape {wave_spec.shape} incompatible with '",
    "                f'max_level={L}, n_leads={C}'",
    '            )',
    '        W = wave_spec.reshape(B, L + 1, C, T)',
    '        W_det = W[:, :L].float()',
    '',
    '        F_det = torch.fft.rfft(W_det, dim=-1)',
    '        F_ref = F_det[:, :, self.ref_lead:self.ref_lead + 1, :]',
    '        S = F_det * F_ref.conj()',
    '        R = torch.fft.irfft(S, n=T, dim=-1)',
    '',
    '        eps = 1e-6',
    '        norm_c = W_det.pow(2).sum(-1, keepdim=True).clamp(min=eps).sqrt()',
    '        norm_r = norm_c[:, :, self.ref_lead:self.ref_lead + 1, :]',
    '        R = R / (norm_c * norm_r + eps)',
    '',
    '        R_shift = torch.fft.fftshift(R, dim=-1)',
    '        center = T // 2',
    '        tau_max = min(self.tau_max, center - 1)',
    '        s, e = center - tau_max, center + tau_max + 1',
    '        Rw = R_shift[..., s:e]',
    '        W_len = Rw.shape[-1]',
    '',
    '        beta = (F.softplus(self.beta_raw) + 1e-3).view(1, L, 1, 1)',
    '        Rb = Rw * beta',
    '        logp = F.log_softmax(Rb, dim=-1)',
    '        p = logp.exp()',
    '        pos = torch.arange(',
    '            -tau_max, tau_max + 1,',
    '            device=wave_spec.device, dtype=wave_spec.dtype,',
    '        ).view(1, 1, 1, W_len)',
    '        tau = (p * pos).sum(-1)',
    '        ent = -(p * logp).sum(-1)',
    '',
    '        tau = tau.transpose(1, 2).contiguous()',
    '        ent = ent.transpose(1, 2).contiguous()',
    '        delta = tau - tau[:, self.ref_lead:self.ref_lead + 1, :]',
    '        return delta, ent',
    '',
    '    def _fourier_features(self, delta: torch.Tensor) -> torch.Tensor:',
    '        """delta: (B, C, L) → (B, C, L, 2*F) sin/cos features."""',
    '        phi = delta.unsqueeze(-1) * self.delay_freqs                # (B, C, L, F)',
    '        return torch.cat([phi.sin(), phi.cos()], dim=-1)            # (B, C, L, 2F)',
    '',
    '    def condition(self, clean, polarities):',
    '        # Three phase-localized detail bands of the canonical beat.',
    '        z = (clean - clean.mean(-1, keepdim=True)) / (clean.std(-1, keepdim=True) + 1e-8)',
    '        z = z * polarities[..., None]',
    '        t = torch.arange(600)',
    '        q = torch.minimum(t, 600 - t) <= 60',
    '        rep = (t >= 70) & (t < 340)',
    '        bands = []',
    '        for scale, gate in zip((2.5, 6., 15.), (q, q, rep)):',
    '            w = 2 * math.pi * torch.fft.rfftfreq(600) * scale',
    '            filt = torch.exp(-.5*w.square()) - torch.exp(-2*w.square())',
    '            bands.append(torch.fft.irfft(torch.fft.rfft(z) * filt) * gate)',
    '        spec = torch.cat([*bands, z], 1)',
    '        lag, _ = self._delay_descriptor_wave_spec(spec)',
    '        return lag, self._fourier_features(lag)',
    '',
]

N_RING, N_AZ = 8, 24
ANGLE = np.array([0., 1., 2., 4., 5., 1.5, 2.6, 3.2, 3.8, 4.4, 5., 5.6])
SIGN = np.array([1, 1, 1, -1, 1, 1, -1, -1, 1, 1, 1, 1.])
SCALE = np.array([4., 10., .18, .25, 1.])


def basis(a):
    return np.stack([np.ones_like(a), np.cos(a), np.sin(a),
                     .72 * np.cos(2 * a), .72 * np.sin(2 * a)], -1) / np.sqrt(2 + .72**2)


H = basis(ANGLE)
AZ = np.tile(np.arange(N_AZ) * 2 * np.pi / N_AZ, N_RING)
Z = np.repeat(np.linspace(.12, 1., N_RING), N_AZ)
U = basis(AZ)
W = np.exp(5 * np.cos(AZ[:, None] - ANGLE))
W /= W.sum(1, keepdims=True)


def fields(x):
    return (H @ x.swapaxes(-1, -2)) * SCALE


def pulse(t, wave):
    if wave == 0:
        return (np.exp(-.5 * (t / 4.6)**2) - .23 * np.exp(-.5 * ((t + 10) / 3.2)**2)
                - .36 * np.exp(-.5 * ((t - 12) / 4.7)**2))
    return .31 * np.exp(-.5 * (t / 21.)**2) + .055 * np.exp(-.5 * ((t + 24) / 14.)**2)


def voltage(f, cal):
    t = np.arange(600)
    y = (.11 * np.exp(-.5 * ((t - 512) / 12.)**2)
         + np.exp(f[..., 2, None]) * pulse((t + 300) % 600 - 300 - f[..., 0, None], 0)
         + np.exp(f[..., 3, None]) * pulse(t - cal['tp'] - f[..., 1, None], 1))
    return y * (SIGN * cal['mv'])[..., None]


class CanonicalEncoder(nn.Module):
    def __init__(self):
        super().__init__()
        self.max_level, self.n_leads = 3, 12
        self.ref_lead, self.tau_max = 1, 50
        self.register_buffer('beta_raw', torch.tensor([21., 26., 48.]))
        num_freq_bands, tau_max = 8, self.tau_max
        freqs = (2.0 ** torch.arange(num_freq_bands).float()) * math.pi / float(max(tau_max, 1))
        self.register_buffer('delay_freqs', freqs)

    def _delay_descriptor_wave_spec(self, wave_spec: torch.Tensor):
        B, flat, T = wave_spec.shape
        L = self.max_level
        C = self.n_leads
        if flat != (L + 1) * C:
            raise ValueError(
                f'wave_spec shape {wave_spec.shape} incompatible with '
                f'max_level={L}, n_leads={C}'
            )
        W_t = wave_spec.reshape(B, L + 1, C, T)
        W_det = W_t[:, :L].float()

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
        phi = delta.unsqueeze(-1) * self.delay_freqs
        return torch.cat([phi.sin(), phi.cos()], dim=-1)

    def condition(self, clean, polarities):
        z = (clean - clean.mean(-1, keepdim=True)) / (clean.std(-1, keepdim=True) + 1e-8)
        z = z * polarities[..., None]
        t = torch.arange(600)
        q = torch.minimum(t, 600 - t) <= 60
        rep = (t >= 70) & (t < 340)
        bands = []
        for scale, gate in zip((2.5, 6., 15.), (q, q, rep)):
            w = 2 * math.pi * torch.fft.rfftfreq(600) * scale
            filt = torch.exp(-.5 * w.square()) - torch.exp(-2 * w.square())
            bands.append(torch.fft.irfft(torch.fft.rfft(z) * filt) * gate)
        spec = torch.cat([*bands, z], 1)
        lag, _ = self._delay_descriptor_wave_spec(spec)
        return lag, self._fourier_features(lag)


def encode(model, y):
    with torch.no_grad():
        lag, phase = model.condition(
            torch.as_tensor(y, dtype=torch.float32),
            torch.as_tensor(SIGN, dtype=torch.float32),
        )
    return lag.numpy().astype(float), phase.numpy().astype(float)


def rest(radii):
    r = np.sqrt(1 - (1 - Z)**2)
    return np.stack((r * radii[0] * np.cos(AZ), r * radii[1] * np.sin(AZ), radii[2] * Z), -1)


def drive(x, phase):
    f = fields(x)
    dep = .5 * (phase[..., 0, 0] + phase[..., 1, 0])
    rep = phase[..., 2, 0]
    return np.stack([.044 * dep + .015 * phase[..., 1, 1] + .002 * f[..., 0],
                     .067 * rep + .024 * phase[..., 2, 1] + .0025 * f[..., 1],
                     .35 * f[..., 2] + .50 * f[..., 3],
                     .10 * phase[..., 2, 1] - .12 * dep], -1)


def positions(x, phase, radii, vertex, frame):
    signal = W[vertex] @ drive(x, phase)
    reserve = (U[vertex] * x[:, None, 4, :]).sum(-1)
    early, late, power, shear = np.moveaxis(signal, -1, 0)
    onset = .071 + .048 * np.tanh(early / .048)
    peak = .373 + .124 * np.tanh((late + .48 * early) / .124)
    end = .82 + .09 * np.tanh(late / .12)
    t = frame / 50.
    active = np.sin(.5 * np.pi * np.clip((t - onset) / (peak - onset), 0., 1.))**2
    active *= np.cos(.5 * np.pi * np.clip((t - peak) / (end - peak), 0., 1.))**2
    a = active * (1 + .37 * np.tanh(.74 * reserve + 2 * power))
    z = Z[vertex]
    theta = AZ[vertex] + a * ((.24 + .18 * np.tanh(shear * 5)) * (.57 - z))
    radius = np.sqrt(1 - (1 - z)**2) * (1 - a * (.26 - .065 * z))
    return np.stack([radii[0] * radius * np.cos(theta), radii[1] * radius * np.sin(theta),
                     radii[2] * z * (1 - .135 * a)], -1)


def tracks(x, phase, study):
    v = study['vertex']
    disp = positions(x, phase, study['radii'], v, study['frame']) - rest(study['radii'])[v]
    return (disp * study['beam']).sum(-1)


def render(model, x, study):
    clean = voltage(fields(x), study)
    lag, phase = encode(model, clean)
    i = np.arange(50 * len(Z))[None]
    xyz = positions(x, phase, study['radii'], i % len(Z), i // len(Z))
    return clean, lag, phase, xyz.reshape(len(x), 50, len(Z), 3)


def make_calibration_probe():
    """Deterministic float32 (2, 12, 600) probe with canonical SIGN."""
    rng = np.random.default_rng(20261230)
    x = rng.normal(0.0, 0.7, size=(2, 5, 5))
    cal = {"tp": np.array(176.0), "mv": np.linspace(0.85, 1.15, 12)}
    clean = voltage(fields(x), cal).astype(np.float32)
    return clean, SIGN.astype(np.float32)
