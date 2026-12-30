"""Immutable reference forward model, encoder, and exact contract scoring."""
import math
import numpy as np
import torch
from torch import nn
import torch.nn.functional as F

CANONICAL_PHANTOM_SHA256 = (
    "1fba7d5787b33f916cdeee7223aa5e115d7071c4788629f1bd041db897a4b083"
)

CANONICAL_ENCODER_PREFIX = [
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
    '        """delta: (B, C, L) \u2192 (B, C, L, 2*F) sin/cos features."""',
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
                     .72 * np.cos(2 * a), .72 * np.sin(2 * a)], -1) / np.sqrt(2 + .72 ** 2)


H = basis(ANGLE)
AZ = np.tile(np.arange(N_AZ) * 2 * np.pi / N_AZ, N_RING)
Z = np.repeat(np.linspace(.12, 1., N_RING), N_AZ)
U = basis(AZ)
W = np.exp(5 * np.cos(AZ[:, None] - ANGLE))
W /= W.sum(1, keepdims=True)

PAIR_I, PAIR_J = np.triu_indices(12, 1)


class RefEncoder(nn.Module):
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


def fields(x):
    return (H @ x.swapaxes(-1, -2)) * SCALE


def pulse(t, wave):
    if wave == 0:
        return (np.exp(-.5 * (t / 4.6) ** 2) - .23 * np.exp(-.5 * ((t + 10) / 3.2) ** 2)
                - .36 * np.exp(-.5 * ((t - 12) / 4.7) ** 2))
    return .31 * np.exp(-.5 * (t / 21.) ** 2) + .055 * np.exp(-.5 * ((t + 24) / 14.) ** 2)


def voltage(f, cal):
    t = np.arange(600)
    y = (.11 * np.exp(-.5 * ((t - 512) / 12.) ** 2)
         + np.exp(f[..., 2, None]) * pulse((t + 300) % 600 - 300 - f[..., 0, None], 0)
         + np.exp(f[..., 3, None]) * pulse(t - cal['tp'] - f[..., 1, None], 1))
    return y * (SIGN * cal['mv'])[..., None]


def encode(model, y):
    with torch.no_grad():
        lag, phase = model.condition(torch.as_tensor(y, dtype=torch.float32),
                                     torch.as_tensor(SIGN, dtype=torch.float32))
    return lag.numpy().astype(float), phase.numpy().astype(float)


def rest(radii):
    r = np.sqrt(1 - (1 - Z) ** 2)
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
    active = np.sin(.5 * np.pi * np.clip((t - onset) / (peak - onset), 0., 1.)) ** 2
    active *= np.cos(.5 * np.pi * np.clip((t - peak) / (end - peak), 0., 1.)) ** 2
    a = active * (1 + .37 * np.tanh(.74 * reserve + 2 * power))
    z = Z[vertex]
    theta = AZ[vertex] + a * ((.24 + .18 * np.tanh(shear * 5)) * (.57 - z))
    radius = np.sqrt(1 - (1 - z) ** 2) * (1 - a * (.26 - .065 * z))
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


def facet_cross(xyz):
    g = xyz.reshape(xyz.shape[0], 50, N_RING, N_AZ, 3)
    e1 = np.roll(g[:, :, :N_RING - 1], -1, axis=3) - g[:, :, :N_RING - 1]
    e2 = g[:, :, 1:] - g[:, :, :N_RING - 1]
    return np.cross(e1, e2)


def check_physical_limits(x_hat, xyz_hat):
    """Return dict of physical-limit maxima/minima and boolean pass flags."""
    max_abs_x = float(np.max(np.abs(x_hat)))
    disp = np.linalg.norm(xyz_hat - xyz_hat[:, 0:1, :, :], axis=-1)
    max_disp = float(np.max(disp))
    step = np.linalg.norm(np.roll(xyz_hat, -1, axis=1) - xyz_hat, axis=-1)
    max_step = float(np.max(step))
    C_hat = facet_cross(xyz_hat)
    dots = np.sum(C_hat * C_hat[:, 0:1, :, :, :], axis=-1)
    # Complementary half of each cell, preserving the diagonal.
    g = xyz_hat.reshape(len(x_hat), 50, N_RING, N_AZ, 3)
    opposite = np.roll(g[:, :, 1:], -1, axis=3)
    C_other = np.cross(g[:, :, 1:]-opposite,
                       np.roll(g[:, :, :-1], -1, axis=3)-opposite)
    other_dot = np.sum(C_other * C_other[:, :1], axis=-1)
    min_dot = float(np.minimum(np.min(dots), np.min(other_dot)))
    return dict(
        max_abs_x=max_abs_x,
        max_disp=max_disp,
        max_step=max_step,
        min_facet_dot=min_dot,
        coef_ok=bool(max_abs_x <= 6.0),
        disp_ok=bool(max_disp <= 24.0),
        step_ok=bool(max_step <= 3.5),
        orient_ok=bool(min_dot > 0.0),
        C_hat=C_hat,
    )


def beat_metrics(clean_hat, lag_hat, xyz_hat, C_hat,
                 clean_true, lag_true, xyz_true, C_true, prev_ev):
    """Compute per-rig RMS arrays for one tick, strictly per CONTRACT.md."""
    ev = clean_hat - clean_true
    v_rms = np.sqrt(np.mean(ev ** 2, axis=(-2, -1)))
    dv_rms = None
    if prev_ev is not None:
        dv_rms = np.sqrt(np.mean((ev - prev_ev) ** 2, axis=(-2, -1)))

    dl = 2.0 * (lag_hat - lag_true)
    pair = dl[:, PAIR_I, :] - dl[:, PAIR_J, :]
    d_rms = np.sqrt(np.mean(pair ** 2, axis=(-2, -1)))

    pos_rms = np.sqrt(np.mean(np.sum((xyz_hat - xyz_true) ** 2, axis=-1), axis=(-2, -1)))

    vel_hat = (np.roll(xyz_hat, -1, axis=1) - xyz_hat) / 0.024
    vel_true = (np.roll(xyz_true, -1, axis=1) - xyz_true) / 0.024
    # Unit damping. Work per vertex, integrated over the whole cycle.
    work_delta = .024 * np.sum(vel_hat**2 - vel_true**2, axis=(1, 3))

    n_hat = np.linalg.norm(C_hat, axis=-1)
    n_true = np.linalg.norm(C_true, axis=-1)
    ra = (n_hat - n_true) / n_true[:, 0:1, :, :]
    area_rms = np.sqrt(np.mean(ra ** 2, axis=(-3, -2, -1)))
    return dict(
        ev=ev,
        voltage=v_rms,
        voltage_change=dv_rms,
        delay=d_rms,
        position=pos_rms,
        work_delta=work_delta,
        area=area_rms,
    )
