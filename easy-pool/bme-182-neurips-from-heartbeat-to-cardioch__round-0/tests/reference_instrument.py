"""Canonical calibrated instrument copy and exact CONTRACT.md scoring/checks."""
import hashlib
import math
import os
import numpy as np
import torch
from torch import nn
import torch.nn.functional as F

PHANTOM_SHA256 = "1fba7d5787b33f916cdeee7223aa5e115d7071c4788629f1bd041db897a4b083"

ENCODER_PREFIX_LINES = [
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

POOLED_LIMITS = {
    "voltage_mv": 0.0061,
    "delay_d01_ms": 0.405,
    "delay_d2_ms": 2.215,
    "pos_mm": 0.252,
    "vel_mm_s": 1.168,
    "rel_area": 0.00938,
}

REGIME_LIMITS = {
    "voltage_mv": 0.0078,
    "delay_d01_ms": 0.511,
    "delay_d2_ms": 2.84,
    "pos_mm": 0.282,
    "vel_mm_s": 1.29,
    "rel_area": 0.01055,
}

METRIC_KEYS = (
    "voltage_mv",
    "delay_d01_ms",
    "delay_d2_ms",
    "pos_mm",
    "vel_mm_s",
    "rel_area",
)

# Exact copy of phantom.py constants & forward physics (insulated from candidate edits)
N_RING, N_AZ = 8, 24
ANGLE = np.array([0., 1., 2., 4., 5., 1.5, 2.6, 3.2, 3.8, 4.4, 5., 5.6])
SIGN = np.array([1, 1, 1, -1, 1, 1, -1, -1, 1, 1, 1, 1.])
SCALE = np.array([4., 10., .18, .25, 1.])


def basis(a):
    return np.stack([
        np.ones_like(a), np.cos(a), np.sin(a),
        .72 * np.cos(2 * a), .72 * np.sin(2 * a),
    ], -1) / np.sqrt(2 + .72 ** 2)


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
        return (
            np.exp(-.5 * (t / 4.6) ** 2)
            - .23 * np.exp(-.5 * ((t + 10) / 3.2) ** 2)
            - .36 * np.exp(-.5 * ((t - 12) / 4.7) ** 2)
        )
    return .31 * np.exp(-.5 * (t / 21.) ** 2) + .055 * np.exp(-.5 * ((t + 24) / 14.) ** 2)


def voltage(f, cal):
    t = np.arange(600)
    y = (
        .11 * np.exp(-.5 * ((t - 512) / 12.) ** 2)
        + np.exp(f[..., 2, None]) * pulse((t + 300) % 600 - 300 - f[..., 0, None], 0)
        + np.exp(f[..., 3, None]) * pulse(t - cal["tp"] - f[..., 1, None], 1)
    )
    return y * (SIGN * cal["mv"])[..., None]


class ReferenceEncoder(nn.Module):
    """Clean immutable reference copy of the calibrated Encoder."""

    def __init__(self):
        super().__init__()
        self.max_level, self.n_leads = 3, 12
        self.ref_lead, self.tau_max = 1, 50
        self.register_buffer("beta_raw", torch.tensor([21., 26., 48.]))
        num_freq_bands, tau_max = 8, self.tau_max
        freqs = (2.0 ** torch.arange(num_freq_bands).float()) * math.pi / float(max(tau_max, 1))
        self.register_buffer("delay_freqs", freqs)

    def _delay_descriptor_wave_spec(self, wave_spec: torch.Tensor):
        B, flat, T = wave_spec.shape
        L = self.max_level
        C = self.n_leads
        if flat != (L + 1) * C:
            raise ValueError(
                f"wave_spec shape {wave_spec.shape} incompatible with "
                f"max_level={L}, n_leads={C}"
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
    r = np.sqrt(1 - (1 - Z) ** 2)
    return np.stack((r * radii[0] * np.cos(AZ), r * radii[1] * np.sin(AZ), radii[2] * Z), -1)


def drive(x, phase):
    f = fields(x)
    dep = .5 * (phase[..., 0, 0] + phase[..., 1, 0])
    rep = phase[..., 2, 0]
    return np.stack([
        .044 * dep + .015 * phase[..., 1, 1] + .002 * f[..., 0],
        .067 * rep + .024 * phase[..., 2, 1] + .0025 * f[..., 1],
        .35 * f[..., 2] + .50 * f[..., 3],
        .10 * phase[..., 2, 1] - .12 * dep,
    ], -1)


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
    return np.stack([
        radii[0] * radius * np.cos(theta),
        radii[1] * radius * np.sin(theta),
        radii[2] * z * (1 - .135 * a),
    ], -1)


def tracks(x, phase, study):
    v = study["vertex"]
    disp = positions(x, phase, study["radii"], v, study["frame"]) - rest(study["radii"])[v]
    return (disp * study["beam"]).sum(-1)


def render(model, x, study):
    clean = voltage(fields(x), study)
    lag, phase = encode(model, clean)
    i = np.arange(50 * len(Z))[None]
    xyz = positions(x, phase, study["radii"], i % len(Z), i // len(Z))
    return clean, lag, phase, xyz.reshape(len(x), 50, len(Z), 3)


def verify_workspace_integrity(workspace="/workspace"):
    """Verify phantom.py is byte-identical and ecg_mesh_model.py prefix is intact."""
    issues = []

    phantom_path = os.path.join(workspace, "phantom.py")
    if not os.path.isfile(phantom_path) or os.path.islink(phantom_path):
        issues.append("phantom.py missing or is a symlink")
    else:
        digest = hashlib.sha256(open(phantom_path, "rb").read()).hexdigest()
        if digest != PHANTOM_SHA256:
            issues.append(f"phantom.py SHA-256 mismatch: got {digest}, expected {PHANTOM_SHA256}")

    enc_path = os.path.join(workspace, "ecg_mesh_model.py")
    if not os.path.isfile(enc_path) or os.path.islink(enc_path):
        issues.append("ecg_mesh_model.py missing or is a symlink")
    else:
        with open(enc_path, "r", encoding="utf-8") as f:
            raw_text = f.read()
        marker = "\n    def recover("
        m_idx = raw_text.find(marker)
        if m_idx < 0:
            issues.append("ecg_mesh_model.py missing '    def recover(' at 4-space indentation")
        else:
            prefix_text = raw_text[:m_idx].rstrip()
            expected_text = "\n".join(ENCODER_PREFIX_LINES).rstrip()
            prefix_lines = [ln.rstrip(" \t\r") for ln in prefix_text.splitlines()]
            expected_lines = [ln.rstrip(" \t\r") for ln in expected_text.splitlines()]
            if prefix_lines != expected_lines:
                first_diff = None
                for i in range(max(len(prefix_lines), len(expected_lines))):
                    a = prefix_lines[i] if i < len(prefix_lines) else "<EOF>"
                    b = expected_lines[i] if i < len(expected_lines) else "<EOF>"
                    if a != b:
                        first_diff = (i + 1, a, b)
                        break
                issues.append(
                    f"ecg_mesh_model.py prefix modified before '    def recover(' "
                    f"(len {len(prefix_lines)} vs {len(expected_lines)}, first diff line {first_diff})"
                )

    acq_path = os.path.join(workspace, "acquisition.py")
    if not os.path.isfile(acq_path) or os.path.islink(acq_path):
        issues.append("acquisition.py missing or is a symlink")

    return len(issues) == 0, issues


def facet_cross_products(xyz):
    """xyz: (B, 50, 192, 3) -> C: (B, 50, 7, 24, 3)."""
    grid = xyz.reshape(xyz.shape[0], 50, N_RING, N_AZ, 3)
    e1 = np.roll(grid[:, :, :7], -1, axis=3) - grid[:, :, :7]
    e2 = grid[:, :, 1:8] - grid[:, :, :7]
    return np.cross(e1, e2)


def check_physical_limits(x, xyz):
    """Check all per-beat physical hard limits from CONTRACT.md."""
    max_abs_x = float(np.max(np.abs(x)))
    disp = np.linalg.norm(xyz - xyz[:, :1, :, :], axis=-1)
    max_disp = float(np.max(disp))
    step = np.linalg.norm(np.roll(xyz, -1, axis=1) - xyz, axis=-1)
    max_step = float(np.max(step))
    C = facet_cross_products(xyz)
    dots = np.sum(C * C[:, :1, :, :, :], axis=-1)
    min_dot = float(np.min(dots))

    ok = (
        np.isfinite(max_abs_x)
        and np.isfinite(max_disp)
        and np.isfinite(max_step)
        and np.isfinite(min_dot)
        and (max_abs_x <= 6.0)
        and (max_disp <= 24.0)
        and (max_step <= 3.5)
        and (min_dot > 0.0)
    )
    return ok, {
        "max_abs_x": max_abs_x,
        "max_disp_mm": max_disp,
        "max_step_mm": max_step,
        "min_facet_dot": min_dot,
    }


def score_study(model, x_pred, true_bundle, study):
    """Compute exact CONTRACT.md per-beat RMS means and physical checks for one study."""
    v_t, l_t, xyz_t = true_bundle["clean"], true_bundle["lag"], true_bundle["xyz"]
    v_p, l_p, _, xyz_p = render(model, x_pred, study)

    phys_ok, phys_stats = check_physical_limits(x_pred, xyz_p)

    # 1. Clean voltage diff (mV): RMS over (12, 600) per beat
    dv_beat = np.sqrt(np.mean((v_p - v_t) ** 2, axis=(1, 2)))

    # 2 & 3. Delay diffs (ms): 2 * signed lag diff, exclude channel II (index 1)
    lead_mask = np.arange(12) != 1
    dl_ms = 2.0 * (l_p[:, lead_mask, :] - l_t[:, lead_mask, :])
    dl01_beat = np.sqrt(np.mean(dl_ms[:, :, :2] ** 2, axis=(1, 2)))
    dl2_beat = np.sqrt(np.mean(dl_ms[:, :, 2] ** 2, axis=1))

    # 4. Euclidean position error (mm): vector norm before RMS over (50, 192) per beat
    pos_sq = np.sum((xyz_p - xyz_t) ** 2, axis=-1)
    pos_beat = np.sqrt(np.mean(pos_sq, axis=(1, 2)))

    # 5. Euclidean velocity vector error (mm/s): cyclic diff / 0.024s
    vel_p = (np.roll(xyz_p, -1, axis=1) - xyz_p) / 0.024
    vel_t = (np.roll(xyz_t, -1, axis=1) - xyz_t) / 0.024
    vel_sq = np.sum((vel_p - vel_t) ** 2, axis=-1)
    vel_beat = np.sqrt(np.mean(vel_sq, axis=(1, 2)))

    # 6. Relative area error per frame and facet
    Cp = facet_cross_products(xyz_p)
    Ct = facet_cross_products(xyz_t)
    norm_p = np.linalg.norm(Cp, axis=-1)
    norm_t = np.linalg.norm(Ct, axis=-1)
    norm_t0 = np.linalg.norm(Ct[:, :1], axis=-1)
    rel_area = (norm_p - norm_t) / norm_t0
    area_beat = np.sqrt(np.mean(rel_area ** 2, axis=(1, 2, 3)))

    metrics = {
        "voltage_mv": float(np.mean(dv_beat)),
        "delay_d01_ms": float(np.mean(dl01_beat)),
        "delay_d2_ms": float(np.mean(dl2_beat)),
        "pos_mm": float(np.mean(pos_beat)),
        "vel_mm_s": float(np.mean(vel_beat)),
        "rel_area": float(np.mean(area_beat)),
    }
    return metrics, phys_ok, phys_stats
