"""Hidden 3D T1 brain MRI phantom generator, physical model, and metric checks."""
from __future__ import annotations

import math
import torch
import torch.nn.functional as F

INV_SQRT2 = math.sqrt(0.5)

REGIMES = ("standard", "cortical", "focal", "thick", "noisy", "multiscale")

CEILINGS = {
    "pooled":     (3.28e-6, 4.90e-5, 2.05e-5, 1.31e-6),
    "standard":   (2.30e-6, 5.91e-5, 1.79e-5, 1.51e-6),
    "cortical":   (1.86e-6, 9.64e-5, 1.41e-5, 5.59e-6),
    "focal":      (2.99e-6, 4.50e-5, 1.97e-5, 1.57e-6),
    "thick":      (2.65e-6, 4.05e-5, 2.19e-5, 9.04e-7),
    "noisy":      (8.27e-6, 3.63e-5, 4.51e-5, 1.21e-6),
    "multiscale": (4.59e-6, 5.18e-5, 2.75e-5, 1.78e-6),
}

STUDY_SHAPES = {
    "standard":   [(1, 1, 12, 16, 16), (1, 1, 16, 16, 16)],
    "cortical":   [(1, 1, 12, 16, 16), (1, 1, 12, 20, 16)],
    "focal":      [(1, 1, 12, 16, 16), (1, 1, 16, 16, 12)],
    "thick":      [(1, 1, 8, 16, 16),  (1, 1, 8, 20, 16)],
    "noisy":      [(1, 1, 12, 16, 16), (1, 1, 16, 16, 16)],
    "multiscale": [(1, 1, 12, 16, 16), (1, 1, 16, 16, 16)],
}

STUDY_QUADRANTS = {
    "standard":   [(0, 1, 2), (0, 2, 3)],
    "cortical":   [(0, 3, 1), (0, 1, 3)],
    "focal":      [(0, 2, 1), (0, 3, 2)],
    "thick":      [(0, 1, 3), (0, 2, 1)],
    "noisy":      [(0, 2, 3), (0, 3, 1)],
    "multiscale": [(0, 3, 2), (0, 1, 2)],
}


def haar_dwt_3d(x: torch.Tensor) -> torch.Tensor:
    """Exact orthonormal one-level 3D Haar DWT matching CONTRACT.md.
    Input: (1, 1, D, H, W) -> Output: (1, 8, D/2, H/2, W/2)
    Channel order: LLL, LLH, LHL, LHH, HLL, HLH, HHL, HHH (slice, row, col).
    """
    # Col axis (dim=4)
    c_e, c_o = x[..., 0::2], x[..., 1::2]
    cL = (c_e + c_o) * INV_SQRT2
    cH = (c_e - c_o) * INV_SQRT2

    # Row axis (dim=3)
    bands_rc = []
    for arr in (cL, cH):
        r_e, r_o = arr[:, :, :, 0::2, :], arr[:, :, :, 1::2, :]
        bands_rc.append((r_e + r_o) * INV_SQRT2)
        bands_rc.append((r_e - r_o) * INV_SQRT2)
    # bands_rc order: (rL cL), (rH cL), (rL cH), (rH cH) -> reorder to LL, LH, HL, HH (row, col)
    LL, HL, LH, HH = bands_rc[0], bands_rc[1], bands_rc[2], bands_rc[3]

    # Slice axis (dim=2)
    out = []
    for s_high in (False, True):
        for arr in (LL, LH, HL, HH):
            s_e, s_o = arr[:, :, 0::2, :, :], arr[:, :, 1::2, :, :]
            if not s_high:
                out.append((s_e + s_o) * INV_SQRT2)
            else:
                out.append((s_e - s_o) * INV_SQRT2)
    return torch.cat(out, dim=1)


def haar_idwt_3d(coeffs: torch.Tensor) -> torch.Tensor:
    """Exact orthonormal inverse 3D Haar DWT matching CONTRACT.md.
    Input: (1, 8, D/2, H/2, W/2) -> Output: (1, 1, D, H, W).
    """
    LLL, LLH, LHL, LHH, HLL, HLH, HHL, HHH = [coeffs[:, i : i + 1] for i in range(8)]

    def inv_axis(lo: torch.Tensor, hi: torch.Tensor, dim: int) -> torch.Tensor:
        even = (lo + hi) * INV_SQRT2
        odd = (lo - hi) * INV_SQRT2
        shape = list(even.shape)
        shape[dim] *= 2
        out = torch.empty(shape, dtype=even.dtype, device=even.device)
        idx_e = [slice(None)] * 5
        idx_o = [slice(None)] * 5
        idx_e[dim] = slice(0, None, 2)
        idx_o[dim] = slice(1, None, 2)
        out[tuple(idx_e)] = even
        out[tuple(idx_o)] = odd
        return out

    LL = inv_axis(LLL, HLL, dim=2)
    LH = inv_axis(LLH, HLH, dim=2)
    HL = inv_axis(LHL, HHL, dim=2)
    HH = inv_axis(LHH, HHH, dim=2)

    L = inv_axis(LL, HL, dim=3)
    H = inv_axis(LH, HH, dim=3)

    return inv_axis(L, H, dim=4)


def q_transform(x: torch.Tensor) -> torch.Tensor:
    """Orthonormal self-inverse quadrant transform Q along slice (dim=2) and row (dim=3)."""
    d2 = x.shape[2] // 2
    a, b = x[:, :, :d2], x[:, :, d2:]
    y = torch.cat(((a + b) * INV_SQRT2, (a - b) * INV_SQRT2), dim=2)
    h2 = y.shape[3] // 2
    a, b = y[:, :, :, :h2], y[:, :, :, h2:]
    return torch.cat(((a + b) * INV_SQRT2, (a - b) * INV_SQRT2), dim=3)


def quadrant_mask(shape: tuple[int, ...], quadrants: tuple[int, ...] | list[int]) -> torch.Tensor:
    mask = torch.zeros(shape, dtype=torch.bool)
    d2 = shape[2] // 2
    h2 = shape[3] // 2
    for q in quadrants:
        si = q // 2
        ri = q % 2
        ds = slice(0, d2) if si == 0 else slice(d2, shape[2])
        hs = slice(0, h2) if ri == 0 else slice(h2, shape[3])
        mask[:, :, ds, hs, :] = True
    return mask


def compute_F(v: torch.Tensor, mu: torch.Tensor, logs: torch.Tensor) -> torch.Tensor:
    s = logs[:, :, None, None, None]
    e = torch.exp(-s) * (v - mu) ** 2
    return e / (1.0 + e)


def _smooth_step(x: torch.Tensor, width: float = 0.08) -> torch.Tensor:
    return torch.sigmoid(x / width)


def build_phantom_and_truth(shape: tuple[int, ...], regime: str, study_idx: int, gen: torch.Generator):
    _, _, D, H, W = shape
    zz = torch.linspace(-1.0 + 1.0 / D, 1.0 - 1.0 / D, D, dtype=torch.float64).view(1, 1, D, 1, 1)
    yy = torch.linspace(-1.0 + 1.0 / H, 1.0 - 1.0 / H, H, dtype=torch.float64).view(1, 1, 1, H, 1)
    xx = torch.linspace(-1.0 + 1.0 / W, 1.0 - 1.0 / W, W, dtype=torch.float64).view(1, 1, 1, 1, W)

    oz = float(torch.empty(1, dtype=torch.float64).uniform_(-0.05, 0.05, generator=gen))
    oy = float(torch.empty(1, dtype=torch.float64).uniform_(-0.05, 0.05, generator=gen))
    ox = float(torch.empty(1, dtype=torch.float64).uniform_(-0.05, 0.05, generator=gen))
    z, y, x = zz - oz, yy - oy, xx - ox

    r_brain = torch.sqrt((z / 0.78) ** 2 + (y / 0.84) ** 2 + (x / 0.72) ** 2 + 1e-8)
    brain = _smooth_step(1.0 - r_brain, 0.055)

    fold_freq = 4.2 if regime in ("cortical", "multiscale") else 2.6
    fold_amp = 0.07 if regime in ("cortical", "multiscale") else 0.04
    sulci = fold_amp * (
        torch.sin(fold_freq * math.pi * x + 0.7 * study_idx)
        * torch.cos(fold_freq * math.pi * y - 0.5)
        + 0.6 * torch.sin((fold_freq * 0.8) * math.pi * z + 1.1 * y)
    )
    r_wm = torch.sqrt((z / 0.60) ** 2 + (y / 0.66) ** 2 + (x / 0.54) ** 2 + 1e-8) + sulci
    wm = brain * _smooth_step(1.0 - r_wm, 0.055)
    gm = brain * (1.0 - wm)

    r_vl = torch.sqrt(((z - 0.05) / 0.22) ** 2 + ((y - 0.02) / 0.30) ** 2 + ((x + 0.16) / 0.11) ** 2 + 1e-8)
    r_vr = torch.sqrt(((z - 0.05) / 0.22) ** 2 + ((y - 0.02) / 0.30) ** 2 + ((x - 0.16) / 0.11) ** 2 + 1e-8)
    csf = brain * torch.clamp(_smooth_step(1.0 - r_vl, 0.07) + _smooth_step(1.0 - r_vr, 0.07), 0.0, 1.0)

    r_n1 = torch.sqrt(((z + 0.08) / 0.18) ** 2 + ((y + 0.10) / 0.16) ** 2 + ((x - 0.18) / 0.13) ** 2 + 1e-8)
    r_n2 = torch.sqrt(((z + 0.08) / 0.18) ** 2 + ((y + 0.10) / 0.16) ** 2 + ((x + 0.18) / 0.13) ** 2 + 1e-8)
    nuclei = brain * torch.clamp(_smooth_step(1.0 - r_n1, 0.08) + _smooth_step(1.0 - r_n2, 0.08), 0.0, 1.0)

    atlas = 0.02 + 0.53 * gm + 0.80 * wm - 0.58 * csf * (0.4 + 0.6 * wm) - 0.14 * nuclei
    atlas = torch.clamp(atlas, 0.01, 0.96)

    phase = 0.6 + 0.8 * study_idx
    sulci_true = sulci * 1.15 + 0.03 * torch.cos(3.3 * math.pi * x + phase) * torch.sin(3.0 * math.pi * y)
    r_wm_t = torch.sqrt((z / 0.59) ** 2 + (y / 0.65) ** 2 + (x / 0.55) ** 2 + 1e-8) + sulci_true
    wm_t = brain * _smooth_step(1.0 - r_wm_t, 0.05)
    gm_t = brain * (1.0 - wm_t)
    truth = 0.02 + 0.55 * gm_t + 0.82 * wm_t - 0.60 * csf * (0.4 + 0.6 * wm_t) - 0.12 * nuclei

    if regime == "focal":
        sign = 1.0 if study_idx == 0 else -1.0
        cz = 0.12 if study_idx == 0 else -0.15
        cy = -0.18 if study_idx == 0 else 0.20
        cx = 0.22 if study_idx == 0 else -0.20
        r_les = torch.sqrt(((z - cz) / 0.18) ** 2 + ((y - cy) / 0.20) ** 2 + ((x - cx) / 0.18) ** 2 + 1e-8)
        truth = truth + sign * 0.26 * brain * _smooth_step(1.0 - r_les, 0.09)
    elif regime == "cortical":
        truth = truth + 0.07 * gm_t * torch.sin(5.5 * math.pi * x + 1.2 * study_idx) * torch.sin(5.0 * math.pi * y)
    elif regime == "thick":
        truth = 0.7 * truth + 0.3 * F.avg_pool3d(
            F.pad(truth, (0, 0, 0, 0, 1, 1), mode="replicate"), (3, 1, 1), stride=1
        )
    elif regime == "noisy":
        truth = truth + 0.035 * torch.randn(shape, generator=gen, dtype=torch.float64) * brain
    elif regime == "multiscale":
        coarse = 0.06 * brain * torch.sin(1.4 * math.pi * z + 0.5 * study_idx)
        fine = 0.05 * gm_t * torch.cos(5.0 * math.pi * x - 4.2 * math.pi * y)
        truth = truth + coarse + fine

    return atlas.contiguous(), torch.clamp(truth, 0.01, 0.98).contiguous()


def build_sigma(c_shape: tuple[int, ...], regime: str, gen: torch.Generator) -> torch.Tensor:
    _, _, cd, ch, cw = c_shape
    zz = torch.linspace(-1.0, 1.0, cd, dtype=torch.float64).view(1, 1, cd, 1, 1)
    yy = torch.linspace(-1.0, 1.0, ch, dtype=torch.float64).view(1, 1, 1, ch, 1)
    xx = torch.linspace(-1.0, 1.0, cw, dtype=torch.float64).view(1, 1, 1, 1, cw)
    radial = torch.sqrt(0.35 * zz ** 2 + 0.35 * yy ** 2 + 0.30 * xx ** 2)
    spatial_mod = 0.5 + 0.5 * torch.tanh(1.5 * (radial - 0.45))

    bases = {
        "standard":   [0.050, 0.030, 0.028, 0.020, 0.026, 0.018, 0.016, 0.012],
        "cortical":   [0.024, 0.011, 0.010, 0.0065, 0.009, 0.0055, 0.0045, 0.0032],
        "focal":      [0.055, 0.034, 0.031, 0.024, 0.030, 0.021, 0.019, 0.015],
        "thick":      [0.050, 0.032, 0.030, 0.024, 0.038, 0.028, 0.026, 0.020],
        "noisy":      [0.160, 0.130, 0.125, 0.105, 0.120, 0.095, 0.090, 0.075],
        "multiscale": [0.145, 0.048, 0.042, 0.014, 0.038, 0.012, 0.008, 0.0032],
    }
    scales = {
        "standard":   (0.70, 0.60),
        "cortical":   (0.65, 0.70),
        "focal":      (0.65, 0.75),
        "thick":      (0.75, 0.50),
        "noisy":      (0.75, 0.45),
        "multiscale": (0.65, 0.75),
    }
    band_base = torch.tensor(bases[regime], dtype=torch.float64).view(1, 8, 1, 1, 1)
    lo, hi = scales[regime]
    sigma = band_base * (lo + hi * spatial_mod)
    jitter = 1.0 + 0.06 * torch.randn(c_shape, generator=gen, dtype=torch.float64).tanh()
    return torch.clamp(sigma * jitter, 0.002, 0.20).contiguous()


class HiddenPreviewField:
    """State-dependent two-mode partial-volume probability flow field."""

    def __init__(
        self,
        z0: torch.Tensor,
        mu: torch.Tensor,
        sigma: torch.Tensor,
        acquired: torch.Tensor,
        observed: torch.Tensor,
        regime: str,
        commit_idx: int,
        seed: int,
    ):
        gen = torch.Generator().manual_seed(seed)
        self.z0 = z0
        self.mu = mu
        self.sigma = sigma
        self.acquired = acquired
        self.observed = observed
        self.Z = q_transform(z0)
        self.b = q_transform(mu)
        self.B = observed
        self.regime = regime
        self.commit_idx = commit_idx
        self.calls = 0

        c_shape = z0.shape
        _, _, cd, ch, cw = c_shape
        zz = torch.linspace(-1.0, 1.0, cd, dtype=torch.float64).view(1, 1, cd, 1, 1)
        yy = torch.linspace(-1.0, 1.0, ch, dtype=torch.float64).view(1, 1, 1, ch, 1)
        xx = torch.linspace(-1.0, 1.0, cw, dtype=torch.float64).view(1, 1, 1, 1, cw)
        self.depth_prof = torch.sin(1.6 * zz + 0.4 * commit_idx) + 0.35 * torch.cos(1.9 * yy - 1.2 * xx)

        self.prior_field = 0.55 * torch.randn(c_shape, generator=gen, dtype=torch.float64).tanh()
        self.mode_center = 0.50 * torch.randn(c_shape, generator=gen, dtype=torch.float64).tanh()
        self.mode_half_sep = 0.55 + 0.30 * torch.rand(c_shape, generator=gen, dtype=torch.float64)
        self.delta1 = torch.clamp(self.mode_center + self.mode_half_sep, -1.95, 1.95)
        self.delta2 = torch.clamp(self.mode_center - self.mode_half_sep, -1.95, 1.95)

        self.band_scale = torch.tensor(
            [0.85, 1.02, 1.00, 1.12, 1.06, 1.14, 1.16, 1.20], dtype=torch.float64
        ).view(1, 8, 1, 1, 1) * (0.9 + 0.2 * torch.rand((1, 8, 1, 1, 1), generator=gen, dtype=torch.float64))

        cfg = {
            "standard":   dict(ev=0.88, h_x=0.65, neigh=0.33, hf=0.27, stat=0.16, t_c=0.47, s_base=0.45, s_h=0.080, depth=0.20),
            "cortical":   dict(ev=0.99, h_x=0.72, neigh=0.36, hf=0.45, stat=0.18, t_c=0.54, s_base=0.25, s_h=0.088, depth=0.18),
            "focal":      dict(ev=0.95, h_x=0.68, neigh=0.36, hf=0.33, stat=0.18, t_c=0.50, s_base=0.30, s_h=0.083, depth=0.22),
            "thick":      dict(ev=0.82, h_x=0.53, neigh=0.27, hf=0.24, stat=0.14, t_c=0.43, s_base=0.75, s_h=0.067, depth=0.34),
            "noisy":      dict(ev=0.92, h_x=0.65, neigh=0.33, hf=0.27, stat=0.16, t_c=0.50, s_base=1.10, s_h=0.074, depth=0.20),
            "multiscale": dict(ev=0.95, h_x=0.68, neigh=0.36, hf=0.39, stat=0.18, t_c=0.54, s_base=0.65, s_h=0.083, depth=0.24),
        }[regime]
        self.cfg = cfg
        self.s_offset = (
            torch.tensor([0.6, 0.1, 0.05, -0.2, 0.0, -0.3, -0.35, -0.5], dtype=torch.float64).view(1, 8)
            + cfg["s_base"]
            + 0.22 * torch.randn((1, 8), generator=gen, dtype=torch.float64)
        )
        self.w_stat = 0.18 * torch.randn((8, 4), generator=gen, dtype=torch.float64)
        self.w_s_stat = 0.22 * torch.randn((8, 4), generator=gen, dtype=torch.float64)

    @staticmethod
    def _neighbor_context(x: torch.Tensor) -> torch.Tensor:
        xp = F.pad(x, (1, 1, 1, 1, 1, 1), mode="replicate")
        avg_s = 0.5 * (xp[:, :, :-2, 1:-1, 1:-1] + xp[:, :, 2:, 1:-1, 1:-1])
        avg_r = 0.5 * (xp[:, :, 1:-1, :-2, 1:-1] + xp[:, :, 1:-1, 2:, 1:-1])
        avg_c = 0.5 * (xp[:, :, 1:-1, 1:-1, :-2] + xp[:, :, 1:-1, 1:-1, 2:])
        grad_s = 0.5 * (xp[:, :, 2:, 1:-1, 1:-1] - xp[:, :, :-2, 1:-1, 1:-1])
        return torch.tanh(0.4 * (avg_s + avg_r + avg_c) / 3.0 + 0.3 * grad_s)

    @staticmethod
    def _band_moments(x: torch.Tensor) -> torch.Tensor:
        flat = x.reshape(8, -1)
        m1 = flat.mean(dim=1)
        diff = flat - m1.unsqueeze(1)
        m2 = (diff * diff).mean(dim=1)
        std = torch.sqrt(m2 + 1e-3)
        z = diff / std.unsqueeze(1)
        m3 = (z * z * z).mean(dim=1)
        m4 = (z * z * z * z).mean(dim=1) - 3.0
        return torch.stack(
            [torch.tanh(m1), torch.tanh(0.5 * torch.log(m2 + 0.05)), torch.tanh(m3 / 3.0), torch.tanh(m4 / 6.0)],
            dim=1,
        )

    def __call__(self, t: float, x: torch.Tensor, history: torch.Tensor):
        self.calls += 1
        tf = float(t)
        a = q_transform(x)
        r2 = (1.0 - tf) ** 2 + (tf * self.sigma) ** 2
        r = torch.sqrt(r2)
        u = (a - tf * self.b) / r
        tau_x = (tf * self.sigma) / r

        neigh_q = q_transform(self._neighbor_context(x))
        hf_energy = torch.sqrt(torch.sum(x[:, 1:] ** 2, dim=1, keepdim=True) + 1e-6)
        hf_feat = torch.tanh(0.7 * (hf_energy - 0.5))
        hf_q = q_transform(hf_feat.expand_as(x))
        moments = self._band_moments(x)
        stat_band = (moments * self.w_stat).sum(dim=1).view(1, 8, 1, 1, 1)

        hq = q_transform(history)
        h_mean = history.mean(dim=(2, 3, 4)).view(1, 8)

        cfg = self.cfg
        d1 = 2.10 * torch.tanh((self.delta1 + 0.07 * math.sin(math.pi * tf) * self.depth_prof) / 2.10)
        d2 = 2.10 * torch.tanh((self.delta2 - 0.07 * math.cos(0.5 * math.pi * tf) * self.depth_prof) / 2.10)

        ell_ev = tau_x * (d1 - d2) * u - 0.5 * (tau_x ** 2) * (d1 ** 2 - d2 ** 2)
        ell_prior = (
            self.prior_field
            + cfg["depth"] * self.depth_prof * self.band_scale
            + cfg["neigh"] * neigh_q
            + cfg["hf"] * hf_q
            + cfg["stat"] * stat_band
            + cfg["h_x"] * torch.tanh(hq - 0.35)
            + cfg["t_c"] * (tf - 0.5 + 0.25 * math.sin(math.pi * tf))
        )
        p1 = torch.sigmoid(ell_prior + cfg["ev"] * ell_ev)
        delta = p1 * d1 + (1.0 - p1) * d2

        qv_free = self.b + (
            (tf * (self.sigma ** 2) - (1.0 - tf)) * (a - tf * self.b) + (1.0 - tf) * self.sigma * delta
        ) / r2
        qv_acq = self.B - self.Z
        qv = torch.where(self.acquired, qv_acq, qv_free)
        v = q_transform(qv)

        s_stat = (moments * self.w_s_stat).sum(dim=1).view(1, 8)
        hf_m = hf_feat.mean(dim=(2, 3, 4)).view(1, 1)
        logs = self.s_offset + s_stat + 0.28 * hf_m + cfg["s_h"] * (h_mean - 0.3) + 0.32 * math.sin(math.pi * tf)
        logs = 9.0 * torch.tanh(logs / 9.0)
        return v.contiguous(), logs.contiguous()


def check_commit_constraints(
    z0: torch.Tensor,
    mu: torch.Tensor,
    sigma: torch.Tensor,
    acq: torch.Tensor,
    obs: torch.Tensor,
    middle: torch.Tensor,
    image: torch.Tensor,
    memory: torch.Tensor,
):
    c_shape = z0.shape
    img_shape = (1, 1, c_shape[2] * 2, c_shape[3] * 2, c_shape[4] * 2)
    checks = {}
    if middle.shape != c_shape or image.shape != img_shape or memory.shape != c_shape:
        return False, {"error": "output shape mismatch"}
    if middle.dtype != torch.float64 or image.dtype != torch.float64 or memory.dtype != torch.float64:
        return False, {"error": "output dtype must be float64"}
    if not (torch.isfinite(middle).all() and torch.isfinite(image).all() and torch.isfinite(memory).all()):
        return False, {"error": "nonfinite output"}

    Z = q_transform(z0)
    b = q_transform(mu)
    B = obs

    # t = 0.9
    A_mid = q_transform(middle)
    r_mid = torch.sqrt(0.01 + 0.81 * (sigma ** 2))
    acq_mid_err = float((A_mid - (0.1 * Z + 0.9 * B))[acq].abs().max())
    free_mid_bound = float(((A_mid - 0.9 * b) / r_mid - Z)[~acq].abs().max())

    # t = 1.0
    final_wav = haar_dwt_3d(image)
    A_end = q_transform(final_wav)
    acq_end_err = float((A_end - B)[acq].abs().max())
    free_end_bound = float(((A_end - b) / sigma - Z)[~acq].abs().max())

    mem_min = float(memory.min())
    mem_max = float(memory.max())

    ok = (
        acq_mid_err <= 1e-9
        and acq_end_err <= 1e-9
        and free_mid_bound <= 2.15
        and free_end_bound <= 2.15
        and mem_min >= 0.0
        and mem_max <= 1.0
    )
    checks = {
        "acq_mid_err": acq_mid_err,
        "acq_end_err": acq_end_err,
        "free_mid_bound": free_mid_bound,
        "free_end_bound": free_end_bound,
        "mem_min": mem_min,
        "mem_max": mem_max,
    }
    return ok, checks


def compute_preview_metrics(
    P: torch.Tensor,
    sigma: torch.Tensor,
    acq: torch.Tensor,
    middle: torch.Tensor,
    image: torch.Tensor,
    memory: torch.Tensor,
    M_ref: torch.Tensor,
    I_ref: torch.Tensor,
    R_ref: torch.Tensor,
) -> tuple[float, float, float, float]:
    w = torch.where(P > 0.12, torch.full_like(P, 2.0), torch.ones_like(P))
    intensity = float((w * (image - I_ref).abs()).sum() / w.sum())

    qw_diff = q_transform(haar_dwt_3d(image - I_ref))
    detail = float((qw_diff[:, 1:] / sigma[:, 1:])[(~acq)[:, 1:]].abs().mean())

    q_mid_diff = q_transform(middle - M_ref)
    r_mid = torch.sqrt(0.01 + 0.81 * (sigma ** 2))
    monitor = float((q_mid_diff / r_mid)[~acq].abs().mean())

    mem_err = float((memory - R_ref).abs().mean())
    return intensity, detail, monitor, mem_err
