"""Independent 12-regime dynamic 4D thoracic CBCT clinical phantom & measurement simulator.

Strictly implements the physical model, mass transport, ray integration, flat-panel
acquisition law, and alternating-arm single-view tracking telemetry in CONTRACT.md.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Dict, List, Tuple

import numpy as np
from scipy.ndimage import convolve1d
import torch
import torch.nn.functional as F

from cbct4d.dataset.dataset_readers import angle2pose


# Separable spatial convolution kernel G: w_i proportional to exp(-i^2 / 8), i = -4..4
_G_IDX = np.arange(-4, 5, dtype=np.float64)
_G_WEIGHTS = np.exp(-(_G_IDX ** 2) / 8.0)
_G_WEIGHTS = _G_WEIGHTS / np.sum(_G_WEIGHTS)


def apply_G_2d(img: np.ndarray) -> np.ndarray:
    """Separable 2D kernel G with mirror edge reflection (-1 -> 1, W -> W-2)."""
    arr = np.asarray(img, dtype=np.float64)
    tmp = convolve1d(arr, _G_WEIGHTS, axis=0, mode="mirror")
    return convolve1d(tmp, _G_WEIGHTS, axis=1, mode="mirror")


def bilinear_sample_nearest_edge(img: np.ndarray, v_coords: np.ndarray, u_coords: np.ndarray) -> np.ndarray:
    """Bilinear interpolation at floating (v, u) coordinates with nearest-edge extension."""
    H, W = img.shape
    v = np.clip(np.asarray(v_coords, dtype=np.float64), 0.0, float(H - 1))
    u = np.clip(np.asarray(u_coords, dtype=np.float64), 0.0, float(W - 1))
    v0 = np.floor(v).astype(np.int64)
    u0 = np.floor(u).astype(np.int64)
    v1 = np.minimum(v0 + 1, H - 1)
    u1 = np.minimum(u0 + 1, W - 1)
    dv = v - v0
    du = u - u0
    img64 = np.asarray(img, dtype=np.float64)
    out = (
        (1.0 - dv) * (1.0 - du) * img64[v0, u0]
        + (1.0 - dv) * du * img64[v0, u1]
        + dv * (1.0 - du) * img64[v1, u0]
        + dv * du * img64[v1, u1]
    )
    return out


def compute_preview_peak5(
    est_mono: np.ndarray,
    est_shift: np.ndarray,
    clean_mono: np.ndarray,
    true_shift: np.ndarray,
    d_detector: np.ndarray,
) -> float:
    """Compute exact preview_peak5 per CONTRACT.md section 5.2."""
    Nt, H, W = est_mono.shape
    du = float(d_detector[0])
    dv = float(d_detector[1])
    vs = np.arange(4, H - 4, dtype=np.float64)[:, None]
    us = np.arange(4, W - 4, dtype=np.float64)[None, :]
    v_grid, u_grid = np.broadcast_arrays(vs, us)

    view_errs = np.empty(Nt, dtype=np.float64)
    for k in range(Nt):
        v_est = v_grid + float(est_shift[k, 1]) / dv
        u_est = u_grid - float(est_shift[k, 0]) / du
        v_ref = v_grid + float(true_shift[k, 1]) / dv
        u_ref = u_grid - float(true_shift[k, 0]) / du
        s_est = bilinear_sample_nearest_edge(est_mono[k], v_est, u_est)
        s_ref = bilinear_sample_nearest_edge(clean_mono[k], v_ref, u_ref)
        view_errs[k] = float(np.mean(np.abs(s_est - s_ref)))

    best = 0.0
    for i in range(0, Nt - 4):
        w_mean = float(np.mean(view_errs[i : i + 5]))
        if w_mean > best:
            best = w_mean
    return best


def compute_protocol_limits(
    off_detector: np.ndarray,
    n_detector: np.ndarray,
    d_detector: np.ndarray,
    angles: np.ndarray,
    mix: np.ndarray,
    n_timestamps: int,
) -> Dict[str, float]:
    """Return per-scan ceilings applying base -> half-fan -> short-arc -> high-lag overrides."""
    limits = {
        "vol_rmse_e3": 0.622,
        "moving_dssim": 0.046,
        "heldout_proj_nrmse_pct": 0.65,
        "tracking_mm": 0.271,
        "preview_peak5": 0.0106,
        "jac_det_mae": 0.00855,
    }
    is_half_fan = float(np.max(np.abs(off_detector[0]))) > 0.20 * float(n_detector[0]) * float(d_detector[0])
    is_short_arc = float(angles[-1] - angles[0]) <= 1.5 * math.pi
    is_high_lag = float(np.sum(np.asarray(mix, dtype=np.float64))) >= 0.25

    if is_half_fan:
        limits["vol_rmse_e3"] = 0.669
        limits["moving_dssim"] = 0.0485
        limits["heldout_proj_nrmse_pct"] = 0.76
        limits["tracking_mm"] = 0.355
        limits["preview_peak5"] = 0.0088
        limits["jac_det_mae"] = 0.0094
    if is_short_arc:
        limits["tracking_mm"] = 0.265 * 47.0 / float(n_timestamps - 1)
        limits["jac_det_mae"] = 0.00745
        limits["preview_peak5"] = 0.0109
    if is_high_lag:
        limits["preview_peak5"] = 0.01535
    return limits


@dataclass
class RegimeSpec:
    name: str
    family: str
    seed: int
    n_views: int
    arc_deg: float  # 360.0 for full scan, ~230..250 for short arc
    n_voxel: Tuple[int, int, int] = (64, 64, 64)
    d_voxel: float = 3.5  # mm -> sVoxel = 224 mm
    n_detector: Tuple[int, int] = (72, 72)
    d_detector: float = 4.4  # mm -> sDetector = 316.8 mm
    dso: float = 1000.0
    dsd: float = 1536.0
    off_origin: Tuple[float, float, float] = (0.0, 0.0, 0.0)
    half_fan_frac: float = 0.0  # signed fraction of detector width
    nonuniform_ts: float = 0.0  # timestamp jitter strength
    motion_kind: str = "mod_resp"
    amp_scale: float = 1.0
    n_tumors: int = 2
    n_tags: int = 192
    i0: float = 18000.0
    sigma_e: float = 11.0
    mix: Tuple[float, float] = (0.10, 0.06)
    retain_profile: str = "normal"
    gain_profile: str = "smooth"
    shift_amp_mm: float = 5.5
    defect_frac: float = 0.012
    n_stripes: int = 1
    soft_range: Tuple[float, float] = (0.30, 0.62)
    scatter_range: Tuple[float, float] = (0.06, 0.16)
    anatomy_variant: int = 0


def build_12_regime_specs() -> List[RegimeSpec]:
    """Construct 12 distinct non-stationary clinical dynamic CBCT regimes."""
    return [
        # F4: Standard full-360 centered regimes
        RegimeSpec(
            name="R01_mod_resp_lowdose",
            family="F4_clinical_standard_full360",
            seed=4101,
            n_views=56,
            arc_deg=360.0,
            d_voxel=3.5,
            n_detector=(72, 72),
            d_detector=4.4,
            motion_kind="mod_resp",
            amp_scale=0.90,
            n_tumors=1,
            n_tags=248,
            i0=9000.0,
            sigma_e=14.0,
            mix=(0.11, 0.07),
            retain_profile="normal",
            gain_profile="drift",
            shift_amp_mm=5.8,
            defect_frac=0.015,
            n_stripes=1,
            anatomy_variant=0,
        ),
        RegimeSpec(
            name="R02_hysteresis_drift",
            family="F4_clinical_standard_full360",
            seed=4102,
            n_views=52,
            arc_deg=360.0,
            d_voxel=3.6,
            n_detector=(72, 72),
            d_detector=4.5,
            off_origin=(2.0, -1.5, 1.0),
            motion_kind="hysteresis_drift",
            amp_scale=0.92,
            n_tumors=2,
            n_tags=252,
            i0=10000.0,
            sigma_e=13.5,
            mix=(0.12, 0.07),
            retain_profile="resets",
            gain_profile="jump",
            shift_amp_mm=6.8,
            defect_frac=0.013,
            n_stripes=1,
            anatomy_variant=1,
        ),
        RegimeSpec(
            name="R03_deep_transient_nonunif",
            family="F4_clinical_standard_full360",
            seed=4103,
            n_views=60,
            arc_deg=360.0,
            d_voxel=3.75,
            n_detector=(76, 76),
            d_detector=4.4,
            nonuniform_ts=0.28,
            motion_kind="deep_transient",
            amp_scale=0.96,
            n_tumors=2,
            n_tags=256,
            i0=10500.0,
            sigma_e=13.0,
            mix=(0.11, 0.06),
            retain_profile="normal",
            gain_profile="jump",
            shift_amp_mm=6.2,
            defect_frac=0.012,
            n_stripes=2,
            anatomy_variant=2,
        ),
        RegimeSpec(
            name="R04_trimode_cardiac_bilateral",
            family="F4_clinical_standard_full360",
            seed=4104,
            n_views=64,
            arc_deg=360.0,
            d_voxel=3.5,
            n_detector=(72, 72),
            d_detector=4.4,
            nonuniform_ts=0.18,
            motion_kind="trimode_cardiac",
            amp_scale=0.94,
            n_tumors=2,
            n_tags=256,
            i0=11500.0,
            sigma_e=12.5,
            mix=(0.10, 0.06),
            retain_profile="holds",
            gain_profile="drift",
            shift_amp_mm=5.6,
            defect_frac=0.016,
            n_stripes=1,
            anatomy_variant=3,
        ),
        # F5: Displaced half-fan detector regimes
        RegimeSpec(
            name="R05_halffan_drift_full360",
            family="F5_clinical_half_fan_truncation",
            seed=4105,
            n_views=56,
            arc_deg=360.0,
            d_voxel=3.5,
            n_detector=(76, 76),
            d_detector=4.5,
            half_fan_frac=0.25,
            motion_kind="hysteresis_drift",
            amp_scale=0.84,
            n_tumors=2,
            n_tags=256,
            i0=11500.0,
            sigma_e=12.5,
            mix=(0.10, 0.06),
            retain_profile="normal",
            gain_profile="jump",
            shift_amp_mm=5.8,
            defect_frac=0.012,
            n_stripes=1,
            anatomy_variant=4,
        ),
        RegimeSpec(
            name="R06_halffan_trimode_shear",
            family="F5_clinical_half_fan_truncation",
            seed=4106,
            n_views=60,
            arc_deg=360.0,
            d_voxel=3.6,
            n_detector=(76, 76),
            d_detector=4.6,
            half_fan_frac=-0.26,
            nonuniform_ts=0.18,
            motion_kind="trimode_shear",
            amp_scale=0.82,
            n_tumors=2,
            n_tags=256,
            i0=12500.0,
            sigma_e=12.0,
            mix=(0.11, 0.05),
            retain_profile="holds",
            gain_profile="drift",
            shift_amp_mm=6.2,
            defect_frac=0.013,
            n_stripes=1,
            anatomy_variant=5,
        ),
        RegimeSpec(
            name="R07_halffan_transient_lowdose",
            family="F5_clinical_half_fan_truncation",
            seed=4107,
            n_views=54,
            arc_deg=360.0,
            d_voxel=3.5,
            n_detector=(76, 76),
            d_detector=4.5,
            half_fan_frac=0.24,
            nonuniform_ts=0.18,
            motion_kind="deep_transient",
            amp_scale=0.88,
            n_tumors=1,
            n_tags=252,
            i0=10500.0,
            sigma_e=13.0,
            mix=(0.10, 0.05),
            retain_profile="resets",
            gain_profile="jump",
            shift_amp_mm=5.5,
            defect_frac=0.015,
            n_stripes=2,
            anatomy_variant=6,
        ),
        # F6: Short-scan limited-arc sparse-view regimes
        RegimeSpec(
            name="R08_shortarc_235_sparse42",
            family="F6_clinical_short_arc_sparse",
            seed=4108,
            n_views=42,
            arc_deg=235.0,
            d_voxel=3.5,
            n_detector=(72, 72),
            d_detector=4.4,
            nonuniform_ts=0.16,
            motion_kind="mod_resp",
            amp_scale=0.80,
            n_tumors=1,
            n_tags=252,
            i0=11000.0,
            sigma_e=13.0,
            mix=(0.11, 0.06),
            retain_profile="normal",
            gain_profile="drift",
            shift_amp_mm=5.2,
            defect_frac=0.012,
            n_stripes=1,
            anatomy_variant=7,
        ),
        RegimeSpec(
            name="R09_shortarc_245_hysteresis48",
            family="F6_clinical_short_arc_sparse",
            seed=4109,
            n_views=48,
            arc_deg=245.0,
            d_voxel=3.6,
            n_detector=(72, 72),
            d_detector=4.5,
            off_origin=(-1.5, 1.0, -0.8),
            motion_kind="hysteresis_drift",
            amp_scale=0.78,
            n_tumors=2,
            n_tags=256,
            i0=11000.0,
            sigma_e=13.0,
            mix=(0.12, 0.06),
            retain_profile="resets",
            gain_profile="jump",
            shift_amp_mm=6.2,
            defect_frac=0.014,
            n_stripes=1,
            anatomy_variant=8,
        ),
        RegimeSpec(
            name="R10_shortarc_240_trimode50",
            family="F6_clinical_short_arc_sparse",
            seed=4110,
            n_views=50,
            arc_deg=240.0,
            d_voxel=3.5,
            n_detector=(72, 72),
            d_detector=4.4,
            nonuniform_ts=0.14,
            motion_kind="trimode_cardiac",
            amp_scale=0.80,
            n_tumors=2,
            n_tags=256,
            i0=11500.0,
            sigma_e=12.5,
            mix=(0.10, 0.06),
            retain_profile="holds",
            gain_profile="drift",
            shift_amp_mm=5.6,
            defect_frac=0.013,
            n_stripes=1,
            anatomy_variant=9,
        ),
        # F7: High electronic lag + retention resets/holds regimes
        RegimeSpec(
            name="R11_highlag_resets_full360",
            family="F7_clinical_high_lag_retention",
            seed=4111,
            n_views=56,
            arc_deg=360.0,
            d_voxel=3.5,
            n_detector=(72, 72),
            d_detector=4.4,
            motion_kind="hysteresis_drift",
            amp_scale=0.88,
            n_tumors=2,
            n_tags=256,
            i0=8000.0,
            sigma_e=14.5,
            mix=(0.24, 0.14),  # sum = 0.38 >= 0.25
            retain_profile="resets_and_holds",
            gain_profile="jump",
            shift_amp_mm=7.2,
            defect_frac=0.016,
            n_stripes=2,
            soft_range=(0.25, 0.68),
            scatter_range=(0.08, 0.20),
            anatomy_variant=10,
        ),
        RegimeSpec(
            name="R12_highlag_halffan_trimode",
            family="F7_clinical_high_lag_retention",
            seed=4112,
            n_views=58,
            arc_deg=360.0,
            d_voxel=3.6,
            n_detector=(76, 76),
            d_detector=4.6,
            half_fan_frac=-0.24,
            nonuniform_ts=0.16,
            motion_kind="trimode_shear",
            amp_scale=0.82,
            n_tumors=2,
            n_tags=256,
            i0=7800.0,
            sigma_e=14.5,
            mix=(0.22, 0.14),  # sum = 0.36 >= 0.25
            retain_profile="resets_and_holds",
            gain_profile="jump",
            shift_amp_mm=6.6,
            defect_frac=0.014,
            n_stripes=1,
            soft_range=(0.28, 0.65),
            scatter_range=(0.07, 0.18),
            anatomy_variant=11,
        ),
    ]


class SmoothThoraxPhantom:
    """Continuous analytical 3D thoracic/upper-abdominal anatomy phi_0(x0) in mm^-1."""

    def __init__(self, variant: int, seed: int, n_tumors: int):
        rng = np.random.RandomState(seed + 17 * variant)
        self.variant = variant
        # Patient-specific geometric perturbations (realistic ~1.05-voxel PSF thoracic CBCT)
        self.torso_rx = float(0.65 + rng.uniform(-0.025, 0.025))
        self.torso_ry = float(0.49 + rng.uniform(-0.020, 0.020))
        self.torso_rz = float(0.81 + rng.uniform(-0.020, 0.020))
        self.mu_soft = float(0.0138 + rng.uniform(-0.0006, 0.0006))
        self.mu_lung = float(0.0038 + rng.uniform(-0.0003, 0.0003))
        self.mu_bone = float(0.0255 + rng.uniform(-0.0012, 0.0012))
        self.mu_heart = float(0.0170 + rng.uniform(-0.0006, 0.0006))
        self.mu_liver = float(0.0168 + rng.uniform(-0.0006, 0.0006))
        self.mu_vessel = float(0.0144 + rng.uniform(-0.0006, 0.0006))

        self.diaph_z0 = float(-0.22 + rng.uniform(-0.04, 0.04))
        self.diaph_curv = float(0.42 + rng.uniform(-0.05, 0.05))
        self.heart_c = np.array(
            [0.14 + rng.uniform(-0.025, 0.025), 0.14 + rng.uniform(-0.02, 0.02), 0.02 + rng.uniform(-0.03, 0.03)],
            dtype=np.float32,
        )
        self.heart_r = np.array([0.19, 0.17, 0.21], dtype=np.float32) * float(1.0 + rng.uniform(-0.06, 0.06))

        # Rib z-levels
        self.rib_zs = np.linspace(-0.42, 0.56, 6, dtype=np.float32) + float(rng.uniform(-0.02, 0.02))

        # Vascular tree segments (start, end, radius) inside left & right lungs
        self.vessels = [
            (np.array([-0.14, -0.02, 0.14]), np.array([-0.42, -0.08, 0.30]), 0.042),
            (np.array([-0.15, 0.02, 0.08]), np.array([-0.44, 0.10, -0.08]), 0.044),
            (np.array([-0.28, 0.04, 0.02]), np.array([-0.46, -0.05, -0.22]), 0.038),
            (np.array([0.16, -0.04, 0.16]), np.array([0.43, -0.10, 0.34]), 0.042),
            (np.array([0.18, -0.02, 0.06]), np.array([0.45, -0.12, -0.12]), 0.042),
            (np.array([0.30, -0.06, -0.02]), np.array([0.46, 0.08, -0.22]), 0.038),
        ]
        # Slight per-patient jitter on vessels
        self.vessels = [
            (
                (a + rng.uniform(-0.015, 0.015, size=3)).astype(np.float32),
                (b + rng.uniform(-0.015, 0.015, size=3)).astype(np.float32),
                float(r),
            )
            for a, b, r in self.vessels
        ]

        # 1-2 moving pulmonary nodules/tumors inside moving lung zones
        t1_c = np.array(
            [-0.31 + rng.uniform(-0.04, 0.04), 0.05 + rng.uniform(-0.05, 0.05), -0.04 + rng.uniform(-0.06, 0.06)],
            dtype=np.float32,
        )
        t1_r = np.array([0.092, 0.084, 0.088], dtype=np.float32) * float(1.0 + rng.uniform(-0.08, 0.08))
        tumors = [(t1_c, t1_r, float(0.0182 + rng.uniform(-0.0008, 0.0008)))]
        if n_tumors >= 2:
            t2_c = np.array(
                [0.33 + rng.uniform(-0.04, 0.04), -0.06 + rng.uniform(-0.05, 0.05), 0.14 + rng.uniform(-0.06, 0.06)],
                dtype=np.float32,
            )
            t2_r = np.array([0.084, 0.078, 0.082], dtype=np.float32) * float(1.0 + rng.uniform(-0.08, 0.08))
            tumors.append((t2_c, t2_r, float(0.0178 + rng.uniform(-0.0008, 0.0008))))
        self.tumors = tumors
        self.tumor_centers = np.stack([t[0] for t in tumors], axis=0).astype(np.float32)

    @staticmethod
    def _ellip_mask(x: torch.Tensor, y: torch.Tensor, z: torch.Tensor, c, r, w: float = 0.048) -> torch.Tensor:
        dx = (x - float(c[0])) / float(r[0])
        dy = (y - float(c[1])) / float(r[1])
        dz = (z - float(c[2])) / float(r[2])
        rg = (float(r[0]) * float(r[1]) * float(r[2])) ** (1.0 / 3.0)
        sdf = (torch.sqrt(dx * dx + dy * dy + dz * dz + 1e-6) - 1.0) * rg
        return torch.sigmoid(-sdf / w)

    @staticmethod
    def _capsule_mask(
        x: torch.Tensor, y: torch.Tensor, z: torch.Tensor, a: np.ndarray, b: np.ndarray, rad: float, w: float = 0.036
    ) -> torch.Tensor:
        abx = float(b[0] - a[0])
        aby = float(b[1] - a[1])
        abz = float(b[2] - a[2])
        ab2 = abx * abx + aby * aby + abz * abz + 1e-8
        apx = x - float(a[0])
        apy = y - float(a[1])
        apz = z - float(a[2])
        t = torch.clamp((apx * abx + apy * aby + apz * abz) / ab2, 0.0, 1.0)
        dx = apx - t * abx
        dy = apy - t * aby
        dz = apz - t * abz
        dist = torch.sqrt(dx * dx + dy * dy + dz * dz + 1e-6) - float(rad)
        return torch.sigmoid(-dist / w)

    def evaluate(self, pts: torch.Tensor) -> torch.Tensor:
        """Evaluate canonical attenuation phi_0(x0) in mm^-1 on [N, 3] tensor."""
        x = pts[..., 0]
        y = pts[..., 1]
        z = pts[..., 2]

        # 1. Outer torso soft tissue (realistic ~1.05-voxel CT PSF transition)
        torso = self._ellip_mask(x, y, z, (0.0, 0.0, 0.0), (self.torso_rx, self.torso_ry, self.torso_rz), w=0.035)
        mu = self.mu_soft * torso

        # 2. Curved paraboloid diaphragm dome: z_dome(x, y)
        z_dome = self.diaph_z0 - 0.035 * x - self.diaph_curv * (
            (x / 0.65) ** 2 + (y / 0.50) ** 2
        )
        above_diaph = torch.sigmoid((z - z_dome) / 0.034)
        below_diaph = 1.0 - above_diaph

        # 3. Left & right lungs above diaphragm
        r_lung = self._ellip_mask(x, y, z, (-0.30, 0.00, 0.14), (0.25, 0.30, 0.50), w=0.034) * above_diaph
        l_lung = self._ellip_mask(x, y, z, (0.30, -0.02, 0.16), (0.24, 0.29, 0.48), w=0.034) * above_diaph
        lung_mask = torch.clamp(r_lung + l_lung - r_lung * l_lung, 0.0, 1.0) * torso
        parenchyma = self.mu_lung * (1.0 + 0.10 * torch.sin(5.0 * x) * torch.cos(5.0 * y) * torch.cos(4.0 * z))
        mu = mu * (1.0 - lung_mask) + parenchyma * lung_mask

        # 4. Liver dome in right upper abdomen below diaphragm
        liver = self._ellip_mask(x, y, z, (-0.20, 0.02, self.diaph_z0 - 0.22), (0.38, 0.31, 0.28), w=0.035)
        liver_mask = liver * below_diaph * torso
        mu = mu * (1.0 - liver_mask) + self.mu_liver * liver_mask

        # 5. Heart in anterior-left mediastinum
        heart = self._ellip_mask(x, y, z, self.heart_c, self.heart_r, w=0.034) * torso
        mu = mu * (1.0 - heart) + self.mu_heart * heart

        # 6. Pulmonary vascular tree branches inside lungs
        vessel_mask = torch.zeros_like(mu)
        for a, b, rad in self.vessels:
            vm = self._capsule_mask(x, y, z, a, b, rad, w=0.028)
            vessel_mask = torch.maximum(vessel_mask, vm)
        vessel_mask = vessel_mask * lung_mask
        mu = mu * (1.0 - vessel_mask) + self.mu_vessel * vessel_mask

        # 7. Trachea & main bronchi airway
        trachea = self._capsule_mask(
            x, y, z, np.array([0.0, -0.06, 0.30]), np.array([0.0, -0.06, 0.78]), 0.055, w=0.028
        )
        b_r = self._capsule_mask(
            x, y, z, np.array([0.0, -0.06, 0.32]), np.array([-0.16, -0.04, 0.20]), 0.040, w=0.026
        )
        b_l = self._capsule_mask(
            x, y, z, np.array([0.0, -0.06, 0.32]), np.array([0.16, -0.04, 0.22]), 0.040, w=0.026
        )
        airway = torch.maximum(trachea, torch.maximum(b_r, b_l)) * torso
        mu = mu * (1.0 - airway) + 0.0005 * airway

        # 8. Thoracic spine (vertebral column + spinal canal)
        spine_r = torch.sqrt(((x / 0.11) ** 2 + ((y + 0.33) / 0.10) ** 2) + 1e-6) - 1.0
        spine_z = torch.sigmoid((0.76 - torch.abs(z)) / 0.035)
        spine_body = torch.sigmoid(-spine_r * 0.105 / 0.030) * spine_z
        vert_mod = 0.90 + 0.10 * torch.cos(18.0 * z)
        canal_r = torch.sqrt(((x / 0.048) ** 2 + ((y + 0.37) / 0.045) ** 2) + 1e-6) - 1.0
        canal = torch.sigmoid(-canal_r * 0.046 / 0.024) * spine_z
        mu = mu * (1.0 - spine_body) + (self.mu_bone * vert_mod) * spine_body
        mu = mu * (1.0 - canal) + 0.011 * canal

        # 9. Curved rib cage arcs around thoracic perimeter
        ring_r = torch.sqrt((x / (self.torso_rx - 0.065)) ** 2 + (y / (self.torso_ry - 0.055)) ** 2 + 1e-6)
        radial_dist = torch.abs(ring_r - 1.0) * 0.54
        ang_keep = torch.sigmoid((torch.abs(x) - 0.09) / 0.032)
        rib_acc = torch.zeros_like(mu)
        for rz in self.rib_zs:
            z_arc = float(rz) - 0.07 * y
            dz = z - z_arc
            dist_tube = torch.sqrt(radial_dist * radial_dist + dz * dz + 1e-6) - 0.028
            rib_acc = torch.maximum(rib_acc, torch.sigmoid(-dist_tube / 0.028))
        rib_mask = rib_acc * ang_keep * torso
        mu = mu * (1.0 - rib_mask) + (0.94 * self.mu_bone) * rib_mask

        # 10. Moving pulmonary nodules / tumors
        for tc, tr, tmu in self.tumors:
            tm = self._ellip_mask(x, y, z, tc, tr, w=0.028) * torso
            mu = mu * (1.0 - tm) + float(tmu) * tm

        return torch.clamp(mu, min=0.0)


class ContinuousDeformationField:
    """Exact smooth analytical 3D+t diffeomorphic field u(x0, t) = sum_r c_r(t) v_r(x0).

    Enforces exact canonical zero-temporal-mean gauge over training timestamps {t_k},
    and provides exact closed-form analytical spatial Jacobian K(x0, t) = I + grad u.
    """

    def __init__(self, spec: RegimeSpec, train_timestamps: np.ndarray):
        self.spec = spec
        self.train_timestamps = np.asarray(train_timestamps, dtype=np.float64)
        rng = np.random.RandomState(spec.seed + 777)

        # Build 2 or 3 smooth Gaussian-windowed affine/quadratic spatial modes.
        # Each mode m is a sum of components: E_c(x) * (a_c + A_c (x - mu_c))
        # where E_c(x) = exp(-0.5 * sum_d ((x_d - mu_d)/sig_d)^2).
        # This has exact closed-form analytical Jacobian and smooth cubic-B-spline representability.
        s = float(spec.amp_scale) * 0.90
        p_sign = 1.0 if (spec.seed % 2 == 0) else -1.0

        # Mode 0: Primary respiratory diaphragm SI + AP chest expansion + physiological lung compression/shear
        g_s = 0.68 * s
        mode0 = [
            {
                "mu": np.array([0.0, 0.05, -0.16], dtype=np.float64),
                "sig": np.array([0.82, 0.72, 0.70], dtype=np.float64),
                "a": np.array([0.0, 0.044 * s, -0.118 * s], dtype=np.float64),
                "A": np.array(
                    [
                        [0.052 * g_s, 0.012 * p_sign * g_s, -0.018 * g_s],
                        [0.010 * p_sign * g_s, 0.068 * g_s, -0.024 * g_s],
                        [0.026 * p_sign * g_s, 0.034 * g_s, 0.112 * g_s],
                    ],
                    dtype=np.float64,
                ),
            },
            {
                "mu": np.array([0.0, 0.22, 0.14], dtype=np.float64),
                "sig": np.array([0.78, 0.62, 0.76], dtype=np.float64),
                "a": np.array([0.0, 0.044 * s, -0.026 * s], dtype=np.float64),
                "A": np.array(
                    [
                        [0.038 * g_s, 0.0, 0.0],
                        [0.0, 0.032 * g_s, -0.014 * g_s],
                        [0.0, 0.014 * g_s, 0.032 * g_s],
                    ],
                    dtype=np.float64,
                ),
            },
        ]

        # Mode 1: Out-of-phase hysteresis / bilateral asymmetry / lateral-SI shear
        mode1 = [
            {
                "mu": np.array([-0.10 * p_sign, 0.10, 0.02], dtype=np.float64),
                "sig": np.array([0.78, 0.72, 0.74], dtype=np.float64),
                "a": np.array([0.026 * p_sign * s, 0.044 * s, -0.034 * s], dtype=np.float64),
                "A": np.array(
                    [
                        [0.034 * g_s, 0.022 * p_sign * g_s, 0.020 * g_s],
                        [-0.016 * p_sign * g_s, 0.048 * g_s, 0.020 * g_s],
                        [0.028 * p_sign * g_s, -0.022 * g_s, 0.044 * g_s],
                    ],
                    dtype=np.float64,
                ),
            }
        ]

        # Mode 2: Cardiac / higher-frequency mediastinal + asymmetric upper-lobe shear
        mode2 = [
            {
                "mu": np.array([0.14, 0.10, 0.04], dtype=np.float64),
                "sig": np.array([0.64, 0.62, 0.66], dtype=np.float64),
                "a": np.array([-0.022 * s, 0.020 * s, 0.022 * s], dtype=np.float64),
                "A": np.array(
                    [
                        [-0.042 * g_s, 0.018 * g_s, 0.010 * g_s],
                        [-0.018 * g_s, -0.038 * g_s, 0.012 * g_s],
                        [0.010 * g_s, -0.014 * g_s, 0.032 * g_s],
                    ],
                    dtype=np.float64,
                ),
            }
        ]

        # Small deterministic per-regime orientation variation in mode amplitudes
        for m in (mode0, mode1, mode2):
            for comp in m:
                comp["mu"] = comp["mu"] + rng.uniform(-0.03, 0.03, size=3)

        if spec.motion_kind in ("trimode_cardiac", "trimode_shear"):
            self.modes = [mode0, mode1, mode2]
        else:
            self.modes = [mode0, mode1]

        # Compute exact temporal-mean offsets over training timestamps
        raw_train = self._raw_curves(self.train_timestamps)  # [Nt, R]
        self.curve_means = np.mean(raw_train, axis=0)  # [R]
        self._cached_device = None
        self._cached_dtype = None
        self._cached_modes = None

    def _get_cached_modes(self, device: torch.device, dtype: torch.dtype):
        if self._cached_modes is not None and self._cached_device == device and self._cached_dtype == dtype:
            return self._cached_modes
        cached = []
        for mode in self.modes:
            m_list = []
            for comp in mode:
                mu = torch.tensor(comp["mu"], dtype=dtype, device=device)
                sig = torch.tensor(comp["sig"], dtype=dtype, device=device)
                inv_sig2 = 1.0 / (sig * sig)
                a = torch.tensor(comp["a"], dtype=dtype, device=device)
                A = torch.tensor(comp["A"], dtype=dtype, device=device)
                m_list.append((mu, inv_sig2, a, A))
            cached.append(m_list)
        self._cached_device = device
        self._cached_dtype = dtype
        self._cached_modes = cached
        return cached

    def _raw_curves(self, t: np.ndarray) -> np.ndarray:
        """Un-centered smooth non-stationary temporal waveforms [T, R]."""
        t = np.asarray(t, dtype=np.float64).reshape(-1)
        kind = self.spec.motion_kind
        ph = 0.35 * (self.spec.seed % 7)

        if kind == "mod_resp":
            env = 0.74 + 0.32 * np.sin(2.0 * np.pi * 0.50 * t + 0.4)
            c0 = env * np.sin(2.0 * np.pi * 1.15 * t + ph) + 0.22 * (t - 0.5)
            c1 = 0.62 * np.cos(2.0 * np.pi * 1.15 * t + ph) * (0.8 + 0.25 * t)
            return np.stack([c0, c1], axis=-1)

        if kind == "hysteresis_drift":
            # Out-of-phase respiratory hysteresis + nonlinear baseline drift
            theta = 2.0 * np.pi * 1.10 * t + 0.22 * np.sin(2.0 * np.pi * 0.55 * t) + ph
            c0 = 0.88 * np.sin(theta) + 0.32 * (t - 0.5) + 0.14 * np.cos(2.0 * np.pi * 0.5 * t)
            c1 = 0.80 * np.cos(theta) - 0.20 * (t - 0.5) ** 2
            return np.stack([c0, c1], axis=-1)

        if kind == "deep_transient":
            # Non-periodic deep inhale/exhale transient superimposed on irregular breathing
            base = 0.62 * np.sin(2.0 * np.pi * 1.10 * t + ph)
            deep_in = 0.78 * np.exp(-0.5 * ((t - 0.38) / 0.12) ** 2)
            deep_ex = -0.64 * np.exp(-0.5 * ((t - 0.74) / 0.13) ** 2)
            c0 = base + deep_in + deep_ex
            c1 = 0.66 * np.cos(2.0 * np.pi * 1.10 * t + ph) + 0.50 * np.exp(-0.5 * ((t - 0.55) / 0.16) ** 2)
            return np.stack([c0, c1], axis=-1)

        if kind == "trimode_cardiac":
            env = 0.78 + 0.26 * np.cos(2.0 * np.pi * 0.55 * t + 0.2)
            c0 = env * np.sin(2.0 * np.pi * 1.15 * t + ph) + 0.20 * (t - 0.5)
            c1 = 0.68 * np.cos(2.0 * np.pi * 1.15 * t + ph + 0.35) - 0.18 * np.sin(2.0 * np.pi * 0.65 * t)
            c2 = (0.75 + 0.25 * np.sin(2.0 * np.pi * 0.75 * t)) * np.sin(2.0 * np.pi * 2.25 * t + 0.5)
            return np.stack([c0, c1, c2], axis=-1)

        if kind == "trimode_shear":
            c0 = 0.85 * np.sin(2.0 * np.pi * 1.05 * t + ph) + 0.26 * (t - 0.5)
            c1 = 0.78 * np.sin(2.0 * np.pi * 1.05 * t + ph + 1.15) + 0.30 * np.exp(-0.5 * ((t - 0.62) / 0.17) ** 2)
            c2 = 0.76 * np.cos(2.0 * np.pi * 2.15 * t + 0.3)
            return np.stack([c0, c1, c2], axis=-1)

        raise ValueError(f"Unknown motion_kind: {kind}")

    def curves(self, timestamps: np.ndarray) -> np.ndarray:
        """Zero-temporal-mean curves c_r(t) of shape [T, R]."""
        return self._raw_curves(timestamps) - self.curve_means[None, :]

    def _eval_modes_torch(
        self, pts: torch.Tensor, dtype: torch.dtype = torch.float32
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Return v [R, P, 3] and dv_dx [R, P, 3, 3] on pts' device."""
        p = pts.to(dtype)  # [P, 3]
        P = p.shape[0]
        R = len(self.modes)
        device = p.device
        v_all = torch.zeros((R, P, 3), dtype=dtype, device=device)
        J_all = torch.zeros((R, P, 3, 3), dtype=dtype, device=device)
        cached_modes = self._get_cached_modes(device, dtype)

        for r, mode in enumerate(cached_modes):
            for mu, inv_sig2, a, A in mode:
                d = p - mu[None, :]  # [P, 3]
                q = -0.5 * torch.sum(d * d * inv_sig2[None, :], dim=-1)  # [P]
                E = torch.exp(q)  # [P]
                g = a[None, :] + torch.matmul(d, A.T)  # [P, 3]
                dE_dx = -E[:, None] * d * inv_sig2[None, :]  # [P, 3]

                v_all[r] += E[:, None] * g
                J_all[r] += g[:, :, None] * dE_dx[:, None, :] + E[:, None, None] * A[None, :, :]
        return v_all, J_all

    def evaluate_torch(
        self, pts: torch.Tensor, timestamps: np.ndarray
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Evaluate u(x0, t) [T, P, 3] and K(x0, t) [T, P, 3, 3] in float32."""
        c = torch.tensor(self.curves(timestamps), dtype=torch.float32, device=pts.device)  # [T, R]
        v_all, J_all = self._eval_modes_torch(pts, dtype=torch.float32)  # [R, P, 3], [R, P, 3, 3]
        disp = torch.einsum("tr,rpi->tpi", c, v_all)
        eye = torch.eye(3, dtype=torch.float32, device=pts.device)[None, None, :, :]
        K = eye + torch.einsum("tr,rpij->tpij", c, J_all)
        return disp, K

    @staticmethod
    def _solve_3x3(J: torch.Tensor, b: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """Fast vectorized analytical 3x3 linear solve J x = b; returns (x, detJ)."""
        a00, a01, a02 = J[:, 0, 0], J[:, 0, 1], J[:, 0, 2]
        a10, a11, a12 = J[:, 1, 0], J[:, 1, 1], J[:, 1, 2]
        a20, a21, a22 = J[:, 2, 0], J[:, 2, 1], J[:, 2, 2]
        c00 = a11 * a22 - a12 * a21
        c01 = a02 * a21 - a01 * a22
        c02 = a01 * a12 - a02 * a11
        c10 = a12 * a20 - a10 * a22
        c11 = a00 * a22 - a02 * a20
        c12 = a02 * a10 - a00 * a12
        c20 = a10 * a21 - a11 * a20
        c21 = a01 * a20 - a00 * a21
        c22 = a00 * a11 - a01 * a10
        det = a00 * c00 + a01 * c10 + a02 * c20
        inv_det = 1.0 / det
        b0, b1, b2 = b[:, 0], b[:, 1], b[:, 2]
        x0 = (c00 * b0 + c01 * b1 + c02 * b2) * inv_det
        x1 = (c10 * b0 + c11 * b1 + c12 * b2) * inv_det
        x2 = (c20 * b0 + c21 * b1 + c22 * b2) * inv_det
        return torch.stack([x0, x1, x2], dim=-1), det

    def inverse_warp_torch(
        self, x_euler: torch.Tensor, t: float, n_iters: int = 6
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Find x0 such that x0 + u(x0, t) = x_euler via fast vectorized Newton iteration."""
        x_target = x_euler.to(torch.float32)
        c = torch.tensor(self.curves(np.array([t], dtype=np.float64))[0], dtype=torch.float32, device=x_target.device)
        eye = torch.eye(3, dtype=torch.float32, device=x_target.device)[None, :, :]
        x0 = x_target.clone()
        for _ in range(n_iters):
            v_all, J_all = self._eval_modes_torch(x0, dtype=torch.float32)
            u = torch.einsum("r,rpi->pi", c, v_all)
            J = eye + torch.einsum("r,rpij->pij", c, J_all)
            res = (x0 + u) - x_target
            step, _ = self._solve_3x3(J, res)
            x0 = x0 - step
        _, J_all = self._eval_modes_torch(x0, dtype=torch.float32)
        K = eye + torch.einsum("r,rpij->pij", c, J_all)
        _, detK = self._solve_3x3(K, x0)
        return x0, detK


def voxel_centers_world(
    n_voxel: Tuple[int, int, int],
    d_voxel_mm: np.ndarray,
    off_origin_mm: np.ndarray,
    scene_scale: float,
    device: torch.device,
) -> torch.Tensor:
    """Return voxel centers in normalized world coordinates [Nx, Ny, Nz, 3] float32."""
    nv = [int(v) for v in n_voxel]
    dv_w = np.asarray(d_voxel_mm, dtype=np.float64) * scene_scale
    sv_w = np.asarray(nv, dtype=np.float64) * dv_w
    oo_w = np.asarray(off_origin_mm, dtype=np.float64) * scene_scale
    axes = [
        torch.tensor(
            oo_w[a] - 0.5 * sv_w[a] + (np.arange(nv[a], dtype=np.float64) + 0.5) * dv_w[a],
            dtype=torch.float32,
            device=device,
        )
        for a in range(3)
    ]
    gx, gy, gz = torch.meshgrid(axes[0], axes[1], axes[2], indexing="ij")
    return torch.stack([gx, gy, gz], dim=-1)


def render_clean_projection_raymarch(
    vol_t: torch.Tensor,
    angle: float,
    off_u_mm: float,
    off_v_mm: float,
    n_detector: Tuple[int, int],
    d_detector_mm: np.ndarray,
    dso_mm: float,
    dsd_mm: float,
    n_voxel: Tuple[int, int, int],
    d_voxel_mm: np.ndarray,
    off_origin_mm: np.ndarray,
    scene_scale: float,
    n_samples: int = 160,
) -> np.ndarray:
    """Exact CONTRACT.md section 2.1 & 5.2 ray-marching line integral in dimensionless units."""
    device = vol_t.device
    W, H = int(n_detector[0]), int(n_detector[1])
    du = float(d_detector_mm[0])
    dv = float(d_detector_mm[1])
    dso_w = float(dso_mm) * scene_scale
    sv_w = np.asarray(n_voxel, dtype=np.float64) * np.asarray(d_voxel_mm, dtype=np.float64) * scene_scale
    oo_w = np.asarray(off_origin_mm, dtype=np.float64) * scene_scale
    origin_min_w = oo_w - 0.5 * sv_w

    half_diag = 0.5 * math.sqrt(float(np.sum(sv_w ** 2)))
    s_min = dso_w - (half_diag + 0.05)
    s_max = dso_w + (half_diag + 0.05)
    s_vals = torch.linspace(s_min, s_max, n_samples, dtype=torch.float32, device=device)
    ds_mm = ((s_max - s_min) / float(n_samples - 1)) / scene_scale

    # Source and camera-to-world rotation from angle2pose
    c2w = angle2pose(dso_w, float(angle))
    rot = torch.tensor(c2w[:3, :3], dtype=torch.float32, device=device)
    src = torch.tensor([dso_w * math.cos(angle), dso_w * math.sin(angle), 0.0], dtype=torch.float32, device=device)

    u = (torch.arange(W, dtype=torch.float32, device=device) + 0.5 - 0.5 * W) * du + float(off_u_mm)
    v = (torch.arange(H, dtype=torch.float32, device=device) + 0.5 - 0.5 * H) * dv - float(off_v_mm)
    vv, uu = torch.meshgrid(v, u, indexing="ij")
    zz = torch.full_like(uu, float(dsd_mm))
    rays_cam = torch.stack([uu, vv, zz], dim=-1)  # [H, W, 3]
    rays_cam = rays_cam / torch.linalg.norm(rays_cam, dim=-1, keepdim=True)
    rays_world = torch.matmul(rays_cam, rot.T)  # [H, W, 3]

    # Sample positions [H, W, S, 3]
    pts = src[None, None, None, :] + rays_world[:, :, None, :] * s_vals[None, None, :, None]
    omin = torch.tensor(origin_min_w, dtype=torch.float32, device=device)
    sv = torch.tensor(sv_w, dtype=torch.float32, device=device)
    norm_xyz = 2.0 * (pts - omin[None, None, None, :]) / sv[None, None, None, :] - 1.0
    # grid_sample expects (z, y, x) order for volume [1, 1, Nx, Ny, Nz]
    grid = norm_xyz[..., [2, 1, 0]].unsqueeze(0)  # [1, H, W, S, 3]
    vol_5d = vol_t.to(torch.float32).unsqueeze(0).unsqueeze(0)  # [1, 1, Nx, Ny, Nz]
    sampled = F.grid_sample(vol_5d, grid, mode="bilinear", padding_mode="zeros", align_corners=False)
    proj = sampled[0, 0].sum(dim=-1) * float(ds_mm)
    return proj.detach().cpu().numpy().astype(np.float32)


def heldout_angles_for_scan(
    train_timestamps: np.ndarray,
    train_angles: np.ndarray,
    heldout_times: np.ndarray,
) -> np.ndarray:
    """Exact held-out angle formula per CONTRACT.md section 5.2."""
    ts = np.asarray(train_timestamps, dtype=np.float64)
    ang = np.asarray(train_angles, dtype=np.float64)
    ht = np.asarray(heldout_times, dtype=np.float64)
    is_short = float(ang[-1] - ang[0]) <= 1.5 * math.pi
    A = float(ang[-1] - ang[0]) if is_short else 2.0 * math.pi
    theta_t = np.interp(ht, ts, ang)
    theta0 = float(ang[0])
    return (theta0 + np.mod(theta_t - theta0 + 0.37 * A, A)).astype(np.float64)


def generate_clinical_regime(spec: RegimeSpec, device: torch.device) -> Dict:
    """Synthesize a complete clinical regime: scan .npz dict + exact ground-truth bundle."""
    rng = np.random.RandomState(spec.seed)
    Nt = int(spec.n_views)
    W, H = int(spec.n_detector[0]), int(spec.n_detector[1])
    n_voxel = np.array(spec.n_voxel, dtype=np.int32)
    d_voxel = np.full(3, float(spec.d_voxel), dtype=np.float32)
    s_voxel = n_voxel.astype(np.float64) * d_voxel.astype(np.float64)
    scene_scale = 2.0 / float(np.max(s_voxel))
    n_detector = np.array([W, H], dtype=np.int32)
    d_detector = np.full(2, float(spec.d_detector), dtype=np.float32)
    off_origin = np.array(spec.off_origin, dtype=np.float32)

    # 1. Timestamps strictly increasing in [0, 1] with exact endpoints 0 and 1
    if spec.nonuniform_ts > 0.0:
        dt_base = np.ones(Nt - 1, dtype=np.float64)
        mod = 1.0 + spec.nonuniform_ts * np.sin(np.linspace(0.0, 2.5 * np.pi, Nt - 1) + 0.4)
        jitter = rng.uniform(-0.15 * spec.nonuniform_ts, 0.15 * spec.nonuniform_ts, size=Nt - 1)
        dts = np.clip(dt_base * mod + jitter, 0.35, 2.5)
        ts = np.concatenate([[0.0], np.cumsum(dts)])
        ts = ts / ts[-1]
        ts[0] = 0.0
        ts[-1] = 1.0
    else:
        ts = np.linspace(0.0, 1.0, Nt, dtype=np.float64)

    # 2. Gantry angles (strictly increasing, unwrapped)
    if spec.arc_deg >= 359.5:
        # Full 360 scan, last angle excluded (uniform angular spacing modulated smoothly with time)
        theta0 = float(rng.uniform(0.0, 0.4))
        angles = theta0 + 2.0 * math.pi * (Nt - 1) / float(Nt) * ts
    else:
        theta0 = float(rng.uniform(0.0, 0.5))
        arc_rad = math.radians(spec.arc_deg)
        angles = theta0 + arc_rad * ts

    # 3. Nominal detector offsets (constant per scan so held-out nominal offsets are exact)
    s_det_u = float(W) * float(d_detector[0])
    off_u_nom = float(spec.half_fan_frac) * s_det_u
    off_v_nom = float(rng.uniform(-2.0, 2.0)) if abs(spec.half_fan_frac) > 0 else 0.0
    off_detector = np.zeros((2, Nt), dtype=np.float32)
    off_detector[0, :] = off_u_nom
    off_detector[1, :] = off_v_nom

    # 4. Anatomy & Continuous Diffeomorphic Motion Field
    phantom = SmoothThoraxPhantom(spec.anatomy_variant, spec.seed, spec.n_tumors)
    deform = ContinuousDeformationField(spec, ts)

    centers_grid = voxel_centers_world(spec.n_voxel, d_voxel, off_origin, scene_scale, device)
    flat_centers = centers_grid.reshape(-1, 3)  # [V, 3]
    Nx, Ny, Nz = spec.n_voxel

    # Canonical reference volume
    with torch.no_grad():
        vol0 = phantom.evaluate(flat_centers).reshape(Nx, Ny, Nz)
        # Verify moving ROI and FOV masks per section 5.2
        eval_times = np.array([i / 7.0 for i in range(8)], dtype=np.float64)
        disp_eval_all, jac_eval_all = deform.evaluate_torch(flat_centers, eval_times)
        max_disp_world = torch.linalg.norm(disp_eval_all, dim=-1).max(dim=0).values.reshape(Nx, Ny, Nz)
        fov_mask = (centers_grid[..., 0] ** 2 + centers_grid[..., 1] ** 2) <= (0.82 ** 2)
        mov_mask = fov_mask & (vol0 > 0.002) & (max_disp_world > 0.035)

        # Ground-truth dynamic volumes at the 8 evaluation times
        gt_eval_vols = []
        for t_ev in eval_times:
            x0_ev, detk_ev = deform.inverse_warp_torch(flat_centers, float(t_ev), n_iters=6)
            phi_t = phantom.evaluate(x0_ev.to(torch.float32)) / detk_ev.to(torch.float32)
            gt_eval_vols.append(phi_t.reshape(Nx, Ny, Nz).cpu().numpy().astype(np.float32))
        gt_eval_vols = np.stack(gt_eval_vols, axis=0)  # [8, Nx, Ny, Nz]

        # Extract moving ROI coordinates, GT displacements, GT Jacobian dets
        mov_pts = flat_centers[mov_mask.reshape(-1)].cpu().numpy().astype(np.float32)
        mov_idx = mov_mask.reshape(-1)
        gt_mov_disp = disp_eval_all[:, mov_idx, :].cpu().numpy().astype(np.float32)  # [8, Pmov, 3]
        gt_mov_detk = torch.linalg.det(jac_eval_all[:, mov_idx, :, :]).cpu().numpy().astype(np.float32)  # [8, Pmov]

        # Tumor landmarks GT displacements
        tumor_pts_t = torch.tensor(phantom.tumor_centers, dtype=torch.float32, device=device)
        gt_tumor_disp, _ = deform.evaluate_torch(tumor_pts_t, eval_times)
        gt_tumor_disp = gt_tumor_disp.cpu().numpy().astype(np.float32)  # [8, M_tum, 3]

    # 5. Actual panel shifts d_k (mm), optical gauge, flux monitor, soft, scatter, retain
    t_norm = ts
    d_true = np.zeros((Nt, 2), dtype=np.float64)
    d_true[:, 0] = spec.shift_amp_mm * (
        0.65 * np.sin(2.0 * np.pi * 1.1 * t_norm + 0.3)
        + 0.35 * np.cos(2.0 * np.pi * 2.3 * t_norm + 0.8)
    )
    d_true[:, 1] = (0.75 * spec.shift_amp_mm) * (
        0.60 * np.cos(2.0 * np.pi * 0.9 * t_norm + 0.5)
        + 0.40 * np.sin(2.0 * np.pi * 1.9 * t_norm + 1.1)
    )
    # Add one mechanical flex step mid-scan
    step_k = Nt // 2
    d_true[step_k:, 0] += float(rng.uniform(-2.2, 2.2))
    d_true[step_k:, 1] += float(rng.uniform(-1.8, 1.8))
    d_true = np.clip(d_true, -12.0, 12.0)

    # Optical gauge [Nt, 8]: d_k . (cos(j*pi/8), sin(j*pi/8)) + N(0, 0.22^2) + up to 1 outlier
    j_idx = np.arange(8, dtype=np.float64)
    gauge_basis = np.stack([np.cos(j_idx * math.pi / 8.0), np.sin(j_idx * math.pi / 8.0)], axis=-1)  # [8, 2]
    gauge = d_true @ gauge_basis.T + rng.normal(0.0, 0.22, size=(Nt, 8))
    for k in range(Nt):
        if rng.rand() < 0.75:
            ch = int(rng.randint(0, 8))
            sign = 1.0 if rng.rand() < 0.5 else -1.0
            gauge[k, ch] += sign * float(rng.uniform(3.5, 11.0))

    # Flux gain g_k and 7-channel monitor [Nt, 7]
    if spec.gain_profile == "jump":
        g_true = 1.0 + 0.06 * np.sin(2.0 * np.pi * 0.8 * t_norm + 0.2)
        g_true[Nt // 3 :] *= float(rng.uniform(0.86, 0.93))
        g_true[2 * Nt // 3 :] *= float(rng.uniform(1.10, 1.20))
    else:
        g_true = 1.0 + 0.09 * np.sin(2.0 * np.pi * 1.1 * t_norm + 0.5) - 0.06 * (t_norm - 0.5)
    g_true = np.clip(g_true, 0.78, 1.26)

    monitor = g_true[:, None] + rng.normal(0.0, 0.003, size=(Nt, 7))
    for k in range(Nt):
        if rng.rand() < 0.75:
            ch = int(rng.randint(0, 7))
            sign = 1.0 if rng.rand() < 0.5 else -1.0
            monitor[k, ch] += sign * float(rng.uniform(0.06, 0.24))

    # Soft spectral fraction and scatter coefficient varying per view
    s_lo, s_hi = spec.soft_range
    sc_lo, sc_hi = spec.scatter_range
    soft = (0.5 * (s_lo + s_hi) + 0.5 * (s_hi - s_lo) * np.sin(2.0 * np.pi * 0.85 * t_norm + 0.3)).astype(np.float64)
    scatter = (0.5 * (sc_lo + sc_hi) + 0.5 * (sc_hi - sc_lo) * np.cos(2.0 * np.pi * 0.70 * t_norm + 0.6)).astype(np.float64)

    # Inter-exposure retention [Nt, 2]
    mix = np.array(spec.mix, dtype=np.float64)
    retain = np.zeros((Nt, 2), dtype=np.float64)
    retain[:, 0] = np.clip(0.84 + 0.06 * np.sin(2.0 * np.pi * 1.2 * t_norm), 0.70, 0.94)
    retain[:, 1] = np.clip(0.55 + 0.10 * np.cos(2.0 * np.pi * 0.9 * t_norm), 0.35, 0.75)
    if spec.retain_profile in ("resets", "resets_and_holds"):
        for rk in (0, Nt // 4, Nt // 2, 3 * Nt // 4):
            if rk < Nt:
                retain[rk, 0] = 0.0
                if rk % 2 == 0:
                    retain[rk, 1] = 0.0
    if spec.retain_profile in ("holds", "resets_and_holds"):
        for hk in (0, Nt // 5, 2 * Nt // 5, 4 * Nt // 5):
            if hk < Nt:
                retain[hk, 1] = 1.0
                if hk == 0:
                    retain[hk, 0] = 1.0

    # 6. Clean training projections P_actual[Nt, H, W] and held-out clean projections [6, H, W]
    clean_train_projs = np.empty((Nt, H, W), dtype=np.float32)
    with torch.no_grad():
        for k in range(Nt):
            x0_k, detk_k = deform.inverse_warp_torch(flat_centers, float(ts[k]), n_iters=6)
            vol_k = (phantom.evaluate(x0_k.to(torch.float32)) / detk_k.to(torch.float32)).reshape(Nx, Ny, Nz)
            clean_train_projs[k] = render_clean_projection_raymarch(
                vol_k,
                float(angles[k]),
                float(off_detector[0, k] + d_true[k, 0]),
                float(off_detector[1, k] + d_true[k, 1]),
                spec.n_detector,
                d_detector,
                spec.dso,
                spec.dsd,
                spec.n_voxel,
                d_voxel,
                off_origin,
                scene_scale,
                n_samples=160,
            )

        heldout_times = np.array([0.09, 0.24, 0.41, 0.58, 0.75, 0.91], dtype=np.float64)
        heldout_angles = heldout_angles_for_scan(ts, angles, heldout_times)
        heldout_clean = np.empty((len(heldout_times), H, W), dtype=np.float32)
        for j, (tj, aj) in enumerate(zip(heldout_times, heldout_angles)):
            x0_h, detk_h = deform.inverse_warp_torch(flat_centers, float(tj), n_iters=6)
            vol_h = (phantom.evaluate(x0_h.to(torch.float32)) / detk_h.to(torch.float32)).reshape(Nx, Ny, Nz)
            heldout_clean[j] = render_clean_projection_raymarch(
                vol_h,
                float(aj),
                float(off_u_nom),
                float(off_v_nom),
                spec.n_detector,
                d_detector,
                spec.dso,
                spec.dsd,
                spec.n_voxel,
                d_voxel,
                off_origin,
                scene_scale,
                n_samples=160,
            )

    # 7. Exact section 4.1 flat-panel acquisition recurrence
    I0 = float(spec.i0)
    sigma_e = float(spec.sigma_e)
    A = np.zeros((H, W), dtype=np.float64)
    H_lag = np.zeros((2, H, W), dtype=np.float64)
    raw_projections = np.empty((Nt, H, W), dtype=np.float32)

    # Persistent bad pixels + intermittent single-pixel readout stripes
    invalid = np.zeros((Nt, H, W), dtype=bool)
    persistent = rng.rand(H, W) < float(spec.defect_frac)
    # Keep a 1-pixel ring not completely solid-bad, though defects can occur anywhere
    invalid[:] = persistent[None, :, :]
    for s_idx in range(spec.n_stripes):
        # Intermittent stripe across ~25% of views
        stripe_views = rng.choice(Nt, size=max(3, Nt // 4), replace=False)
        if s_idx % 2 == 0:
            col = int(rng.randint(6, W - 6))
            invalid[stripe_views, :, col] = True
        else:
            row = int(rng.randint(6, H - 6))
            invalid[stripe_views, row, :] = True

    for k in range(Nt):
        Pk = clean_train_projs[k].astype(np.float64)
        fk = float(soft[k])
        sk = float(scatter[k])
        gk = float(g_true[k])
        rk = retain[k]

        Tk = fk * np.exp(-1.31 * Pk) + (1.0 - fk) * np.exp(-0.79 * Pk)
        Fk = gk * (Tk + sk * apply_G_2d(1.0 - Tk))
        lam = np.maximum(I0 * Fk, 0.0)
        Xk = rng.poisson(lam).astype(np.float64) / I0

        A_col_mean = np.mean(A, axis=0, keepdims=True)  # [1, W] broadcasts to [H, W]
        Lk = 0.65 * A + 0.35 * A_col_mean
        eta_k = 1.0 / (1.0 + (0.14 + 0.18 * fk) * Lk)
        Qk = (eta_k * Xk) / (1.0 + 0.095 * Xk)
        Sk = 0.84 * Qk + 0.16 * apply_G_2d(Qk)
        A = 0.92 * A + 0.08 * Xk

        H_lag[0] = rk[0] * H_lag[0] + (1.0 - rk[0]) * Sk
        H_lag[1] = rk[1] * H_lag[1] + (1.0 - rk[1]) * Sk
        eps_k = rng.normal(0.0, sigma_e / I0, size=(H, W))
        Yk = (1.0 - mix[0] - mix[1]) * Sk + mix[0] * H_lag[0] + mix[1] * H_lag[1] + eps_k

        proj_k = -np.log(np.maximum(Yk, 1.0 / I0))
        # Corrupt flagged sites ONLY AFTER readout & state updates
        inv_k = invalid[k]
        if np.any(inv_k):
            n_bad = int(np.sum(inv_k))
            corrupt_vals = np.where(
                rng.rand(n_bad) < 0.5,
                rng.uniform(-1.8, -0.1, size=n_bad),
                rng.uniform(4.0, 9.0, size=n_bad),
            )
            proj_k = proj_k.copy()
            proj_k[inv_k] = corrupt_vals
        raw_projections[k] = proj_k.astype(np.float32)

    # 8. Exact section 4.0 alternating-arm single-view feature tracking telemetry
    # Select M canonical tag points via spatial-stratified sampling across the moving torso
    # (covering interior and outer moving tissue, strictly distinct from tumor landmarks)
    M = int(spec.n_tags)
    cand_pts = flat_centers[(fov_mask & (vol0 > 0.0015)).reshape(-1)].cpu().numpy().astype(np.float32)
    keep = np.ones(len(cand_pts), dtype=bool)
    for tc in phantom.tumor_centers:
        dists = np.linalg.norm(cand_pts - tc[None, :], axis=-1)
        keep &= dists >= 0.07
    cand_pts = cand_pts[keep]
    # Stratified cell sampling on a 6x6x7 spatial grid so every moving sub-region has tags
    n_bx, n_by, n_bz = 6, 6, 7
    bx = np.clip(((cand_pts[:, 0] + 0.85) / 1.70 * n_bx).astype(np.int64), 0, n_bx - 1)
    by = np.clip(((cand_pts[:, 1] + 0.85) / 1.70 * n_by).astype(np.int64), 0, n_by - 1)
    bz = np.clip(((cand_pts[:, 2] + 0.90) / 1.80 * n_bz).astype(np.int64), 0, n_bz - 1)
    cell_id = (bx * n_by + by) * n_bz + bz
    chosen = []
    uniq_cells = np.unique(cell_id)
    rng.shuffle(uniq_cells)
    for cid in uniq_cells:
        idxs = np.where(cell_id == cid)[0]
        chosen.append(int(idxs[rng.randint(0, len(idxs))]))
        if len(chosen) >= M:
            break
    if len(chosen) < M:
        used = set(chosen)
        rem = [i for i in rng.permutation(len(cand_pts)) if int(i) not in used]
        chosen.extend(int(i) for i in rem[: M - len(chosen)])
    tag_pts = cand_pts[chosen[:M]].astype(np.float32)  # [M, 3]
    M_actual = tag_pts.shape[0]

    with torch.no_grad():
        tag_pts_t = torch.tensor(tag_pts, dtype=torch.float32, device=device)
        tag_disp_all, _ = deform.evaluate_torch(tag_pts_t, ts)  # [Nt, M, 3]
        tag_pos_all = (tag_pts_t[None, :, :].to(torch.float64) + tag_disp_all).cpu().numpy()  # [Nt, M, 3]

    dso_w = float(spec.dso) * scene_scale
    dsd_mm = float(spec.dsd)
    half_w_mm = 0.5 * float(W) * float(d_detector[0])
    half_h_mm = 0.5 * float(H) * float(d_detector[1])

    tag_uv = np.zeros((Nt, M_actual, 2), dtype=np.float32)
    tag_valid = np.zeros((Nt, M_actual), dtype=bool)
    for k in range(Nt):
        if k % 3 == 0:
            arm_angle = float(angles[k]) + 0.5 * math.pi
            ou, ov = 0.0, 0.0
        else:
            arm_angle = float(angles[k])
            ou = float(off_detector[0, k] + d_true[k, 0])
            ov = float(off_detector[1, k] + d_true[k, 1])
        w2c = np.linalg.inv(angle2pose(dso_w, arm_angle))
        pts_cam = tag_pos_all[k] @ w2c[:3, :3].T + w2c[:3, 3][None, :]  # [M, 3]
        X, Y, Z = pts_cam[:, 0], pts_cam[:, 1], pts_cam[:, 2]
        qu = dsd_mm * (X / Z) - ou
        qv = dsd_mm * (Y / Z) + ov
        vis = (Z > 0.0) & (np.abs(qu) < half_w_mm) & (np.abs(qv) < half_h_mm)
        drop = rng.rand(M_actual) < 0.12
        valid_k = vis & (~drop)
        if np.any(valid_k):
            idx_v = np.where(valid_k)[0]
            nv_k = len(idx_v)
            noise = rng.normal(0.0, 0.48, size=(nv_k, 2))
            outliers = rng.rand(nv_k) < 0.025
            if np.any(outliers):
                noise[outliers] += rng.normal(0.0, 8.0, size=(int(np.sum(outliers)), 2))
            tag_uv[k, idx_v, 0] = (qu[idx_v] + noise[:, 0]).astype(np.float32)
            tag_uv[k, idx_v, 1] = (qv[idx_v] + noise[:, 1]).astype(np.float32)
            tag_valid[k, idx_v] = True

    scan_dict = {
        "projections": raw_projections,
        "angles": angles.astype(np.float32),
        "timestamps": ts.astype(np.float32),
        "DSD": np.float32(spec.dsd),
        "DSO": np.float32(spec.dso),
        "nVoxel": n_voxel,
        "dVoxel": d_voxel,
        "nDetector": n_detector,
        "dDetector": d_detector,
        "offOrigin": off_origin,
        "offDetector": off_detector,
        "mode": np.array("cone"),
        "invalid": invalid,
        "gauge": gauge.astype(np.float32),
        "monitor": monitor.astype(np.float32),
        "soft": soft.astype(np.float32),
        "scatter": scatter.astype(np.float32),
        "mix": mix.astype(np.float32),
        "retain": retain.astype(np.float32),
        "tag_uv": tag_uv,
        "tag_valid": tag_valid,
    }

    gt_dict = {
        "spec": spec,
        "scene_scale": scene_scale,
        "clean_train_projs": clean_train_projs,
        "true_shift": d_true.astype(np.float32),
        "true_gain": g_true.astype(np.float32),
        "eval_times": eval_times.astype(np.float32),
        "gt_eval_vols": gt_eval_vols,
        "fov_mask": fov_mask.cpu().numpy(),
        "mov_mask": mov_mask.cpu().numpy(),
        "mov_pts": mov_pts,
        "gt_mov_disp": gt_mov_disp,
        "gt_mov_detk": gt_mov_detk,
        "tumor_centers": phantom.tumor_centers,
        "gt_tumor_disp": gt_tumor_disp,
        "heldout_times": heldout_times.astype(np.float32),
        "heldout_angles": heldout_angles.astype(np.float32),
        "heldout_off_detector": np.array([off_u_nom, off_v_nom], dtype=np.float32),
        "heldout_clean": heldout_clean,
        "limits": compute_protocol_limits(
            off_detector, n_detector, d_detector, angles, mix, Nt
        ),
    }
    return {"scan": scan_dict, "gt": gt_dict}
