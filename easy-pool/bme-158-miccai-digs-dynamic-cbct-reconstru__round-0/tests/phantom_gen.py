"""Independent 4D Thoracic/Upper-Abdominal CBCT Phantom & 12-Regime Clinical Workload Generator.

Generates physically authentic, strictly diffeomorphic 3D+t dynamic cone-beam CT scans
with exact analytical ground-truth volumes, DVFs, spatial Jacobians, tumor trajectories,
and held-out clean cone-beam projections strictly adhering to CONTRACT.md.
"""
import math
from dataclasses import dataclass, field
from typing import Dict, List, Tuple
import numpy as np
import torch

from cbct4d.dataset.dataset_readers import angle2pose
from cbct4d.utils.graphics_utils import getWorld2View2, getProjectionMatrix


def _smooth_step(val: torch.Tensor, sharpness: float = 18.0) -> torch.Tensor:
    """Smooth indicator ~1 for val < 0 and ~0 for val > 0."""
    return torch.sigmoid(-sharpness * val)


@dataclass
class RegimeSpec:
    name: str
    family: str
    seed: int
    n_voxel: Tuple[int, int, int] = (48, 48, 48)
    s_voxel_mm: float = 224.0
    n_detector: Tuple[int, int] = (48, 48)
    s_detector_mm: Tuple[float, float] = (280.0, 280.0)
    dsd_mm: float = 1536.0
    dso_mm: float = 1000.0
    n_views: int = 56
    arc_deg: float = 360.0
    off_u_frac: float = 0.0        # fraction of s_detector_mm[0]
    off_v_jitter_mm: float = 0.0
    nonuniform_ts: bool = False
    motion_kind: str = "amp_mod_drift"
    resp_amp_world: float = 0.13   # ~14.5 mm at s_voxel=224
    ap_amp_world: float = 0.045
    lat_amp_world: float = 0.032
    compress_gain: float = 1.0
    shear_gain: float = 1.0
    cardiac_amp_world: float = 0.0
    n_tumors: int = 1
    i0_photons: float = 25000.0
    elec_sigma: float = 8.0
    defect_pixel_frac: float = 0.0
    n_defect_stripes: int = 0


# 12 Distinct Non-Stationary Clinical Dynamic CBCT Regimes across 6 Adversarial Clinical Families
REGIME_SPECS: List[RegimeSpec] = [
    # Family: irregular_respiratory
    RegimeSpec(
        name="R01_amp_mod_drift",
        family="irregular_respiratory",
        seed=101,
        n_views=56,
        motion_kind="amp_mod_drift",
        resp_amp_world=0.145,
        ap_amp_world=0.060,
        lat_amp_world=0.044,
        n_tumors=1,
        i0_photons=28000.0,
    ),
    RegimeSpec(
        name="R02_hysteresis_out_of_phase",
        family="irregular_respiratory",
        seed=102,
        s_voxel_mm=232.0,
        n_views=56,
        motion_kind="hysteresis",
        resp_amp_world=0.145,
        ap_amp_world=0.072,
        lat_amp_world=0.052,
        n_tumors=2,
        i0_photons=24000.0,
    ),
    # Family: transients_and_multimode
    RegimeSpec(
        name="R03_deep_inhale_transient",
        family="transients_and_multimode",
        seed=103,
        n_views=60,
        motion_kind="deep_transient",
        resp_amp_world=0.145,
        ap_amp_world=0.064,
        lat_amp_world=0.046,
        n_tumors=1,
        i0_photons=26000.0,
    ),
    RegimeSpec(
        name="R04_cardiac_respiratory_3mode",
        family="transients_and_multimode",
        seed=104,
        s_voxel_mm=236.0,
        n_views=64,
        motion_kind="three_mode_cardiac",
        resp_amp_world=0.140,
        ap_amp_world=0.062,
        lat_amp_world=0.046,
        cardiac_amp_world=0.072,
        n_tumors=2,
        i0_photons=28000.0,
    ),
    # Family: biomech_shear_compression
    RegimeSpec(
        name="R05_strong_lung_compression",
        family="biomech_shear_compression",
        seed=105,
        n_views=56,
        motion_kind="strong_compression",
        resp_amp_world=0.160,
        ap_amp_world=0.068,
        lat_amp_world=0.058,
        compress_gain=1.35,
        shear_gain=1.15,
        n_tumors=2,
        i0_photons=26000.0,
    ),
    RegimeSpec(
        name="R06_diaphragm_shear_sliding",
        family="biomech_shear_compression",
        seed=106,
        s_voxel_mm=228.0,
        n_views=56,
        motion_kind="shear_sliding",
        resp_amp_world=0.160,
        ap_amp_world=0.064,
        lat_amp_world=0.046,
        compress_gain=1.15,
        shear_gain=1.45,
        n_tumors=2,
        i0_photons=24000.0,
    ),
    # Family: geometry_halffan_shortscan
    RegimeSpec(
        name="R07_displaced_halffan",
        family="geometry_halffan_shortscan",
        seed=107,
        n_detector=(52, 48),
        s_detector_mm=(256.0, 280.0),
        n_views=60,
        arc_deg=360.0,
        off_u_frac=0.35,
        off_v_jitter_mm=3.5,
        motion_kind="hysteresis",
        resp_amp_world=0.140,
        ap_amp_world=0.065,
        lat_amp_world=0.048,
        n_tumors=2,
        i0_photons=26000.0,
    ),
    RegimeSpec(
        name="R08_shortscan_limited_arc",
        family="geometry_halffan_shortscan",
        seed=108,
        n_views=52,
        arc_deg=240.0,
        off_u_frac=0.0,
        motion_kind="amp_mod_drift",
        resp_amp_world=0.140,
        ap_amp_world=0.058,
        lat_amp_world=0.044,
        n_tumors=1,
        i0_photons=26000.0,
    ),
    # Family: sparse_nonuniform_acquisition
    RegimeSpec(
        name="R09_sparse_42views",
        family="sparse_nonuniform_acquisition",
        seed=109,
        n_views=42,
        arc_deg=360.0,
        motion_kind="hysteresis",
        resp_amp_world=0.140,
        ap_amp_world=0.060,
        lat_amp_world=0.045,
        n_tumors=1,
        i0_photons=28000.0,
    ),
    RegimeSpec(
        name="R10_nonuniform_timestamps_halffan",
        family="sparse_nonuniform_acquisition",
        seed=110,
        s_voxel_mm=230.0,
        n_detector=(52, 48),
        s_detector_mm=(264.0, 280.0),
        n_views=54,
        arc_deg=360.0,
        off_u_frac=-0.30,
        off_v_jitter_mm=2.5,
        nonuniform_ts=True,
        motion_kind="amp_mod_drift",
        resp_amp_world=0.145,
        ap_amp_world=0.062,
        lat_amp_world=0.046,
        n_tumors=2,
        i0_photons=25000.0,
    ),
    # Family: lowdose_defective_detector
    RegimeSpec(
        name="R11_lowdose_quantum_noise",
        family="lowdose_defective_detector",
        seed=111,
        n_views=58,
        motion_kind="hysteresis",
        resp_amp_world=0.140,
        ap_amp_world=0.062,
        lat_amp_world=0.046,
        n_tumors=1,
        i0_photons=7000.0,
        elec_sigma=16.0,
        defect_pixel_frac=0.015,
        n_defect_stripes=0,
    ),
    RegimeSpec(
        name="R12_defective_stripes_combined",
        family="lowdose_defective_detector",
        seed=112,
        s_voxel_mm=228.0,
        n_detector=(52, 48),
        s_detector_mm=(264.0, 280.0),
        n_views=58,
        arc_deg=360.0,
        off_u_frac=0.28,
        nonuniform_ts=True,
        motion_kind="deep_transient",
        resp_amp_world=0.145,
        ap_amp_world=0.064,
        lat_amp_world=0.046,
        n_tumors=2,
        i0_photons=9500.0,
        elec_sigma=14.0,
        defect_pixel_frac=0.012,
        n_defect_stripes=2,
    ),
]


class ThoracicAnatomy:
    """Continuous 3D thoracic/upper-abdominal linear attenuation field mu(x0) in mm^-1.

    World coordinate frame: x in [-1, 1] (left-right), y in [-1, 1] (anterior +y / posterior -y),
    z in [-1, 1] (superior +z / inferior -z).
    """

    def __init__(self, seed: int, n_tumors: int = 1):
        rng = np.random.RandomState(seed)
        self.torso_rx = float(rng.uniform(0.68, 0.74))
        self.torso_ry = float(rng.uniform(0.51, 0.56))
        self.mu_soft = float(rng.uniform(0.0155, 0.0168))
        self.mu_bone = float(rng.uniform(0.030, 0.034))
        self.mu_lung = float(rng.uniform(0.0036, 0.0044))
        self.mu_heart = float(rng.uniform(0.0185, 0.0200))
        self.mu_liver = float(rng.uniform(0.0185, 0.0200))
        self.mu_vessel = float(rng.uniform(0.0145, 0.0162))
        self.mu_tumor = float(rng.uniform(0.0185, 0.0210))

        # Diaphragm dome height offset
        self.diaph_z0 = float(rng.uniform(-0.24, -0.14))
        self.heart_center = (
            float(rng.uniform(0.08, 0.14)),
            float(rng.uniform(0.06, 0.12)),
            float(rng.uniform(-0.04, 0.04)),
        )
        self.heart_radii = (
            float(rng.uniform(0.18, 0.21)),
            float(rng.uniform(0.17, 0.20)),
            float(rng.uniform(0.22, 0.26)),
        )

        # 1 or 2 pulmonary tumors inside mid/lower lung lobes (well inside lung air for crisp tracking)
        tumors = []
        # Tumor 1: right lower/mid lung lobe (x < 0)
        t1 = (
            float(rng.uniform(-0.34, -0.22)),
            float(rng.uniform(-0.06, 0.12)),
            float(rng.uniform(-0.06, 0.12)),
            float(rng.uniform(0.088, 0.105)),
        )
        tumors.append(t1)
        if n_tumors >= 2:
            # Tumor 2: left lower/mid paracardiac-lateral lung lobe (x > 0)
            t2 = (
                float(rng.uniform(0.24, 0.36)),
                float(rng.uniform(-0.08, 0.10)),
                float(rng.uniform(-0.02, 0.18)),
                float(rng.uniform(0.082, 0.098)),
            )
            tumors.append(t2)
        self.tumors = tumors  # list of (cx, cy, cz, r)
        self.tumor_centers = np.array([[t[0], t[1], t[2]] for t in tumors], dtype=np.float32)

        # Rib z-levels
        self.rib_zs = np.linspace(-0.55, 0.65, 7).tolist()

        # Pulmonary vessel segments: (p0, p1, radius)
        self.vessels = [
            ((-0.12, 0.00, 0.18), (-0.42, 0.08, -0.04), 0.036),
            ((-0.12, 0.00, 0.18), (-0.38, -0.14, 0.36), 0.032),
            ((0.14, -0.02, 0.22), (0.44, 0.06, 0.02), 0.036),
            ((0.14, -0.02, 0.22), (0.38, -0.12, 0.42), 0.032),
        ]

    @torch.no_grad()
    def eval_torch(self, pts: torch.Tensor) -> torch.Tensor:
        """Evaluate reference linear attenuation mu(x0) in mm^-1 at pts [..., 3]."""
        x = pts[..., 0]
        y = pts[..., 1]
        z = pts[..., 2]

        # Keep anatomy smoothly inside the cone-beam detector's observable axial frustum (|z| <= 0.78)
        # so zero unobservable tissue sits outside the cone-beam vertical FOV.
        in_box = (
            (x.abs() <= 1.0) & (y.abs() <= 1.0) & (z.abs() <= 1.0)
        ).to(pts.dtype)
        z_fov_taper = _smooth_step(z.abs() - 0.78, sharpness=24.0)

        # 1. Torso soft-tissue body envelope
        r_torso = torch.sqrt((x / self.torso_rx) ** 2 + (y / self.torso_ry) ** 2 + 1e-8)
        w_torso = _smooth_step(r_torso - 1.0, sharpness=22.0) * z_fov_taper
        mu = w_torso * self.mu_soft

        # 2. Curved diaphragm dome: z_diaph(x, y) is slightly higher on right (x < 0, liver) than left
        z_diaph = (
            self.diaph_z0
            + 0.06 * torch.tanh(-3.0 * x)
            - 0.24 * ((x / 0.60) ** 2 + (y / 0.46) ** 2)
        )

        # 3. Left & right lungs above diaphragm dome
        # Right lung (x < 0) and Left lung (x > 0), indented medially for spine/heart
        rl_d = torch.sqrt(
            ((x + 0.30) / 0.27) ** 2 + ((y - 0.01) / 0.33) ** 2 + ((z - 0.22) / 0.64) ** 2 + 1e-8
        )
        ll_d = torch.sqrt(
            ((x - 0.30) / 0.26) ** 2 + ((y - 0.00) / 0.32) ** 2 + ((z - 0.24) / 0.62) ** 2 + 1e-8
        )
        w_above_diaph = _smooth_step(z_diaph - z, sharpness=26.0)
        w_lung = torch.clamp(
            _smooth_step(rl_d - 1.0, sharpness=22.0) + _smooth_step(ll_d - 1.0, sharpness=22.0),
            0.0,
            1.0,
        ) * w_above_diaph * w_torso
        mu = mu * (1.0 - w_lung) + self.mu_lung * w_lung

        # 4. Liver dome below diaphragm (predominantly right/anterior upper abdomen)
        liv_d = torch.sqrt(
            ((x + 0.16) / 0.42) ** 2 + ((y - 0.05) / 0.34) ** 2 + ((z - (self.diaph_z0 - 0.28)) / 0.38) ** 2 + 1e-8
        )
        w_liver = _smooth_step(liv_d - 1.0, sharpness=22.0) * (1.0 - w_above_diaph) * w_torso
        mu = mu * (1.0 - w_liver) + self.mu_liver * w_liver

        # 5. Heart / mediastinum (tilted ellipsoid)
        hx, hy, hz = self.heart_center
        hrx, hry, hrz = self.heart_radii
        h_d = torch.sqrt(((x - hx) / hrx) ** 2 + ((y - hy) / hry) ** 2 + ((z - hz) / hrz) ** 2 + 1e-8)
        w_heart = _smooth_step(h_d - 1.0, sharpness=22.0) * w_torso
        mu = mu * (1.0 - w_heart) + self.mu_heart * w_heart

        # 6. Trachea / upper airway (superior midline)
        tr_r = torch.sqrt((x / 0.055) ** 2 + ((y + 0.04) / 0.055) ** 2 + 1e-8)
        w_trach = _smooth_step(tr_r - 1.0, sharpness=28.0) * _smooth_step(0.28 - z, sharpness=20.0)
        mu = mu * (1.0 - w_trach) + 0.0008 * w_trach

        # 7. Pulmonary vascular trees inside lungs
        w_ves = torch.zeros_like(mu)
        for p0, p1, rad in self.vessels:
            p0t = torch.tensor(p0, device=pts.device, dtype=pts.dtype)
            p1t = torch.tensor(p1, device=pts.device, dtype=pts.dtype)
            seg = p1t - p0t
            seg_len2 = (seg * seg).sum().clamp_min(1e-8)
            proj = torch.clamp(((pts - p0t) * seg).sum(dim=-1) / seg_len2, 0.0, 1.0)
            closest = p0t + proj.unsqueeze(-1) * seg
            dist = torch.linalg.norm(pts - closest, dim=-1)
            w_ves = torch.maximum(w_ves, _smooth_step((dist - rad) / rad, sharpness=8.0))
        w_ves = w_ves * w_lung * (1.0 - w_heart)
        mu = mu * (1.0 - w_ves) + self.mu_vessel * w_ves

        # 8. Spine (posterior vertebral body + posterior spinous process — bone)
        sp_d = torch.sqrt((x / 0.115) ** 2 + ((y + 0.31) / 0.105) ** 2 + 1e-8)
        sp_proc = torch.sqrt((x / 0.045) ** 2 + ((y + 0.43) / 0.075) ** 2 + 1e-8)
        w_spine = torch.maximum(
            _smooth_step(sp_d - 1.0, sharpness=26.0),
            _smooth_step(sp_proc - 1.0, sharpness=26.0),
        ) * w_torso
        mu = mu * (1.0 - w_spine) + self.mu_bone * w_spine

        # 9. Sternum (anterior midline bone)
        st_d = torch.sqrt((x / 0.085) ** 2 + ((y - 0.44) / 0.042) ** 2 + ((z - 0.12) / 0.48) ** 2 + 1e-8)
        w_sternum = _smooth_step(st_d - 1.0, sharpness=24.0) * w_torso
        mu = mu * (1.0 - w_sternum) + (0.88 * self.mu_bone) * w_sternum

        # 10. Ribs (curved bony shell arcs along chest wall)
        rib_ring = torch.exp(-((r_torso - 0.90) / 0.045) ** 2)
        rib_mask_xy = rib_ring * _smooth_step(0.10 - x.abs(), sharpness=24.0) * z_fov_taper
        w_rib = torch.zeros_like(mu)
        for rz in self.rib_zs:
            # Slight downward anterior slope of ribs
            z_curve = rz - 0.06 * y
            w_rib = torch.maximum(w_rib, torch.exp(-((z - z_curve) / 0.036) ** 2))
        w_rib = torch.clamp(w_rib * rib_mask_xy, 0.0, 1.0)
        mu = mu * (1.0 - 0.85 * w_rib) + (0.90 * self.mu_bone) * (0.85 * w_rib)

        # 11. Moving pulmonary nodules / tumors
        for cx, cy, cz, rad in self.tumors:
            td = torch.sqrt((x - cx) ** 2 + (y - cy) ** 2 + (z - cz) ** 2 + 1e-8) / rad
            w_tum = _smooth_step(td - 1.0, sharpness=16.0)
            mu = mu * (1.0 - w_tum) + self.mu_tumor * w_tum

        return mu * in_box


class ContinuousDeformationField:
    """Smooth, strictly diffeomorphic, zero-temporal-mean Lagrangian 3D+t deformation field.

    u(x0, t) = sum_{r=0}^{R-1} v_r(x0) * w_r_centered(t)
    K(x0, t) = I + sum_{r=0}^{R-1} grad_{x0} v_r(x0) * w_r_centered(t)
    """

    def __init__(self, spec: RegimeSpec, train_timestamps: np.ndarray, heart_center: Tuple[float, float, float]):
        self.spec = spec
        self.train_ts = np.asarray(train_timestamps, dtype=np.float64)
        self.heart_center = heart_center
        self.rng = np.random.RandomState(spec.seed + 500)
        self.phase0 = float(self.rng.uniform(0.0, 2.0 * math.pi))
        self.n_cycles = float(self.rng.uniform(1.65, 2.35))
        self.transient_t0 = float(self.rng.uniform(0.32, 0.68))

        # Precompute exact training temporal means of raw basis functions for strict zero-mean gauge
        raw_tr = self._raw_temporal_modes_np(self.train_ts)  # [Nt, R]
        self.mode_means = raw_tr.mean(axis=0)  # [R]

    def _raw_temporal_modes_np(self, t: np.ndarray) -> np.ndarray:
        """Compute raw uncentered temporal mode curves [T, R] for t in [0, 1]."""
        t = np.asarray(t, dtype=np.float64).reshape(-1)
        ph = 2.0 * math.pi * self.n_cycles * t + self.phase0
        kind = self.spec.motion_kind

        if kind == "amp_mod_drift":
            env = 0.72 + 0.42 * np.sin(math.pi * t + 0.35)
            w0 = env * np.sin(ph) + 0.22 * (t - 0.5) + 0.14 * np.sin(2.0 * ph - 0.4)
            w1 = 0.55 * env * np.cos(ph + 0.3) - 0.18 * (t - 0.5)
            return np.stack([w0, w1], axis=-1)

        if kind == "hysteresis":
            env = 0.80 + 0.30 * np.cos(1.3 * math.pi * t - 0.4)
            w0 = env * np.sin(ph) + 0.16 * np.sin(2.0 * ph)
            # 90-degree phase-shifted hysteresis mode + low-frequency wander
            w1 = env * np.cos(ph) + 0.20 * np.sin(math.pi * t)
            return np.stack([w0, w1], axis=-1)

        if kind == "deep_transient":
            # Irregular breathing + strong non-periodic deep inhale/exhale transient surge
            env = 0.85 + 0.30 * np.sin(1.4 * math.pi * t + 0.4)
            t_pk1 = 3.0 / 7.0
            t_pk2 = 5.0 / 7.0
            # Align transient sign with local breath phase so it genuinely creates a deep inhale/exhale surge
            s1 = 1.0 if math.sin(2.0 * math.pi * self.n_cycles * t_pk1 + self.phase0) >= 0 else -1.0
            bump = s1 * 0.72 * np.exp(-0.5 * ((t - t_pk1) / 0.095) ** 2)
            bump2 = -s1 * 0.55 * np.exp(-0.5 * ((t - t_pk2) / 0.095) ** 2)
            w0 = 0.90 * env * np.sin(ph) + bump + bump2
            w1 = 0.75 * env * np.cos(ph + 0.4) + 0.45 * bump
            return np.stack([w0, w1], axis=-1)

        if kind == "three_mode_cardiac":
            env = 0.80 + 0.28 * np.sin(1.2 * math.pi * t + 0.2)
            w0 = env * np.sin(ph) + 0.15 * (t - 0.5)
            # Mode 1: bilateral phase-lagged respiratory/hysteresis mode
            w1 = 0.75 * env * np.cos(ph - 0.25)
            # Mode 2: higher-frequency cardiac cycle (~4.2-4.8 beats over scan)
            c_ph = 2.0 * math.pi * 4.5 * t + 0.7
            w2 = 0.85 * np.sin(c_ph) + 0.28 * np.sin(2.0 * c_ph + 0.5)
            return np.stack([w0, w1, w2], axis=-1)

        if kind == "strong_compression":
            env = 0.85 + 0.28 * np.sin(1.1 * math.pi * t + 0.5)
            w0 = env * np.sin(ph) + 0.20 * np.sin(2.0 * ph - 0.3)
            w1 = 0.68 * env * np.cos(ph + 0.2) + 0.18 * (t - 0.5)
            return np.stack([w0, w1], axis=-1)

        if kind == "shear_sliding":
            env = 0.78 + 0.35 * np.cos(1.15 * math.pi * t - 0.2)
            w0 = env * np.sin(ph) + 0.22 * (t - 0.5)
            w1 = 0.72 * env * np.cos(ph - 0.35) + 0.18 * np.sin(2.0 * ph)
            return np.stack([w0, w1], axis=-1)

        raise ValueError(f"Unknown motion_kind: {kind}")

    def temporal_weights(self, timestamps: np.ndarray, device: torch.device) -> torch.Tensor:
        """Return strictly zero-train-mean temporal mode weights [T, R]."""
        raw = self._raw_temporal_modes_np(timestamps)
        centered = raw - self.mode_means[None, :]
        return torch.tensor(centered, dtype=torch.float32, device=device)

    def _spatial_modes_torch(self, pts: torch.Tensor) -> torch.Tensor:
        """Compute smooth spatial basis vector fields [P, 3, R] for pts [P, 3].

        Differentiable with PyTorch autograd to yield exact analytical spatial Jacobians.
        """
        x = pts[:, 0]
        y = pts[:, 1]
        z = pts[:, 2]

        # Smooth spine-anchoring mask: vanishes posteriorly near spine (y ~ -0.35, |x| small),
        # rises smoothly anteriorly and laterally into lungs/diaphragm/chest wall.
        # Also smoothly tapers near outer boundary |x|,|y|,|z| -> 1.0 to keep deformation inside cube.
        box_taper = (
            torch.sigmoid(10.0 * (0.94 - x.abs()))
            * torch.sigmoid(10.0 * (0.94 - y.abs()))
            * torch.sigmoid(10.0 * (0.94 - z.abs()))
        )
        # Posterior spine rigid anchor (stronger with shear_gain)
        spine_shield = 1.0 - 0.90 * torch.exp(-((x / 0.22) ** 2 + ((y + 0.34) / 0.18) ** 2))
        # Anterior-posterior shear gradient: sliding increases anteriorly (y > -0.25)
        ap_grad = torch.sigmoid((2.4 * self.spec.shear_gain) * (y + 0.24))

        # Superior-inferior lung compression profile: strong in lower/mid thorax (z ~ -0.25),
        # decays smoothly toward lung apex (z ~ +0.75) -> generates strong volumetric compression d(uz)/dz!
        si_env = torch.exp(-((z + 0.26) / (0.68 / math.sqrt(self.spec.compress_gain))) ** 2)
        in_thorax = torch.exp(-((x / 0.88) ** 2 + ((y - 0.02) / 0.72) ** 2))

        # Mode 0: Primary diaphragmatic SI piston + AP chest expansion + ML rib expansion
        u0_z = -self.spec.resp_amp_world * si_env * (0.42 + 0.58 * ap_grad) * spine_shield * in_thorax * box_taper
        u0_y = (
            self.spec.ap_amp_world
            * torch.tanh(2.4 * (y + 0.25))
            * torch.exp(-((z - 0.02) / 0.72) ** 2)
            * spine_shield
            * in_thorax
            * box_taper
        )
        u0_x = (
            self.spec.lat_amp_world
            * torch.tanh(2.8 * x)
            * torch.exp(-((z - 0.02) / 0.72) ** 2)
            * (0.40 + 0.60 * ap_grad)
            * spine_shield
            * in_thorax
            * box_taper
        )
        v0 = torch.stack([u0_x, u0_y, u0_z], dim=-1)  # [P, 3]

        # Mode 1: Out-of-phase hysteresis / anterior-lateral chest wall & asymmetric lung mode
        ap_env1 = torch.exp(-((z - 0.05) / 0.68) ** 2) * spine_shield * in_thorax * box_taper
        u1_x = 0.85 * self.spec.lat_amp_world * torch.tanh(2.4 * x) * (0.4 + 0.6 * torch.sigmoid(2.5 * y)) * ap_env1
        u1_y = 0.90 * self.spec.ap_amp_world * torch.tanh(2.4 * (y + 0.20)) * ap_env1
        # Bilateral subtle SI tilt/phase-lag
        u1_z = 0.42 * self.spec.resp_amp_world * torch.tanh(2.2 * x) * si_env * spine_shield * in_thorax * box_taper
        v1 = torch.stack([u1_x, u1_y, u1_z], dim=-1)

        modes = [v0, v1]

        if self.spec.motion_kind == "three_mode_cardiac":
            hx, hy, hz = self.heart_center
            dx = x - hx
            dy = y - hy
            dz = z - hz
            r2 = (dx / 0.34) ** 2 + (dy / 0.32) ** 2 + (dz / 0.36) ** 2
            card_env = torch.exp(-r2) * spine_shield * box_taper
            # Localized cardiac radial contraction + slight lateral/SI shift
            amp_c = self.spec.cardiac_amp_world
            u2_x = amp_c * (0.65 - 1.1 * dx) * card_env
            u2_y = amp_c * (0.55 - 1.1 * dy) * card_env
            u2_z = amp_c * (-0.35 - 0.8 * dz) * card_env
            v2 = torch.stack([u2_x, u2_y, u2_z], dim=-1)
            modes.append(v2)

        return torch.stack(modes, dim=-1)  # [P, 3, R]

    def eval_disp_and_jacobian(
        self, pts: torch.Tensor, timestamps: np.ndarray
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Evaluate exact displacement [T, P, 3] and analytical Jacobian [T, P, 3, 3] on GPU."""
        device = pts.device
        P = pts.shape[0]
        w = self.temporal_weights(timestamps, device=device)  # [T, R]

        with torch.enable_grad():
            pts_req = pts.detach().clone().requires_grad_(True)
            V = self._spatial_modes_torch(pts_req)  # [P, 3, R]
            R = V.shape[-1]
            # Compute spatial Jacobian d(V[p, i, r]) / d(pts[p, j]) -> [P, 3, 3, R]
            J_modes = torch.zeros((P, 3, 3, R), dtype=pts.dtype, device=device)
            for i in range(3):
                for r in range(R):
                    grad_ir = torch.autograd.grad(
                        V[:, i, r].sum(), pts_req, create_graph=False, retain_graph=True
                    )[0]
                    J_modes[:, i, :, r] = grad_ir

        V_det = V.detach()
        disp = torch.einsum("pir,tr->tpi", V_det, w)
        eye = torch.eye(3, dtype=pts.dtype, device=device).view(1, 1, 3, 3)
        jac = eye + torch.einsum("pijr,tr->tpij", J_modes, w)
        return disp, jac

    @torch.no_grad()
    def inverse_map(self, x_target: torch.Tensor, t: float, n_iters: int = 20) -> torch.Tensor:
        """Solve x0 + u(x0, t) = x_target via fast damped fixed-point iteration (exact to <1e-5)."""
        device = x_target.device
        w = self.temporal_weights(np.array([t], dtype=np.float64), device=device)[0]  # [R]
        x0 = x_target.clone()
        for _ in range(n_iters):
            V = self._spatial_modes_torch(x0)  # [P, 3, R]
            u = torch.einsum("pir,r->pi", V, w)  # [P, 3]
            res = (x0 + u) - x_target
            if float(res.abs().max().item()) < 5e-6:
                break
            x0 = x0 - 0.85 * res
        return x0


def _build_camera_rays(
    angle: float,
    off_u_w: float,
    off_v_w: float,
    scanner_cfg_w: dict,
    device: torch.device,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Build exact world-space cone-beam ray origin & unit ray directions matching cbct4d Camera."""
    W = int(scanner_cfg_w["nDetector"][0])
    H = int(scanner_cfg_w["nDetector"][1])
    DSD = float(scanner_cfg_w["DSD"])
    DSO = float(scanner_cfg_w["DSO"])
    sDet = scanner_cfg_w["sDetector"]
    FovX = float(np.arctan2(sDet[0] / 2.0, DSD) * 2.0)
    FovY = float(np.arctan2(sDet[1] / 2.0, DSD) * 2.0)

    c2w = angle2pose(DSO, float(angle))
    w2c = np.linalg.inv(c2w)
    R = np.transpose(w2c[:3, :3])
    T = w2c[:3, 3]
    wvt = torch.tensor(getWorld2View2(R, T), dtype=torch.float32).T.to(device).contiguous()
    pm = (
        getProjectionMatrix(FovX, FovY, float(off_u_w), -float(off_v_w), 1, scanner_cfg_w)
        .T.to(device)
        .contiguous()
    )
    fpt = (wvt.unsqueeze(0).bmm(pm.unsqueeze(0))).squeeze(0).contiguous()
    inv_fpt = torch.linalg.inv(fpt)
    cam_origin = torch.linalg.inv(wvt)[3, :3]  # [3]

    us = (torch.arange(W, device=device, dtype=torch.float32) + 0.5) * 2.0 / W - 1.0
    vs = (torch.arange(H, device=device, dtype=torch.float32) + 0.5) * 2.0 / H - 1.0
    gv, gu = torch.meshgrid(vs, us, indexing="ij")
    ndc_far = torch.stack([gu, gv, torch.ones_like(gu), torch.ones_like(gu)], dim=-1)
    world_far_h = ndc_far @ inv_fpt
    world_far = world_far_h[..., :3] / world_far_h[..., 3:4]
    ray_dir = world_far - cam_origin
    ray_dir = ray_dir / ray_dir.norm(dim=-1, keepdim=True)
    return cam_origin, ray_dir  # [3], [H, W, 3]


@torch.no_grad()
def raymarch_volume_projection(
    vol: torch.Tensor,
    angle: float,
    off_u_w: float,
    off_v_w: float,
    scanner_cfg_w: dict,
    scene_scale: float,
    n_samples: int = 160,
) -> np.ndarray:
    """Render dimensionless cone-beam line integral int mu(r(s)) ds_mm via trilinear ray marching."""
    device = vol.device
    cam_origin, ray_dir = _build_camera_rays(angle, off_u_w, off_v_w, scanner_cfg_w, device)
    DSO = float(scanner_cfg_w["DSO"])
    s_vox = torch.tensor(scanner_cfg_w["sVoxel"], device=device, dtype=torch.float32)
    off_orig = torch.tensor(scanner_cfg_w["offOrigin"], device=device, dtype=torch.float32)
    diag = float(torch.linalg.norm(s_vox * 0.5).item()) + 0.05

    s_vals = torch.linspace(DSO - diag, DSO + diag, n_samples, device=device, dtype=torch.float32)
    ds_world = float(s_vals[1] - s_vals[0])
    ds_mm = ds_world / scene_scale

    # pts: [H, W, S, 3]
    pts = cam_origin[None, None, None, :] + ray_dir[:, :, None, :] * s_vals[None, None, :, None]
    # Normalize to grid_sample [-1, 1] with align_corners=False (exact voxel-center convention!)
    # grid_sample expects coords (z, y, x) for volume shaped [1, 1, Nx, Ny, Nz]
    norm = (pts - off_orig) / (s_vox * 0.5)  # [-1, 1] for voxel cube
    grid = torch.stack([norm[..., 2], norm[..., 1], norm[..., 0]], dim=-1)  # [H, W, S, 3]
    sampled = torch.nn.functional.grid_sample(
        vol[None, None],
        grid.unsqueeze(0),
        mode="bilinear",
        padding_mode="zeros",
        align_corners=False,
    )[0, 0]  # [H, W, S]
    proj_mm = sampled.sum(dim=-1) * ds_mm
    return proj_mm.detach().cpu().numpy().astype(np.float32)


@torch.no_grad()
def evaluate_gt_volume(
    anatomy: ThoracicAnatomy,
    deform: ContinuousDeformationField,
    voxel_centers: torch.Tensor,
    t: float,
    n_voxel: Tuple[int, int, int],
) -> torch.Tensor:
    """Evaluate exact deformed ground-truth volume phi_gt(x, t) = phi_0(D^{-1}(x, t)) [Nx, Ny, Nz]."""
    x0 = deform.inverse_map(voxel_centers, t, n_iters=10)
    vals = anatomy.eval_torch(x0)
    return vals.view(n_voxel[0], n_voxel[1], n_voxel[2])


def corrupt_projections(
    projs_clean: np.ndarray,
    spec: RegimeSpec,
    rng: np.random.RandomState,
) -> np.ndarray:
    """Apply realistic Beer-Lambert quantum Poisson + electronic noise + sparse detector defects."""
    I0 = float(spec.i0_photons)
    expected = I0 * np.exp(-np.clip(projs_clean.astype(np.float64), 0.0, 10.0))
    noisy_counts = rng.poisson(np.maximum(expected, 1.0)).astype(np.float64)
    noisy_counts += rng.normal(0.0, float(spec.elec_sigma), size=noisy_counts.shape)
    noisy_counts = np.maximum(noisy_counts, 1.0)
    noisy_p = np.maximum(-np.log(noisy_counts / I0), 0.0).astype(np.float32)

    Nt, H, W = noisy_p.shape
    p_hi = float(np.percentile(projs_clean, 99.5))

    # Sparse dead / hot flat-panel detector pixels (persistent across views + transient)
    if spec.defect_pixel_frac > 0.0:
        n_def = max(1, int(round(spec.defect_pixel_frac * H * W)))
        ys = rng.randint(0, H, size=n_def)
        xs = rng.randint(0, W, size=n_def)
        is_hot = rng.rand(n_def) < 0.55
        for idx in range(n_def):
            if is_hot[idx]:
                noisy_p[:, ys[idx], xs[idx]] = float(rng.uniform(1.35 * p_hi, 2.0 * p_hi))
            else:
                noisy_p[:, ys[idx], xs[idx]] = 0.0

    # Single-pixel defective readout stripes (vertical or horizontal)
    if spec.n_defect_stripes > 0:
        for s_i in range(spec.n_defect_stripes):
            if s_i % 2 == 0:
                col = int(rng.randint(int(0.18 * W), int(0.82 * W)))
                # Corrupt 40-60% of views along this readout column
                v_mask = rng.rand(Nt) < 0.55
                if s_i == 0:
                    noisy_p[v_mask, :, col] = 0.0
                else:
                    noisy_p[v_mask, :, col] = np.clip(noisy_p[v_mask, :, col] + 0.85 * p_hi, 0.0, 2.2 * p_hi)
            else:
                row = int(rng.randint(int(0.18 * H), int(0.82 * H)))
                v_mask = rng.rand(Nt) < 0.55
                noisy_p[v_mask, row, :] = np.clip(noisy_p[v_mask, row, :] + 0.75 * p_hi, 0.0, 2.2 * p_hi)

    return noisy_p


def generate_regime_data(spec: RegimeSpec, device: torch.device) -> Dict:
    """Generate both the public input scan dict (for .npz) and private hidden ground truth."""
    rng = np.random.RandomState(spec.seed)
    n_vox = np.array(spec.n_voxel, dtype=np.int32)
    d_vox = np.full(3, spec.s_voxel_mm / float(spec.n_voxel[0]), dtype=np.float32)
    s_vox = n_vox.astype(np.float32) * d_vox
    n_det = np.array(spec.n_detector, dtype=np.int32)  # [W, H]
    # Scale vertical detector proportionally when s_voxel_mm > 224 so axial cone-beam FOV is consistent
    s_det_h = max(spec.s_detector_mm[1], 1.26 * spec.s_voxel_mm)
    s_det_mm_eff = (spec.s_detector_mm[0], s_det_h)
    d_det = np.array(
        [s_det_mm_eff[0] / n_det[0], s_det_mm_eff[1] / n_det[1]],
        dtype=np.float32,
    )
    off_origin = np.zeros(3, dtype=np.float32)
    scene_scale = 2.0 / float(np.max(s_vox))

    # Acquisition timestamps in [0, 1]
    if spec.nonuniform_ts:
        # Smooth non-uniform gantry / respiratory-pause bunching, strictly monotonic in [0, 1]
        u = np.linspace(0.0, 1.0, spec.n_views, dtype=np.float64)
        ts = u + 0.055 * np.sin(2.0 * math.pi * u * 2.0) - 0.03 * np.sin(2.0 * math.pi * u)
        ts = (ts - ts.min()) / (ts.max() - ts.min())
        # Enforce strict monotonicity
        for k in range(1, len(ts)):
            if ts[k] <= ts[k - 1] + 1e-4:
                ts[k] = ts[k - 1] + 1e-4
        ts = (ts - ts.min()) / (ts.max() - ts.min())
        timestamps = ts.astype(np.float32)
    else:
        timestamps = np.linspace(0.0, 1.0, spec.n_views, dtype=np.float32)

    # Gantry angles
    arc_rad = math.radians(spec.arc_deg)
    if spec.arc_deg >= 359.5:
        angles = np.linspace(0.0, arc_rad, spec.n_views, endpoint=False, dtype=np.float32)
    else:
        angles = np.linspace(0.0, arc_rad, spec.n_views, endpoint=True, dtype=np.float32)

    # Detector offsets [2, Nt] in mm
    off_u_mm = spec.off_u_frac * spec.s_detector_mm[0]
    off_det = np.zeros((2, spec.n_views), dtype=np.float32)
    off_det[0, :] = off_u_mm
    if spec.off_v_jitter_mm > 0.0:
        off_det[1, :] = spec.off_v_jitter_mm * np.sin(2.0 * math.pi * timestamps)

    scanner_cfg_w = {
        "DSD": float(spec.dsd_mm * scene_scale),
        "DSO": float(spec.dso_mm * scene_scale),
        "nVoxel": n_vox.tolist(),
        "dVoxel": (d_vox * scene_scale).tolist(),
        "sVoxel": (s_vox * scene_scale).tolist(),
        "nDetector": n_det.tolist(),
        "dDetector": (d_det * scene_scale).tolist(),
        "sDetector": (np.array(s_det_mm_eff) * scene_scale).tolist(),
        "offOrigin": (off_origin * scene_scale).tolist(),
    }

    # Build voxel center grid [Nx*Ny*Nz, 3]
    nx, ny, nz = spec.n_voxel
    dv_w = d_vox * scene_scale
    sv_w = s_vox * scene_scale
    xs = -0.5 * sv_w[0] + (np.arange(nx, dtype=np.float32) + 0.5) * dv_w[0]
    ys = -0.5 * sv_w[1] + (np.arange(ny, dtype=np.float32) + 0.5) * dv_w[1]
    zs = -0.5 * sv_w[2] + (np.arange(nz, dtype=np.float32) + 0.5) * dv_w[2]
    gx, gy, gz = np.meshgrid(xs, ys, zs, indexing="ij")
    voxel_centers_np = np.stack([gx, gy, gz], axis=-1).reshape(-1, 3).astype(np.float32)
    voxel_centers = torch.tensor(voxel_centers_np, dtype=torch.float32, device=device)

    anatomy = ThoracicAnatomy(seed=spec.seed, n_tumors=spec.n_tumors)
    deform = ContinuousDeformationField(spec, timestamps, anatomy.heart_center)

    # Render training clean projections from exact warped 4D volumes
    projs_clean = np.zeros((spec.n_views, int(n_det[1]), int(n_det[0])), dtype=np.float32)
    for k in range(spec.n_views):
        vol_k = evaluate_gt_volume(anatomy, deform, voxel_centers, float(timestamps[k]), spec.n_voxel)
        projs_clean[k] = raymarch_volume_projection(
            vol_k,
            float(angles[k]),
            float(off_det[0, k] * scene_scale),
            float(off_det[1, k] * scene_scale),
            scanner_cfg_w,
            scene_scale,
        )

    projs_noisy = corrupt_projections(projs_clean, spec, rng)

    # Evaluation timestamps: 8 evenly spaced timestamps across [0, 1]
    t_eval = np.linspace(0.0, 1.0, 8, dtype=np.float32)
    gt_vols_eval = np.zeros((len(t_eval), nx, ny, nz), dtype=np.float32)
    for i, te in enumerate(t_eval):
        vol_e = evaluate_gt_volume(anatomy, deform, voxel_centers, float(te), spec.n_voxel)
        gt_vols_eval[i] = vol_e.detach().cpu().numpy().astype(np.float32)

    # Reference volume phi_0(x0) for Omega_mov mask
    ref_vol = anatomy.eval_torch(voxel_centers).view(nx, ny, nz).detach().cpu().numpy().astype(np.float32)

    # Ground-truth DVF and Jacobian on all voxel centers at t_eval
    gt_disp_all, gt_jac_all = deform.eval_disp_and_jacobian(voxel_centers, t_eval)
    gt_disp_all_np = gt_disp_all.detach().cpu().numpy().astype(np.float32)  # [8, Nvox, 3]
    gt_jac_det_all_np = torch.linalg.det(gt_jac_all).detach().cpu().numpy().astype(np.float32)  # [8, Nvox]

    # Sanity check: ground-truth deformation itself must be strictly diffeomorphic everywhere
    gt_det_min = float(gt_jac_det_all_np.min())
    gt_det_max = float(gt_jac_det_all_np.max())
    assert gt_det_min > 0.45 and gt_det_max < 2.0, (
        f"GT phantom {spec.name} out of diffeomorphic bounds: detK=[{gt_det_min:.3f}, {gt_det_max:.3f}]"
    )

    # Omega_FOV and Omega_mov masks per CONTRACT.md Section 5.2
    r2_xy = voxel_centers_np[:, 0] ** 2 + voxel_centers_np[:, 1] ** 2
    omega_fov_flat = r2_xy <= (0.82 ** 2)
    max_disp_flat = np.linalg.norm(gt_disp_all_np, axis=-1).max(axis=0)  # [Nvox]
    omega_mov_flat = omega_fov_flat & (ref_vol.reshape(-1) > 0.002) & (max_disp_flat > 0.035)
    assert int(omega_mov_flat.sum()) >= 500, (
        f"Too few moving voxels in {spec.name}: {int(omega_mov_flat.sum())}"
    )

    # Ground-truth tumor trajectories
    tumor_pts = torch.tensor(anatomy.tumor_centers, dtype=torch.float32, device=device)
    gt_tumor_disp, _ = deform.eval_disp_and_jacobian(tumor_pts, t_eval)
    gt_tumor_disp_np = gt_tumor_disp.detach().cpu().numpy().astype(np.float32)  # [8, M, 3]

    # 6 held-out unseen views (interleaved unseen angles within scan arc and unseen timestamps)
    n_ho = 6
    ho_ts = np.linspace(0.08, 0.92, n_ho, dtype=np.float32)
    # Offset angles halfway between training views inside the scan arc
    if spec.arc_deg >= 359.5:
        d_ang = arc_rad / spec.n_views
        ho_angles = (np.linspace(0.0, arc_rad, n_ho, endpoint=False) + 0.5 * d_ang + 0.13).astype(np.float32) % (2.0 * math.pi)
    else:
        ho_angles = np.linspace(0.08 * arc_rad, 0.92 * arc_rad, n_ho, dtype=np.float32)
    ho_off_det = np.zeros((2, n_ho), dtype=np.float32)
    ho_off_det[0, :] = off_u_mm
    if spec.off_v_jitter_mm > 0.0:
        ho_off_det[1, :] = spec.off_v_jitter_mm * np.sin(2.0 * math.pi * ho_ts)

    ho_projs_clean = np.zeros((n_ho, int(n_det[1]), int(n_det[0])), dtype=np.float32)
    for m in range(n_ho):
        vol_m = evaluate_gt_volume(anatomy, deform, voxel_centers, float(ho_ts[m]), spec.n_voxel)
        ho_projs_clean[m] = raymarch_volume_projection(
            vol_m,
            float(ho_angles[m]),
            float(ho_off_det[0, m] * scene_scale),
            float(ho_off_det[1, m] * scene_scale),
            scanner_cfg_w,
            scene_scale,
        )

    scan_input = {
        "projections": projs_noisy,
        "angles": angles,
        "timestamps": timestamps,
        "DSD": np.float32(spec.dsd_mm),
        "DSO": np.float32(spec.dso_mm),
        "nVoxel": n_vox,
        "dVoxel": d_vox,
        "nDetector": n_det,
        "dDetector": d_det,
        "offOrigin": off_origin,
        "offDetector": off_det,
        "mode": np.array("cone"),
    }

    gt_bundle = {
        "scene_scale": scene_scale,
        "scanner_cfg_w": scanner_cfg_w,
        "t_eval": t_eval,
        "gt_vols_eval": gt_vols_eval,
        "voxel_centers": voxel_centers_np,
        "omega_fov": omega_fov_flat.reshape(nx, ny, nz),
        "omega_mov": omega_mov_flat.reshape(nx, ny, nz),
        "gt_disp_mov": gt_disp_all_np[:, omega_mov_flat, :],
        "gt_jac_det_mov": gt_jac_det_all_np[:, omega_mov_flat],
        "tumor_centers": anatomy.tumor_centers,
        "gt_tumor_disp": gt_tumor_disp_np,
        "ho_ts": ho_ts,
        "ho_angles": ho_angles,
        "ho_off_det": ho_off_det,
        "ho_projs_clean": ho_projs_clean,
        "gt_det_range": (gt_det_min, gt_det_max),
        "max_disp_mm": float(max_disp_flat[omega_mov_flat].max() / scene_scale),
    }
    return {"scan_input": scan_input, "gt": gt_bundle}
