"""Independent 4D Dynamic Thoracic/Upper-Abdominal CBCT Phantom & Detector Simulator.

Strictly follows CONTRACT.md §2, §4, §4.1, §4.2, and §5.2 for 12 non-stationary
clinical dynamic CBCT regimes grouped into 6 adversarial physical families.
"""
from dataclasses import dataclass
from typing import Dict, List, Tuple
import math
import numpy as np
import torch
import torch.nn.functional as F

from cbct4d.dataset.dataset_readers import angle2pose


@dataclass(frozen=True)
class RegimeSpec:
    case_id: str
    family: str
    cardiac: Tuple[float, float]
    breathing: Tuple[float, float, float, float]
    seed: int
    nt: int
    arc_deg: float
    nonuniform_ts: bool
    n_voxel: Tuple[int, int, int]
    d_voxel_mm: float
    n_detector: Tuple[int, int]
    d_detector_mm: float
    dsd_mm: float
    dso_mm: float
    off_origin_mm: Tuple[float, float, float]
    off_detector_u_mm: float
    off_detector_v_mm: float
    # Motion configuration
    motion_kind: str
    resp_amp_mm: float
    cardiac_amp_mm: float
    shear_amp_mm: float
    n_tumors: int
    # Detector / acquisition physics
    i0: float
    sigma_e: float
    mix: Tuple[float, float]
    scatter_range: Tuple[float, float]
    soft_mode: str
    gain_mode: str
    flex_amp_mm: float
    flex_step_mm: float
    defect_frac: float
    n_stripes: int
    retain_mode: str
    outlier_prob: float


def get_12_regime_specs() -> List[RegimeSpec]:
    """Return 12 distinct clinical dynamic CBCT regimes across 6 adversarial families."""
    return [
        # Family 1: irregular_respiratory_fullfan
        RegimeSpec(
            case_id="scan_01_resp_amp_mod",
            family="irregular_respiratory_fullfan",
            breathing=(2.1770211480782353, 0.8397731372207112, 0.3765520177032422, 1.0),
            cardiac=(5.354042296156471, 0.8397731372207112),
            seed=1683963773,
            nt=48,
            arc_deg=360.0,
            nonuniform_ts=False,
            n_voxel=(56, 56, 56),
            d_voxel_mm=4.25,  # sVoxel = 240 mm
            n_detector=(64, 64),
            d_detector_mm=5.4,  # sDetector = 345.6 mm (covers full torso height cleanly)
            dsd_mm=1536.0,
            dso_mm=1000.0,
            off_origin_mm=(0.0, 0.0, 0.0),
            off_detector_u_mm=0.0,
            off_detector_v_mm=0.0,
            motion_kind="amp_mod_drift",
            resp_amp_mm=8.5,
            cardiac_amp_mm=0.0,
            shear_amp_mm=2.5,
            n_tumors=2,
            i0=25000.0,
            sigma_e=8.5,
            mix=(0.10, 0.06),
            scatter_range=(0.08, 0.18),
            soft_mode="drift",
            gain_mode="smooth",
            flex_amp_mm=6.5,
            flex_step_mm=0.0,
            defect_frac=0.006,
            n_stripes=1,
            retain_mode="nominal",
            outlier_prob=0.85,
        ),
        RegimeSpec(
            case_id="scan_02_resp_transient_drift",
            family="irregular_respiratory_fullfan",
            breathing=(1.766076133691984, 1.0477844910301315, 0.549475745185444, -1.0),
            cardiac=(4.532152267383967, 1.0477844910301315),
            seed=1683963774,
            nt=56,
            arc_deg=360.0,
            nonuniform_ts=True,
            n_voxel=(56, 56, 56),
            d_voxel_mm=4.30,  # sVoxel = 240.8 mm
            n_detector=(64, 64),
            d_detector_mm=5.5,
            dsd_mm=1520.0,
            dso_mm=980.0,
            off_origin_mm=(0.0, 0.0, 0.0),
            off_detector_u_mm=0.0,
            off_detector_v_mm=0.0,
            motion_kind="deep_transient_drift",
            resp_amp_mm=7.8,
            cardiac_amp_mm=0.0,
            shear_amp_mm=2.8,
            n_tumors=1,
            i0=21000.0,
            sigma_e=9.5,
            mix=(0.13, 0.08),
            scatter_range=(0.10, 0.22),
            soft_mode="switch",
            gain_mode="jump",
            flex_amp_mm=7.5,
            flex_step_mm=3.0,
            defect_frac=0.008,
            n_stripes=1,
            retain_mode="resets",
            outlier_prob=0.90,
        ),
        # Family 2: hysteresis_cardiopulmonary_multimode
        RegimeSpec(
            case_id="scan_03_hysteresis_cardiac",
            family="hysteresis_cardiopulmonary_multimode",
            breathing=(1.8071875769551216, 2.5937273548471587, 0.6021350094720284, 1.0),
            cardiac=(4.614375153910243, 2.5937273548471587),
            seed=1683963873,
            nt=56,
            arc_deg=360.0,
            nonuniform_ts=False,
            n_voxel=(56, 56, 56),
            d_voxel_mm=4.25,
            n_detector=(64, 64),
            d_detector_mm=5.4,
            dsd_mm=1536.0,
            dso_mm=1000.0,
            off_origin_mm=(0.0, 0.0, 0.0),
            off_detector_u_mm=0.0,
            off_detector_v_mm=0.0,
            motion_kind="hysteresis_cardiac",
            resp_amp_mm=8.0,
            cardiac_amp_mm=3.2,
            shear_amp_mm=4.2,
            n_tumors=2,
            i0=23000.0,
            sigma_e=9.0,
            mix=(0.12, 0.07),
            scatter_range=(0.10, 0.20),
            soft_mode="drift",
            gain_mode="jump",
            flex_amp_mm=8.5,
            flex_step_mm=2.5,
            defect_frac=0.008,
            n_stripes=1,
            retain_mode="nominal",
            outlier_prob=0.95,
        ),
        RegimeSpec(
            case_id="scan_04_bilateral_3mode_shear",
            family="hysteresis_cardiopulmonary_multimode",
            breathing=(2.044917054521025, 4.489380718419128, 0.45205687822550567, -1.0),
            cardiac=(5.08983410904205, 4.489380718419128),
            seed=1683963874,
            nt=60,
            arc_deg=360.0,
            nonuniform_ts=True,
            n_voxel=(56, 56, 56),
            d_voxel_mm=4.25,
            n_detector=(64, 64),
            d_detector_mm=5.4,
            dsd_mm=1540.0,
            dso_mm=1010.0,
            off_origin_mm=(0.0, 0.0, 0.0),
            off_detector_u_mm=0.0,
            off_detector_v_mm=0.0,
            motion_kind="bilateral_cardiac_3mode",
            resp_amp_mm=8.5,
            cardiac_amp_mm=3.5,
            shear_amp_mm=4.8,
            n_tumors=2,
            i0=19500.0,
            sigma_e=10.0,
            mix=(0.14, 0.09),
            scatter_range=(0.11, 0.24),
            soft_mode="switch",
            gain_mode="jump",
            flex_amp_mm=8.0,
            flex_step_mm=3.0,
            defect_frac=0.010,
            n_stripes=2,
            retain_mode="resets_holds",
            outlier_prob=1.0,
        ),
        # Family 3: displaced_halffan_truncation
        RegimeSpec(
            case_id="scan_05_halffan_resp_drift",
            family="displaced_halffan_truncation",
            breathing=(1.9236704635950215, 1.021251265652028, 0.5009873666679886, 1.0),
            cardiac=(4.847340927190043, 1.021251265652028),
            seed=1683963973,
            nt=60,
            arc_deg=360.0,
            nonuniform_ts=False,
            n_voxel=(56, 56, 56),
            d_voxel_mm=4.25,
            n_detector=(64, 64),
            d_detector_mm=5.0,  # sDetector = 320 mm; 20% = 64 mm
            dsd_mm=1536.0,
            dso_mm=1000.0,
            off_origin_mm=(0.0, 0.0, 0.0),
            off_detector_u_mm=88.0,  # 27.5% of sDetector[0] (> 20%)
            off_detector_v_mm=4.0,
            motion_kind="amp_mod_drift",
            resp_amp_mm=8.2,
            cardiac_amp_mm=0.0,
            shear_amp_mm=3.0,
            n_tumors=2,
            i0=23000.0,
            sigma_e=9.5,
            mix=(0.12, 0.07),
            scatter_range=(0.10, 0.20),
            soft_mode="drift",
            gain_mode="smooth",
            flex_amp_mm=7.0,
            flex_step_mm=0.0,
            defect_frac=0.008,
            n_stripes=1,
            retain_mode="nominal",
            outlier_prob=0.90,
        ),
        RegimeSpec(
            case_id="scan_06_halffan_hysteresis_flex",
            family="displaced_halffan_truncation",
            breathing=(2.0988673240128106, 0.7427635176606057, 0.4048055333707934, -1.0),
            cardiac=(5.197734648025621, 0.7427635176606057),
            seed=1683963974,
            nt=64,
            arc_deg=360.0,
            nonuniform_ts=True,
            n_voxel=(56, 56, 56),
            d_voxel_mm=4.25,
            n_detector=(64, 64),
            d_detector_mm=5.0,  # sDetector = 320 mm
            dsd_mm=1536.0,
            dso_mm=1000.0,
            off_origin_mm=(0.0, 0.0, 0.0),
            off_detector_u_mm=-92.0,  # 28.75% of sDetector[0] (> 20%)
            off_detector_v_mm=-4.0,
            motion_kind="hysteresis_cardiac",
            resp_amp_mm=7.8,
            cardiac_amp_mm=2.8,
            shear_amp_mm=3.8,
            n_tumors=2,
            i0=18500.0,
            sigma_e=10.5,
            mix=(0.14, 0.08),
            scatter_range=(0.12, 0.22),
            soft_mode="switch",
            gain_mode="jump",
            flex_amp_mm=9.0,
            flex_step_mm=3.5,
            defect_frac=0.010,
            n_stripes=1,
            retain_mode="resets",
            outlier_prob=1.0,
        ),
        # Family 4: shortscan_limited_arc_sparse
        RegimeSpec(
            case_id="scan_07_shortscan_240deg_sparse",
            family="shortscan_limited_arc_sparse",
            breathing=(1.6850610351704534, 6.149059798497739, 0.6550154570248352, -1.0),
            cardiac=(4.370122070340907, 6.149059798497739),
            seed=1683964073,
            nt=44,
            arc_deg=240.0,
            nonuniform_ts=True,
            n_voxel=(56, 56, 56),
            d_voxel_mm=4.25,
            n_detector=(64, 64),
            d_detector_mm=5.4,
            dsd_mm=1536.0,
            dso_mm=1000.0,
            off_origin_mm=(0.0, 0.0, 0.0),
            off_detector_u_mm=0.0,
            off_detector_v_mm=0.0,
            motion_kind="deep_transient_drift",
            resp_amp_mm=8.2,
            cardiac_amp_mm=0.0,
            shear_amp_mm=3.2,
            n_tumors=1,
            i0=22000.0,
            sigma_e=9.5,
            mix=(0.14, 0.09),
            scatter_range=(0.10, 0.22),
            soft_mode="drift",
            gain_mode="smooth",
            flex_amp_mm=7.0,
            flex_step_mm=2.5,
            defect_frac=0.008,
            n_stripes=1,
            retain_mode="nominal",
            outlier_prob=0.90,
        ),
        RegimeSpec(
            case_id="scan_08_shortscan_232deg_cardiac",
            family="shortscan_limited_arc_sparse",
            breathing=(2.130727683577938, 5.572921253470611, 0.6602885465647149, 1.0),
            cardiac=(5.261455367155876, 5.572921253470611),
            seed=1683964074,
            nt=48,
            arc_deg=242.0,
            nonuniform_ts=False,
            n_voxel=(56, 56, 56),
            d_voxel_mm=4.25,
            n_detector=(64, 64),
            d_detector_mm=5.4,
            dsd_mm=1500.0,
            dso_mm=970.0,
            off_origin_mm=(0.0, 0.0, 0.0),
            off_detector_u_mm=0.0,
            off_detector_v_mm=0.0,
            motion_kind="hysteresis_cardiac",
            resp_amp_mm=8.0,
            cardiac_amp_mm=3.0,
            shear_amp_mm=3.5,
            n_tumors=2,
            i0=20000.0,
            sigma_e=10.0,
            mix=(0.13, 0.08),
            scatter_range=(0.11, 0.24),
            soft_mode="switch",
            gain_mode="jump",
            flex_amp_mm=8.0,
            flex_step_mm=2.0,
            defect_frac=0.010,
            n_stripes=2,
            retain_mode="resets",
            outlier_prob=0.95,
        ),
        # Family 5: lowdose_quantum_panel_stress
        RegimeSpec(
            case_id="scan_09_lowdose_heavy_lag_stripes",
            family="lowdose_quantum_panel_stress",
            breathing=(2.3740189819470325, 5.198829011204663, 0.4052777178524221, 1.0),
            cardiac=(5.748037963894065, 5.198829011204663),
            seed=1683964173,
            nt=52,
            arc_deg=360.0,
            nonuniform_ts=False,
            n_voxel=(56, 56, 56),
            d_voxel_mm=4.25,
            n_detector=(64, 64),
            d_detector_mm=5.4,
            dsd_mm=1536.0,
            dso_mm=1000.0,
            off_origin_mm=(0.0, 0.0, 0.0),
            off_detector_u_mm=0.0,
            off_detector_v_mm=0.0,
            motion_kind="amp_mod_drift",
            resp_amp_mm=8.0,
            cardiac_amp_mm=0.0,
            shear_amp_mm=3.0,
            n_tumors=2,
            i0=13000.0,
            sigma_e=13.0,
            mix=(0.17, 0.10),
            scatter_range=(0.13, 0.24),
            soft_mode="drift",
            gain_mode="jump",
            flex_amp_mm=9.0,
            flex_step_mm=3.0,
            defect_frac=0.014,
            n_stripes=2,
            retain_mode="resets_holds",
            outlier_prob=1.0,
        ),
        RegimeSpec(
            case_id="scan_10_lowdose_spectral_jumps",
            family="lowdose_quantum_panel_stress",
            breathing=(1.704465531933499, 4.812165568304158, 0.3968813124044035, 1.0),
            cardiac=(4.408931063866998, 4.812165568304158),
            seed=1683964174,
            nt=56,
            arc_deg=360.0,
            nonuniform_ts=True,
            n_voxel=(56, 56, 56),
            d_voxel_mm=4.25,
            n_detector=(64, 64),
            d_detector_mm=5.4,
            dsd_mm=1536.0,
            dso_mm=1000.0,
            off_origin_mm=(0.0, 0.0, 0.0),
            off_detector_u_mm=0.0,
            off_detector_v_mm=0.0,
            motion_kind="bilateral_cardiac_3mode",
            resp_amp_mm=8.0,
            cardiac_amp_mm=3.0,
            shear_amp_mm=3.6,
            n_tumors=2,
            i0=13500.0,
            sigma_e=12.5,
            mix=(0.16, 0.10),
            scatter_range=(0.13, 0.24),
            soft_mode="rapid_switch",
            gain_mode="multi_jump",
            flex_amp_mm=8.5,
            flex_step_mm=4.0,
            defect_frac=0.013,
            n_stripes=2,
            retain_mode="resets_holds",
            outlier_prob=1.0,
        ),
        # Family 6: anisotropic_compression_anatomical_shift
        RegimeSpec(
            case_id="scan_11_shifted_origin_high_shear",
            family="anisotropic_compression_anatomical_shift",
            breathing=(2.2233312604581954, 0.5720482041919877, 0.5525822687816022, -1.0),
            cardiac=(5.446662520916391, 0.5720482041919877),
            seed=1683964273,
            nt=52,
            arc_deg=360.0,
            nonuniform_ts=True,
            n_voxel=(56, 56, 56),
            d_voxel_mm=4.25,
            n_detector=(64, 64),
            d_detector_mm=5.5,
            dsd_mm=1540.0,
            dso_mm=1000.0,
            off_origin_mm=(8.0, -6.0, 6.0),
            off_detector_u_mm=8.0,
            off_detector_v_mm=-4.0,
            motion_kind="high_compression_shear",
            resp_amp_mm=9.0,
            cardiac_amp_mm=2.5,
            shear_amp_mm=5.0,
            n_tumors=2,
            i0=19000.0,
            sigma_e=10.5,
            mix=(0.14, 0.08),
            scatter_range=(0.11, 0.22),
            soft_mode="switch",
            gain_mode="jump",
            flex_amp_mm=8.5,
            flex_step_mm=2.5,
            defect_frac=0.010,
            n_stripes=1,
            retain_mode="resets",
            outlier_prob=0.95,
        ),
        RegimeSpec(
            case_id="scan_12_sparse40_large_excursion",
            family="anisotropic_compression_anatomical_shift",
            breathing=(2.0130984962373, 3.9109639263672484, 0.4125653259515376, -1.0),
            cardiac=(5.0261969924746, 3.9109639263672484),
            seed=1683964276,
            nt=46,
            arc_deg=250.0,
            nonuniform_ts=True,
            n_voxel=(56, 56, 56),
            d_voxel_mm=4.25,
            n_detector=(64, 64),
            d_detector_mm=5.4,
            dsd_mm=1536.0,
            dso_mm=1000.0,
            off_origin_mm=(-4.0, 3.0, -2.0),
            off_detector_u_mm=0.0,
            off_detector_v_mm=0.0,
            motion_kind="large_excursion_hysteresis",
            resp_amp_mm=8.0,
            cardiac_amp_mm=0.0,
            shear_amp_mm=3.6,
            n_tumors=2,
            i0=17000.0,
            sigma_e=11.0,
            mix=(0.14, 0.08),
            scatter_range=(0.11, 0.22),
            soft_mode="drift",
            gain_mode="jump",
            flex_amp_mm=7.5,
            flex_step_mm=2.5,
            defect_frac=0.010,
            n_stripes=1,
            retain_mode="resets_holds",
            outlier_prob=0.95,
        ),
    ]


def _smooth_step(x: torch.Tensor, sharpness: float = 18.0) -> torch.Tensor:
    """Smooth indicator ~1 for x < 0, ~0 for x > 0."""
    return torch.sigmoid(-sharpness * x)


class DynamicThoraxPhantom:
    """Analytic 3D thoracic/upper-abdominal anatomy + exact diffeomorphic 3D+t motion."""

    def __init__(self, spec: RegimeSpec, ts_train: np.ndarray, device: str = "cuda"):
        self.spec = spec
        self.device = torch.device(device)
        self.rng = np.random.RandomState(spec.seed)
        self.n_voxel = np.array(spec.n_voxel, dtype=np.int64)
        self.d_voxel_mm = np.full(3, spec.d_voxel_mm, dtype=np.float64)
        self.s_voxel_mm = self.n_voxel * self.d_voxel_mm
        self.scene_scale = 2.0 / float(np.max(self.s_voxel_mm))
        self.off_origin_mm = np.array(spec.off_origin_mm, dtype=np.float64)
        self.off_origin_w = (self.off_origin_mm * self.scene_scale).astype(np.float64)
        self.origin_tensor = torch.tensor(self.off_origin_w, device=self.device, dtype=torch.float64)
        self.graphs = {}
        self.d_voxel_w = self.d_voxel_mm * self.scene_scale
        self.s_voxel_w = self.s_voxel_mm * self.scene_scale

        # Subtle per-subject anatomical variation around thorax center (off_origin_w)
        self.torso_rx = float(0.66 + self.rng.uniform(-0.03, 0.03))
        self.torso_ry = float(0.50 + self.rng.uniform(-0.03, 0.03))
        self.diaph_z0 = float(-0.16 + self.rng.uniform(-0.04, 0.04))
        self.heart_cx = float(-0.14 + self.rng.uniform(-0.03, 0.03))
        self.heart_cy = float(0.14 + self.rng.uniform(-0.03, 0.03))
        self.heart_cz = float(0.06 + self.rng.uniform(-0.03, 0.03))
        self.mu_scale = float(0.82 + self.rng.uniform(-0.04, 0.06))

        # 1-2 moving pulmonary nodules/tumors inside lung parenchyma
        # Relative to off_origin_w
        tumor_rel = [
            (
                float(0.30 + self.rng.uniform(-0.05, 0.05)),
                float(0.04 + self.rng.uniform(-0.06, 0.06)),
                float(self.diaph_z0 + 0.22 + self.rng.uniform(-0.04, 0.05)),
                float(0.082 + self.rng.uniform(-0.01, 0.012)),
            ),
            (
                float(-0.31 + self.rng.uniform(-0.05, 0.05)),
                float(0.02 + self.rng.uniform(-0.06, 0.06)),
                float(self.diaph_z0 + 0.34 + self.rng.uniform(-0.04, 0.05)),
                float(0.075 + self.rng.uniform(-0.01, 0.012)),
            ),
        ]
        self.tumors_rel = tumor_rel[: spec.n_tumors]
        self.tumor_centers_world = np.array(
            [
                [
                    self.off_origin_w[0] + cx,
                    self.off_origin_w[1] + cy,
                    self.off_origin_w[2] + cz,
                ]
                for cx, cy, cz, _ in self.tumors_rel
            ],
            dtype=np.float32,
        )

        # Temporal mode parameters centered exactly on ts_train
        self.ts_train = np.asarray(ts_train, dtype=np.float64)
        # Prescribed cycles per scan, starting phase, transient location and sign.
        self.resp_freq, self.resp_phase, self.transient_t0, self.transient_sign = spec.breathing
        self.card_freq, self.card_phase = spec.cardiac

        # Compute exact training means of temporal curves to guarantee zero-temporal-mean gauge
        raw_tr = self._raw_temporal_modes(self.ts_train)  # [Nt, 3]
        self.mode_means = np.mean(raw_tr, axis=0)  # [3]

        # Scale amplitudes in normalized world units (keeps excursions <= ~22 mm per CONTRACT §4.2)
        self.resp_w = float((spec.resp_amp_mm * 0.98) * self.scene_scale)
        self.card_w = float((spec.cardiac_amp_mm * 1.15) * self.scene_scale)
        self.shear_w = float((spec.shear_amp_mm * 1.10) * self.scene_scale)

    def _raw_temporal_modes(self, t: np.ndarray) -> np.ndarray:
        """Return [T, 3] uncentered smooth temporal basis curves a_m(t)."""
        t = np.asarray(t, dtype=np.float64).reshape(-1)
        f_r = self.resp_freq
        ph_r = self.resp_phase
        kind = self.spec.motion_kind

        if kind == "amp_mod_drift":
            env = 0.72 + 0.35 * np.sin(2.0 * math.pi * 0.65 * t + 0.4)
            m0 = env * np.sin(2.0 * math.pi * f_r * t + ph_r) + 0.28 * (t - 0.5)
            m1 = 0.55 * env * np.cos(2.0 * math.pi * f_r * t + ph_r - 0.5)
            m2 = np.zeros_like(t)
        elif kind == "deep_transient_drift":
            trans = 0.75 * self.transient_sign * np.exp(-0.5 * ((t - self.transient_t0) / 0.11) ** 2)
            m0 = 0.72 * np.sin(2.0 * math.pi * f_r * t + ph_r) + trans + 0.25 * (t - 0.5)
            m1 = 0.50 * np.sin(2.0 * math.pi * f_r * t + ph_r + 0.8) - 0.35 * trans
            m2 = np.zeros_like(t)
        elif kind == "hysteresis_cardiac":
            env = 0.82 + 0.22 * np.cos(2.0 * math.pi * 0.55 * t)
            m0 = env * np.sin(2.0 * math.pi * f_r * t + ph_r) + 0.18 * (t - 0.5)
            m1 = env * np.sin(2.0 * math.pi * f_r * t + ph_r + 1.15)  # strong hysteresis
            m2 = np.sin(2.0 * math.pi * self.card_freq * t + self.card_phase) + 0.28 * np.sin(
                4.0 * math.pi * self.card_freq * t + 2.0 * self.card_phase
            )
        elif kind == "bilateral_cardiac_3mode":
            env = 0.80 + 0.25 * np.sin(2.0 * math.pi * 0.75 * t + 0.8)
            m0 = env * np.sin(2.0 * math.pi * f_r * t + ph_r) + 0.20 * (t - 0.5)
            m1 = env * np.cos(2.0 * math.pi * (f_r * 0.92) * t + ph_r + 0.6)
            m2 = np.sin(2.0 * math.pi * self.card_freq * t + self.card_phase)
        elif kind == "high_compression_shear":
            env = 0.78 + 0.30 * np.sin(2.0 * math.pi * 0.8 * t + 0.2)
            m0 = env * np.sin(2.0 * math.pi * f_r * t + ph_r) + 0.22 * np.sin(
                4.0 * math.pi * f_r * t + 2.0 * ph_r
            )
            m1 = env * np.cos(2.0 * math.pi * f_r * t + ph_r) - 0.22 * (t - 0.5)
            m2 = np.sin(2.0 * math.pi * self.card_freq * t + self.card_phase)
        elif kind == "large_excursion_hysteresis":
            trans = 0.55 * self.transient_sign * np.exp(-0.5 * ((t - self.transient_t0) / 0.13) ** 2)
            m0 = 0.88 * np.sin(2.0 * math.pi * f_r * t + ph_r) + trans + 0.18 * (t - 0.5)
            m1 = 0.80 * np.cos(2.0 * math.pi * f_r * t + ph_r + 0.35)
            m2 = np.zeros_like(t)
        else:
            raise ValueError(f"Unknown motion_kind {kind}")

        return np.stack([m0, m1, m2], axis=-1)

    def temporal_modes(self, t: np.ndarray) -> np.ndarray:
        """Return [T, 3] centered temporal modes with exact zero mean over ts_train."""
        return self._raw_temporal_modes(t) - self.mode_means[None, :]

    def _spatial_modes_and_grads(
        self, pts_world: torch.Tensor, dtype: torch.dtype = torch.float64
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Compute 3 spatial vector modes v_m(x0) [P, 3, 3] (mode, coord) and their spatial grads [P, 3, 3, 3] (mode, i, j)."""
        pts = pts_world.to(dtype=dtype)
        off = self.origin_tensor.to(dtype)
        rel = pts - off  # [P, 3]
        x, y, z = rel[:, 0], rel[:, 1], rel[:, 2]

        # Spine damping factor: near 0 at posterior spine (x~0, y~-0.38), ~1 anteriorly/laterally
        # Smooth envelope g_r(x, y, z) for primary respiratory motion
        sx_r, sy_r, sz_r = 0.62, 0.55, 0.58
        yc_r, zc_r = 0.12, self.diaph_z0 + 0.05
        arg_r = -0.5 * ((x / sx_r) ** 2 + ((y - yc_r) / sy_r) ** 2 + ((z - zc_r) / sz_r) ** 2)
        g_r = torch.exp(arg_r)
        dg_r_dx = g_r * (-x / (sx_r**2))
        dg_r_dy = g_r * (-(y - yc_r) / (sy_r**2))
        dg_r_dz = g_r * (-(z - zc_r) / (sz_r**2))

        # Spine mask: 1 - 0.85 * exp(-0.5 * ((x/0.18)^2 + ((y+0.38)/0.16)^2))
        arg_sp = -0.5 * ((x / 0.18) ** 2 + ((y + 0.38) / 0.16) ** 2)
        e_sp = 0.85 * torch.exp(arg_sp)
        m_sp = 1.0 - e_sp
        dm_sp_dx = e_sp * (x / (0.18**2))
        dm_sp_dy = e_sp * ((y + 0.38) / (0.16**2))
        dm_sp_dz = torch.zeros_like(x)

        w_r = g_r * m_sp
        dw_r_dx = dg_r_dx * m_sp + g_r * dm_sp_dx
        dw_r_dy = dg_r_dy * m_sp + g_r * dm_sp_dy
        dw_r_dz = dg_r_dz * m_sp + g_r * dm_sp_dz

        # Mode 0: Primary respiratory SI excursion + AP chest heave + strong anisotropic lung compression
        Ar = self.resp_w
        fx0 = 0.78 * x + 0.14 * (y + 0.10)
        fy0 = 0.50 + 0.85 * (y + 0.10)
        fz0 = -0.98 + 1.45 * (z - zc_r)

        v0x = Ar * fx0 * w_r
        v0y = Ar * fy0 * w_r
        v0z = Ar * fz0 * w_r

        dv0 = torch.zeros((pts.shape[0], 3, 3), device=pts.device, dtype=dtype)
        dv0[:, 0, 0] = Ar * (0.78 * w_r + fx0 * dw_r_dx)
        dv0[:, 0, 1] = Ar * (0.14 * w_r + fx0 * dw_r_dy)
        dv0[:, 0, 2] = Ar * (fx0 * dw_r_dz)
        dv0[:, 1, 0] = Ar * (fy0 * dw_r_dx)
        dv0[:, 1, 1] = Ar * (0.85 * w_r + fy0 * dw_r_dy)
        dv0[:, 1, 2] = Ar * (fy0 * dw_r_dz)
        dv0[:, 2, 0] = Ar * (fz0 * dw_r_dx)
        dv0[:, 2, 1] = Ar * (fz0 * dw_r_dy)
        dv0[:, 2, 2] = Ar * (1.45 * w_r + fz0 * dw_r_dz)

        # Mode 1: Out-of-phase hysteresis / bilateral asymmetry / pleural shear
        As = self.shear_w
        sx_s, sy_s, sz_s = 0.54, 0.46, 0.50
        zc_s = self.diaph_z0 + 0.18
        arg_s = -0.5 * ((x / sx_s) ** 2 + ((y - 0.05) / sy_s) ** 2 + ((z - zc_s) / sz_s) ** 2)
        g_s = torch.exp(arg_s)
        dg_s_dx = g_s * (-x / (sx_s**2))
        dg_s_dy = g_s * (-(y - 0.05) / (sy_s**2))
        dg_s_dz = g_s * (-(z - zc_s) / (sz_s**2))

        w_s = g_s * m_sp
        dw_s_dx = dg_s_dx * m_sp + g_s * dm_sp_dx
        dw_s_dy = dg_s_dy * m_sp + g_s * dm_sp_dy
        dw_s_dz = dg_s_dz * m_sp + g_s * dm_sp_dz

        bilat = 0.85 if self.spec.motion_kind == "bilateral_cardiac_3mode" else 0.45
        fx1 = 0.60 * (y - 0.05) + 0.55 * x
        fy1 = 0.72 + 0.45 * (y - 0.05) - 0.45 * (z - zc_s)
        fz1 = bilat * x - 0.55 * (y + 0.10) + 0.60 * (z - zc_s)

        v1x = As * fx1 * w_s
        v1y = As * fy1 * w_s
        v1z = As * fz1 * w_s

        dv1 = torch.zeros((pts.shape[0], 3, 3), device=pts.device, dtype=dtype)
        dv1[:, 0, 0] = As * (0.55 * w_s + fx1 * dw_s_dx)
        dv1[:, 0, 1] = As * (0.60 * w_s + fx1 * dw_s_dy)
        dv1[:, 0, 2] = As * (fx1 * dw_s_dz)
        dv1[:, 1, 0] = As * (fy1 * dw_s_dx)
        dv1[:, 1, 1] = As * (0.45 * w_s + fy1 * dw_s_dy)
        dv1[:, 1, 2] = As * (-0.45 * w_s + fy1 * dw_s_dz)
        dv1[:, 2, 0] = As * (bilat * w_s + fz1 * dw_s_dx)
        dv1[:, 2, 1] = As * (-0.55 * w_s + fz1 * dw_s_dy)
        dv1[:, 2, 2] = As * (0.60 * w_s + fz1 * dw_s_dz)

        # Mode 2: Localized cardiac radial contraction + slight twist around heart center
        Ac = self.card_w
        dx_c = x - self.heart_cx
        dy_c = y - self.heart_cy
        dz_c = z - self.heart_cz
        sc = 0.28
        arg_c = -0.5 * (dx_c**2 + dy_c**2 + dz_c**2) / (sc**2)
        g_c = torch.exp(arg_c)
        dg_c_dx = g_c * (-dx_c / (sc**2))
        dg_c_dy = g_c * (-dy_c / (sc**2))
        dg_c_dz = g_c * (-dz_c / (sc**2))

        fx2 = 1.6 * dx_c - 0.45 * dy_c
        fy2 = 1.6 * dy_c + 0.45 * dx_c
        fz2 = 1.1 * dz_c + 0.20

        v2x = Ac * fx2 * g_c
        v2y = Ac * fy2 * g_c
        v2z = Ac * fz2 * g_c

        dv2 = torch.zeros((pts.shape[0], 3, 3), device=pts.device, dtype=dtype)
        dv2[:, 0, 0] = Ac * (1.6 * g_c + fx2 * dg_c_dx)
        dv2[:, 0, 1] = Ac * (-0.45 * g_c + fx2 * dg_c_dy)
        dv2[:, 0, 2] = Ac * (fx2 * dg_c_dz)
        dv2[:, 1, 0] = Ac * (0.45 * g_c + fy2 * dg_c_dx)
        dv2[:, 1, 1] = Ac * (1.6 * g_c + fy2 * dg_c_dy)
        dv2[:, 1, 2] = Ac * (fy2 * dg_c_dz)
        dv2[:, 2, 0] = Ac * (fz2 * dg_c_dx)
        dv2[:, 2, 1] = Ac * (fz2 * dg_c_dy)
        dv2[:, 2, 2] = Ac * (1.1 * g_c + fz2 * dg_c_dz)

        v_modes = torch.stack(
            [
                torch.stack([v0x, v0y, v0z], dim=-1),
                torch.stack([v1x, v1y, v1z], dim=-1),
                torch.stack([v2x, v2y, v2z], dim=-1),
            ],
            dim=1,
        )  # [P, 3, 3]
        dv_modes = torch.stack([dv0, dv1, dv2], dim=1)  # [P, 3, 3, 3]
        return v_modes, dv_modes

    def displacement_and_jacobian(
        self, pts_world: torch.Tensor, timestamps: np.ndarray
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Evaluate u(x0, t) [T, P, 3] and K(x0, t) [T, P, 3, 3] in float32 on self.device."""
        pts = pts_world.to(device=self.device, dtype=torch.float64)
        a_np = self.temporal_modes(timestamps)  # [T, 3]
        a = torch.tensor(a_np, device=self.device, dtype=torch.float64)
        v_modes, dv_modes = self._spatial_modes_and_grads(pts)  # [P, 3, 3], [P, 3, 3, 3]
        disp = torch.einsum("tm,pmc->tpc", a, v_modes)
        eye = torch.eye(3, device=self.device, dtype=torch.float64)[None, None, :, :]
        jac = eye + torch.einsum("tm,pmij->tpij", a, dv_modes)
        return disp.to(dtype=torch.float32), jac.to(dtype=torch.float32)

    def _volume_kernel(self, name, points):
        """Replay fixed-shape operations within one subject, without caching values.

        The returned scratch buffers are consumed before the next call to
        the same kernel. Newton stopping and all sampling remain eager.
        """
        def evaluate(x):
            if name == "modes":
                return self._spatial_modes_and_grads(x, dtype=torch.float32)
            return self.reference_attenuation(x)

        if not points.is_cuda or torch.is_grad_enabled():
            return evaluate(points)
        key = (name, points.shape, points.dtype)
        if key not in self.graphs:
            static = torch.empty_like(points)
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph):
                out = evaluate(static)
            self.graphs[key] = graph, static, out
        graph, static, out = self.graphs[key]
        static.copy_(points)
        graph.replay()
        return out

    def inverse_warp(self, pts_target: torch.Tensor, t: float, n_iter: int = 6) -> Tuple[torch.Tensor, torch.Tensor]:
        """Solve D(x0, t) = pts_target via batched float32 Newton iterations using exact Jacobian."""
        x_tgt = pts_target.to(device=self.device, dtype=torch.float32)
        a_np = self.temporal_modes(np.array([t], dtype=np.float64))[0]  # [3]
        a = torch.tensor(a_np, device=self.device, dtype=torch.float32)
        eye = torch.eye(3, device=self.device, dtype=torch.float32)[None, :, :]

        # Initial guess
        v0, _ = self._volume_kernel("modes", x_tgt)
        x0 = x_tgt - torch.einsum("m,pmc->pc", a, v0)
        for _ in range(n_iter):
            v_m, dv_m = self._volume_kernel("modes", x0)
            u = torch.einsum("m,pmc->pc", a, v_m)
            res = x0 + u - x_tgt  # [P, 3]
            if float(res.abs().max().item()) < 2e-5:
                break
            K = eye + torch.einsum("m,pmij->pij", a, dv_m)
            step = torch.linalg.solve(K, res.unsqueeze(-1)).squeeze(-1)
            x0 = x0 - step
        # Recompute at the converged footpoint even if Newton used its full budget.
        _, dv = self._volume_kernel("modes", x0)
        K = eye + torch.einsum("m,pmij->pij", a, dv)
        det = torch.sum(K[:, 0] * torch.linalg.cross(K[:, 1], K[:, 2]), dim=1)
        if not (det > 0).all():
            raise ValueError("Folded material map in reference")
        return x0, det

    def reference_attenuation(self, pts_world: torch.Tensor) -> torch.Tensor:
        """Evaluate canonical thoracic/upper-abdominal linear attenuation mu(x0) in mm^-1."""
        pts = pts_world.to(device=self.device, dtype=torch.float32)
        off = self.origin_tensor.float()
        rel = pts - off
        x, y, z = rel[:, 0], rel[:, 1], rel[:, 2]

        # 1. Torso envelope (smooth elliptic cylinder kept strictly inside cone-beam vertical FOV!)
        r_torso = torch.sqrt((x / self.torso_rx) ** 2 + (y / self.torso_ry) ** 2 + 1e-8)
        torso_xy = _smooth_step(r_torso - 1.0, sharpness=15.0)
        torso_z = _smooth_step(torch.abs(z) - 0.72, sharpness=15.0)
        torso = torso_xy * torso_z
        mu = 0.0165 * torso

        # 2. Curved diaphragm surface separating thorax (above) from liver/abdomen (below)
        diaph_z = (
            self.diaph_z0
            + 0.05 * torch.tanh(2.5 * x)
            + 0.08 * torch.exp(-((x - 0.25) ** 2 + (y - 0.02) ** 2) / 0.14)
            + 0.05 * torch.exp(-((x + 0.25) ** 2 + (y - 0.02) ** 2) / 0.14)
            - 0.08 * (y + 0.05) ** 2
        )
        above_diaph = _smooth_step(diaph_z - z, sharpness=18.0)
        below_diaph = 1.0 - above_diaph

        # 3. Left & right lung cavities (above diaphragm, inside chest wall)
        # Include realistic smooth dorsal-ventral gravitational density gradient in lung parenchyma
        r_rlung = torch.sqrt(((x - 0.28) / 0.25) ** 2 + ((y - 0.02) / 0.32) ** 2 + ((z - 0.15) / 0.48) ** 2 + 1e-8)
        r_llung = torch.sqrt(((x + 0.28) / 0.23) ** 2 + ((y - 0.01) / 0.31) ** 2 + ((z - 0.16) / 0.47) ** 2 + 1e-8)
        rlung = _smooth_step(r_rlung - 1.0, sharpness=14.0) * above_diaph
        llung = _smooth_step(r_llung - 1.0, sharpness=14.0) * above_diaph
        lungs = torch.clamp(rlung + llung, 0.0, 1.0) * torso
        lung_mu = 0.0046 - 0.0010 * y + 0.0012 * torch.exp(-((x.abs() - 0.18) ** 2 + y**2) / 0.06)
        mu = mu * (1.0 - lungs) + lung_mu * lungs

        # 4. Pulmonary vascular trees (branching curved vessels inside lungs for rich texture)
        vess = torch.zeros_like(mu)
        branches = [
            (1.0, 0.22, 0.20, 0.30, 0.060),
            (1.0, -0.24, 0.06, -0.22, 0.062),
            (1.0, 0.05, 0.36, 0.16, 0.056),
            (-1.0, 0.20, 0.22, 0.26, 0.060),
            (-1.0, -0.20, 0.08, -0.18, 0.058),
            (-1.0, -0.05, 0.38, 0.20, 0.056),
        ]
        for sx, ys, z0, zs, w in branches:
            t_param = torch.clamp(sx * x / 0.46, 0.15, 0.95)
            yc = 0.02 + ys * t_param
            zc = z0 + zs * (t_param - 0.45)
            d2 = (y - yc) ** 2 + (z - zc) ** 2
            tube = torch.exp(-0.5 * d2 / (w**2)) * _smooth_step(0.10 - sx * x, sharpness=16.0)
            vess = torch.maximum(vess, tube)
        mu = mu + 0.0100 * vess * lungs

        # 5. Liver (right upper abdomen below diaphragm) & spleen/soft organs
        r_liver = torch.sqrt(((x - 0.22) / 0.33) ** 2 + ((y - 0.02) / 0.31) ** 2 + ((z - (self.diaph_z0 - 0.22)) / 0.25) ** 2 + 1e-8)
        liver = _smooth_step(r_liver - 1.0, sharpness=15.0) * below_diaph * torso
        mu = mu + 0.0042 * liver

        # 6. Heart (left anterior mediastinum)
        r_heart = torch.sqrt(
            ((x - self.heart_cx) / 0.19) ** 2
            + ((y - self.heart_cy) / 0.17) ** 2
            + ((z - self.heart_cz) / 0.20) ** 2
            + 1e-8
        )
        heart = _smooth_step(r_heart - 1.0, sharpness=15.0) * torso
        mu = mu * (1.0 - heart) + 0.0210 * heart

        # 7. Trachea (central superior airway)
        r_trach = torch.sqrt((x / 0.062) ** 2 + ((y + 0.08) / 0.062) ** 2 + 1e-8)
        trach = _smooth_step(r_trach - 1.0, sharpness=16.0) * _smooth_step(0.14 - z, sharpness=16.0) * torso
        mu = mu * (1.0 - trach) + 0.0008 * trach

        # 8. Spine (posterior vertebral column)
        r_spine = torch.sqrt((x / 0.110) ** 2 + ((y + 0.35) / 0.110) ** 2 + 1e-8)
        spine = _smooth_step(r_spine - 1.0, sharpness=15.0) * torso
        vertebra_mod = 0.90 + 0.10 * torch.cos(2.0 * math.pi * z / 0.26)
        mu = mu * (1.0 - spine) + (0.0310 * vertebra_mod) * spine

        # 9. Rib cage (smooth curved bony arcs around chest wall)
        r_rib_ring = torch.sqrt((x / (self.torso_rx - 0.06)) ** 2 + (y / (self.torso_ry - 0.05)) ** 2 + 1e-8)
        rib_shell = torch.exp(-0.5 * ((r_rib_ring - 0.94) / 0.072) ** 2)
        rib_z_wave = torch.clamp(torch.cos(2.0 * math.pi * (z + 0.04) / 0.28) - 0.10, 0.0, 1.0) / 0.90
        rib_mask = rib_shell * rib_z_wave * _smooth_step(-0.44 - z, sharpness=15.0) * _smooth_step(z - 0.60, sharpness=15.0) * torso
        mu = mu + 0.0110 * rib_mask

        # 10. Pulmonary nodules / tumors (1-2 solid lesions in moving lungs)
        for cx, cy, cz, rad in self.tumors_rel:
            r_tum = torch.sqrt(((x - cx) / rad) ** 2 + ((y - cy) / (rad * 0.95)) ** 2 + ((z - cz) / (rad * 1.05)) ** 2 + 1e-8)
            tum = _smooth_step(r_tum - 1.0, sharpness=16.0) * torso
            mu = mu * (1.0 - tum) + 0.0215 * tum

        return torch.clamp(mu * self.mu_scale, min=0.0)

    def voxel_centers(self) -> torch.Tensor:
        """Voxel center coordinates [Nx, Ny, Nz, 3] in normalized world units per CONTRACT §2.1."""
        axes = []
        for a in range(3):
            nv = int(self.n_voxel[a])
            dv = float(self.d_voxel_w[a])
            sv = float(self.s_voxel_w[a])
            origin_min = float(self.off_origin_w[a]) - 0.5 * sv
            coords = origin_min + (torch.arange(nv, device=self.device, dtype=torch.float32) + 0.5) * dv
            axes.append(coords)
        gx, gy, gz = torch.meshgrid(axes[0], axes[1], axes[2], indexing="ij")
        return torch.stack([gx, gy, gz], dim=-1)  # [Nx, Ny, Nz, 3]

    def volume_at_time(self, t: float, voxel_centers_flat: torch.Tensor) -> torch.Tensor:
        """Clean reference volume at time t: phi_0(D^-1(x,t))/det K(D^-1(x,t),t) shaped [Nx, Ny, Nz]."""
        x0, det = self.inverse_warp(voxel_centers_flat, t)
        mu = self._volume_kernel("attenuation", x0) / det
        return mu.reshape(int(self.n_voxel[0]), int(self.n_voxel[1]), int(self.n_voxel[2]))


def raycast_volume_clean(
    vol: torch.Tensor,
    angle: float,
    off_u_mm: float,
    off_v_mm: float,
    scanner_cfg: dict,
    scene_scale: float,
) -> np.ndarray:
    """Exact CONTRACT §5.2 clean cone-beam ray integral (mm-units) using 160 equally spaced samples."""
    device = vol.device
    W, H = int(scanner_cfg["nDetector"][0]), int(scanner_cfg["nDetector"][1])
    du_w, dv_w = float(scanner_cfg["dDetector"][0]), float(scanner_cfg["dDetector"][1])
    DSD_w, DSO_w = float(scanner_cfg["DSD"]), float(scanner_cfg["DSO"])
    off_u_w = float(off_u_mm) * scene_scale
    off_v_w = float(off_v_mm) * scene_scale

    u_idx = torch.arange(W, device=device, dtype=torch.float32)
    v_idx = torch.arange(H, device=device, dtype=torch.float32)
    vv, uu = torch.meshgrid(v_idx, u_idx, indexing="ij")

    xc_zc = ((uu + 0.5 - W * 0.5) * du_w + off_u_w) / DSD_w
    yc_zc = ((vv + 0.5 - H * 0.5) * dv_w - off_v_w) / DSD_w
    dirs_cam = torch.stack([xc_zc, yc_zc, torch.ones_like(xc_zc)], dim=-1)
    dirs_cam = dirs_cam / torch.linalg.norm(dirs_cam, dim=-1, keepdim=True)

    c2w = angle2pose(DSO_w, float(angle))
    rot_t = torch.tensor(c2w[:3, :3], device=device, dtype=torch.float32)
    src_t = torch.tensor(c2w[:3, 3], device=device, dtype=torch.float32)
    dirs_w = torch.einsum("ij,hwj->hwi", rot_t, dirs_cam)

    half_diag = 0.5 * float(np.linalg.norm(scanner_cfg["sVoxel"]))
    s_near = DSO_w - (half_diag + 0.05)
    s_far = DSO_w + (half_diag + 0.05)
    n_samples = 160
    s_vals = torch.linspace(s_near, s_far, n_samples, device=device, dtype=torch.float32)
    ds_mm = float((s_far - s_near) / (n_samples - 1) / scene_scale)

    pts_ray = src_t[None, None, None, :] + dirs_w[:, :, None, :] * s_vals[None, None, :, None]
    off_t = torch.tensor(scanner_cfg["offOrigin"], device=device, dtype=torch.float32)
    half_sv = torch.tensor(scanner_cfg["sVoxel"], device=device, dtype=torch.float32) * 0.5
    grid_zyx = ((pts_ray - off_t) / half_sv)[..., [2, 1, 0]].unsqueeze(0)

    sampled = F.grid_sample(
        vol.unsqueeze(0).unsqueeze(0),
        grid_zyx,
        mode="bilinear",
        padding_mode="zeros",
        align_corners=False,
    )[0, 0]  # [H, W, 160]
    proj_mm = sampled.sum(dim=-1) * ds_mm
    return proj_mm.detach().cpu().numpy().astype(np.float32)


def _scatter_convolve(arr: np.ndarray) -> np.ndarray:
    """Separable 9-tap convolution with weights proportional to exp(-i^2/8), i=-4..4.

    Edges reflect without repeating endpoint (-1 -> 1, W -> W-2) per CONTRACT §4.1.
    """
    idx = np.arange(-4, 5, dtype=np.float64)
    w = np.exp(-(idx**2) / 8.0)
    w = w / np.sum(w)

    # Pad with np.pad mode='reflect' (which maps -1 -> 1 and N -> N-2 without repeating endpoint!)
    x = np.asarray(arr, dtype=np.float64)
    # Convolve along axis 0 (height)
    xp = np.pad(x, ((4, 4), (0, 0)), mode="reflect")
    tmp = np.zeros_like(x)
    for k in range(9):
        tmp += w[k] * xp[k : k + x.shape[0], :]
    # Convolve along axis 1 (width)
    tp = np.pad(tmp, ((0, 0), (4, 4)), mode="reflect")
    out = np.zeros_like(x)
    for k in range(9):
        out += w[k] * tp[:, k : k + x.shape[1]]
    return out


def tag_readout(phantom, vol_ref, centers, angles, ts, actual_mm, spec):
    """Synthetic single-view QA feature localizer. Only noisy panel positions leave here."""
    rng = np.random.default_rng(spec.seed + 937)
    # Stratification keeps the mobile phantom instrumented throughout the material.
    from scipy.stats import qmc
    candidates = qmc.Sobol(3, scramble=True, seed=spec.seed).random_base2(12)
    ijk = (candidates * phantom.n_voxel).astype(int)
    selected = ijk[vol_ref[tuple(ijk.T)] > 0.002][:256]
    ref = torch.as_tensor(centers[tuple(selected.T)], device=phantom.device)
    disp, _ = phantom.displacement_and_jacobian(ref, ts)
    world = (ref + disp).cpu().numpy() / phantom.scene_scale
    # Interleave a rigid orthogonal localizer. No simultaneous stereo pairs.
    tag_angles = angles.copy()
    tag_angles[::3] += np.pi / 2
    offsets = actual_mm.copy()
    offsets[::3] = 0
    poses = np.stack([angle2pose(spec.dso_mm, theta) for theta in tag_angles])
    cam = (world - poses[:, None, :3, 3]) @ poses[:, :3, :3]
    uv = spec.dsd_mm * cam[..., :2] / cam[..., 2:]
    uv -= offsets[:, None] * np.array([1., -1.])
    visible = np.all(abs(uv) < np.array(spec.n_detector) * spec.d_detector_mm / 2, axis=-1)
    visible &= rng.random(visible.shape) > 0.12
    uv += rng.normal(size=uv.shape) * 0.48
    uv += rng.normal(size=uv.shape) * 8.0 * (rng.random(visible.shape) < 0.025)[..., None]
    uv[~visible] = 0
    return uv.astype(np.float32), visible


def generate_hidden_case(spec: RegimeSpec, device: str = "cuda") -> Dict[str, object]:
    """Generate a complete hidden scan dict (public NPZ payload + ground truth for scoring)."""
    rng = np.random.RandomState(spec.seed + 1000)
    nt = spec.nt

    # 1. Timestamps (strictly increasing in [0, 1]) & gantry angles
    if spec.nonuniform_ts:
        # Smooth non-uniform spacing (slower / faster gantry cadence)
        u = np.linspace(0.0, 1.0, nt, dtype=np.float64)
        gaps = 1.0 + 0.35 * np.sin(2.0 * math.pi * 1.5 * u + 0.5) + rng.uniform(-0.12, 0.12, size=nt)
        gaps = np.clip(gaps, 0.45, 1.8)
        ts = np.cumsum(gaps)
        ts = (ts - ts[0]) / (ts[-1] - ts[0])
        ts[0] = 0.0
        ts[-1] = 1.0
    else:
        ts = np.linspace(0.0, 1.0, nt, dtype=np.float64)

    arc_rad = math.radians(spec.arc_deg)
    angle_offset = float(rng.uniform(0.0, 0.4))
    if spec.arc_deg >= 359.5:
        angles = angle_offset + np.linspace(0.0, arc_rad, nt, endpoint=False, dtype=np.float64)
    else:
        angles = angle_offset + np.linspace(0.0, arc_rad, nt, endpoint=True, dtype=np.float64)

    # Held-out 6 unseen views/timestamps inside arc and (0, 1)
    ts_held = np.array([0.09, 0.24, 0.41, 0.58, 0.75, 0.91], dtype=np.float32)
    # Test the transported volume away from the instantaneous training ray.
    held_angles = angles[0] + ((np.interp(ts_held, ts, angles) - angles[0]
                               + 0.37 * arc_rad) % arc_rad)

    # 2. Build phantom & normalized scanner config
    phantom = DynamicThoraxPhantom(spec, ts, device=device)
    n_voxel = np.array(spec.n_voxel, dtype=np.int32)
    d_voxel = np.full(3, spec.d_voxel_mm, dtype=np.float32)
    s_voxel = n_voxel.astype(np.float64) * d_voxel.astype(np.float64)
    n_detector = np.array(spec.n_detector, dtype=np.int32)  # [W, H]
    d_detector = np.full(2, spec.d_detector_mm, dtype=np.float32)
    s_detector = n_detector.astype(np.float64) * d_detector.astype(np.float64)
    off_origin = np.array(spec.off_origin_mm, dtype=np.float32)
    scene_scale = phantom.scene_scale

    # Nominal offDetector [2, Nt] in mm
    off_det_nom = np.zeros((2, nt), dtype=np.float32)
    off_det_nom[0, :] = float(spec.off_detector_u_mm)
    off_det_nom[1, :] = float(spec.off_detector_v_mm)

    scanner_cfg = {
        "DSD": float(spec.dsd_mm * scene_scale),
        "DSO": float(spec.dso_mm * scene_scale),
        "nVoxel": n_voxel.tolist(),
        "dVoxel": (d_voxel.astype(np.float64) * scene_scale).tolist(),
        "sVoxel": (s_voxel * scene_scale).tolist(),
        "nDetector": n_detector.tolist(),
        "dDetector": (d_detector.astype(np.float64) * scene_scale).tolist(),
        "sDetector": (s_detector * scene_scale).tolist(),
        "offOrigin": (off_origin.astype(np.float64) * scene_scale).tolist(),
        "offDetector": (off_det_nom.astype(np.float64) * scene_scale).tolist(),
        "mode": "cone",
    }

    # 3. True panel flex shift [Nt, 2] in mm (within +-16 mm)
    shift_u = (
        spec.flex_amp_mm * 0.72 * np.sin(angles + 0.3)
        + spec.flex_amp_mm * 0.32 * (ts - 0.5)
    )
    shift_v = (
        spec.flex_amp_mm * 0.65 * np.cos(angles - 0.4)
        - spec.flex_amp_mm * 0.25 * np.sin(2.0 * angles)
    )
    if spec.flex_step_mm != 0.0:
        step_idx = nt // 2
        shift_u[step_idx:] += spec.flex_step_mm
        shift_v[step_idx:] -= 0.7 * spec.flex_step_mm
    shift_true = np.stack([shift_u, shift_v], axis=-1)
    shift_true = np.clip(shift_true, -14.5, 14.5).astype(np.float32)

    # 4. Telemetry: soft, scatter, gain, retain, gauge, monitor
    if spec.soft_mode == "drift":
        soft = np.clip(0.35 + 0.28 * np.sin(2.0 * math.pi * ts + 0.4) + 0.15 * ts, 0.05, 0.95)
    elif spec.soft_mode == "switch":
        soft = np.where((np.arange(nt) // 4) % 2 == 0, 0.20, 0.80) + rng.uniform(-0.04, 0.04, size=nt)
        soft = np.clip(soft, 0.05, 0.95)
    elif spec.soft_mode == "rapid_switch":
        soft = np.where(np.arange(nt) % 2 == 0, 0.12, 0.88) + rng.uniform(-0.03, 0.03, size=nt)
        soft = np.clip(soft, 0.05, 0.95)
    else:
        soft = np.full(nt, 0.5, dtype=np.float64)
    soft = soft.astype(np.float32)

    s_lo, s_hi = spec.scatter_range
    scatter = (
        0.5 * (s_lo + s_hi)
        + 0.42 * (s_hi - s_lo) * np.cos(2.0 * angles + 0.3)
        + rng.uniform(-0.08, 0.08, size=nt) * (s_hi - s_lo)
    )
    scatter = np.clip(scatter, s_lo, s_hi).astype(np.float32)

    if spec.gain_mode == "smooth":
        gain = 1.0 + 0.12 * np.sin(2.0 * math.pi * ts + 0.5)
    elif spec.gain_mode == "jump":
        gain = 1.0 + 0.08 * np.cos(2.0 * math.pi * ts)
        gain[nt // 3 :] *= 1.18
        gain[(2 * nt) // 3 :] *= 0.82
    elif spec.gain_mode == "multi_jump":
        gain = np.ones(nt, dtype=np.float64)
        for seg_i, mult in enumerate([0.85, 1.24, 0.78, 1.16]):
            a0 = (seg_i * nt) // 4
            a1 = ((seg_i + 1) * nt) // 4 if seg_i < 3 else nt
            gain[a0:a1] = mult + 0.04 * np.sin(4.0 * math.pi * ts[a0:a1])
    else:
        gain = np.ones(nt, dtype=np.float64)
    gain = np.clip(gain, 0.65, 1.45).astype(np.float64)

    mix = np.array(spec.mix, dtype=np.float32)
    retain = np.zeros((nt, 2), dtype=np.float64)
    retain[:, 0] = np.clip(0.55 + 0.12 * np.sin(3.0 * ts), 0.25, 0.85)
    retain[:, 1] = np.clip(0.84 + 0.07 * np.cos(2.0 * ts), 0.60, 0.95)
    if spec.retain_mode in ("resets", "resets_holds"):
        retain[nt // 4, 0] = 0.0
        retain[(3 * nt) // 4, 1] = 0.0
        retain[nt // 2, :] = 0.0
    if spec.retain_mode == "resets_holds":
        retain[0, 1] = 1.0  # hold initial zero state on exposure 0
        retain[nt // 3, 0] = 1.0
        retain[(2 * nt) // 3, 1] = 1.0
    retain = retain.astype(np.float32)

    # Gauge readings [Nt, 8]: d_k . (cos(j*pi/8), sin(j*pi/8)) + N(0, 0.22^2) + <=1 outlier
    j_idx = np.arange(8, dtype=np.float64)
    basis_g = np.stack([np.cos(j_idx * math.pi / 8.0), np.sin(j_idx * math.pi / 8.0)], axis=-1)  # [8, 2]
    gauge = shift_true.astype(np.float64) @ basis_g.T + rng.normal(0.0, 0.22, size=(nt, 8))
    for k in range(nt):
        if rng.rand() < spec.outlier_prob:
            ch = int(rng.randint(0, 8))
            gauge[k, ch] += float(rng.choice([-1.0, 1.0]) * rng.uniform(3.5, 11.0))
    gauge = gauge.astype(np.float32)

    # Monitor readings [Nt, 7]: g_k + N(0, 0.003^2) + <=1 outlier
    monitor = gain[:, None] + rng.normal(0.0, 0.003, size=(nt, 7))
    for k in range(nt):
        if rng.rand() < spec.outlier_prob:
            ch = int(rng.randint(0, 7))
            monitor[k, ch] += float(rng.choice([-1.0, 1.0]) * rng.uniform(0.08, 0.30))
    monitor = monitor.astype(np.float32)

    # 5. Ray-cast clean monochromatic projections on ACTUAL displaced panel
    vox_centers = phantom.voxel_centers()  # [Nx, Ny, Nz, 3]
    vox_flat = vox_centers.reshape(-1, 3)

    W, H = int(n_detector[0]), int(n_detector[1])
    P_clean_train = np.zeros((nt, H, W), dtype=np.float32)
    with torch.no_grad():
        for k in range(nt):
            vol_k = phantom.volume_at_time(float(ts[k]), vox_flat)
            P_clean_train[k] = raycast_volume_clean(
                vol_k,
                float(angles[k]),
                float(off_det_nom[0, k] + shift_true[k, 0]),
                float(off_det_nom[1, k] + shift_true[k, 1]),
                scanner_cfg,
                scene_scale,
            )

    # 6. Apply exact physical acquisition law (§4.1): spectral -> scatter -> gain -> Poisson -> 2-stage lag -> read noise -> -log
    i0 = float(spec.i0)
    sigma_e = float(spec.sigma_e)
    b0, b1 = float(mix[0]), float(mix[1])
    H0 = np.zeros((H, W), dtype=np.float64)
    H1 = np.zeros((H, W), dtype=np.float64)
    trapped = np.zeros_like(H0)
    raw_projs = np.zeros((nt, H, W), dtype=np.float32)

    for k in range(nt):
        Pk = P_clean_train[k].astype(np.float64)
        fk = float(soft[k])
        sk = float(scatter[k])
        gk = float(gain[k])
        Tk = fk * np.exp(-1.31 * Pk) + (1.0 - fk) * np.exp(-0.79 * Pk)
        Fk = gk * (Tk + sk * _scatter_convolve(1.0 - Tk))
        lam = np.maximum(i0 * Fk, 1e-6)
        Xk = rng.poisson(lam).astype(np.float64) / i0

        r0, r1 = float(retain[k, 0]), float(retain[k, 1])
        # Dose-dependent collection efficiency and charge sharing. Trap occupancy
        # follows deposited dose even when either electronic lag bank resets.
        load = 0.65 * trapped + 0.35 * trapped.mean(axis=0, keepdims=True)
        eta = 1.0 / (1 + (0.14 + 0.18 * fk) * load)
        q = eta * Xk / (1 + 0.095 * Xk)
        shared = 0.84 * q + 0.16 * _scatter_convolve(q)
        trapped = 0.92 * trapped + 0.08 * Xk
        H0 = r0 * H0 + (1.0 - r0) * shared
        H1 = r1 * H1 + (1.0 - r1) * shared
        eps = rng.normal(0.0, sigma_e / i0, size=(H, W))
        Yk = (1.0 - b0 - b1) * shared + b0 * H0 + b1 * H1 + eps
        raw_projs[k] = (-np.log(np.maximum(Yk, 1.0 / i0))).astype(np.float32)

    # 7. Defective pixels & up to 2 intermittent single-pixel readout stripes (AFTER lag/noise!)
    invalid = np.zeros((nt, H, W), dtype=bool)
    persistent_mask = rng.rand(H, W) < spec.defect_frac
    invalid[:, persistent_mask] = True
    for s_i in range(spec.n_stripes):
        # Intermittent stripe active on ~14% of views (at least 3 views)
        active_views = rng.rand(nt) < 0.14
        if int(np.sum(active_views)) < 3:
            pick = rng.choice(nt, size=min(3, nt), replace=False)
            active_views[pick] = True
        if s_i % 2 == 0:
            row = int(rng.randint(5, H - 5))
            invalid[active_views, row, :] = True
        else:
            col = int(rng.randint(5, W - 5))
            invalid[active_views, :, col] = True

    # Corrupt flagged sites with adversarial non-physical readouts
    corrupt_vals = rng.choice(
        np.array([-0.85, 0.0, 4.5, 7.2], dtype=np.float32),
        size=int(np.sum(invalid)),
    )
    raw_projs[invalid] = corrupt_vals

    # 8. Ground truth evaluation targets: 8 evenly spaced volumes, 6 held-out projections, ROI masks, GT DVF/Jac
    ts_eval = np.linspace(0.0, 1.0, 8, dtype=np.float32)
    gt_vols = np.zeros((len(ts_eval), int(n_voxel[0]), int(n_voxel[1]), int(n_voxel[2])), dtype=np.float32)
    with torch.no_grad():
        vol_ref = phantom.reference_attenuation(vox_flat).reshape(
            int(n_voxel[0]), int(n_voxel[1]), int(n_voxel[2])
        )
        for ti, t_val in enumerate(ts_eval):
            gt_vols[ti] = phantom.volume_at_time(float(t_val), vox_flat).cpu().numpy()

        # Held-out clean projections at nominal camera offsets
        gt_heldout_projs = np.zeros((len(ts_held), H, W), dtype=np.float32)
        for hi in range(len(ts_held)):
            vol_h = phantom.volume_at_time(float(ts_held[hi]), vox_flat)
            gt_heldout_projs[hi] = raycast_volume_clean(
                vol_h,
                float(held_angles[hi]),
                float(spec.off_detector_u_mm),
                float(spec.off_detector_v_mm),
                scanner_cfg,
                scene_scale,
            )

        # Compute FOV mask & moving ROI mask per CONTRACT §5.2
        vc_np = vox_centers.cpu().numpy()
        fov_mask = (vc_np[..., 0] ** 2 + vc_np[..., 1] ** 2) <= (0.82**2)

        # Evaluate GT disp over ts_eval on all voxels to identify moving ROI (max_t ||u|| > 0.035)
        # Process in chunks to keep GPU memory low
        disp_eval_all = np.zeros((len(ts_eval), vox_flat.shape[0], 3), dtype=np.float32)
        chunk = 65536
        for s0 in range(0, vox_flat.shape[0], chunk):
            s1 = min(s0 + chunk, vox_flat.shape[0])
            d_c, _ = phantom.displacement_and_jacobian(vox_flat[s0:s1], ts_eval)
            disp_eval_all[:, s0:s1, :] = d_c.cpu().numpy()

        max_disp = np.max(np.linalg.norm(disp_eval_all, axis=-1), axis=0).reshape(
            int(n_voxel[0]), int(n_voxel[1]), int(n_voxel[2])
        )
        vol_ref_np = vol_ref.cpu().numpy()
        moving_mask = fov_mask & (vol_ref_np > 0.002) & (max_disp > 0.035)

        mov_pts_world = vc_np[moving_mask].astype(np.float32)  # [P_mov, 3]
        mov_pts_t = torch.tensor(mov_pts_world, device=phantom.device, dtype=torch.float32)
        gt_mov_disp, gt_mov_jac = phantom.displacement_and_jacobian(mov_pts_t, ts_eval)
        gt_mov_disp_np = gt_mov_disp.cpu().numpy()  # [8, P_mov, 3]
        gt_mov_det_np = torch.linalg.det(gt_mov_jac).cpu().numpy()  # [8, P_mov]

        tumor_pts_t = torch.tensor(phantom.tumor_centers_world, device=phantom.device, dtype=torch.float32)
        gt_tumor_disp, _ = phantom.displacement_and_jacobian(tumor_pts_t, ts_eval)
        gt_tumor_disp_np = gt_tumor_disp.cpu().numpy()  # [8, M_tum, 3]

    tags, visible = tag_readout(phantom, vol_ref_np, vc_np, angles, ts,
                                off_det_nom.T + shift_true, spec)
    npz_payload = {
        "tag_uv": tags,
        "tag_valid": visible,
        "projections": raw_projs,
        "angles": angles.astype(np.float32),
        "timestamps": ts.astype(np.float32),
        "DSD": np.float32(spec.dsd_mm),
        "DSO": np.float32(spec.dso_mm),
        "nVoxel": n_voxel,
        "dVoxel": d_voxel,
        "nDetector": n_detector,
        "dDetector": d_detector,
        "offOrigin": off_origin,
        "offDetector": off_det_nom,
        "mode": np.array("cone"),
        "invalid": invalid,
        "gauge": gauge,
        "monitor": monitor,
        "soft": soft,
        "scatter": scatter,
        "mix": mix,
        "retain": retain,
    }

    gt_payload = {
        "spec": spec,
        "scanner_cfg": scanner_cfg,
        "scene_scale": float(scene_scale),
        "P_clean_train": P_clean_train,
        "shift_true": shift_true,
        "ts_eval": ts_eval,
        "gt_vols": gt_vols,
        "fov_mask": fov_mask,
        "moving_mask": moving_mask,
        "mov_pts_world": mov_pts_world,
        "gt_mov_disp": gt_mov_disp_np,
        "gt_mov_det": gt_mov_det_np,
        "tumor_centers_world": phantom.tumor_centers_world,
        "gt_tumor_disp": gt_tumor_disp_np,
        "ts_held": ts_held,
        "held_angles": held_angles.astype(np.float32),
        "gt_heldout_projs": gt_heldout_projs,
        "off_det_held_mm": np.array([spec.off_detector_u_mm, spec.off_detector_v_mm], dtype=np.float32),
    }
    return {"npz": npz_payload, "gt": gt_payload}
