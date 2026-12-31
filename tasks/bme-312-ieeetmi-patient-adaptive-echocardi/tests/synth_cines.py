"""Independent synthetic apical cardiac ultrasound cine generator.

Generates 8 distinct clinical/physical regimes (10 cines each = 80 scored cines)
plus adversarial interface/boundary/prefix-causality test cines strictly from
CONTRACT.md specifications (18 frames at 25 ms = 450 ms cardiac window).
"""

from dataclasses import dataclass
from typing import List, Tuple
import numpy as np
from scipy.ndimage import gaussian_filter


H = 96
W = 96
N_FRAMES = 18
Z_DEPTH = ((np.arange(H, dtype=np.float64) - 47.5) / 47.5)[:, None]


def bilinear_resample_edge(img: np.ndarray, rr: np.ndarray, cc: np.ndarray) -> np.ndarray:
    """Exact bilinear resampling with edge replication on a (H, W) array."""
    h, w = img.shape
    r = np.clip(rr, 0.0, h - 1.0)
    c = np.clip(cc, 0.0, w - 1.0)
    r0 = np.floor(r).astype(np.int64)
    c0 = np.floor(c).astype(np.int64)
    r1 = np.minimum(r0 + 1, h - 1)
    c1 = np.minimum(c0 + 1, w - 1)
    dr = r - r0
    dc = c - c0
    v00 = img[r0, c0]
    v01 = img[r0, c1]
    v10 = img[r1, c0]
    v11 = img[r1, c1]
    return (
        v00 * (1.0 - dr) * (1.0 - dc)
        + v01 * (1.0 - dr) * dc
        + v10 * dr * (1.0 - dc)
        + v11 * dr * dc
    )


def _correlated_field(rng: np.random.Generator, sigma_r: float, sigma_j: float) -> np.ndarray:
    raw = rng.standard_normal((H, W))
    filt = gaussian_filter(raw, sigma=(sigma_r, sigma_j), mode="nearest")
    std = float(np.std(filt))
    if std > 1e-12:
        filt = filt / std
    return filt


def _sigmoid(x: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-np.clip(x, -40.0, 40.0)))


@dataclass(frozen=True)
class RegimeConfig:
    name: str
    description: str
    contraction_range: Tuple[float, float]
    cycles_450ms_range: Tuple[float, float]
    rotation_range: Tuple[float, float]
    drift_range: Tuple[float, float]
    step_prob: float
    step_mag_range: Tuple[float, float]
    innov_rms_range: Tuple[float, float]
    innov_rho: float
    global_tgc_range: Tuple[float, float]
    shadow_prob: float
    shadow_amp_range: Tuple[float, float]
    leaflet_amp: float
    a_range: Tuple[float, float]
    b0_max: float
    c0_max: float
    sigma_b: float
    sigma_c: float
    n_jumps_range: Tuple[int, int]
    clutter_band_count: Tuple[int, int]
    clutter_prob: float
    clutter_amp_range: Tuple[float, float]
    sigma_n: float


REGIMES: List[RegimeConfig] = [
    RegimeConfig(
        name="R1_standard_apical",
        description="Baseline apical cardiac cine with moderate contraction, drift, and clutter",
        contraction_range=(0.21, 0.28),
        cycles_450ms_range=(0.60, 0.74),
        rotation_range=(0.035, 0.065),
        drift_range=(0.9, 1.6),
        step_prob=0.40,
        step_mag_range=(0.75, 1.05),
        innov_rms_range=(0.015, 0.0195),
        innov_rho=0.82,
        global_tgc_range=(0.020, 0.035),
        shadow_prob=0.70,
        shadow_amp_range=(0.10, 0.14),
        leaflet_amp=0.38,
        a_range=(0.72, 1.28),
        b0_max=0.11,
        c0_max=0.085,
        sigma_b=0.017,
        sigma_c=0.0125,
        n_jumps_range=(2, 3),
        clutter_band_count=(1, 2),
        clutter_prob=0.52,
        clutter_amp_range=(0.13, 0.22),
        sigma_n=0.0065,
    ),
    RegimeConfig(
        name="R2_rapid_contraction_torsion",
        description="Brisk systolic contraction, rotational torsion, and active mitral leaflets",
        contraction_range=(0.24, 0.31),
        cycles_450ms_range=(0.68, 0.84),
        rotation_range=(0.065, 0.105),
        drift_range=(0.8, 1.4),
        step_prob=0.35,
        step_mag_range=(0.75, 1.0),
        innov_rms_range=(0.014, 0.019),
        innov_rho=0.82,
        global_tgc_range=(0.018, 0.032),
        shadow_prob=0.60,
        shadow_amp_range=(0.09, 0.13),
        leaflet_amp=0.40,
        a_range=(0.73, 1.27),
        b0_max=0.11,
        c0_max=0.085,
        sigma_b=0.017,
        sigma_c=0.0125,
        n_jumps_range=(2, 3),
        clutter_band_count=(1, 2),
        clutter_prob=0.48,
        clutter_amp_range=(0.12, 0.22),
        sigma_n=0.0065,
    ),
    RegimeConfig(
        name="R3_probe_drift_step",
        description="Sustained probe translation with abrupt mid-cine probe displacements",
        contraction_range=(0.21, 0.28),
        cycles_450ms_range=(0.60, 0.76),
        rotation_range=(0.04, 0.07),
        drift_range=(1.5, 2.4),
        step_prob=1.0,
        step_mag_range=(0.95, 1.32),
        innov_rms_range=(0.015, 0.020),
        innov_rho=0.82,
        global_tgc_range=(0.022, 0.036),
        shadow_prob=0.70,
        shadow_amp_range=(0.10, 0.14),
        leaflet_amp=0.38,
        a_range=(0.72, 1.28),
        b0_max=0.115,
        c0_max=0.088,
        sigma_b=0.018,
        sigma_c=0.013,
        n_jumps_range=(2, 3),
        clutter_band_count=(1, 2),
        clutter_prob=0.52,
        clutter_amp_range=(0.13, 0.22),
        sigma_n=0.0068,
    ),
    RegimeConfig(
        name="R4_moving_shadow_tgc",
        description="Moving distal acoustic shadow and real depth brightness shift in X vs fast TGC",
        contraction_range=(0.20, 0.26),
        cycles_450ms_range=(0.58, 0.74),
        rotation_range=(0.035, 0.065),
        drift_range=(0.8, 1.5),
        step_prob=0.4,
        step_mag_range=(0.75, 1.05),
        innov_rms_range=(0.014, 0.019),
        innov_rho=0.82,
        global_tgc_range=(0.030, 0.052),
        shadow_prob=1.0,
        shadow_amp_range=(0.13, 0.19),
        leaflet_amp=0.36,
        a_range=(0.70, 1.30),
        b0_max=0.12,
        c0_max=0.095,
        sigma_b=0.018,
        sigma_c=0.0135,
        n_jumps_range=(2, 3),
        clutter_band_count=(1, 2),
        clutter_prob=0.50,
        clutter_amp_range=(0.13, 0.22),
        sigma_n=0.0065,
    ),
    RegimeConfig(
        name="R5_receiver_jumps_clipping",
        description="Frequent joint (a, b, c) receiver jumps near bounds causing clipping/saturation",
        contraction_range=(0.20, 0.26),
        cycles_450ms_range=(0.60, 0.76),
        rotation_range=(0.035, 0.065),
        drift_range=(0.8, 1.5),
        step_prob=0.4,
        step_mag_range=(0.75, 1.05),
        innov_rms_range=(0.015, 0.020),
        innov_rho=0.82,
        global_tgc_range=(0.020, 0.035),
        shadow_prob=0.60,
        shadow_amp_range=(0.10, 0.14),
        leaflet_amp=0.36,
        a_range=(0.65, 1.35),
        b0_max=0.128,
        c0_max=0.098,
        sigma_b=0.0195,
        sigma_c=0.0148,
        n_jumps_range=(3, 4),
        clutter_band_count=(1, 2),
        clutter_prob=0.52,
        clutter_amp_range=(0.14, 0.23),
        sigma_n=0.0072,
    ),
    RegimeConfig(
        name="R6_clustered_clutter_suppression",
        description="Strong moving angular bands of signed clutter and suppression plus read noise",
        contraction_range=(0.20, 0.26),
        cycles_450ms_range=(0.58, 0.74),
        rotation_range=(0.035, 0.065),
        drift_range=(0.8, 1.5),
        step_prob=0.4,
        step_mag_range=(0.75, 1.05),
        innov_rms_range=(0.015, 0.020),
        innov_rho=0.82,
        global_tgc_range=(0.020, 0.035),
        shadow_prob=0.60,
        shadow_amp_range=(0.10, 0.14),
        leaflet_amp=0.36,
        a_range=(0.71, 1.29),
        b0_max=0.118,
        c0_max=0.090,
        sigma_b=0.018,
        sigma_c=0.0135,
        n_jumps_range=(2, 3),
        clutter_band_count=(2, 3),
        clutter_prob=0.68,
        clutter_amp_range=(0.16, 0.25),
        sigma_n=0.0078,
    ),
    RegimeConfig(
        name="R7_speckle_decorr_fluctuation",
        description="Elevated correlated speckle decorrelation and intrinsic log-amplitude fluctuations",
        contraction_range=(0.20, 0.26),
        cycles_450ms_range=(0.58, 0.74),
        rotation_range=(0.035, 0.065),
        drift_range=(0.8, 1.4),
        step_prob=0.35,
        step_mag_range=(0.70, 1.00),
        innov_rms_range=(0.0155, 0.0200),
        innov_rho=0.82,
        global_tgc_range=(0.020, 0.036),
        shadow_prob=0.60,
        shadow_amp_range=(0.10, 0.14),
        leaflet_amp=0.36,
        a_range=(0.72, 1.28),
        b0_max=0.115,
        c0_max=0.088,
        sigma_b=0.0175,
        sigma_c=0.013,
        n_jumps_range=(2, 3),
        clutter_band_count=(1, 2),
        clutter_prob=0.50,
        clutter_amp_range=(0.14, 0.22),
        sigma_n=0.007,
    ),
    RegimeConfig(
        name="R8_combined_adversarial",
        description="Simultaneous brisk motion, probe step, moving shadow, jumps, and clutter bands",
        contraction_range=(0.21, 0.27),
        cycles_450ms_range=(0.62, 0.76),
        rotation_range=(0.045, 0.080),
        drift_range=(0.9, 1.6),
        step_prob=0.80,
        step_mag_range=(0.75, 1.10),
        innov_rms_range=(0.0140, 0.0185),
        innov_rho=0.82,
        global_tgc_range=(0.022, 0.040),
        shadow_prob=0.85,
        shadow_amp_range=(0.11, 0.155),
        leaflet_amp=0.36,
        a_range=(0.68, 1.32),
        b0_max=0.125,
        c0_max=0.095,
        sigma_b=0.0185,
        sigma_c=0.014,
        n_jumps_range=(3, 4),
        clutter_band_count=(2, 2),
        clutter_prob=0.55,
        clutter_amp_range=(0.14, 0.23),
        sigma_n=0.0072,
    ),
]


class CineStream:
    """Causal frame-by-frame cine generator so future frames do not exist in memory."""

    def __init__(self, regime: RegimeConfig, case_seed: int):
        self.regime = regime
        self.case_seed = int(case_seed)
        self.rng = np.random.default_rng(self.case_seed)
        self._init_anatomy_and_params()

    def _init_anatomy_and_params(self) -> None:
        rng = self.rng
        cfg = self.regime
        rr, jj = np.meshgrid(
            np.arange(H, dtype=np.float64),
            np.arange(W, dtype=np.float64),
            indexing="ij",
        )
        self.rr = rr
        self.jj = jj

        # Apical four-chamber geometry (ventricular half-width 13-17 columns)
        self.r_c = float(rng.uniform(40.0, 49.0))
        self.j_c = float(rng.uniform(37.0, 59.0))
        self.rx = float(rng.uniform(13.0, 17.0))
        self.ry = float(rng.uniform(24.0, 29.0))
        tilt = float(rng.uniform(-0.20, 0.20))

        dr_lv = (rr - self.r_c) / self.ry
        dj_lv = (jj - self.j_c) / self.rx
        dj_taper = dj_lv * (1.0 + 0.18 * dr_lv) + tilt * dr_lv
        rad_lv = np.hypot(dj_taper, dr_lv) + 0.028 * _correlated_field(rng, 5.0, 5.0)

        # Sharp acoustic impedance borders for LV myocardium and dark cavity
        open_base = _sigmoid((0.86 - dr_lv) * 32.0)
        lv_wall = _sigmoid((rad_lv - 0.97) * 36.0) * _sigmoid((1.28 - rad_lv) * 34.0) * open_base
        lv_cav = _sigmoid((1.00 - rad_lv) * 24.0) * _sigmoid((0.86 - dr_lv) * 20.0)

        # Neighboring Right Ventricle (left) and Left Atrium (deep)
        rad_rv = np.hypot((dj_taper + 1.72) * 1.32, dr_lv + 0.05)
        rv_wall = np.exp(-((rad_rv - 1.0) / 0.14) ** 2) * _sigmoid((0.76 - dr_lv) * 20.0)
        rad_la = np.hypot(dj_taper * 1.12, (dr_lv - 1.50) * 1.55)
        la_wall = np.exp(-((rad_la - 1.0) / 0.13) ** 2) * _sigmoid((dr_lv - 0.94) * 18.0)

        # Papillary muscles and bright specular pericardium
        pap = np.exp(-((np.abs(dj_taper + 0.10) - 0.57) / 0.095) ** 2 - ((dr_lv - 0.22) / 0.25) ** 2)
        tissue = np.maximum.reduce([lv_wall, 0.78 * rv_wall, 0.78 * la_wall, 0.72 * pap])
        pericard = np.exp(-((rad_lv - 1.39) / 0.045) ** 2) * _sigmoid(-dr_lv * 5.0)

        # Correlated quadrature log-envelope material speckle (~0.8-1.0 depth x 1.2-1.6 cols)
        sp_r = float(rng.uniform(0.72, 0.98))
        sp_j = float(rng.uniform(1.20, 1.55))
        iq_env = np.hypot(_correlated_field(rng, sp_r, sp_j), _correlated_field(rng, sp_r, sp_j))
        scatter = (20.0 * np.log10(0.16 + iq_env) - 2.7) / 60.0

        level = 0.29 + 0.39 * tissue - 0.16 * lv_cav + 0.32 * pericard + 0.04 * _correlated_field(rng, 6.0, 6.0)
        material_img = gaussian_filter(level + (0.72 + 0.52 * tissue) * scatter, sigma=(0.42, 0.56), mode="nearest")
        self.material_img = np.clip(material_img, 0.0, 1.0)

        # Kinematics (realistic 450 ms window)
        self.contraction = float(rng.uniform(*cfg.contraction_range))
        self.cycles = float(rng.uniform(*cfg.cycles_450ms_range))
        self.phase0 = float(rng.uniform(0.0, 2.0 * np.pi))
        self.rot_amp = float(rng.uniform(*cfg.rotation_range)) * float(rng.choice([-1.0, 1.0]))
        self.drift_sign_r = float(rng.choice([-1.0, 1.0]))
        self.drift_sign_j = float(rng.choice([-1.0, 1.0]))
        self.strain_fx = _correlated_field(rng, 15.0, 15.0)
        self.strain_fy = _correlated_field(rng, 15.0, 15.0)

        # Probe drift & abrupt step
        self.drift_r = self.drift_sign_r * float(rng.uniform(*cfg.drift_range)) * 0.72
        self.drift_j = self.drift_sign_j * float(rng.uniform(*cfg.drift_range)) * 1.10

        self.step_events: List[Tuple[int, float, float]] = []
        if rng.random() < cfg.step_prob:
            step_t = int(rng.integers(6, 14))
            smag = float(rng.uniform(*cfg.step_mag_range))
            sang = float(rng.uniform(0.0, 2.0 * np.pi))
            self.step_events.append((step_t, smag * np.sin(sang), smag * np.cos(sang)))

        # Correlated speckle decorrelation & intrinsic log-amplitude innovation (~0.012-0.023 RMS)
        self.innov_rms = float(rng.uniform(*cfg.innov_rms_range))
        self.innov_rho = cfg.innov_rho
        self.innov_state = _correlated_field(rng, 0.95, 1.55)

        # Global depth-dependent brightness change belonging to X
        tgc_amp = float(rng.uniform(*cfg.global_tgc_range))
        self.x_g0_amp = float(rng.uniform(-1.0, 1.0)) * tgc_amp
        self.x_g1_amp = float(rng.uniform(-1.0, 1.0)) * tgc_amp
        self.x_g_freq = float(rng.uniform(0.8, 1.5))

        # Moving real distal acoustic shadow belonging to X
        self.has_shadow = bool(rng.random() < cfg.shadow_prob)
        self.shadow_amp = float(rng.uniform(*cfg.shadow_amp_range)) if self.has_shadow else 0.0
        self.shadow_j0 = self.j_c + float(rng.choice([-1.0, 1.0])) * self.rx
        self.shadow_j0 = float(np.clip(self.shadow_j0, 14.0, W - 15.0))
        self.shadow_vel = float(rng.uniform(-0.35, 0.35))
        self.shadow_w = float(rng.uniform(4.2, 6.5))
        self.shadow_r0 = float(rng.uniform(28.0, 42.0))

        # Leaflet geometry
        self.r_mitral = self.r_c + self.ry * 0.84
        self.dj_taper = dj_taper
        self.dr_lv = dr_lv
        self.leaflet_amp = cfg.leaflet_amp
        self.leaflet_base = self._leaflet_pattern(0.0)

        # Fast-path receiver state schedule (causal joint jumps + drift)
        n_jumps = int(rng.integers(cfg.n_jumps_range[0], cfg.n_jumps_range[1] + 1))
        self.jump_times = set(rng.choice(np.arange(3, N_FRAMES), size=n_jumps, replace=False).tolist())
        self.a_t = float(rng.uniform(*cfg.a_range))
        self.b0_t = float(rng.uniform(-cfg.b0_max, cfg.b0_max))
        self.c0_t = float(rng.uniform(-cfg.c0_max, cfg.c0_max))
        self.a_vel = float(rng.uniform(-0.015, 0.015))
        self.b0_vel = float(rng.uniform(-0.008, 0.008))
        self.c0_vel = float(rng.uniform(-0.006, 0.006))

        # Moving angular clutter bands
        n_bands = int(rng.integers(cfg.clutter_band_count[0], cfg.clutter_band_count[1] + 1))
        self.clutter_bands = []
        for _ in range(n_bands):
            self.clutter_bands.append({
                "j0": float(rng.uniform(10.0, 86.0)),
                "vel": float(rng.uniform(-2.2, 2.2)),
                "hw": float(rng.uniform(5.5, 10.5)),
                "polarity": float(rng.choice([-1.0, 1.0])),
            })

        self.cum_step_r = 0.0
        self.cum_step_j = 0.0
        self.x0 = np.clip(self.material_img + self.leaflet_base, 0.0, 1.0)

    def _leaflet_pattern(self, disp_r: float) -> np.ndarray:
        """Thin bright mitral leaflet echo in material coordinates."""
        r_dist = (self.rr - self.r_mitral) + disp_r * (1.0 - 1.45 * np.abs(self.dj_taper))
        gate = _sigmoid((0.64 - np.abs(self.dj_taper)) * 34.0)
        return self.leaflet_amp * np.exp(-0.5 * (r_dist / 1.15) ** 2) * gate

    def _render_x(self, t: int) -> np.ndarray:
        tau = t / float(N_FRAMES)
        omega = 2.0 * np.pi * self.cycles * tau
        beat = 0.5 * (1.0 - np.cos(omega))
        sway = np.sin(0.72 * omega + self.phase0) - np.sin(self.phase0)

        for ts, sr, sj in self.step_events:
            if t == ts:
                self.cum_step_r += sr
                self.cum_step_j += sj

        shift_r = self.drift_r * sway + self.cum_step_r
        shift_j = self.drift_j * np.sin(0.82 * omega) + self.cum_step_j

        env = np.exp(-0.45 * (self.dr_lv * self.dr_lv + self.dj_taper * self.dj_taper))

        disp_j = (
            shift_j
            + self.contraction * 24.0 * beat * self.dj_taper * env
            + self.rot_amp * 28.0 * self.dr_lv * env * np.sin(omega)
            + 0.95 * self.strain_fx * np.sin(omega)
        )
        disp_r = (
            shift_r
            + self.contraction * 19.0 * beat * self.dr_lv * env
            - self.rot_amp * 21.0 * self.dj_taper * env * np.sin(omega)
            + 1.05 * self.strain_fy * beat
        )

        # Independent mitral leaflet motion added in material coordinates before warp
        valve_disp = 4.0 * np.sin(omega) * (0.85 + 0.15 * np.cos(3.0 * omega))
        ref_t = self.material_img + self._leaflet_pattern(valve_disp)
        warped = bilinear_resample_edge(ref_t, self.rr + disp_r, self.jj + disp_j)

        # Evolve correlated speckle decorrelation / intrinsic log-amplitude fluctuation
        innov_new = _correlated_field(self.rng, 0.95, 1.55)
        self.innov_state = (
            self.innov_rho * self.innov_state
            + np.sqrt(max(0.0, 1.0 - self.innov_rho**2)) * innov_new
        )
        amp_t = self.innov_rms * (0.62 + 0.68 * beat)
        warped = warped + amp_t * self.innov_state + 0.0042 * self.rng.standard_normal((H, W))

        # Sector-wide depth-dependent brightness drift belonging to X
        g_mod = np.sin(np.pi * self.x_g_freq * tau)
        warped = warped + (self.x_g0_amp + Z_DEPTH * self.x_g1_amp) * g_mod

        # Moving real distal acoustic shadow belonging to X
        if self.has_shadow:
            j_sh = np.clip(self.shadow_j0 + self.shadow_vel * t + 3.5 * np.sin(omega), 6.0, W - 7.0)
            depth_ramp = _sigmoid((self.rr - self.shadow_r0) / 5.5)
            ang_prof = np.exp(-0.5 * ((self.jj - j_sh) / self.shadow_w) ** 2)
            warped = warped - self.shadow_amp * (0.25 + 0.75 * beat) * depth_ramp * ang_prof

        return np.clip(warped, 0.0, 1.0)

    def _render_y(self, t: int, x_t: np.ndarray) -> np.ndarray:
        rng = self.rng
        cfg = self.regime

        if t in self.jump_times:
            self.a_t = float(rng.uniform(*cfg.a_range))
            self.b0_t = float(rng.uniform(-cfg.b0_max, cfg.b0_max))
            self.c0_t = float(rng.uniform(-cfg.c0_max, cfg.c0_max))
            self.a_vel = float(rng.uniform(-0.015, 0.015))
            self.b0_vel = float(rng.uniform(-0.008, 0.008))
            self.c0_vel = float(rng.uniform(-0.006, 0.006))
            for band in self.clutter_bands:
                band["polarity"] = float(rng.choice([-1.0, 1.0]))
        elif t > 1:
            self.a_t = float(np.clip(self.a_t + self.a_vel, cfg.a_range[0], cfg.a_range[1]))
            self.b0_t = float(np.clip(self.b0_t + self.b0_vel, -cfg.b0_max, cfg.b0_max))
            self.c0_t = float(np.clip(self.c0_t + self.c0_vel, -cfg.c0_max, cfg.c0_max))

        b_j = self.b0_t + rng.normal(0.0, cfg.sigma_b, size=(1, W))
        c_j = self.c0_t + rng.normal(0.0, cfg.sigma_c, size=(1, W))

        # Intermittent depth-localized signed clutter/suppression in moving angular bands
        art = np.zeros((H, W), dtype=np.float64)
        for band in self.clutter_bands:
            jc = (band["j0"] + band["vel"] * t) % W
            dist = np.abs(np.arange(W) - jc)
            p_col = 0.06 + cfg.clutter_prob * np.exp(-0.5 * (dist / band["hw"]) ** 2)
            hits = rng.random(W) < p_col
            for j in np.where(hits)[0]:
                amp = band["polarity"] * float(rng.uniform(*cfg.clutter_amp_range))
                r0 = float(rng.uniform(14.0, H - 15.0))
                wr = float(rng.uniform(3.0, 7.5))
                art[:, j] += amp * np.exp(-0.5 * ((np.arange(H) - r0) / wr) ** 2)
        art = np.clip(art, -0.25, 0.25)

        noise = rng.normal(0.0, cfg.sigma_n, size=(H, W))
        y = 0.30 + self.a_t * (x_t - 0.30) + b_j + Z_DEPTH * c_j + art + noise
        return np.clip(y, 0.0, 1.0)

    def next_frame(self, t: int) -> Tuple[np.ndarray, np.ndarray]:
        x_t = self._render_x(t)
        y_t = self._render_y(t, x_t)
        return x_t, y_t


def make_edge_case_cines() -> List[Tuple[str, np.ndarray, List[Tuple[np.ndarray, np.ndarray]]]]:
    """Return adversarial interface/boundary cines in [0, 1]."""
    cases = []

    z0 = np.zeros((H, W), dtype=np.float64)
    cases.append(("edge_all_zero", z0, [(z0.copy(), z0.copy()) for _ in range(N_FRAMES)]))

    o1 = np.ones((H, W), dtype=np.float64)
    cases.append(("edge_all_one", o1, [(o1.copy(), o1.copy()) for _ in range(N_FRAMES)]))

    mid = np.full((H, W), 0.5, dtype=np.float64)
    seq_mid = [
        (mid.copy(), np.zeros((H, W)) if t % 2 == 1 else np.ones((H, W)))
        for t in range(1, N_FRAMES + 1)
    ]
    cases.append(("edge_constant_mid_saturated_fast", mid, seq_mid))

    rng = np.random.default_rng(77001)
    base = np.clip(gaussian_filter(rng.uniform(0.0, 1.0, (H, W)), sigma=2.0), 0.0, 1.0)
    base[:, ::11] = 0.0
    base[:, 5::11] = 1.0
    seq_stat = [
        (base.copy(), np.clip(1.0 - base + rng.normal(0.0, 0.05, (H, W)), 0.0, 1.0))
        for _ in range(N_FRAMES)
    ]
    cases.append(("edge_static_exact_extremes", base, seq_stat))

    stream_a = CineStream(REGIMES[0], 77002)
    stream_b = CineStream(REGIMES[3], 77003)
    seq_shock = []
    for t in range(1, N_FRAMES + 1):
        xa, ya = stream_a.next_frame(t)
        xb, yb = stream_b.next_frame(t)
        if t < 9:
            seq_shock.append((xa, ya))
        else:
            seq_shock.append((1.0 - xb, np.clip(1.0 - yb, 0.0, 1.0)))
    cases.append(("edge_abrupt_scene_switch", stream_a.x0, seq_shock))

    rr, jj = np.meshgrid(np.arange(H), np.arange(W), indexing="ij")
    chk0 = (((rr // 4) + (jj // 4)) % 2).astype(np.float64)
    seq_chk = []
    for t in range(1, N_FRAMES + 1):
        xt = (((rr // 4) + ((jj + t) // 4)) % 2).astype(np.float64)
        yt = np.clip(0.30 + 1.35 * (xt - 0.30) + 0.12, 0.0, 1.0)
        seq_chk.append((xt, yt))
    cases.append(("edge_binary_checkerboard", chk0, seq_chk))

    return cases
