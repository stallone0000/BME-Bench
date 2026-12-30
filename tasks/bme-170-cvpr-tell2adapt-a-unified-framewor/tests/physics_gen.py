"""Independent 6-regime simultaneous 3-plane cardiac MR physics simulator.

Strictly constructed from CONTRACT.md specifications:
- Tracked 3-layer midventricular slab (z=0 apical, z=1 mid, z=2 basal)
- Longitudinal shortening h[t] in [6, 10] mm with exact slab myocardial volume conservation
- Smooth interlayer taper, twist, redistribution, regional dysfunction, center motion
- Dark papillary bundles inside the blood pool, moving low-contrast bands, single-plane
  broad-sector dual-interface dropout, smooth spatial receive gain variation
- Calibrated symmetric tridiagonal slice cross-talk mixing[t] applied before magnitude
  formation, followed by Rician magnitude noise and uint8 quantization
- Correlated displaced coarse labels, protocol-shifted confidence, and 0-2 pulsating
  mimic cavity/wall candidates (including single-layer score dominance)
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple
import numpy as np
from scipy import ndimage
from scipy.special import erf
from scipy.stats import beta as beta_dist

from metrics import N_RAYS, check_geometry_and_conservation

REGIME_NAMES = (
    "regime_0_sms_crosstalk_taper",
    "regime_1_sector_dropout_coupling",
    "regime_2_mimic_protocol_shift",
    "regime_3_longitudinal_redistribution",
    "regime_4_papillary_low_contrast_bands",
    "regime_5_combined_stress_boundary",
)

STUDIES_PER_REGIME = 36

THETA_RAYS = 2.0 * np.pi * np.arange(N_RAYS, dtype=np.float64) / N_RAYS
SIN_RAYS = np.sin(THETA_RAYS)
COS_RAYS = np.cos(THETA_RAYS)

# Exact prior parameters from environment/cardiac.json (for verifying fair slab identifiability)
_LV_PROB_AB = (964.9072936969454, 17.21177762137991)
_LV_INT_AB = (5.880290818671821, 4.100959742819713)
_MYO_PROB_AB = (448.3393673888417, 17.591805257426998)
_MYO_INT_AB = (5.208511169313307, 15.910705163394415)


@dataclass
class Study:
    study_id: str
    regime: str
    image: np.ndarray          # uint8 (3*T, H, W)
    labels: np.ndarray         # uint8 (3*T, H, W)
    confidence: np.ndarray     # float32 (3*T, 2, H, W)
    spacing: float
    dt: float
    mixing: np.ndarray         # float64 (T, 3, 3)
    depth: np.ndarray          # float64 (T,)
    true_centers: np.ndarray   # float64 (3*T, 2) latent LV centers
    target_centers: np.ndarray # float64 (3*T, 2) assigned coarse LV cavity centroids
    target_indices: np.ndarray # int64 (3*T,) 0-based index of LV among cavity components
    target_radii: np.ndarray   # float64 (3, T, 2, 72) exact intersections about target_centers


def _cardiac_wave(tau: np.ndarray, a2: float, psi2: float, a3: float, psi3: float) -> np.ndarray:
    """Smooth periodic cardiac contraction wave in [0, 1] (0=ED, 1=ES)."""
    ang = 2.0 * np.pi * tau
    w = -0.5 * np.cos(ang) + a2 * np.sin(2.0 * ang + psi2) + a3 * np.cos(3.0 * ang + psi3)
    w_min = float(np.min(w))
    w_max = float(np.max(w))
    if w_max - w_min < 1e-6:
        return np.zeros_like(tau)
    return (w - w_min) / (w_max - w_min)


def _eval_fourier_trig(
    c1: np.ndarray,
    s1: np.ndarray,
    a0: float,
    am: np.ndarray,
    bm: np.ndarray,
) -> np.ndarray:
    """Fast K=4 Fourier evaluation using recurrence on cos(phi)=c1, sin(phi)=s1."""
    c2 = 2.0 * c1 * c1 - 1.0
    s2 = 2.0 * s1 * c1
    c3 = c2 * c1 - s2 * s1
    s3 = s2 * c1 + c2 * s1
    c4 = 2.0 * c2 * c2 - 1.0
    s4 = 2.0 * s2 * c2
    return (
        a0
        + am[0] * c1 + bm[0] * s1
        + am[1] * c2 + bm[1] * s2
        + am[2] * c3 + bm[2] * s3
        + am[3] * c4 + bm[3] * s4
    )


def _eval_fourier_curve(
    phi: np.ndarray,
    a0: np.ndarray,
    am: np.ndarray,
    bm: np.ndarray,
) -> np.ndarray:
    """Evaluate r(phi) = a0 + sum_{m=1}^4 (am[..., m-1]*cos(m*phi) + bm[..., m-1]*sin(m*phi))."""
    c1 = np.cos(phi)
    s1 = np.sin(phi)
    c2 = 2.0 * c1 * c1 - 1.0
    s2 = 2.0 * s1 * c1
    c3 = c2 * c1 - s2 * s1
    s3 = s2 * c1 + c2 * s1
    c4 = 2.0 * c2 * c2 - 1.0
    s4 = 2.0 * s2 * c2
    return (
        a0
        + am[..., 0] * c1 + bm[..., 0] * s1
        + am[..., 1] * c2 + bm[..., 1] * s2
        + am[..., 2] * c3 + bm[..., 2] * s3
        + am[..., 3] * c4 + bm[..., 3] * s4
    )


def _intersect_rays_fourier(
    c_true: np.ndarray,
    c_assigned: np.ndarray,
    a0: np.ndarray,
    am: np.ndarray,
    bm: np.ndarray,
    r_lo: float = 0.2,
    r_hi: float = 42.0,
    iters: int = 44,
) -> np.ndarray:
    """Compute exact ray intersections from c_assigned along THETA_RAYS for all (z, t)."""
    dr0 = (c_assigned[:, :, 0] - c_true[:, :, 0])[:, :, None]
    dc0 = (c_assigned[:, :, 1] - c_true[:, :, 1])[:, :, None]
    s_th = SIN_RAYS[None, None, :]
    c_th = COS_RAYS[None, None, :]

    a0_e = a0[:, :, None]
    am_e = am[:, :, None, :]
    bm_e = bm[:, :, None, :]

    lo = np.full((3, c_true.shape[1], N_RAYS), r_lo, dtype=np.float64)
    hi = np.full_like(lo, r_hi)

    for _ in range(iters):
        mid = 0.5 * (lo + hi)
        dy = dr0 + mid * s_th
        dx = dc0 + mid * c_th
        dist = np.hypot(dy, dx)
        inv_d = np.where(dist > 1e-12, 1.0 / np.maximum(dist, 1e-12), 0.0)
        c1 = dx * inv_d
        s1 = dy * inv_d
        c2 = 2.0 * c1 * c1 - 1.0
        s2 = 2.0 * s1 * c1
        c3 = c2 * c1 - s2 * s1
        s3 = s2 * c1 + c2 * s1
        c4 = 2.0 * c2 * c2 - 1.0
        s4 = 2.0 * s2 * c2
        r_surf = (
            a0_e
            + am_e[..., 0] * c1 + bm_e[..., 0] * s1
            + am_e[..., 1] * c2 + bm_e[..., 1] * s2
            + am_e[..., 2] * c3 + bm_e[..., 2] * s3
            + am_e[..., 3] * c4 + bm_e[..., 3] * s4
        )
        inside = dist < r_surf
        lo = np.where(inside, mid, lo)
        hi = np.where(inside, hi, mid)

    return 0.5 * (lo + hi)


def _ang_diff(a: np.ndarray, b: float) -> np.ndarray:
    return np.arctan2(np.sin(a - b), np.cos(a - b))


def _beta_pair_score(p_cav: float, i_cav: float, p_myo: float, i_myo: float) -> float:
    pc = float(np.clip(p_cav, 1e-6, 1.0 - 1e-6))
    ic = float(np.clip(i_cav / 256.0, 1e-6, 1.0 - 1e-6))
    pm = float(np.clip(p_myo, 1e-6, 1.0 - 1e-6))
    im = float(np.clip(i_myo / 256.0, 1e-6, 1.0 - 1e-6))
    sc_c = float(beta_dist.logpdf(pc, *_LV_PROB_AB) + 3.0 * beta_dist.logpdf(ic, *_LV_INT_AB))
    sc_m = float(beta_dist.logpdf(pm, *_MYO_PROB_AB) + 3.0 * beta_dist.logpdf(im, *_MYO_INT_AB))
    return sc_c + sc_m


def _make_mixing(
    rng: np.random.Generator,
    T: int,
    off_lo: float,
    off_hi: float,
    fixed_off: Optional[float] = None,
) -> np.ndarray:
    t_idx = np.arange(T, dtype=np.float64)
    mixing = np.zeros((T, 3, 3), dtype=np.float64)
    if fixed_off is not None:
        a = np.full(T, fixed_off, dtype=np.float64)
        b = np.full(T, fixed_off, dtype=np.float64)
    else:
        a0 = rng.uniform(off_lo, off_hi)
        b0 = rng.uniform(off_lo, off_hi)
        a_amp = rng.uniform(0.0, min(0.035, 0.25 - a0, a0))
        b_amp = rng.uniform(0.0, min(0.035, 0.25 - b0, b0))
        pa = rng.uniform(0.0, 2.0 * np.pi)
        pb = rng.uniform(0.0, 2.0 * np.pi)
        a = np.clip(a0 + a_amp * np.cos(2.0 * np.pi * t_idx / T + pa), 0.0, 0.25)
        b = np.clip(b0 + b_amp * np.cos(2.0 * np.pi * t_idx / T + pb), 0.0, 0.25)

    mixing[:, 0, 0] = 1.0 - a
    mixing[:, 0, 1] = a
    mixing[:, 1, 0] = a
    mixing[:, 1, 1] = 1.0 - a - b
    mixing[:, 1, 2] = b
    mixing[:, 2, 1] = b
    mixing[:, 2, 2] = 1.0 - b
    return mixing


def _generate_study_once(
    rng: np.random.Generator,
    study_id: str,
    regime: str,
    override: Optional[Dict] = None,
) -> Optional[Study]:
    ov = override or {}

    # 1. Regime-specific physical and clinical parameters
    if regime == "regime_0_sms_crosstalk_taper":
        H = int(rng.integers(88, 129))
        W = int(rng.integers(88, 129))
        T = int(rng.integers(10, 16))
        spacing = float(rng.uniform(1.30, 1.85))
        dt = float(rng.uniform(0.055, 0.095))
        off_lo, off_hi = 0.18, 0.25
        taper_lo, taper_hi = 2.4, 3.8
        long_lo, long_hi = 0.10, 0.16
        redist_amp = float(rng.uniform(0.05, 0.10))
        dys_strength = float(rng.uniform(0.05, 0.22))
        sigma_noise = float(rng.uniform(3.6, 5.1))
        gain_amp = float(rng.uniform(0.08, 0.15))
        n_pap = int(rng.integers(1, 3))
        pap_scale = float(rng.uniform(0.55, 0.80))
        dropout_enabled = False
        band_enabled = False
        n_mimics = int(rng.choice([1, 2], p=[0.65, 0.35]))
        single_layer_dom = False
        frame_flip_prob = 0.12
        protocol_shift = False
        label_disp_scale = float(rng.uniform(1.6, 2.6))
    elif regime == "regime_1_sector_dropout_coupling":
        H = int(rng.integers(88, 129))
        W = int(rng.integers(88, 129))
        T = int(rng.integers(11, 16))
        spacing = float(rng.uniform(1.30, 1.80))
        dt = float(rng.uniform(0.055, 0.095))
        off_lo, off_hi = 0.11, 0.21
        taper_lo, taper_hi = 1.5, 2.8
        long_lo, long_hi = 0.10, 0.16
        redist_amp = float(rng.uniform(0.05, 0.10))
        dys_strength = float(rng.uniform(0.08, 0.26))
        sigma_noise = float(rng.uniform(3.5, 4.9))
        gain_amp = float(rng.uniform(0.08, 0.15))
        n_pap = int(rng.integers(1, 3))
        pap_scale = float(rng.uniform(0.50, 0.75))
        dropout_enabled = True
        band_enabled = False
        n_mimics = int(rng.choice([1, 2], p=[0.7, 0.3]))
        single_layer_dom = False
        frame_flip_prob = 0.10
        protocol_shift = False
        label_disp_scale = float(rng.uniform(2.0, 3.0))
    elif regime == "regime_2_mimic_protocol_shift":
        H = int(rng.integers(96, 145))
        W = int(rng.integers(96, 145))
        T = int(rng.integers(10, 16))
        spacing = float(rng.uniform(1.30, 1.85))
        dt = float(rng.uniform(0.050, 0.095))
        off_lo, off_hi = 0.13, 0.23
        taper_lo, taper_hi = 1.7, 3.0
        long_lo, long_hi = 0.10, 0.17
        redist_amp = float(rng.uniform(0.05, 0.11))
        dys_strength = float(rng.uniform(0.08, 0.26))
        sigma_noise = float(rng.uniform(3.6, 5.1))
        gain_amp = float(rng.uniform(0.10, 0.17))
        n_pap = int(rng.integers(1, 3))
        pap_scale = float(rng.uniform(0.55, 0.80))
        dropout_enabled = False
        band_enabled = False
        n_mimics = int(rng.choice([1, 2], p=[0.45, 0.55]))
        single_layer_dom = True
        frame_flip_prob = 0.12
        protocol_shift = True
        label_disp_scale = float(rng.uniform(2.0, 3.1))
    elif regime == "regime_3_longitudinal_redistribution":
        H = int(rng.integers(88, 129))
        W = int(rng.integers(88, 129))
        T = int(rng.integers(10, 17))
        spacing = float(rng.uniform(1.25, 1.90))
        dt = float(rng.uniform(0.045, 0.105))
        off_lo, off_hi = 0.11, 0.21
        taper_lo, taper_hi = 1.7, 3.1
        long_lo, long_hi = 0.18, 0.25
        redist_amp = float(rng.uniform(0.14, 0.23))
        dys_strength = float(rng.uniform(0.45, 0.72))
        sigma_noise = float(rng.uniform(3.5, 4.9))
        gain_amp = float(rng.uniform(0.08, 0.16))
        n_pap = int(rng.integers(1, 3))
        pap_scale = float(rng.uniform(0.55, 0.80))
        dropout_enabled = False
        band_enabled = False
        n_mimics = int(rng.choice([1, 2], p=[0.65, 0.35]))
        single_layer_dom = False
        frame_flip_prob = 0.12
        protocol_shift = False
        label_disp_scale = float(rng.uniform(1.7, 2.7))
    elif regime == "regime_4_papillary_low_contrast_bands":
        H = int(rng.integers(88, 129))
        W = int(rng.integers(88, 129))
        T = int(rng.integers(10, 16))
        spacing = float(rng.uniform(1.30, 1.85))
        dt = float(rng.uniform(0.055, 0.095))
        off_lo, off_hi = 0.11, 0.20
        taper_lo, taper_hi = 1.6, 2.9
        long_lo, long_hi = 0.10, 0.17
        redist_amp = float(rng.uniform(0.06, 0.11))
        dys_strength = float(rng.uniform(0.10, 0.30))
        sigma_noise = float(rng.uniform(3.6, 5.1))
        gain_amp = float(rng.uniform(0.17, 0.24))
        n_pap = 2
        pap_scale = float(rng.uniform(0.82, 1.00))
        dropout_enabled = False
        band_enabled = True
        n_mimics = int(rng.choice([1, 2], p=[0.7, 0.3]))
        single_layer_dom = False
        frame_flip_prob = 0.12
        protocol_shift = False
        label_disp_scale = float(rng.uniform(1.8, 2.8))
    else:  # regime_5_combined_stress_boundary
        H = int(rng.integers(76, 161))
        W = int(rng.integers(76, 161))
        T = int(rng.integers(10, 17))
        spacing = float(rng.uniform(1.20, 2.00))
        dt = float(rng.uniform(0.045, 0.105))
        off_lo, off_hi = 0.14, 0.24
        taper_lo, taper_hi = 1.8, 3.2
        long_lo, long_hi = 0.14, 0.21
        redist_amp = float(rng.uniform(0.08, 0.15))
        dys_strength = float(rng.uniform(0.22, 0.45))
        sigma_noise = float(rng.uniform(3.6, 5.1))
        gain_amp = float(rng.uniform(0.12, 0.19))
        n_pap = 2
        pap_scale = float(rng.uniform(0.68, 0.88))
        dropout_enabled = bool(rng.random() < 0.45)
        band_enabled = bool(rng.random() < 0.45)
        n_mimics = int(rng.choice([1, 2], p=[0.55, 0.45]))
        single_layer_dom = bool(rng.random() < 0.45)
        frame_flip_prob = 0.12
        protocol_shift = bool(rng.random() < 0.6)
        label_disp_scale = float(rng.uniform(1.9, 3.0))

    H = int(ov.get("H", H))
    W = int(ov.get("W", W))
    T = int(ov.get("T", T))
    spacing = float(ov.get("spacing", spacing))
    dt = float(ov.get("dt", dt))
    n_mimics = int(ov.get("n_mimics", n_mimics))
    if H < 80 or W < 80:
        n_mimics = min(n_mimics, 1 if min(H, W) >= 72 else 0)
        if "n_mimics" in ov:
            n_mimics = int(ov["n_mimics"])

    # 2. Cardiac phase wave & longitudinal shortening depth h[t]
    phase0 = float(rng.uniform(0.0, 1.0))
    tau = (np.arange(T, dtype=np.float64) / T + phase0) % 1.0
    a2 = float(rng.uniform(0.10, 0.20))
    psi2 = float(rng.uniform(-0.35, 0.35))
    a3 = float(rng.uniform(-0.06, 0.04))
    psi3 = float(rng.uniform(-0.5, 0.5))
    wave = _cardiac_wave(tau, a2, psi2, a3, psi3)

    if "h_const" in ov:
        depth = np.full(T, float(ov["h_const"]), dtype=np.float64)
    else:
        h_ed = float(rng.uniform(8.2, 9.8))
        f_long = float(rng.uniform(long_lo, long_hi))
        lag_h = float(rng.uniform(-0.03, 0.03))
        wave_h = _cardiac_wave((tau + lag_h) % 1.0, a2, psi2, a3, psi3)
        depth = np.clip(h_ed * (1.0 - f_long * wave_h), 6.05, 9.95)

    # 3. Slice cross-talk mixing[t]
    mixing = _make_mixing(rng, T, off_lo, off_hi, fixed_off=ov.get("fixed_off"))

    # 4. Latent LV center c_true[z, t]
    max_r_allowed = min(28.0, 0.41 * min(H, W))
    r_mid_ed = float(np.clip(rng.uniform(19.5, 24.5) / spacing, 10.5, max_r_allowed - 9.0))
    taper_px = float(np.clip(rng.uniform(taper_lo, taper_hi), 1.0, 0.24 * r_mid_ed))
    w_base = float(np.clip(rng.uniform(6.8, 9.2) / spacing, 3.8, 6.4))

    margin_req = min(int(np.ceil(r_mid_ed + taper_px + w_base + 5.5)), min(H, W) // 2 - 2)
    cy_lo, cy_hi = margin_req, H - 1 - margin_req
    cx_lo, cx_hi = margin_req, W - 1 - margin_req
    if cy_hi < cy_lo or cx_hi < cx_lo:
        return None

    if n_mimics > 0 and max(H, W) >= 84:
        side_y = rng.choice([-1.0, 1.0])
        side_x = rng.choice([-1.0, 1.0])
        cy0 = float(np.clip(0.5 * (cy_lo + cy_hi) + side_y * rng.uniform(0.0, 0.35 * (cy_hi - cy_lo)), cy_lo, cy_hi))
        cx0 = float(np.clip(0.5 * (cx_lo + cx_hi) + side_x * rng.uniform(0.0, 0.35 * (cx_hi - cx_lo)), cx_lo, cx_hi))
    else:
        cy0 = float(rng.uniform(cy_lo, cy_hi))
        cx0 = float(rng.uniform(cx_lo, cx_hi))

    z_vec = np.array([-1.0, 0.0, 1.0], dtype=np.float64)[:, None]
    dz_y = float(rng.uniform(-2.0, 2.0))
    dz_x = float(rng.uniform(-2.0, 2.0))
    dz_curv_y = float(rng.uniform(-0.4, 0.4))
    dz_curv_x = float(rng.uniform(-0.4, 0.4))

    orb_y = float(rng.uniform(0.7, 1.8))
    orb_x = float(rng.uniform(0.7, 1.8))
    orb_py = float(rng.uniform(0.0, 2.0 * np.pi))
    orb_px = float(rng.uniform(0.0, 2.0 * np.pi))
    ang_t = 2.0 * np.pi * tau[None, :]

    c_true = np.empty((3, T, 2), dtype=np.float64)
    c_true[:, :, 0] = cy0 + dz_y * z_vec + dz_curv_y * (z_vec ** 2) + orb_y * np.cos(ang_t + orb_py + 0.12 * z_vec)
    c_true[:, :, 1] = cx0 + dz_x * z_vec + dz_curv_x * (z_vec ** 2) + orb_x * np.sin(ang_t + orb_px + 0.12 * z_vec)

    # 5. Endocardial & epicardial K=4 Fourier surfaces with exact slab volume conservation
    K_HARM = 4
    ef_r = float(rng.uniform(0.20, 0.29))
    twist_per_layer = float(rng.uniform(-0.28, 0.28))

    phi_grid = np.linspace(0.0, 2.0 * np.pi, 144, endpoint=False)
    phi_dys = float(rng.uniform(0.0, 2.0 * np.pi))
    sigma_dys = float(rng.uniform(0.55, 0.85))
    dys_prof = np.exp(-0.5 * (_ang_diff(phi_grid, phi_dys) / sigma_dys) ** 2)

    amp2_ed = float(rng.uniform(0.03, 0.085))
    ang2 = float(rng.uniform(0.0, 2.0 * np.pi))
    amp2_es_delta = float(rng.uniform(-0.025, 0.035))
    amp3 = float(rng.uniform(0.01, 0.035))
    ang3 = float(rng.uniform(0.0, 2.0 * np.pi))
    amp4 = float(rng.uniform(0.005, 0.018))
    ang4 = float(rng.uniform(0.0, 2.0 * np.pi))

    dys_lag = float(rng.uniform(0.04, 0.10))
    wave_dys = _cardiac_wave((tau - dys_lag) % 1.0, a2, psi2, a3, psi3)

    r_in_grid = np.empty((3, T, len(phi_grid)), dtype=np.float64)
    w0_grid = np.empty((3, T, len(phi_grid)), dtype=np.float64)

    w_taper = float(rng.uniform(0.20, 0.75))
    w_amp1 = float(rng.uniform(0.04, 0.11))
    w_ang1 = float(rng.uniform(0.0, 2.0 * np.pi))
    w_amp2 = float(rng.uniform(0.03, 0.08))
    w_ang2 = float(rng.uniform(0.0, 2.0 * np.pi))
    redist_sign = float(rng.choice([-1.0, 1.0]))

    curv_r_z = float(rng.uniform(-1.25, -0.45))  # realistic bullet-shaped apical-to-basal curvature
    curv_w_z = float(rng.uniform(-0.48, 0.48))
    for z in range(3):
        zf = float(z - 1)
        r_ed_z = r_mid_ed + zf * taper_px + curv_r_z * (zf ** 2)
        phi_tw = phi_grid - zf * twist_per_layer
        # Mild layer-dependent regional harmonic modulation (interlayer shape bending)
        amp2_z = float(rng.uniform(-0.018, 0.018))
        amp3_z = float(rng.uniform(-0.012, 0.012))
        for t in range(T):
            wt = wave[t]
            c_loc = (1.0 - dys_strength * dys_prof) * wt + 0.25 * dys_strength * dys_prof * wave_dys[t]
            r_base = r_ed_z * (1.0 - ef_r * c_loc)
            shape_mod = (
                1.0
                + (amp2_ed + amp2_es_delta * wt + amp2_z) * np.cos(2.0 * phi_tw - ang2)
                + (amp3 + amp3_z) * np.cos(3.0 * phi_tw - ang3)
                + amp4 * np.cos(4.0 * phi_tw - ang4)
            )
            r_in_grid[z, t] = r_base * shape_mod
            redist_z = 1.0 + redist_sign * redist_amp * zf * (wt - 0.5)
            w_mod = (
                1.0
                + w_amp1 * np.cos(phi_tw - w_ang1)
                + w_amp2 * np.cos(2.0 * phi_tw - w_ang2)
                - 0.28 * dys_strength * dys_prof * wt
            )
            w0_grid[z, t] = (w_base + zf * w_taper + curv_w_z * (zf ** 2)) * redist_z * w_mod

    def _fit_fourier(vals: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        a0 = np.mean(vals, axis=-1)
        am = np.empty((3, T, K_HARM), dtype=np.float64)
        bm = np.empty((3, T, K_HARM), dtype=np.float64)
        for m in range(1, K_HARM + 1):
            am[:, :, m - 1] = 2.0 * np.mean(vals * np.cos(m * phi_grid)[None, None, :], axis=-1)
            bm[:, :, m - 1] = 2.0 * np.mean(vals * np.sin(m * phi_grid)[None, None, :], axis=-1)
        return a0, am, bm

    a0_in, am_in, bm_in = _fit_fourier(r_in_grid)
    a0_w0, am_w0, bm_w0 = _fit_fourier(w0_grid)

    r_in_s = _eval_fourier_curve(phi_grid[None, None, :], a0_in[:, :, None], am_in[:, :, None, :], bm_in[:, :, None, :])
    w0_s = _eval_fourier_curve(phi_grid[None, None, :], a0_w0[:, :, None], am_w0[:, :, None, :], bm_w0[:, :, None, :])
    if np.min(r_in_s) < 5.5 or np.min(w0_s) < 2.2:
        return None

    # Exact slab myocardial volume conservation
    A_in_px = np.pi * np.mean(r_in_s ** 2, axis=-1)
    A_out0_px = np.pi * np.mean((r_in_s + w0_s) ** 2, axis=-1)
    M_unscaled = depth * (spacing ** 2) * np.sum(A_out0_px - A_in_px, axis=0)
    M0 = float(np.mean(M_unscaled))

    c_lin = 2.0 * np.sum(np.mean(r_in_s * w0_s, axis=-1), axis=0)
    c_quad = np.sum(np.mean(w0_s ** 2, axis=-1), axis=0)
    rhs = M0 / (depth * np.pi * (spacing ** 2))
    lam = (-c_lin + np.sqrt(c_lin ** 2 + 4.0 * c_quad * rhs)) / (2.0 * c_quad)

    a0_out = a0_in + lam[None, :] * a0_w0
    am_out = am_in + lam[None, :, None] * am_w0
    bm_out = bm_in + lam[None, :, None] * bm_w0

    r_out_s = _eval_fourier_curve(phi_grid[None, None, :], a0_out[:, :, None], am_out[:, :, None, :], bm_out[:, :, None, :])
    if np.max(r_out_s) > 30.5 or np.min(r_out_s - r_in_s) < 2.2:
        return None

    # 6. Place 0..2 pulsating mimics well clear of LV
    mimics = []
    min_lv_max_r = float(np.max(r_out_s))
    for m_idx in range(n_mimics):
        placed = False
        for _attempt in range(80):
            mr_in = float(rng.uniform(5.5, 9.5))
            mr_w = float(rng.uniform(2.8, 4.5))
            mr_out = mr_in + mr_w
            pad_m = int(np.ceil(mr_out + 4.5))
            if pad_m >= min(H, W) // 2:
                continue
            my0 = float(rng.uniform(pad_m, H - 1 - pad_m))
            mx0 = float(rng.uniform(pad_m, W - 1 - pad_m))
            if np.min(np.hypot(c_true[:, :, 0] - my0, c_true[:, :, 1] - mx0)) < min_lv_max_r + mr_out + 7.5:
                continue
            if any(np.hypot(om["y0"] - my0, om["x0"] - mx0) < om["r_out_max"] + mr_out + 7.0 for om in mimics):
                continue
            m_phase = float(rng.uniform(0.0, 1.0))
            m_ef = float(rng.uniform(0.12, 0.25))
            m_ell = float(rng.uniform(0.05, 0.22))
            m_ang = float(rng.uniform(0.0, 2.0 * np.pi))
            m_dz_y = float(rng.uniform(-1.5, 1.5))
            m_dz_x = float(rng.uniform(-1.5, 1.5))
            mc = np.empty((3, T, 2), dtype=np.float64)
            m_ang_t = 2.0 * np.pi * ((np.arange(T) / T + m_phase) % 1.0)[None, :]
            mc[:, :, 0] = my0 + m_dz_y * z_vec + 0.9 * np.cos(m_ang_t)
            mc[:, :, 1] = mx0 + m_dz_x * z_vec + 0.9 * np.sin(m_ang_t)
            if (
                np.min(mc[:, :, 0]) < mr_out + 3.0
                or np.max(mc[:, :, 0]) > H - 1 - mr_out - 3.0
                or np.min(mc[:, :, 1]) < mr_out + 3.0
                or np.max(mc[:, :, 1]) > W - 1 - mr_out - 3.0
            ):
                continue
            if np.min(np.hypot(c_true[:, :, 0] - mc[:, :, 0], c_true[:, :, 1] - mc[:, :, 1])) < min_lv_max_r + mr_out + 6.5:
                continue
            present_mask = np.ones((3, T), dtype=bool)
            if m_idx == 1 and rng.random() < 0.5:
                present_mask[:] = False
                z_sel = int(rng.integers(0, 3))
                t_start = int(rng.integers(0, T))
                t_len = int(rng.integers(max(3, T // 3), T))
                for k in range(t_len):
                    present_mask[z_sel, (t_start + k) % T] = True
            mimics.append(
                dict(
                    y0=my0,
                    x0=mx0,
                    centers=mc,
                    r_in=mr_in,
                    r_w=mr_w,
                    r_out_max=mr_out * (1.0 + m_ell) + 1.5,
                    phase=m_phase,
                    ef=m_ef,
                    ell=m_ell,
                    ang=m_ang,
                    present=present_mask,
                )
            )
            placed = True
            break
        if not placed and m_idx == 0 and n_mimics > 0 and "n_mimics" in ov:
            return None

    # Dropout & moving-band parameters chosen BEFORE coarse labels so dropout displacement aligns
    z_drop = int(rng.integers(0, 3))
    phi_drop = float(rng.uniform(0.0, 2.0 * np.pi))
    drop_half_width = float(rng.uniform(0.45, 0.68))
    drop_t_start = int(rng.integers(0, T))
    drop_t_len = int(round(T * float(rng.uniform(0.55, 0.72))))
    drop_strength = float(rng.uniform(0.84, 0.94))

    band_phi0 = float(rng.uniform(0.0, 2.0 * np.pi))
    band_dir = float(rng.choice([-1.0, 1.0]))
    band_speed = float(rng.uniform(1.0, 1.6)) * 2.0 * np.pi / T
    band_ang_sig = float(rng.uniform(0.28, 0.42))
    band_strength = float(rng.uniform(0.58, 0.76))
    band_z_shift = float(rng.uniform(0.25, 0.55))

    # 7. FIRST synthesize & validate coarse labels, target_centers, and target_radii
    #    (avoids wasting any image rendering work on rejected candidates!)
    yy_full = np.arange(H, dtype=np.float64)[:, None]
    xx_full = np.arange(W, dtype=np.float64)[None, :]

    labels = np.zeros((3, T, H, W), dtype=np.uint8)
    confidence = np.zeros((3, T, 2, H, W), dtype=np.float32)

    disp_ang_in = float(rng.uniform(0.0, 2.0 * np.pi))
    disp_ang_out = float(rng.uniform(0.0, 2.0 * np.pi))
    if dropout_enabled:
        disp_ang_in = phi_drop + float(rng.uniform(-0.25, 0.25))
        disp_ang_out = phi_drop + float(rng.uniform(-0.25, 0.25))
    disp_sign_in = float(rng.choice([-1.0, 1.0]))
    disp_sign_out = float(rng.choice([-1.0, 1.0]))
    disp_t_phase = float(rng.uniform(0.0, 2.0 * np.pi))

    z_mimic_dom = int(rng.integers(0, 3)) if (single_layer_dom and len(mimics) > 0) else -1
    lv_dom_overconf = bool(rng.random() < 0.5)

    target_centers = np.empty((3, T, 2), dtype=np.float64)
    target_indices = np.empty((3, T), dtype=np.int64)

    # Precompute geometric polar coordinates and masks per (z, t) for both labels and image rendering
    geom_cache: List[List[Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]]] = [[None] * T for _ in range(3)]  # type: ignore
    lv_mask_cache = np.zeros((3, T, H, W), dtype=bool)
    wall_mask_cache = np.zeros((3, T, H, W), dtype=bool)
    mimic_masks_cache: List[List[List[Tuple[np.ndarray, np.ndarray]]]] = [[[] for _ in range(T)] for _ in range(3)]

    for z in range(3):
        zf = float(z - 1)
        for t in range(T):
            cy, cx = c_true[z, t, 0], c_true[z, t, 1]
            dy_f = yy_full - cy
            dx_f = xx_full - cx
            dist_f = np.hypot(dy_f, dx_f)
            inv_d = np.where(dist_f > 1e-12, 1.0 / np.maximum(dist_f, 1e-12), 0.0)
            c1 = dx_f * inv_d
            s1 = dy_f * inv_d
            phi_f = np.arctan2(dy_f, dx_f)

            r_in_f = _eval_fourier_trig(c1, s1, a0_in[z, t], am_in[z, t], bm_in[z, t])
            r_out_f = _eval_fourier_trig(c1, s1, a0_out[z, t], am_out[z, t], bm_out[z, t])
            geom_cache[z][t] = (dist_f, phi_f, r_in_f, r_out_f)

            t_mod = 0.72 + 0.28 * np.cos(2.0 * np.pi * t / T + disp_t_phase + 0.3 * zf)
            arc_in = np.exp(-0.5 * (_ang_diff(phi_f, disp_ang_in + 0.2 * zf) / 0.85) ** 2)
            arc_out = np.exp(-0.5 * (_ang_diff(phi_f, disp_ang_out - 0.15 * zf) / 0.85) ** 2)

            dr_in = (
                disp_sign_in * label_disp_scale * t_mod * arc_in
                + 0.45 * label_disp_scale * np.cos(2.0 * phi_f - disp_ang_in)
            )
            dr_out = (
                disp_sign_out * label_disp_scale * t_mod * arc_out
                + 0.45 * label_disp_scale * np.sin(2.0 * phi_f - disp_ang_out)
            )
            r_in_c = np.clip(r_in_f + dr_in, 3.8, r_out_f + 2.5)
            r_out_c = np.maximum(r_out_f + dr_out, r_in_c + 2.4)

            lv_c = dist_f < r_in_c
            wall_c = (~lv_c) & (dist_f < r_out_c)
            lbl = np.zeros((H, W), dtype=np.uint8)
            lbl[wall_c] = 2
            lbl[lv_c] = 1

            _, lv_cnt = ndimage.label(lbl == 1, np.ones((3, 3), bool))
            _, w_cnt = ndimage.label(lbl == 2, np.ones((3, 3), bool))
            if lv_cnt != 1 or w_cnt != 1:
                return None
            c_lv = np.array(ndimage.center_of_mass(lbl == 1), dtype=np.float64)
            if np.hypot(c_lv[0] - cy, c_lv[1] - cx) > 5.2:
                return None

            lv_mask_cache[z, t] = lv_c
            wall_mask_cache[z, t] = wall_c

            for m_idx, m in enumerate(mimics):
                if not m["present"][z, t]:
                    continue
                mcy, mcx = m["centers"][z, t, 0], m["centers"][z, t, 1]
                mdy = yy_full - mcy
                mdx = xx_full - mcx
                mdist = np.hypot(mdy, mdx)
                mphi = np.arctan2(mdy, mdx)
                mw = 0.5 * (1.0 - np.cos(2.0 * np.pi * ((t / T + m["phase"]) % 1.0)))
                mr_in = m["r_in"] * (1.0 - m["ef"] * mw) * (1.0 + m["ell"] * np.cos(2.0 * mphi - m["ang"]))
                mr_out = mr_in + m["r_w"] * (1.0 + 0.15 * mw)
                m_cav = mdist < mr_in
                m_wall = (~m_cav) & (mdist < mr_out)

                dil_exist = ndimage.binary_dilation(lbl > 0, structure=np.ones((3, 3), bool))
                if np.any(dil_exist & (m_cav | m_wall)):
                    return None
                if int(np.count_nonzero(m_cav)) < 12 or int(np.count_nonzero(m_wall)) < 15:
                    return None
                lbl[m_wall] = 2
                lbl[m_cav] = 1
                mimic_masks_cache[z][t].append((m_cav, m_wall))

            cav_ids, cav_cnt = ndimage.label(lbl == 1, np.ones((3, 3), bool))
            _, wall_cnt = ndimage.label(lbl == 2, np.ones((3, 3), bool))
            if not (1 <= cav_cnt <= 3) or wall_cnt < cav_cnt:
                return None
            cav_centers = ndimage.center_of_mass(lbl == 1, cav_ids, np.arange(1, cav_cnt + 1))
            dists_to_true = [float(np.hypot(c[0] - cy, c[1] - cx)) for c in cav_centers]
            matches = [idx for idx, d in enumerate(dists_to_true) if d <= 6.0]
            if len(matches) != 1:
                return None
            lv_idx = matches[0]
            for idx, d in enumerate(dists_to_true):
                if idx != lv_idx and d < 14.0:
                    return None

            target_indices[z, t] = lv_idx
            target_centers[z, t] = cav_centers[lv_idx]
            labels[z, t] = lbl

    # 8. Compute & validate exact continuous ray intersections about target_centers
    r_in_target = _intersect_rays_fourier(c_true, target_centers, a0_in, am_in, bm_in)
    r_out_target = _intersect_rays_fourier(c_true, target_centers, a0_out, am_out, bm_out)
    target_radii = np.stack([r_in_target, r_out_target], axis=2)

    ok_geom, diag, _ = check_geometry_and_conservation(
        target_radii, target_centers.reshape(3 * T, 2), H, W, spacing, depth
    )
    if not ok_geom:
        return None
    if diag["conservation_error"] > 0.0004 or diag["min_r_in"] < 3.4 or diag["max_r_out"] > 32.5:
        return None
    if diag["min_wall_gap"] < 1.8 or diag["max_ray_step"] > 3.6 or diag["max_bound_excess"] > -0.5:
        return None

    # 9. Synthesize unmixed slice signals S[3, T, H, W] using analytical subpixel edge
    #    anti-aliasing + 1-pixel scale Gaussian PSF blur + artifacts + cross-talk + Rician noise
    I_blood = float(rng.uniform(146.0, 166.0))
    I_myo = float(rng.uniform(57.0, 68.0))
    I_ext = float(rng.uniform(112.0, 130.0))
    sigma_psf = float(rng.uniform(0.78, 1.02))

    yn = yy_full / max(H - 1, 1) - 0.5
    xn = xx_full / max(W - 1, 1) - 0.5
    gx = float(rng.uniform(-gain_amp, gain_amp))
    gy = float(rng.uniform(-gain_amp, gain_amp))
    gq = float(rng.uniform(-0.6 * gain_amp, 0.6 * gain_amp))
    gz = float(rng.uniform(-0.04, 0.04))
    bg_tex_amp = float(rng.uniform(3.0, 7.5))
    bg_fx = float(rng.uniform(1.5, 3.0))
    bg_fy = float(rng.uniform(1.5, 3.0))
    bg_p = float(rng.uniform(0.0, 2.0 * np.pi))
    bg_tex = bg_tex_amp * np.sin(2.0 * np.pi * (bg_fx * xn + bg_fy * yn) + bg_p)

    pap_angles = []
    if n_pap >= 1:
        pap_angles.append(float(rng.uniform(0.0, 2.0 * np.pi)))
    if n_pap >= 2:
        pap_angles.append((pap_angles[0] + float(rng.uniform(1.55, 2.55))) % (2.0 * np.pi))
    pap_params = [
        dict(
            ang0=p_ang,
            rad_frac=float(rng.uniform(0.54, 0.68) if pap_scale < 0.85 else rng.uniform(0.58, 0.72)),
            rad_sig=float(rng.uniform(0.85, 1.30) * pap_scale),
            ang_sig=float(rng.uniform(0.12, 0.18) * np.sqrt(pap_scale)),
            darkness=float(rng.uniform(0.65, 0.86)),
            z_bias=float(rng.uniform(-0.18, 0.18)),
        )
        for p_ang in pap_angles
    ]

    # Pre-blur pixel partial-volume transition scale (0.36 px subpixel antialiasing; combined
    # with Gaussian PSF sigma_eff = sqrt(sigma_psf^2 - 0.36^2) so total transition PSF == sigma_psf)
    aa_sig = 0.36
    psf_rem = float(np.sqrt(max(sigma_psf ** 2 - aa_sig ** 2, 0.25 ** 2)))
    inv_aa = 1.0 / (np.sqrt(2.0) * aa_sig)

    S = np.empty((3, T, H, W), dtype=np.float64)

    for z in range(3):
        zf = float(z - 1)
        gain_z = np.clip(1.0 + gx * xn + gy * yn + gq * (xn ** 2 + yn ** 2 - 0.16) + gz * zf, 0.65, 1.38)
        for t in range(T):
            dist_f, phi_f, r_in_f, r_out_f = geom_cache[z][t]

            # Exact continuous subpixel fractions for LV blood pool and myocardium
            f_in = 0.5 * (1.0 - erf((dist_f - r_in_f) * inv_aa))
            f_out = 0.5 * (1.0 - erf((dist_f - r_out_f) * inv_aa))
            f_wall = np.clip(f_out - f_in, 0.0, 1.0)
            f_ext = np.clip(1.0 - f_out, 0.0, 1.0)

            img_clean = f_in * I_blood + f_wall * I_myo + f_ext * I_ext

            # Dark papillary bundles strictly inside LV blood pool (intraluminal, varying gently across z)
            for pp in pap_params:
                p_ang = pp["ang0"] + 0.18 * zf + 0.10 * wave[t]
                r_p = (pp["rad_frac"] - 0.04 * wave[t]) * r_in_f
                d_r = (dist_f - r_p) / pp["rad_sig"]
                d_a = _ang_diff(phi_f, p_ang) / pp["ang_sig"]
                z_atten = np.clip(1.0 + pp["z_bias"] * zf, 0.55, 1.15)
                lobe = np.exp(-0.5 * (d_r ** 2 + d_a ** 2)) * f_in * z_atten
                img_clean = img_clean - pp["darkness"] * (I_blood - I_myo) * lobe

            # Adjacent pulsating mimics
            for m in mimics:
                if not m["present"][z, t]:
                    continue
                mcy, mcx = m["centers"][z, t, 0], m["centers"][z, t, 1]
                mdy = yy_full - mcy
                mdx = xx_full - mcx
                mdist = np.hypot(mdy, mdx)
                mphi = np.arctan2(mdy, mdx)
                mw = 0.5 * (1.0 - np.cos(2.0 * np.pi * ((t / T + m["phase"]) % 1.0)))
                mr_in = m["r_in"] * (1.0 - m["ef"] * mw) * (1.0 + m["ell"] * np.cos(2.0 * mphi - m["ang"]))
                mr_out = mr_in + m["r_w"] * (1.0 + 0.15 * mw)
                mf_in = 0.5 * (1.0 - erf((mdist - mr_in) * inv_aa))
                mf_out = 0.5 * (1.0 - erf((mdist - mr_out) * inv_aa))
                mf_wall = np.clip(mf_out - mf_in, 0.0, 1.0)
                img_clean = img_clean * (1.0 - mf_out) + mf_in * (I_blood - 6.0) + mf_wall * (I_myo + 4.0)

            ext_weight = np.clip((dist_f - r_out_f - 1.5) / 3.0, 0.0, 1.0)
            img_clean = img_clean + ext_weight * bg_tex

            img_blur = ndimage.gaussian_filter(img_clean, sigma=psf_rem, mode="nearest")
            sig = img_blur * gain_z

            if dropout_enabled and z == z_drop:
                t_rel = (t - drop_t_start) % T
                if t_rel < drop_t_len:
                    env_t = 0.72 if (t_rel == 0 or t_rel == drop_t_len - 1) else 1.0
                    ang_d = np.abs(_ang_diff(phi_f, phi_drop))
                    env_a = np.clip(1.0 - (ang_d - 0.65 * drop_half_width) / (0.45 * drop_half_width), 0.0, 1.0)
                    env_a = env_a * env_a * (3.0 - 2.0 * env_a)
                    env_r = np.exp(-0.5 * ((dist_f - (r_out_f - 0.4 * w_base)) / (1.3 * w_base + 5.0)) ** 2)
                    blend = drop_strength * env_t * env_a * env_r
                    mid_val = gain_z * (0.52 * I_myo + 0.48 * I_ext + 8.0)
                    sig = (1.0 - blend) * sig + blend * mid_val

            if band_enabled:
                b_phi = band_phi0 + band_dir * band_speed * t + zf * band_z_shift
                ang_b = _ang_diff(phi_f, b_phi)
                env_b = np.exp(-0.5 * (ang_b / band_ang_sig) ** 2)
                env_r = np.exp(-0.5 * ((dist_f - (r_out_f - 0.35 * w_base)) / (1.2 * w_base + 4.0)) ** 2)
                blend_b = band_strength * env_b * env_r
                mid_b = gain_z * (0.48 * I_myo + 0.52 * I_ext + 6.0)
                sig = (1.0 - blend_b) * sig + blend_b * mid_b

            S[z, t] = np.clip(sig, 1.0, 245.0)

    # 10. Cross-talk mixing[t] BEFORE magnitude formation + Rician noise
    u = np.einsum("tzk,kthw->zthw", mixing, S)
    n1 = rng.normal(0.0, sigma_noise, size=u.shape)
    n2 = rng.normal(0.0, sigma_noise, size=u.shape)
    image_3t = np.clip(np.rint(np.hypot(u + n1, n2)), 0.0, 255.0).astype(np.uint8)

    # 11. Calibrated protocol-shifted confidence maps (guarantees fair slab identifiability
    #     under cardiac.json priors while allowing genuine single-frame & single-layer dominance)
    lv_layer_scores = np.zeros(3, dtype=np.float64)
    m0_layer_scores = np.zeros(3, dtype=np.float64)
    has_persistent_m0 = len(mimics) > 0 and bool(np.all(mimics[0]["present"]))

    for z in range(3):
        for t in range(T):
            dist_f, _, r_in_f, r_out_f = geom_cache[z][t]
            lv_c = lv_mask_cache[z, t]
            wall_c = wall_mask_cache[z, t]
            img_zt = image_3t[z, t].astype(np.float64)

            p_cav = rng.uniform(0.01, 0.14, size=(H, W))
            p_myo = rng.uniform(0.01, 0.16, size=(H, W))
            if protocol_shift:
                p_cav = np.clip(p_cav + 0.25 * np.exp(-0.5 * ((dist_f - r_out_f) / 3.5) ** 2), 0.0, 0.999)
                p_myo = np.clip(p_myo + 0.30 * np.exp(-0.5 * ((dist_f - r_in_f) / 3.5) ** 2), 0.0, 0.999)

            frame_flip = (len(mimics) > 0) and (z != z_mimic_dom) and (rng.random() < frame_flip_prob)
            lv_degraded = (z == z_mimic_dom) or frame_flip

            if z == z_mimic_dom:
                # Moderate shift so mimic wins this entire layer by ~10-25 nats/frame,
                # while LV still easily wins across the other 2 layers & the full slab!
                if lv_dom_overconf:
                    lv_p_c = float(rng.uniform(0.9935, 0.9958))
                    lv_p_w = float(rng.uniform(0.986, 0.992))
                else:
                    lv_p_c = float(rng.uniform(0.946, 0.962))
                    lv_p_w = float(rng.uniform(0.918, 0.940))
            elif frame_flip:
                if rng.random() < 0.5:
                    lv_p_c = float(rng.uniform(0.9935, 0.9960))
                    lv_p_w = float(rng.uniform(0.986, 0.992))
                else:
                    lv_p_c = float(rng.uniform(0.935, 0.958))
                    lv_p_w = float(rng.uniform(0.905, 0.935))
            else:
                lv_p_c = float(rng.uniform(0.978, 0.9855))
                lv_p_w = float(rng.uniform(0.956, 0.967))

            n_c_pix = int(np.count_nonzero(lv_c))
            n_w_pix = int(np.count_nonzero(wall_c))
            noise_c = rng.normal(0.0, 0.006, size=n_c_pix)
            noise_c -= np.mean(noise_c)
            p_cav[lv_c] = np.clip(lv_p_c + noise_c, 0.01, 0.9998)

            noise_w = rng.normal(0.0, 0.009, size=n_w_pix)
            noise_w -= np.mean(noise_w)
            p_myo[wall_c] = np.clip(lv_p_w + noise_w, 0.01, 0.9998)

            if protocol_shift:
                p_myo[lv_c] = np.clip(rng.uniform(0.15, 0.45, size=n_c_pix), 0.0, 0.999)
                p_cav[wall_c] = np.clip(rng.uniform(0.15, 0.45, size=n_w_pix), 0.0, 0.999)

            lv_layer_scores[z] += _beta_pair_score(
                float(np.mean(p_cav[lv_c])), float(np.mean(img_zt[lv_c])),
                float(np.mean(p_myo[wall_c])), float(np.mean(img_zt[wall_c])),
            )

            for m_local_i, (m_cav, m_wall) in enumerate(mimic_masks_cache[z][t]):
                if m_local_i == 0 and lv_degraded:
                    mp_c = float(rng.uniform(0.980, 0.9845))
                    mp_w = float(rng.uniform(0.959, 0.965))
                else:
                    # Clearly lower density than nominal LV on non-dominated layers
                    if rng.random() < 0.35:
                        mp_c = float(rng.uniform(0.9965, 0.9988))
                        mp_w = float(rng.uniform(0.993, 0.9975))
                    else:
                        mp_c = float(rng.uniform(0.88, 0.935))
                        mp_w = float(rng.uniform(0.83, 0.905))

                mc_n = int(np.count_nonzero(m_cav))
                mw_n = int(np.count_nonzero(m_wall))
                nc = rng.normal(0.0, 0.008, size=mc_n)
                nc -= np.mean(nc)
                nw = rng.normal(0.0, 0.010, size=mw_n)
                nw -= np.mean(nw)
                p_cav[m_cav] = np.clip(mp_c + nc, 0.01, 0.9998)
                p_myo[m_wall] = np.clip(mp_w + nw, 0.01, 0.9998)

                if m_local_i == 0 and has_persistent_m0:
                    m0_layer_scores[z] += _beta_pair_score(
                        float(np.mean(p_cav[m_cav])), float(np.mean(img_zt[m_cav])),
                        float(np.mean(p_myo[m_wall])), float(np.mean(img_zt[m_wall])),
                    )

            confidence[z, t, 0] = p_cav.astype(np.float32)
            confidence[z, t, 1] = p_myo.astype(np.float32)

    # Verify fair joint slab identifiability under cardiac.json priors!
    if has_persistent_m0:
        # LV must strictly beat mimic 0 on the full 3-layer slab AND on at least 2 layers
        layers_won_by_lv = int(np.sum(lv_layer_scores > m0_layer_scores))
        if np.sum(lv_layer_scores) < np.sum(m0_layer_scores) + 120.0 or layers_won_by_lv < 2:
            return None
        if z_mimic_dom >= 0 and m0_layer_scores[z_mimic_dom] <= lv_layer_scores[z_mimic_dom] + 20.0:
            return None

    return Study(
        study_id=study_id,
        regime=regime,
        image=image_3t.reshape(3 * T, H, W),
        labels=labels.reshape(3 * T, H, W),
        confidence=confidence.reshape(3 * T, 2, H, W),
        spacing=spacing,
        dt=dt,
        mixing=mixing,
        depth=depth,
        true_centers=c_true.reshape(3 * T, 2),
        target_centers=target_centers.reshape(3 * T, 2),
        target_indices=target_indices.reshape(3 * T),
        target_radii=target_radii,
    )


def generate_study(
    seed: int,
    study_id: str,
    regime: str,
    override: Optional[Dict] = None,
) -> Study:
    """Deterministically generate a valid Study for the given seed and regime."""
    rng = np.random.default_rng(seed)
    for _ in range(96):
        study = _generate_study_once(rng, study_id, regime, override=override)
        if study is not None:
            return study
    raise RuntimeError(f"Failed to generate valid study {study_id} ({regime}, seed={seed})")


def generate_regime_studies(regime_idx: int, count: int = STUDIES_PER_REGIME) -> List[Study]:
    regime = REGIME_NAMES[regime_idx]
    base_seed = 20260400 + regime_idx * 10000
    return [
        generate_study(base_seed + i * 17 + 3, f"{regime}_s{i:02d}", regime)
        for i in range(count)
    ]


def generate_boundary_studies() -> List[Study]:
    """Generate 8 extreme contract-boundary studies testing grid, timing, mixing, and candidate corners."""
    specs = [
        ("bound_min_grid_64x64_T10", 900101, dict(H=64, W=64, T=10, spacing=1.95, dt=0.04, h_const=6.0, fixed_off=0.0, n_mimics=0)),
        ("bound_max_grid_192x192_T16", 900202, dict(H=192, W=192, T=16, spacing=1.20, dt=0.11, h_const=10.0, fixed_off=0.25, n_mimics=2)),
        ("bound_nonsquare_tall_144x72", 900303, dict(H=144, W=72, T=12, spacing=1.75, dt=0.06, n_mimics=1)),
        ("bound_nonsquare_wide_72x152", 900404, dict(H=72, W=152, T=13, spacing=1.65, dt=0.08, n_mimics=2)),
        ("bound_zero_crosstalk_1cand", 900505, dict(H=96, W=96, T=11, spacing=1.50, dt=0.07, fixed_off=0.0, n_mimics=0)),
        ("bound_max_crosstalk_025_3cand", 900606, dict(H=112, W=112, T=14, spacing=1.40, dt=0.05, fixed_off=0.25, n_mimics=2)),
        ("bound_fast_dt04_s12", 900707, dict(H=104, W=104, T=16, spacing=1.20, dt=0.04, n_mimics=1)),
        ("bound_slow_dt11_s20", 900808, dict(H=88, W=88, T=10, spacing=2.00, dt=0.11, n_mimics=1)),
    ]
    return [
        generate_study(seed, sid, "regime_5_combined_stress_boundary", override=ov)
        for sid, seed, ov in specs
    ]
