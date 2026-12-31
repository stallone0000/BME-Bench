"""Independent 12-regime 4D incompressible no-slip aortic flow phantom & dual-VENC MRI simulator."""
import numpy as np
from scipy.ndimage import gaussian_filter


# 12 distinct adversarial hidden regimes (8 scans each = 96 scans total)
REGIME_SPECS = [
    {
        "name": "R01_baseline_eccentric_aorta",
        "d_range": (1.65, 1.95),
        "Rd_range": (6.7, 7.3),
        "dt_range": (0.036, 0.048),
        "sxy_range": (0.65, 0.78),
        "sz_range": (0.50, 0.62),
        "venc_low_xy": (300.0, 420.0),
        "venc_low_z": (380.0, 520.0),
        "venc_hi_xy": (850.0, 1200.0),
        "venc_hi_z": (1400.0, 1950.0),
        "peak_z": (1250.0, 1580.0),
        "ecc": (0.22, 0.38),
        "rev_amp": (240.0, 360.0),
        "swirl_amp": (140.0, 240.0),
        "dean_amp": (150.0, 260.0),
        "axial_amp": (100.0, 180.0),
        "noise_kappa": (0.036, 0.045),
        "mag_lumen": (0.82, 1.12),
        "bg2_amp": (30.0, 65.0),
        "bg3_amp": (4.0, 9.0),
        "static_motion": 0.0,
        "dropout_prob": 0.0,
        "outlier_rate": 0.008,
        "corr_amp": 0.0,
    },
    {
        "name": "R02_multifold_high_jet",
        "d_range": (1.65, 1.95),
        "Rd_range": (6.6, 7.4),
        "dt_range": (0.035, 0.046),
        "sxy_range": (0.62, 0.76),
        "sz_range": (0.48, 0.60),
        "venc_low_xy": (270.0, 370.0),
        "venc_low_z": (290.0, 380.0),
        "venc_hi_xy": (800.0, 1150.0),
        "venc_hi_z": (1050.0, 1450.0),  # High VENC also wraps 1x on fast jets!
        "peak_z": (1800.0, 2200.0),
        "ecc": (0.26, 0.42),
        "rev_amp": (220.0, 340.0),
        "swirl_amp": (150.0, 260.0),
        "dean_amp": (160.0, 280.0),
        "axial_amp": (110.0, 190.0),
        "noise_kappa": (0.035, 0.044),
        "mag_lumen": (0.80, 1.12),
        "bg2_amp": (35.0, 70.0),
        "bg3_amp": (4.0, 9.0),
        "static_motion": 0.0,
        "dropout_prob": 0.0,
        "outlier_rate": 0.010,
        "corr_amp": 0.0,
    },
    {
        "name": "R03_heavy_partial_volume_shear",
        "d_range": (1.75, 2.00),
        "Rd_range": (6.5, 6.85),
        "dt_range": (0.038, 0.050),
        "sxy_range": (0.82, 0.90),
        "sz_range": (0.65, 0.75),
        "venc_low_xy": (290.0, 400.0),
        "venc_low_z": (360.0, 480.0),
        "venc_hi_xy": (850.0, 1200.0),
        "venc_hi_z": (1400.0, 1900.0),
        "peak_z": (1300.0, 1650.0),
        "ecc": (0.24, 0.38),
        "rev_amp": (240.0, 350.0),
        "swirl_amp": (140.0, 230.0),
        "dean_amp": (150.0, 250.0),
        "axial_amp": (95.0, 165.0),
        "noise_kappa": (0.034, 0.042),
        "mag_lumen": (0.82, 1.14),
        "bg2_amp": (30.0, 65.0),
        "bg3_amp": (4.0, 9.0),
        "static_motion": 0.0,
        "dropout_prob": 0.0,
        "outlier_rate": 0.008,
        "corr_amp": 0.0,
    },
    {
        "name": "R04_strong_near_wall_reversal_osi",
        "d_range": (1.60, 1.92),
        "Rd_range": (6.6, 7.3),
        "dt_range": (0.035, 0.049),
        "sxy_range": (0.66, 0.80),
        "sz_range": (0.50, 0.64),
        "venc_low_xy": (280.0, 390.0),
        "venc_low_z": (340.0, 460.0),
        "venc_hi_xy": (820.0, 1180.0),
        "venc_hi_z": (1350.0, 1850.0),
        "peak_z": (1300.0, 1650.0),
        "ecc": (0.26, 0.42),
        "rev_amp": (340.0, 480.0),  # Strong near-wall retrograde & oscillatory shear
        "swirl_amp": (150.0, 250.0),
        "dean_amp": (160.0, 270.0),
        "axial_amp": (100.0, 175.0),
        "noise_kappa": (0.035, 0.044),
        "mag_lumen": (0.80, 1.12),
        "bg2_amp": (30.0, 65.0),
        "bg3_amp": (4.0, 9.0),
        "static_motion": 0.0,
        "dropout_prob": 0.0,
        "outlier_rate": 0.008,
        "corr_amp": 0.0,
    },
    {
        "name": "R05_intense_helical_dean_secondary",
        "d_range": (1.62, 1.95),
        "Rd_range": (6.7, 7.4),
        "dt_range": (0.036, 0.048),
        "sxy_range": (0.65, 0.80),
        "sz_range": (0.50, 0.64),
        "venc_low_xy": (255.0, 340.0),  # Transverse wraps in low VENC!
        "venc_low_z": (360.0, 480.0),
        "venc_hi_xy": (850.0, 1250.0),
        "venc_hi_z": (1400.0, 1950.0),
        "peak_z": (1300.0, 1650.0),
        "ecc": (0.22, 0.36),
        "rev_amp": (230.0, 340.0),
        "swirl_amp": (360.0, 540.0),
        "dean_amp": (400.0, 580.0),
        "axial_amp": (110.0, 190.0),
        "noise_kappa": (0.035, 0.044),
        "mag_lumen": (0.80, 1.12),
        "bg2_amp": (30.0, 65.0),
        "bg3_amp": (4.0, 9.0),
        "static_motion": 0.0,
        "dropout_prob": 0.0,
        "outlier_rate": 0.010,
        "corr_amp": 0.0,
    },
    {
        "name": "R06_strong_axial_jet_evolution",
        "d_range": (1.62, 1.94),
        "Rd_range": (6.7, 7.4),
        "dt_range": (0.036, 0.049),
        "sxy_range": (0.64, 0.78),
        "sz_range": (0.52, 0.70),
        "venc_low_xy": (280.0, 380.0),
        "venc_low_z": (350.0, 470.0),
        "venc_hi_xy": (850.0, 1200.0),
        "venc_hi_z": (1450.0, 2000.0),
        "peak_z": (1350.0, 1720.0),
        "ecc": (0.24, 0.40),
        "rev_amp": (230.0, 350.0),
        "swirl_amp": (190.0, 310.0),
        "dean_amp": (190.0, 310.0),
        "axial_amp": (280.0, 440.0),  # Strong axial redistribution + compensating (ux, uy)
        "noise_kappa": (0.035, 0.044),
        "mag_lumen": (0.80, 1.12),
        "bg2_amp": (35.0, 68.0),
        "bg3_amp": (4.0, 9.0),
        "static_motion": 0.0,
        "dropout_prob": 0.0,
        "outlier_rate": 0.010,
        "corr_amp": 0.0,
    },
    {
        "name": "R07_static_tissue_motion_contamination",
        "d_range": (1.65, 1.95),
        "Rd_range": (6.6, 7.3),
        "dt_range": (0.036, 0.048),
        "sxy_range": (0.65, 0.78),
        "sz_range": (0.48, 0.62),
        "venc_low_xy": (290.0, 400.0),
        "venc_low_z": (360.0, 490.0),
        "venc_hi_xy": (850.0, 1200.0),
        "venc_hi_z": (1400.0, 1950.0),
        "peak_z": (1300.0, 1650.0),
        "ecc": (0.22, 0.38),
        "rev_amp": (230.0, 350.0),
        "swirl_amp": (150.0, 250.0),
        "dean_amp": (160.0, 260.0),
        "axial_amp": (100.0, 170.0),
        "noise_kappa": (0.035, 0.044),
        "mag_lumen": (0.80, 1.12),
        "bg2_amp": (35.0, 70.0),
        "bg3_amp": (5.0, 10.0),
        "static_motion": 210.0,  # Coherent pulsatile adjacent vessel/myocardium in r >= R+2d
        "dropout_prob": 0.0,
        "outlier_rate": 0.010,
        "corr_amp": 0.0,
    },
    {
        "name": "R08_cubic_timevarying_eddy_residual",
        "d_range": (1.65, 1.96),
        "Rd_range": (6.6, 7.3),
        "dt_range": (0.036, 0.050),
        "sxy_range": (0.65, 0.78),
        "sz_range": (0.48, 0.62),
        "venc_low_xy": (290.0, 410.0),
        "venc_low_z": (360.0, 500.0),
        "venc_hi_xy": (850.0, 1250.0),
        "venc_hi_z": (1400.0, 2000.0),
        "peak_z": (1300.0, 1650.0),
        "ecc": (0.22, 0.38),
        "rev_amp": (230.0, 350.0),
        "swirl_amp": (150.0, 250.0),
        "dean_amp": (160.0, 260.0),
        "axial_amp": (100.0, 170.0),
        "noise_kappa": (0.035, 0.044),
        "mag_lumen": (0.80, 1.12),
        "bg2_amp": (40.0, 75.0),
        "bg3_amp": (14.0, 24.0),  # Strong cubic + time-varying eddy current residual!
        "static_motion": 0.0,
        "dropout_prob": 0.0,
        "outlier_rate": 0.010,
        "corr_amp": 0.0,
    },
    {
        "name": "R09_low_snr_high_venc_ratio",
        "d_range": (1.65, 1.95),
        "Rd_range": (6.7, 7.4),
        "dt_range": (0.036, 0.049),
        "sxy_range": (0.62, 0.76),
        "sz_range": (0.46, 0.60),
        "venc_low_xy": (260.0, 350.0),
        "venc_low_z": (310.0, 420.0),
        "venc_hi_xy": (1100.0, 1550.0),
        "venc_hi_z": (1850.0, 2380.0),  # Very noisy high VENC!
        "peak_z": (1300.0, 1680.0),
        "ecc": (0.22, 0.36),
        "rev_amp": (220.0, 340.0),
        "swirl_amp": (150.0, 250.0),
        "dean_amp": (160.0, 260.0),
        "axial_amp": (95.0, 165.0),
        "noise_kappa": (0.045, 0.056),
        "mag_lumen": (0.58, 0.82),  # Low baseline SNR
        "bg2_amp": (30.0, 65.0),
        "bg3_amp": (4.0, 9.0),
        "static_motion": 0.0,
        "dropout_prob": 0.0,
        "outlier_rate": 0.010,
        "corr_amp": 0.0,
    },
    {
        "name": "R10_transient_systolic_signal_loss",
        "d_range": (1.65, 1.95),
        "Rd_range": (6.6, 7.4),
        "dt_range": (0.036, 0.049),
        "sxy_range": (0.65, 0.78),
        "sz_range": (0.48, 0.62),
        "venc_low_xy": (280.0, 390.0),
        "venc_low_z": (350.0, 470.0),
        "venc_hi_xy": (850.0, 1250.0),
        "venc_hi_z": (1450.0, 2000.0),
        "peak_z": (1350.0, 1750.0),
        "ecc": (0.24, 0.40),
        "rev_amp": (230.0, 350.0),
        "swirl_amp": (160.0, 270.0),
        "dean_amp": (160.0, 270.0),
        "axial_amp": (105.0, 180.0),
        "noise_kappa": (0.036, 0.046),
        "mag_lumen": (0.78, 1.08),
        "bg2_amp": (32.0, 65.0),
        "bg3_amp": (4.0, 9.0),
        "static_motion": 0.0,
        "dropout_prob": 1.0,  # Transient dephasing / slab signal loss down to mag~0.06
        "outlier_rate": 0.010,
        "corr_amp": 0.0,
    },
    {
        "name": "R11_sparse_outliers_at_good_mag",
        "d_range": (1.65, 1.95),
        "Rd_range": (6.6, 7.4),
        "dt_range": (0.036, 0.049),
        "sxy_range": (0.65, 0.78),
        "sz_range": (0.48, 0.62),
        "venc_low_xy": (290.0, 400.0),
        "venc_low_z": (350.0, 480.0),
        "venc_hi_xy": (850.0, 1200.0),
        "venc_hi_z": (1450.0, 1980.0),
        "peak_z": (1300.0, 1680.0),
        "ecc": (0.22, 0.38),
        "rev_amp": (230.0, 350.0),
        "swirl_amp": (150.0, 260.0),
        "dean_amp": (160.0, 270.0),
        "axial_amp": (100.0, 175.0),
        "noise_kappa": (0.035, 0.044),
        "mag_lumen": (0.82, 1.18),
        "bg2_amp": (32.0, 65.0),
        "bg3_amp": (4.0, 9.0),
        "static_motion": 0.0,
        "dropout_prob": 0.0,
        "outlier_rate": 0.045,  # 4.5% unreliable phase samples even at high magnitude!
        "corr_amp": 0.0,
    },
    {
        "name": "R12_correlated_artifacts_compound_stress",
        "d_range": (1.65, 1.95),
        "Rd_range": (6.6, 7.2),
        "dt_range": (0.035, 0.048),
        "sxy_range": (0.70, 0.84),
        "sz_range": (0.52, 0.66),
        "venc_low_xy": (275.0, 365.0),
        "venc_low_z": (320.0, 430.0),
        "venc_hi_xy": (850.0, 1250.0),
        "venc_hi_z": (1200.0, 1650.0),
        "peak_z": (1480.0, 1880.0),
        "ecc": (0.25, 0.40),
        "rev_amp": (240.0, 360.0),
        "swirl_amp": (190.0, 310.0),
        "dean_amp": (200.0, 320.0),
        "axial_amp": (130.0, 220.0),
        "noise_kappa": (0.036, 0.045),
        "mag_lumen": (0.76, 1.06),
        "bg2_amp": (35.0, 70.0),
        "bg3_amp": (8.0, 15.0),
        "static_motion": 150.0,
        "dropout_prob": 0.65,
        "outlier_rate": 0.020,
        "corr_amp": 36.0,  # Spatially correlated artifact blobs in one encoding/frames!
    },
]


def _periodic_gauss(t_norm, center, width):
    """Smooth periodic Gaussian pulse on [0, 1)."""
    diff = ((t_norm - center + 0.5) % 1.0) - 0.5
    return np.exp(-0.5 * (diff / width) ** 2)


def _generate_cardiac_waveforms(T, rng):
    t = np.arange(T, dtype=np.float64) / float(T)
    t_sys = rng.uniform(0.18, 0.30)
    w_sys = rng.uniform(0.075, 0.105)
    t_dia = (t_sys + rng.uniform(0.22, 0.30)) % 1.0
    w_dia = rng.uniform(0.065, 0.095)
    t_late = (t_dia + rng.uniform(0.20, 0.30)) % 1.0

    # Bulk pulsatile waveform: physiological ~34% systolic ejection + dicrotic dip + Windkessel forward flow
    q_bulk = (
        0.22
        + 1.00 * _periodic_gauss(t, t_sys, w_sys * 1.25)
        + rng.uniform(0.24, 0.38) * _periodic_gauss(t, (t_sys + 0.11) % 1.0, w_sys * 1.35)
        - rng.uniform(0.14, 0.26) * _periodic_gauss(t, t_dia, w_dia)
        + rng.uniform(0.10, 0.18) * _periodic_gauss(t, t_late, 0.17)
    )
    q_bulk = q_bulk / np.max(np.abs(q_bulk))

    # Slightly sharper eccentric jet waveform
    q_jet = (
        0.08
        + 1.00 * _periodic_gauss(t, (t_sys + rng.uniform(-0.02, 0.02)) % 1.0, w_sys * rng.uniform(0.95, 1.15))
        - rng.uniform(0.05, 0.14) * _periodic_gauss(t, t_dia, w_dia * 1.1)
    )
    q_jet = q_jet / np.max(np.abs(q_jet))

    # Near-wall Womersley phase-advanced oscillatory reversal waveform
    t_rev_neg = (t_sys + rng.uniform(0.12, 0.20)) % 1.0
    t_rev_pos = (t_sys - rng.uniform(0.06, 0.11)) % 1.0
    q_rev = (
        -1.00 * _periodic_gauss(t, t_rev_neg, rng.uniform(0.08, 0.12))
        + rng.uniform(0.30, 0.55) * _periodic_gauss(t, t_rev_pos, rng.uniform(0.06, 0.09))
        - rng.uniform(0.15, 0.35) * _periodic_gauss(t, (t_rev_neg + 0.22) % 1.0, 0.13)
    )
    q_rev = q_rev / np.max(np.abs(q_rev))

    # Secondary circulation (lags peak systole slightly, persists in deceleration)
    q_sec = (
        1.00 * _periodic_gauss(t, (t_sys + rng.uniform(0.03, 0.08)) % 1.0, w_sys * rng.uniform(1.1, 1.4))
        + rng.uniform(-0.25, 0.25) * _periodic_gauss(t, (t_dia + 0.05) % 1.0, 0.12)
    )
    q_sec = q_sec / np.max(np.abs(q_sec))

    # Axial evolution waveform
    q_ax = (
        1.00 * _periodic_gauss(t, (t_sys + rng.uniform(-0.02, 0.05)) % 1.0, w_sys * rng.uniform(0.95, 1.25))
        - rng.uniform(0.08, 0.22) * _periodic_gauss(t, t_dia, 0.10)
    )
    q_ax = q_ax / np.max(np.abs(q_ax))
    return q_bulk, q_jet, q_rev, q_sec, q_ax


def _generate_analytic_flow(N, Z, T, spacing, radius, spec, rng):
    """Exact continuous div(u)=0, u(r=R)=0 4D aortic velocity field."""
    d, _, h = spacing
    R = float(radius)
    Lz = (Z - 1) * h

    xc = (np.arange(N, dtype=np.float64) - (N - 1) / 2.0) * d
    yc = (np.arange(N, dtype=np.float64) - (N - 1) / 2.0) * d
    zc = np.arange(Z, dtype=np.float64) * h
    X, Y, Zg = np.meshgrid(xc, yc, zc, indexing="ij")
    r = np.hypot(X, Y)
    lumen = r < R
    xi = X / R
    eta = Y / R
    rho2 = xi * xi + eta * eta

    q_bulk, q_jet, q_rev, q_sec, q_ax = _generate_cardiac_waveforms(T, rng)

    # Jet geometry
    ecc = rng.uniform(*spec["ecc"])
    theta_j = rng.uniform(0.0, 2.0 * np.pi)
    xi_j, eta_j = ecc * np.cos(theta_j), ecc * np.sin(theta_j)
    s_j = rng.uniform(0.38, 0.52)
    jet_prof = np.exp(-0.5 * ((xi - xi_j) ** 2 + (eta - eta_j) ** 2) / (s_j ** 2))

    # Core + eccentric jet + near-wall reversal (z-independent -> exact div = 0, exact no-slip)
    peak_z = rng.uniform(*spec["peak_z"])
    c_flat = rng.uniform(0.85, 1.25)  # Womersley-like bluntness -> realistic aortic TAWSS (~0.35-0.60 Pa)
    bulk_share = rng.uniform(0.42, 0.56)
    jet_share = 1.0 - bulk_share

    w_bulk_spatial = np.where(lumen, (1.0 - rho2) * (1.0 + c_flat * rho2), 0.0)
    w_bulk_spatial /= max(np.max(w_bulk_spatial), 1e-12)

    w_jet_spatial = np.where(lumen, (1.0 - rho2) * jet_prof, 0.0)
    w_jet_spatial /= max(np.max(w_jet_spatial), 1e-12)

    theta_r = theta_j + np.pi + rng.uniform(-0.7, 0.7)  # reversal strongest opposite to jet
    asym_r = rng.uniform(0.35, 0.75)
    rev_amp = rng.uniform(*spec["rev_amp"])
    w_rev_spatial = np.where(
        lumen,
        (1.0 - rho2) * rho2 * (1.0 + asym_r * (xi * np.cos(theta_r) + eta * np.sin(theta_r))),
        0.0,
    )
    w_rev_spatial /= max(np.max(np.abs(w_rev_spatial)), 1e-12)

    uz_indep = (
        (peak_z * bulk_share) * w_bulk_spatial[..., None] * q_bulk[None, None, None, :]
        + (peak_z * jet_share) * w_jet_spatial[..., None] * q_jet[None, None, None, :]
        + rev_amp * w_rev_spatial[..., None] * q_rev[None, None, None, :]
    )

    # Vector potential A = (1 - rho^2)^2 * Psi(x,y,z) for exact 3D div=0, no-slip secondary & axial-evolving flow
    swirl_amp = rng.uniform(*spec["swirl_amp"]) * rng.choice([-1.0, 1.0])
    dean_amp = rng.uniform(*spec["dean_amp"]) * rng.choice([-1.0, 1.0])
    theta_d = theta_j + rng.uniform(-0.6, 0.6)
    twist_s = rng.uniform(-0.35, 0.35)
    twist_d = rng.uniform(-0.35, 0.35)

    axial_amp = rng.uniform(*spec["axial_amp"])
    theta_a = theta_j + rng.uniform(-0.8, 0.8)
    ca, sa = np.cos(theta_a), np.sin(theta_a)
    ax_quad = rng.uniform(-0.35, 0.35)
    ax_lin = rng.choice([-1.0, 1.0]) * rng.uniform(0.6, 1.0)

    def vec_pot_sec(xx, yy, zz):
        x1 = xx / R
        y1 = yy / R
        r2 = x1 * x1 + y1 * y1
        phi = np.where(r2 < 1.0, (1.0 - r2) ** 2, 0.0)
        zn = (zz - 0.5 * Lz) / Lz  # [-0.5, 0.5]
        # Only Psi_z -> pure in-plane (u_x, u_y), u_z = 0, exact div=0
        psi_z = R * (
            0.35 * swirl_amp * (1.0 + twist_s * zn)
            + 0.45 * dean_amp * (x1 * np.sin(theta_d) - y1 * np.cos(theta_d)) * (1.0 + twist_d * zn)
        )
        return np.zeros_like(phi), np.zeros_like(phi), phi * psi_z

    def vec_pot_ax(xx, yy, zz):
        x1 = xx / R
        y1 = yy / R
        r2 = x1 * x1 + y1 * y1
        phi = np.where(r2 < 1.0, (1.0 - r2) ** 2, 0.0)
        zn = (zz - 0.5 * Lz) / Lz  # [-0.5, 0.5]
        # Smooth axial variation of jet eccentricity & profile along z
        fz = ax_lin * zn + ax_quad * (zn * zn - 1.0 / 12.0)
        # Rotate coords along theta_a
        xr = x1 * ca + y1 * sa
        yr = -x1 * sa + y1 * ca
        # Dipole + slight radial expansion along z
        psi_xr = R * 0.35 * axial_amp * fz * (yr + 0.35 * xr * yr)
        psi_yr = R * 0.35 * axial_amp * fz * (-xr + 0.25 * (xr * xr - yr * yr))
        psi_x = psi_xr * ca - psi_yr * sa
        psi_y = psi_xr * sa + psi_yr * ca
        return phi * psi_x, phi * psi_y, np.zeros_like(phi)

    def analytic_curl(fn):
        eps = 1e-4
        _, Ayp, Azp = fn(X + eps, Y, Zg)
        _, Aym, Azm = fn(X - eps, Y, Zg)
        dAy_dx = (Ayp - Aym) / (2.0 * eps)
        dAz_dx = (Azp - Azm) / (2.0 * eps)

        Axp, _, Azp = fn(X, Y + eps, Zg)
        Axm, _, Azm = fn(X, Y - eps, Zg)
        dAx_dy = (Axp - Axm) / (2.0 * eps)
        dAz_dy = (Azp - Azm) / (2.0 * eps)

        Axp, Ayp, _ = fn(X, Y, Zg + eps)
        Axm, Aym, _ = fn(X, Y, Zg - eps)
        dAx_dz = (Axp - Axm) / (2.0 * eps)
        dAy_dz = (Ayp - Aym) / (2.0 * eps)

        return dAz_dy - dAy_dz, dAx_dz - dAz_dx, dAy_dx - dAx_dy

    sx, sy, sz_c = analytic_curl(vec_pot_sec)
    ax, ay, az = analytic_curl(vec_pot_ax)

    U = np.zeros((N, N, Z, T, 3), dtype=np.float64)
    U[..., 0] = sx[..., None] * q_sec[None, None, None, :] + ax[..., None] * q_ax[None, None, None, :]
    U[..., 1] = sy[..., None] * q_sec[None, None, None, :] + ay[..., None] * q_ax[None, None, None, :]
    U[..., 2] = uz_indep + sz_c[..., None] * q_sec[None, None, None, :] + az[..., None] * q_ax[None, None, None, :]
    U[~lumen] = 0.0

    # Keep peak speed comfortably under 2500 mm/s (well below 3000 mm/s cap)
    max_spd = float(np.max(np.linalg.norm(U, axis=-1)))
    if max_spd > 2450.0:
        U *= 2450.0 / max_spd

    return U, X, Y, Zg, r, lumen


def _poly3_background(N, Z, T, bg2_amp, bg3_amp, rng):
    """Smooth time-dependent 3D polynomial background bias (order 0..2 + order 3)."""
    xn = np.linspace(-1.0, 1.0, N)
    yn = np.linspace(-1.0, 1.0, N)
    zn = np.linspace(-1.0, 1.0, Z)
    Xn, Yn, Zn = np.meshgrid(xn, yn, zn, indexing="ij")
    t = 2.0 * np.pi * np.arange(T, dtype=np.float64) / float(T)

    # Basis functions for order <= 2 (10 terms) and exact order == 3 (10 terms)
    b2 = [
        np.ones_like(Xn),
        Xn, Yn, Zn,
        Xn * Xn, Xn * Yn, Yn * Yn, Xn * Zn, Yn * Zn, Zn * Zn,
    ]
    b3 = [
        Xn**3, Xn**2 * Yn, Xn * Yn**2, Yn**3,
        Xn**2 * Zn, Xn * Yn * Zn, Yn**2 * Zn,
        Xn * Zn**2, Yn * Zn**2, Zn**3,
    ]

    bg = np.zeros((N, N, Z, T, 3), dtype=np.float64)
    for c in range(3):
        # Smooth temporal weights (DC + 1st + 2nd harmonic)
        for basis, amp in ((b2, bg2_amp), (b3, bg3_amp)):
            scale = amp / np.sqrt(len(basis))
            for bf in basis:
                c0 = rng.normal(0.0, scale)
                c1 = rng.normal(0.0, 0.35 * scale)
                s1 = rng.normal(0.0, 0.35 * scale)
                c2 = rng.normal(0.0, 0.15 * scale)
                s2 = rng.normal(0.0, 0.15 * scale)
                wt = c0 + c1 * np.cos(t) + s1 * np.sin(t) + c2 * np.cos(2 * t) + s2 * np.sin(2 * t)
                bg[..., c] += bf[..., None] * wt[None, None, None, :]
    return bg


def _static_tissue_contamination(X, Y, Zg, r, radius, d, T, amp, rng):
    """Localized coherent pulsatile moving organ/vessel patch strictly outside r >= R + 2*d."""
    N, _, Z = X.shape
    out = np.zeros((N, N, Z, T, 3), dtype=np.float64)
    if amp <= 0.0:
        return out
    t = 2.0 * np.pi * np.arange(T, dtype=np.float64) / float(T)
    outer_ring = r >= (radius + 2.0 * d)
    n_blobs = rng.integers(1, 3)
    for _ in range(n_blobs):
        theta = rng.uniform(0.0, 2.0 * np.pi)
        r_c = radius + rng.uniform(2.3, 3.6) * d
        xc, yc = r_c * np.cos(theta), r_c * np.sin(theta)
        rad_blob = rng.uniform(1.1, 1.8) * d
        dist2 = (X - xc) ** 2 + (Y - yc) ** 2
        blob = np.exp(-0.5 * dist2 / (rad_blob ** 2))
        blob = np.where(outer_ring & (blob > 0.25), blob, 0.0)
        # Coherent pulsatile + steady motion (adjacent pulmonary artery / myocardium)
        phase0 = rng.uniform(0.0, 2.0 * np.pi)
        for c in range(3):
            dc = rng.normal(0.0, amp * (0.45 if c == 2 else 0.30))
            ac = rng.normal(0.0, amp * (0.75 if c == 2 else 0.45))
            wt = dc + ac * np.sin(t + phase0) + 0.30 * ac * np.cos(2.0 * (t + phase0))
            out[..., c] += blob[..., None] * wt[None, None, None, :]
    return out


def _generate_magnitude(X, Y, Zg, r, radius, d, T, spec, rng):
    """Generate realistic 4D Flow MRI magnitude in [0.04, 1.4] for both encodings."""
    N, _, Z = X.shape
    xn = X / (0.5 * N * d)
    yn = Y / (0.5 * N * d)
    zn = np.linspace(-1.0, 1.0, Z)[None, None, :]
    t = 2.0 * np.pi * np.arange(T, dtype=np.float64) / float(T)
    lumen = r < radius

    mag = np.zeros((2, N, N, Z, T), dtype=np.float64)
    # Smooth coil sensitivity shading
    gx, gy, gz = rng.uniform(-0.18, 0.18, size=3)
    coil = 1.0 + gx * xn + gy * yn + gz * zn

    base_lumen = rng.uniform(*spec["mag_lumen"])
    base_static = rng.uniform(0.50, 0.85) * min(1.0, base_lumen + 0.15)

    # Low-signal air/lung sector in a small corner outside lumen
    ang_air = rng.uniform(0.0, 2.0 * np.pi)
    air_dist = np.hypot(X - (radius + 4.0 * d) * np.cos(ang_air), Y - (radius + 4.0 * d) * np.sin(ang_air))
    air_atten = np.where((r >= radius + 2.2 * d) & (air_dist < 2.2 * d), rng.uniform(0.20, 0.40), 1.0)

    for e in range(2):
        # Mild encoding difference & inflow pulsatility
        enc_scale = rng.uniform(0.92, 1.08)
        inflow = 1.0 + rng.uniform(0.05, 0.14) * np.sin(t + rng.uniform(0.0, 2.0 * np.pi))
        spatial = np.where(lumen, base_lumen, base_static) * coil * air_atten
        m = enc_scale * spatial[..., None] * np.where(lumen[..., None], inflow[None, None, None, :], 1.0)
        m += rng.normal(0.0, 0.025, size=m.shape)

        # Transient signal loss (dephasing / slab dropout)
        if spec["dropout_prob"] > 0.0 and rng.uniform() < spec["dropout_prob"]:
            # 1-2 transient localized dropout events in space-time
            n_ev = rng.integers(1, 3)
            for _ in range(n_ev):
                t0 = rng.integers(0, T)
                tw = rng.integers(2, 5)
                z0 = rng.integers(0, Z)
                zw = rng.integers(2, 4)
                ang = rng.uniform(0.0, 2.0 * np.pi)
                rad_pos = rng.uniform(0.15, 0.75) * radius
                cx, cy = rad_pos * np.cos(ang), rad_pos * np.sin(ang)
                w_sp = rng.uniform(1.6, 3.0) * d
                t_idx = np.arange(T)
                td = np.minimum(np.abs(t_idx - t0), T - np.abs(t_idx - t0))
                t_env = np.exp(-0.5 * (td / (0.65 * tw)) ** 2)
                z_env = np.exp(-0.5 * ((np.arange(Z) - z0) / (0.65 * zw)) ** 2)
                xy_env = np.exp(-0.5 * ((X[:, :, 0] - cx) ** 2 + (Y[:, :, 0] - cy) ** 2) / (w_sp ** 2))
                drop = 1.0 - rng.uniform(0.72, 0.90) * xy_env[:, :, None, None] * z_env[None, None, :, None] * t_env[None, None, None, :]
                m *= drop

        mag[e] = np.clip(m, 0.04, 1.40)
    return mag


def _invert_registered_geometry(V_reg, M_reg):
    """Exact inverse of Dicoms_to_vtk.registered spatial & component remapping."""
    # Forward: swapaxes(0,1) -> flip(axis=1) -> * [1,1,-1] -> perm (0<-1, 1<-2, 2<-0)
    # Inverse: inv_perm (0<-2, 1<-0, 2<-1) -> * [1,1,-1] -> flip(axis=1) -> swapaxes(0,1)
    a3 = np.empty_like(V_reg)
    a3[..., 0] = V_reg[..., 2]
    a3[..., 1] = V_reg[..., 0]
    a3[..., 2] = V_reg[..., 1]
    a2 = a3.copy()
    a2[..., 2] = -a2[..., 2]
    a1 = np.flip(a2, axis=1)
    raw = np.swapaxes(a1, 0, 1).copy()

    m1 = np.flip(M_reg, axis=1)
    magnitude = np.swapaxes(m1, 0, 1).copy()
    return raw, magnitude


def generate_scan(regime_idx, scan_idx, master_seed=20260417):
    """Generate one deterministic hidden scan for (regime_idx, scan_idx)."""
    spec = REGIME_SPECS[regime_idx]
    seed = int(master_seed + 1009 * regime_idx + 37 * scan_idx)
    rng = np.random.default_rng(seed)

    N, Z, T = 22, 9, 20
    d = float(rng.uniform(*spec["d_range"]))
    h = 3.75
    spacing = np.array([d, d, h], dtype=np.float64)
    radius = float(rng.uniform(*spec["Rd_range"]) * d)
    dt = float(rng.uniform(*spec["dt_range"]))
    sxy = float(rng.uniform(*spec["sxy_range"]))
    sz = float(rng.uniform(*spec["sz_range"]))
    sigma = np.array([sxy, sxy, sz], dtype=np.float64)

    venc = np.array(
        [
            [
                rng.uniform(*spec["venc_low_xy"]),
                rng.uniform(*spec["venc_low_xy"]),
                rng.uniform(*spec["venc_low_z"]),
            ],
            [
                rng.uniform(*spec["venc_hi_xy"]),
                rng.uniform(*spec["venc_hi_xy"]),
                rng.uniform(*spec["venc_hi_z"]),
            ],
        ],
        dtype=np.float64,
    )

    U, X, Y, Zg, r, lumen = _generate_analytic_flow(N, Z, T, spacing, radius, spec, rng)

    # Separable normalized Gaussian blur on sampled grid (zero outside lumen), radius=floor(4*sigma+0.5), mode='nearest'
    U_blur = np.empty_like(U)
    for t_i in range(T):
        for c_i in range(3):
            U_blur[..., t_i, c_i] = gaussian_filter(
                U[..., t_i, c_i], sigma=(sxy, sxy, sz), mode="nearest", truncate=4.0
            )

    mag_reg = _generate_magnitude(X, Y, Zg, r, radius, d, T, spec, rng)

    raw_list = []
    mag_list = []
    kappa = float(rng.uniform(*spec["noise_kappa"]))
    bg2_amp = float(rng.uniform(*spec["bg2_amp"]))
    bg3_amp = float(rng.uniform(*spec["bg3_amp"]))
    # Shared physical moving structure in stationary tissue outside lumen across both synchronized encodings
    contam_shared = _static_tissue_contamination(X, Y, Zg, r, radius, d, T, spec["static_motion"], rng)

    for e in range(2):
        bg = _poly3_background(N, Z, T, bg2_amp, bg3_amp, rng)
        v_e = U_blur + bg + contam_shared

        # Phase noise: grows with VENC, decreases with magnitude
        for c in range(3):
            std_v = kappa * venc[e, c] / (np.pi * mag_reg[e])
            v_e[..., c] += rng.normal(0.0, 1.0, size=(N, N, Z, T)) * std_v

        # Spatially correlated artifacts (localized smooth-ish blobs affecting subset of frames/encoding)
        if spec["corr_amp"] > 0.0 and (e == 0 or rng.uniform() < 0.5):
            n_frames = rng.integers(3, 7)
            frames = rng.choice(T, size=n_frames, replace=False)
            for c in range(3):
                scale_c = spec["corr_amp"] * (1.0 if c == 2 else 0.65)
                for fr in frames:
                    raw_blob = rng.normal(0.0, 1.0, size=(N, N, Z))
                    smooth_blob = gaussian_filter(raw_blob, sigma=(1.6, 1.6, 1.1), mode="nearest")
                    smooth_blob /= max(float(np.std(smooth_blob)), 1e-12)
                    # Localize to a spatial region
                    cx = rng.uniform(-0.6, 0.6) * radius
                    cy = rng.uniform(-0.6, 0.6) * radius
                    env = np.exp(-0.5 * ((X - cx) ** 2 + (Y - cy) ** 2) / ((0.55 * radius) ** 2))
                    v_e[..., fr, c] += scale_c * env * smooth_blob

        # Fold into [-V, V) with period 2V BEFORE driver's initial correction
        for c in range(3):
            V_c = venc[e, c]
            v_e[..., c] = ((v_e[..., c] + V_c) % (2.0 * V_c)) - V_c

        # Sparse unreliable phase samples even at good magnitude (random phase in [-V, V))
        if spec["outlier_rate"] > 0.0:
            for c in range(3):
                V_c = venc[e, c]
                omask = rng.uniform(0.0, 1.0, size=(N, N, Z, T)) < spec["outlier_rate"]
                n_out = int(omask.sum())
                if n_out > 0:
                    v_e[..., c][omask] = rng.uniform(-V_c, V_c, size=n_out)

        raw_e, mag_e = _invert_registered_geometry(v_e, mag_reg[e])
        raw_list.append(raw_e)
        mag_list.append(mag_e)

    raw = np.stack(raw_list, axis=0)
    magnitude = np.stack(mag_list, axis=0)
    return {
        "regime": spec["name"],
        "regime_idx": regime_idx,
        "scan_idx": scan_idx,
        "raw": raw,
        "magnitude": magnitude,
        "venc": venc,
        "spacing": spacing,
        "dt": dt,
        "radius": radius,
        "sigma": sigma,
        "U": U,
    }
