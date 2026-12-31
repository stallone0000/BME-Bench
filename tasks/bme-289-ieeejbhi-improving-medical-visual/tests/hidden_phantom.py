"""Independent chest subtraction digital projection phantom generator.

Implements 12 distinct clinical/physical acquisition regimes (2 independent sites
per regime = 24 sites total) strictly adhering to CONTRACT.md.
"""

import math
import numpy as np

Y_GRID, X_GRID = np.mgrid[0:64, 0:64].astype(np.float64)


def render_gaussian(x0, y0, s1, s2, theta, peak):
    dx = X_GRID - x0
    dy = Y_GRID - y0
    c = math.cos(theta)
    s = math.sin(theta)
    u = dx * c + dy * s
    v = -dx * s + dy * c
    return peak * np.exp(-0.5 * ((u / s1) ** 2 + (v / s2) ** 2))


def render_batch_components(params, active=None):
    x0 = params[..., 0, None, None]
    y0 = params[..., 1, None, None]
    s1 = params[..., 2, None, None]
    s2 = params[..., 3, None, None]
    th = params[..., 4, None, None]
    pk = params[..., 5, None, None]
    dx = X_GRID[None, None] - x0
    dy = Y_GRID[None, None] - y0
    c = np.cos(th)
    s = np.sin(th)
    u = dx * c + dy * s
    v = -dx * s + dy * c
    comp = pk * np.exp(-0.5 * ((u / s1) ** 2 + (v / s2) ** 2))
    if active is not None:
        comp = comp * active[..., None, None]
    return comp


# 12 distinct acquisition regimes; each regime evaluates 2 independent sites.
REGIMES = [
    {
        "name": "R01_baseline_clinical",
        "bilateral_shift": (2.8, 3.8),
        "lung_diff": 0.45,
        "quad_warp": 0.40,
        "mag_range": (0.93, 1.07),
        "dtheta_site": 0.08,
        "gain_grad": 0.12,
        "gain_lung": 0.06,
        "cal_jitter": (0.28, 0.034, 0.046, 0.040),
        "cal_noise": 0.0042,
        "test_jitter": (1.15, 0.11, 0.14, 0.12),
        "test_noise": 0.0095,
        "bias_amp": 0.028,
        "rib_amp": 0.011,
        "anat_amp": 0.013,
        "dev_prob": 0.25,
        "dist_rate": 0.65,
        "near_dist_prob": 0.18,
        "min_sep": 9.5,
        "band_prob": 0.30,
        "peak_scale": 1.0,
    },
    {
        "name": "R02_bilateral_lung_warp",
        "bilateral_shift": (3.8, 5.8),
        "lung_diff": 1.05,
        "quad_warp": 0.95,
        "mag_range": (0.90, 1.10),
        "dtheta_site": 0.12,
        "gain_grad": 0.14,
        "gain_lung": 0.10,
        "cal_jitter": (0.28, 0.034, 0.048, 0.041),
        "cal_noise": 0.0044,
        "test_jitter": (1.20, 0.11, 0.15, 0.12),
        "test_noise": 0.0100,
        "bias_amp": 0.030,
        "rib_amp": 0.013,
        "anat_amp": 0.015,
        "dev_prob": 0.30,
        "dist_rate": 0.70,
        "near_dist_prob": 0.20,
        "min_sep": 9.5,
        "band_prob": 0.30,
        "peak_scale": 1.0,
    },
    {
        "name": "R03_heel_attenuation_mag",
        "bilateral_shift": (2.6, 4.0),
        "lung_diff": 0.55,
        "quad_warp": 0.55,
        "mag_range": (0.83, 1.18),
        "dtheta_site": 0.15,
        "gain_grad": 0.26,
        "gain_lung": 0.18,
        "cal_jitter": (0.28, 0.034, 0.048, 0.041),
        "cal_noise": 0.0044,
        "test_jitter": (1.15, 0.12, 0.15, 0.12),
        "test_noise": 0.0100,
        "bias_amp": 0.030,
        "rib_amp": 0.013,
        "anat_amp": 0.015,
        "dev_prob": 0.30,
        "dist_rate": 0.70,
        "near_dist_prob": 0.18,
        "min_sep": 9.5,
        "band_prob": 0.30,
        "peak_scale": 1.0,
    },
    {
        "name": "R04_heavy_subtraction_bias",
        "bilateral_shift": (3.0, 4.4),
        "lung_diff": 0.60,
        "quad_warp": 0.60,
        "mag_range": (0.90, 1.10),
        "dtheta_site": 0.10,
        "gain_grad": 0.16,
        "gain_lung": 0.08,
        "cal_jitter": (0.28, 0.034, 0.046, 0.041),
        "cal_noise": 0.0044,
        "test_jitter": (1.20, 0.11, 0.14, 0.12),
        "test_noise": 0.0100,
        "bias_amp": 0.064,
        "rib_amp": 0.013,
        "anat_amp": 0.016,
        "dev_prob": 0.30,
        "dist_rate": 0.75,
        "near_dist_prob": 0.20,
        "min_sep": 9.5,
        "band_prob": 0.30,
        "peak_scale": 1.0,
    },
    {
        "name": "R05_residual_ribs_anatomy",
        "bilateral_shift": (3.0, 4.4),
        "lung_diff": 0.60,
        "quad_warp": 0.60,
        "mag_range": (0.90, 1.10),
        "dtheta_site": 0.10,
        "gain_grad": 0.15,
        "gain_lung": 0.08,
        "cal_jitter": (0.28, 0.034, 0.046, 0.041),
        "cal_noise": 0.0044,
        "test_jitter": (1.20, 0.11, 0.15, 0.12),
        "test_noise": 0.0100,
        "bias_amp": 0.032,
        "rib_amp": 0.024,
        "anat_amp": 0.026,
        "dev_prob": 0.30,
        "dist_rate": 0.70,
        "near_dist_prob": 0.20,
        "min_sep": 9.5,
        "band_prob": 0.30,
        "peak_scale": 1.0,
    },
    {
        "name": "R06_devices_tubes_leads",
        "bilateral_shift": (3.0, 4.4),
        "lung_diff": 0.60,
        "quad_warp": 0.60,
        "mag_range": (0.90, 1.10),
        "dtheta_site": 0.10,
        "gain_grad": 0.15,
        "gain_lung": 0.08,
        "cal_jitter": (0.28, 0.034, 0.046, 0.041),
        "cal_noise": 0.0044,
        "test_jitter": (1.20, 0.11, 0.15, 0.12),
        "test_noise": 0.0100,
        "bias_amp": 0.032,
        "rib_amp": 0.014,
        "anat_amp": 0.016,
        "dev_prob": 0.92,
        "dist_rate": 0.75,
        "near_dist_prob": 0.20,
        "min_sep": 9.5,
        "band_prob": 0.30,
        "peak_scale": 1.0,
    },
    {
        "name": "R07_unreported_distractors",
        "bilateral_shift": (3.0, 4.5),
        "lung_diff": 0.65,
        "quad_warp": 0.65,
        "mag_range": (0.90, 1.12),
        "dtheta_site": 0.10,
        "gain_grad": 0.16,
        "gain_lung": 0.10,
        "cal_jitter": (0.28, 0.034, 0.048, 0.041),
        "cal_noise": 0.0044,
        "test_jitter": (1.20, 0.11, 0.15, 0.12),
        "test_noise": 0.0100,
        "bias_amp": 0.032,
        "rib_amp": 0.014,
        "anat_amp": 0.016,
        "dev_prob": 0.35,
        "dist_rate": 1.75,
        "near_dist_prob": 0.45,
        "min_sep": 9.5,
        "band_prob": 0.30,
        "peak_scale": 1.0,
    },
    {
        "name": "R08_crowded_same_lung",
        "bilateral_shift": (3.0, 4.5),
        "lung_diff": 0.65,
        "quad_warp": 0.65,
        "mag_range": (0.90, 1.10),
        "dtheta_site": 0.10,
        "gain_grad": 0.15,
        "gain_lung": 0.08,
        "cal_jitter": (0.27, 0.033, 0.046, 0.039),
        "cal_noise": 0.0044,
        "test_jitter": (1.25, 0.11, 0.14, 0.12),
        "test_noise": 0.0100,
        "bias_amp": 0.032,
        "rib_amp": 0.013,
        "anat_amp": 0.015,
        "dev_prob": 0.30,
        "dist_rate": 0.80,
        "near_dist_prob": 0.22,
        "min_sep": 6.6,
        "band_prob": 0.35,
        "peak_scale": 1.0,
    },
    {
        "name": "R09_band_anisotropy_angle",
        "bilateral_shift": (3.0, 4.5),
        "lung_diff": 0.65,
        "quad_warp": 0.65,
        "mag_range": (0.88, 1.13),
        "dtheta_site": 0.16,
        "gain_grad": 0.16,
        "gain_lung": 0.10,
        "cal_jitter": (0.25, 0.031, 0.042, 0.037),
        "cal_noise": 0.0044,
        "test_jitter": (1.20, 0.13, 0.19, 0.12),
        "test_noise": 0.0100,
        "bias_amp": 0.032,
        "rib_amp": 0.014,
        "anat_amp": 0.016,
        "dev_prob": 0.30,
        "dist_rate": 0.72,
        "near_dist_prob": 0.20,
        "min_sep": 9.5,
        "band_prob": 0.80,
        "peak_scale": 1.0,
    },
    {
        "name": "R10_high_noise_low_snr",
        "bilateral_shift": (2.8, 4.2),
        "lung_diff": 0.60,
        "quad_warp": 0.55,
        "mag_range": (0.90, 1.10),
        "dtheta_site": 0.10,
        "gain_grad": 0.15,
        "gain_lung": 0.08,
        "cal_jitter": (0.28, 0.034, 0.048, 0.041),
        "cal_noise": 0.0052,
        "test_jitter": (1.15, 0.11, 0.15, 0.12),
        "test_noise": 0.0165,
        "bias_amp": 0.032,
        "rib_amp": 0.014,
        "anat_amp": 0.016,
        "dev_prob": 0.30,
        "dist_rate": 0.70,
        "near_dist_prob": 0.20,
        "min_sep": 9.5,
        "band_prob": 0.30,
        "peak_scale": 0.90,
    },
    {
        "name": "R11_large_obs_jitter",
        "bilateral_shift": (3.0, 4.5),
        "lung_diff": 0.65,
        "quad_warp": 0.65,
        "mag_range": (0.90, 1.12),
        "dtheta_site": 0.12,
        "gain_grad": 0.16,
        "gain_lung": 0.10,
        "cal_jitter": (0.28, 0.034, 0.048, 0.041),
        "cal_noise": 0.0044,
        "test_jitter": (1.75, 0.15, 0.19, 0.15),
        "test_noise": 0.0105,
        "bias_amp": 0.032,
        "rib_amp": 0.014,
        "anat_amp": 0.016,
        "dev_prob": 0.30,
        "dist_rate": 0.75,
        "near_dist_prob": 0.20,
        "min_sep": 9.5,
        "band_prob": 0.35,
        "peak_scale": 1.0,
    },
    {
        "name": "R12_combined_adverse",
        "bilateral_shift": (3.4, 5.2),
        "lung_diff": 0.85,
        "quad_warp": 0.85,
        "mag_range": (0.85, 1.15),
        "dtheta_site": 0.15,
        "gain_grad": 0.22,
        "gain_lung": 0.14,
        "cal_jitter": (0.27, 0.033, 0.046, 0.040),
        "cal_noise": 0.0048,
        "test_jitter": (1.40, 0.13, 0.17, 0.14),
        "test_noise": 0.0128,
        "bias_amp": 0.048,
        "rib_amp": 0.019,
        "anat_amp": 0.021,
        "dev_prob": 0.65,
        "dist_rate": 1.25,
        "near_dist_prob": 0.32,
        "min_sep": 7.6,
        "band_prob": 0.45,
        "peak_scale": 0.94,
    },
]


class SiteModel:
    """Smooth bilateral spatial warp, Jacobian+isotropic magnification, and attenuation gain."""

    def __init__(self, regime, rng):
        self.regime = regime
        lo, hi = regime["bilateral_shift"]
        mag_shift = rng.uniform(lo, hi)
        ang_base = rng.uniform(0.0, 2.0 * math.pi)
        self.dx0 = mag_shift * math.cos(ang_base)
        self.dy0 = mag_shift * math.sin(ang_base)

        ld = regime["lung_diff"] * rng.uniform(1.3, 2.7)
        ang_diff = rng.uniform(0.0, 2.0 * math.pi)
        self.dx_lung = ld * math.cos(ang_diff)
        self.dy_lung = ld * math.sin(ang_diff)

        self.ax = rng.uniform(-0.04, 0.04)
        self.ay = rng.uniform(-0.04, 0.04)
        self.sxy = rng.uniform(-0.03, 0.03)
        self.syx = rng.uniform(-0.03, 0.03)
        qw = regime["quad_warp"]
        self.qx = rng.uniform(-qw, qw)
        self.qy = rng.uniform(-qw, qw)
        self.qxy = rng.uniform(-qw, qw)
        self.qyx = rng.uniform(-qw, qw)

        mlo, mhi = regime["mag_range"]
        self.mag0 = rng.uniform(mlo, mhi)
        self.mag_gx = rng.uniform(-0.055, 0.055)
        self.mag_gy = rng.uniform(-0.055, 0.055)
        self.dtheta = rng.uniform(-regime["dtheta_site"], regime["dtheta_site"])
        self.dtheta_lung = rng.uniform(-0.05, 0.05)

        self.gain0 = rng.uniform(0.88, 1.15)
        gg = regime["gain_grad"]
        self.gx = rng.uniform(-gg, gg)
        self.gy = rng.uniform(-gg, gg)
        self.g_lung = rng.uniform(-regime["gain_lung"], regime["gain_lung"])
        self.g_rad = rng.uniform(-0.10, 0.10)

    def map_nominal(self, reports):
        x = reports[..., 0].astype(np.float64)
        y = reports[..., 1].astype(np.float64)
        s1 = reports[..., 2].astype(np.float64)
        s2 = reports[..., 3].astype(np.float64)
        th = reports[..., 4].astype(np.float64)
        pk = reports[..., 5].astype(np.float64)

        nx = (x - 31.5) / 24.0
        ny = (y - 31.5) / 24.0
        lung = np.tanh((x - 31.5) / 6.0)
        dlung_dx = (1.0 - lung * lung) / 6.0

        xp = (
            x
            + self.dx0
            + self.dx_lung * lung
            + self.ax * (x - 31.5)
            + self.sxy * (y - 31.5)
            + self.qx * (nx**2 - 0.35)
            + self.qxy * nx * ny
        )
        yp = (
            y
            + self.dy0
            + self.dy_lung * lung
            + self.ay * (y - 31.5)
            + self.syx * (x - 31.5)
            + self.qy * (ny**2 - 0.35)
            + self.qyx * nx * ny
        )
        xp = np.clip(xp, 5.5, 57.5)
        yp = np.clip(yp, 5.5, 57.5)

        # Analytical local warp Jacobian * smooth isotropic magnification + site rotation
        j00 = 1.0 + self.dx_lung * dlung_dx + self.ax + (2.0 * self.qx * nx + self.qxy * ny) / 24.0
        j01 = self.sxy + (self.qxy * nx) / 24.0
        j10 = self.dy_lung * dlung_dx + self.syx + (self.qyx * ny) / 24.0
        j11 = 1.0 + self.ay + (2.0 * self.qy * ny + self.qyx * nx) / 24.0

        m_loc = np.clip(self.mag0 * (1.0 + self.mag_gx * nx + self.mag_gy * ny), 0.78, 1.24)
        rot = self.dtheta + self.dtheta_lung * lung
        cr = np.cos(rot)
        sr = np.sin(rot)
        a00 = m_loc * (cr * j00 - sr * j10)
        a01 = m_loc * (cr * j01 - sr * j11)
        a10 = m_loc * (sr * j00 + cr * j10)
        a11 = m_loc * (sr * j01 + cr * j11)

        ct = np.cos(th)
        st = np.sin(th)
        v1 = s1 * s1
        v2 = s2 * s2
        sig00 = ct * ct * v1 + st * st * v2
        sig01 = ct * st * (v1 - v2)
        sig11 = st * st * v1 + ct * ct * v2

        # Sigma_det = A @ Sigma_nom @ A^T
        t00 = a00 * sig00 + a01 * sig01
        t01 = a00 * sig01 + a01 * sig11
        t10 = a10 * sig00 + a11 * sig01
        t11 = a10 * sig01 + a11 * sig11

        d00 = t00 * a00 + t01 * a01
        d01 = t00 * a10 + t01 * a11
        d11 = t10 * a10 + t11 * a11

        tr = d00 + d11
        diff = d00 - d11
        disc = np.sqrt(np.maximum(diff * diff + 4.0 * d01 * d01, 0.0))
        lam1 = np.maximum(0.5 * (tr + disc), 0.50)
        lam2 = np.maximum(0.5 * (tr - disc), 0.35)
        s1p = np.clip(np.sqrt(lam1), 1.1, 6.2)
        s2p = np.clip(np.sqrt(lam2), 0.65, 4.4)
        thp = 0.5 * np.arctan2(2.0 * d01, diff)

        gain = np.clip(
            self.gain0
            + self.gx * nx
            + self.gy * ny
            + self.g_lung * lung
            + self.g_rad * (nx**2 + ny**2 - 0.6),
            0.62,
            1.42,
        )
        pkp = np.clip(pk * gain, 0.030, 0.24)
        return np.stack([xp, yp, s1p, s2p, thp, pkp], axis=-1)


def sample_reports(n, regime, rng):
    out = np.zeros((n, 4, 6), dtype=np.float64)
    min_sep = regime["min_sep"]
    band_p = regime["band_prob"]
    pk_scale = regime["peak_scale"]

    for i in range(n):
        rows = []
        for xlo, xhi in [(11.0, 26.0), (37.0, 52.0)]:
            pts = None
            for _ in range(200):
                cand = np.column_stack(
                    [rng.uniform(xlo, xhi, 2), rng.uniform(11.0, 52.0, 2)]
                )
                dist = math.hypot(cand[0, 0] - cand[1, 0], cand[0, 1] - cand[1, 1])
                if dist >= min_sep and (min_sep > 8.0 or dist <= min_sep + 9.0):
                    pts = cand
                    break
            if pts is None:
                pts = np.array([[0.5 * (xlo + xhi), 20.0], [0.5 * (xlo + xhi), 42.0]])
            for k in range(2):
                if rng.random() < band_p:
                    s1 = rng.uniform(3.2, 5.0)
                    s2 = rng.uniform(0.88, min(1.85, s1 * 0.55))
                else:
                    s1 = rng.uniform(1.8, 4.4)
                    s2 = rng.uniform(max(0.88, s1 * 0.45), min(3.45, s1))
                theta = rng.uniform(-math.pi / 2.0, math.pi / 2.0)
                if rng.random() < 0.35:
                    theta += math.pi * rng.choice([-1.0, 1.0])
                pk_lo = 0.058
                pk_hi = max(0.072, min(0.12, 0.12 * pk_scale))
                pk = rng.uniform(pk_lo, pk_hi)
                rows.append([pts[k, 0], pts[k, 1], s1, s2, theta, pk])
        perm = rng.permutation(4)
        out[i] = np.array(rows)[perm]
    return out


def perturb_params(sys_params, jitter, rng):
    j_pos, j_w, j_th, j_pk = jitter
    p = sys_params.copy()
    p[..., 0] = np.clip(p[..., 0] + rng.normal(0.0, j_pos, p[..., 0].shape), 4.5, 58.5)
    p[..., 1] = np.clip(p[..., 1] + rng.normal(0.0, j_pos, p[..., 1].shape), 4.5, 58.5)
    p[..., 2] = np.clip(p[..., 2] * np.exp(rng.normal(0.0, j_w, p[..., 2].shape)), 1.0, 6.4)
    p[..., 3] = np.clip(p[..., 3] * np.exp(rng.normal(0.0, j_w, p[..., 3].shape)), 0.58, 4.6)
    p[..., 4] = p[..., 4] + rng.normal(0.0, j_th, p[..., 4].shape)
    p[..., 5] = np.clip(p[..., 5] * np.exp(rng.normal(0.0, j_pk, p[..., 5].shape)), 0.024, 0.27)
    mass_est = 2.0 * math.pi * p[..., 2] * p[..., 3] * p[..., 5]
    over = mass_est > 24.0
    if np.any(over):
        p[..., 5][over] *= 24.0 / mass_est[over]
    return p


def add_nuisances(n, regime, true_params, active, rng):
    nuis = np.zeros((n, 64, 64), dtype=np.float64)
    nx = (X_GRID - 31.5) / 31.5
    ny = (Y_GRID - 31.5) / 31.5
    lung_mask = np.exp(-0.5 * ((np.abs(X_GRID - 31.5) - 14.0) / 8.5) ** 2) * np.exp(
        -0.5 * ((Y_GRID - 32.0) / 21.0) ** 2
    )

    for i in range(n):
        img = np.zeros((64, 64), dtype=np.float64)

        # 1. Smooth nonuniform subtraction bias
        ba = regime["bias_amp"]
        if ba > 0:
            c0 = rng.normal(0.0, 0.45 * ba)
            cx = rng.normal(0.0, 0.55 * ba)
            cy = rng.normal(0.0, 0.55 * ba)
            cxx = rng.normal(0.0, 0.35 * ba)
            cyy = rng.normal(0.0, 0.35 * ba)
            cxy = rng.normal(0.0, 0.30 * ba)
            img += (
                c0
                + cx * nx
                + cy * ny
                + cxx * (nx**2 - 0.33)
                + cyy * (ny**2 - 0.33)
                + cxy * nx * ny
            )
            fx = rng.uniform(0.5, 0.90) * math.pi
            fy = rng.uniform(0.5, 0.90) * math.pi
            px = rng.uniform(0.0, 2.0 * math.pi)
            py = rng.uniform(0.0, 2.0 * math.pi)
            img += rng.normal(0.0, 0.28 * ba) * np.cos(fx * nx + px) * np.cos(fy * ny + py)

        # 2. Residual ribs & anatomy
        ra = regime["rib_amp"]
        if ra > 0:
            rib_freq = rng.uniform(0.65, 0.85)
            rib_tilt = rng.uniform(0.16, 0.28)
            phase = rng.uniform(0.0, 2.0 * math.pi)
            amp = rng.normal(0.0, ra)
            coord_r = Y_GRID + rib_tilt * (X_GRID - 18.0)
            coord_l = Y_GRID - rib_tilt * (X_GRID - 45.0)
            w_r = 0.5 * (1.0 - np.tanh((X_GRID - 31.5) / 3.5))
            ribs = w_r * np.sin(rib_freq * coord_r + phase) + (1.0 - w_r) * np.sin(
                rib_freq * coord_l + phase
            )
            img += amp * ribs * lung_mask

        aa = regime["anat_amp"]
        if aa > 0:
            med_x = 31.5 + rng.uniform(-1.5, 1.5)
            img += rng.normal(0.0, aa) * np.exp(
                -0.5 * ((X_GRID - med_x) / rng.uniform(2.5, 4.2)) ** 2
            )
            diaph_y = rng.uniform(54.0, 58.5) + 0.012 * (X_GRID - 31.5) ** 2
            img += rng.normal(0.0, 0.85 * aa) * 0.5 * (1.0 + np.tanh((Y_GRID - diaph_y) / 2.0))
            img += rng.normal(0.0, 0.65 * aa) * np.exp(
                -0.5 * (((X_GRID - 38.0) / 5.0) ** 2 + ((Y_GRID - 45.0) / 6.0) ** 2)
            )

        # 3. Devices (ECG leads, thin wires/tubes, apical clips)
        if rng.random() < regime["dev_prob"]:
            n_dev = int(rng.integers(1, 3))
            for _ in range(n_dev):
                kind = rng.choice(["lead", "wire", "clip"], p=[0.45, 0.40, 0.15])
                sign = float(rng.choice([-1.0, 1.0], p=[0.35, 0.65]))
                if kind == "lead":
                    lx = rng.uniform(6.0, 57.0)
                    ly = rng.uniform(6.0, 57.0)
                    ls = rng.uniform(0.55, 0.85)
                    lp = sign * rng.uniform(0.12, 0.24)
                    img += lp * np.exp(
                        -0.5 * (((X_GRID - lx) ** 2 + (Y_GRID - ly) ** 2) / (ls**2))
                    )
                elif kind == "wire":
                    x1 = rng.uniform(4.0, 60.0)
                    y1 = rng.uniform(2.0, 16.0)
                    x2 = rng.uniform(12.0, 52.0)
                    y2 = rng.uniform(36.0, 61.0)
                    vx, vy = x2 - x1, y2 - y1
                    l2 = vx * vx + vy * vy + 1e-6
                    t = np.clip(((X_GRID - x1) * vx + (Y_GRID - y1) * vy) / l2, 0.0, 1.0)
                    dist2 = (X_GRID - (x1 + t * vx)) ** 2 + (Y_GRID - (y1 + t * vy)) ** 2
                    img += sign * rng.uniform(0.055, 0.12) * np.exp(-0.5 * dist2 / (0.58**2))
                else:
                    bx = rng.uniform(7.0, 16.0) if rng.random() < 0.5 else rng.uniform(47.0, 56.0)
                    by = rng.uniform(6.0, 13.0)
                    lp = sign * rng.uniform(0.11, 0.20)
                    img += lp * np.exp(
                        -0.5 * ((((X_GRID - bx) / 1.4) ** 4) + (((Y_GRID - by) / 1.6) ** 4))
                    )

        # 4. Unreported opacities (distractors)
        n_dist = min(int(rng.poisson(regime["dist_rate"])), 3)
        inactive_idxs = np.where(active[i] == 0)[0]
        for d_idx in range(n_dist):
            dx0, dy0 = None, None
            for _ in range(45):
                if (
                    len(inactive_idxs) > 0
                    and d_idx == 0
                    and rng.random() < regime["near_dist_prob"]
                ):
                    idx = int(rng.choice(inactive_idxs))
                    ang = rng.uniform(0.0, 2.0 * math.pi)
                    rad = rng.uniform(6.2, 9.8)
                    cx = float(np.clip(true_params[i, idx, 0] + rad * math.cos(ang), 6.0, 57.0))
                    cy = float(np.clip(true_params[i, idx, 1] + rad * math.sin(ang), 6.0, 57.0))
                else:
                    cx = float(rng.uniform(9.0, 27.0) if rng.random() < 0.5 else rng.uniform(36.0, 54.0))
                    cy = float(rng.uniform(10.0, 53.0))
                dists_all = np.hypot(true_params[i, :, 0] - cx, true_params[i, :, 1] - cy)
                if float(np.min(dists_all)) >= 6.0:
                    dx0, dy0 = cx, cy
                    break
            if dx0 is None:
                continue
            ds1 = rng.uniform(1.7, 4.4)
            ds2 = rng.uniform(0.85, min(3.1, ds1))
            dth = rng.uniform(-math.pi / 2.0, math.pi / 2.0)
            dpk = rng.uniform(0.055, 0.135)
            img += render_gaussian(dx0, dy0, ds1, ds2, dth, dpk)

        # 5. Measurement noise (white + mild spatial correlation)
        tn = regime["test_noise"]
        white = rng.normal(0.0, tn * 0.85, (64, 64))
        raw_c = rng.normal(0.0, tn * 0.55, (66, 66))
        corr = (
            raw_c[1:65, 1:65]
            + 0.5
            * (
                raw_c[0:64, 1:65]
                + raw_c[2:66, 1:65]
                + raw_c[1:65, 0:64]
                + raw_c[1:65, 2:66]
            )
        ) / math.sqrt(2.0)
        img += white + corr
        nuis[i] = img
    return nuis


def generate_site(regime, seed, n_cal=128, n_test=256):
    rng = np.random.default_rng(seed)
    site = SiteModel(regime, rng)

    cal_rep = sample_reports(n_cal, regime, rng)
    cal_sys = site.map_nominal(cal_rep)
    cal_true = perturb_params(cal_sys, regime["cal_jitter"], rng)
    cal_clean = render_batch_components(cal_true).sum(axis=1)
    cal_img = cal_clean + rng.normal(0.0, regime["cal_noise"], cal_clean.shape)

    ro_rep = sample_reports(n_test, regime, rng)
    ro_sys = site.map_nominal(ro_rep)
    ro_true = perturb_params(ro_sys, regime["cal_jitter"], rng)
    ro_target = np.clip(render_batch_components(ro_true).sum(axis=1), 0.0, 0.75)

    pt_rep = sample_reports(n_test, regime, rng)
    pt_sys = site.map_nominal(pt_rep)
    pt_true = perturb_params(pt_sys, regime["test_jitter"], rng)
    active = np.zeros((n_test, 4), dtype=np.float64)
    for i in range(n_test):
        k_sup = int(rng.choice([2, 3, 4], p=[0.30, 0.45, 0.25]))
        chosen = rng.choice(4, size=k_sup, replace=False)
        active[i, chosen] = 1.0
    if active.sum() == n_test * 4:
        active[0, 0] = 0.0
    pt_T = render_batch_components(pt_true, active)
    nuis = add_nuisances(n_test, regime, pt_true, active, rng)
    pt_img = pt_T.sum(axis=1) + nuis

    return {
        "cal_images": np.ascontiguousarray(cal_img, dtype=np.float32),
        "cal_reports": np.ascontiguousarray(cal_rep, dtype=np.float32),
        "ro_reports": np.ascontiguousarray(ro_rep, dtype=np.float32),
        "ro_target": np.ascontiguousarray(ro_target, dtype=np.float32),
        "pt_images": np.ascontiguousarray(pt_img, dtype=np.float32),
        "pt_reports": np.ascontiguousarray(pt_rep, dtype=np.float32),
        "pt_T": np.ascontiguousarray(pt_T, dtype=np.float64),
    }
