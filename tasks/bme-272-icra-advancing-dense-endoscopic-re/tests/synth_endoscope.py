"""Independent physical forward model for wet folded endoscopic RGB-D bursts.

Generates six acquisition regimes with paired stresses (16 independent
bursts each = 96 bursts) plus boundary-condition bursts strictly adhering to
CONTRACT.md.
"""
import numpy as np
from scipy.ndimage import gaussian_filter

H_EVAL = 48
W_EVAL = 64
N_FRAMES = 7


def _axis_angle_to_rot(axis, angle_rad):
    axis = np.asarray(axis, dtype=np.float64)
    norm = np.linalg.norm(axis)
    if norm < 1e-12 or abs(angle_rad) < 1e-12:
        return np.eye(3, dtype=np.float64)
    u = axis / norm
    ux, uy, uz = u
    K = np.array([[0.0, -uz, uy], [uz, 0.0, -ux], [-uy, ux, 0.0]], dtype=np.float64)
    c, s = np.cos(angle_rad), np.sin(angle_rad)
    return np.eye(3) + s * K + (1.0 - c) * (K @ K)


def _rot_to_quat(R):
    """Scalar-first unit quaternion matching geometry.build_rotation."""
    tr = np.trace(R)
    if tr > 0.0:
        s = 2.0 * np.sqrt(tr + 1.0)
        w = 0.25 * s
        x = (R[2, 1] - R[1, 2]) / s
        y = (R[0, 2] - R[2, 0]) / s
        z = (R[1, 0] - R[0, 1]) / s
    elif R[0, 0] > R[1, 1] and R[0, 0] > R[2, 2]:
        s = 2.0 * np.sqrt(1.0 + R[0, 0] - R[1, 1] - R[2, 2])
        w = (R[2, 1] - R[1, 2]) / s
        x = 0.25 * s
        y = (R[0, 1] + R[1, 0]) / s
        z = (R[0, 2] + R[2, 0]) / s
    elif R[1, 1] > R[2, 2]:
        s = 2.0 * np.sqrt(1.0 + R[1, 1] - R[0, 0] - R[2, 2])
        w = (R[0, 2] - R[2, 0]) / s
        x = (R[0, 1] + R[1, 0]) / s
        y = 0.25 * s
        z = (R[1, 2] + R[2, 1]) / s
    else:
        s = 2.0 * np.sqrt(1.0 + R[2, 2] - R[0, 0] - R[1, 1])
        w = (R[1, 0] - R[0, 1]) / s
        x = (R[0, 2] + R[2, 0]) / s
        y = (R[1, 2] + R[2, 1]) / s
        z = 0.25 * s
    q = np.array([w, x, y, z], dtype=np.float64)
    q /= np.linalg.norm(q)
    if q[0] < 0:
        q = -q
    return q


def _make_pose(R, cam_center):
    T = np.eye(4, dtype=np.float64)
    T[:3, :3] = R
    T[:3, 3] = -R @ cam_center
    return T


class TissueSurface:
    """Smooth rigid mucosal patch Z = F(X, Y) with folds, protrusions and vessels."""

    def __init__(self, rng, z_mean, relief_scale=1.0, steep_folds=False):
        self.z_mean = float(z_mean)
        self.tilt_x = rng.uniform(-0.08, 0.08) * relief_scale
        self.tilt_y = rng.uniform(-0.08, 0.08) * relief_scale
        self.curv_xx = rng.uniform(-0.0035, 0.0055) * relief_scale
        self.curv_yy = rng.uniform(-0.0035, 0.0055) * relief_scale
        self.curv_xy = rng.uniform(-0.003, 0.003) * relief_scale

        n_folds = 4 if steep_folds else 3
        self.folds = []
        for _ in range(n_folds):
            ang = rng.uniform(0.0, np.pi)
            wl = rng.uniform(14.0, 22.0) if steep_folds else rng.uniform(16.0, 28.0)
            amp = rng.uniform(0.55, 1.15) * relief_scale * (1.20 if steep_folds else 1.0)
            phase = rng.uniform(0.0, 2.0 * np.pi)
            self.folds.append((2.0 * np.pi * np.cos(ang) / wl,
                               2.0 * np.pi * np.sin(ang) / wl,
                               amp, phase))

        n_bumps = 5 if steep_folds else 4
        self.bumps = []
        for _ in range(n_bumps):
            bx = rng.uniform(-11.0, 11.0)
            by = rng.uniform(-8.0, 8.0)
            sigma = rng.uniform(2.8, 4.8)
            amp = rng.uniform(0.75, 1.65) * relief_scale * (1.18 if steep_folds else 1.0)
            sign = -1.0 if rng.random() < 0.8 else 0.7  # mostly protrusions toward camera
            self.bumps.append((bx, by, sigma, sign * amp))

        # Diffuse vascular mucosal albedo parameters
        self.base_rgb = np.array([
            rng.uniform(0.56, 0.70),
            rng.uniform(0.32, 0.44),
            rng.uniform(0.28, 0.40),
        ], dtype=np.float64)

        self.tone_modes = []
        for _ in range(6):
            ang = rng.uniform(0.0, 2.0 * np.pi)
            wl = rng.uniform(10.0, 30.0)
            amp = rng.uniform(-0.045, 0.045, size=3)
            phase = rng.uniform(0.0, 2.0 * np.pi)
            self.tone_modes.append((2.0 * np.pi * np.cos(ang) / wl,
                                    2.0 * np.pi * np.sin(ang) / wl,
                                    amp, phase))

        self.micro_modes = []
        for _ in range(10):
            ang = rng.uniform(0.0, 2.0 * np.pi)
            wl = rng.uniform(5.5, 12.0)
            amp = rng.uniform(-0.024, 0.024, size=3)
            phase = rng.uniform(0.0, 2.0 * np.pi)
            self.micro_modes.append((2.0 * np.pi * np.cos(ang) / wl,
                                     2.0 * np.pi * np.sin(ang) / wl,
                                     amp, phase))

        # Branching/meandering mucosal vessels (band-limited for 48x64 Nyquist)
        self.vessels = []
        n_vessels = rng.integers(7, 11)
        for _ in range(n_vessels):
            theta = rng.uniform(0.0, np.pi)
            c, s = np.cos(theta), np.sin(theta)
            x0 = rng.uniform(-14.0, 14.0)
            y0 = rng.uniform(-10.0, 10.0)
            a2 = rng.uniform(-0.02, 0.02)
            a1 = rng.uniform(-0.25, 0.25)
            w_amp = rng.uniform(0.4, 1.8)
            w_freq = rng.uniform(0.18, 0.40)
            w_phase = rng.uniform(0.0, 2.0 * np.pi)
            half_w = rng.uniform(1.05, 1.95)
            length = rng.uniform(8.0, 20.0)
            strength = rng.uniform(0.55, 1.0)
            self.vessels.append((c, s, x0, y0, a2, a1, w_amp, w_freq, w_phase,
                                 half_w, length, strength))

        # Subtle pale/reddish mucosal patches
        self.patches = []
        for _ in range(5):
            px = rng.uniform(-14.0, 14.0)
            py = rng.uniform(-10.0, 10.0)
            ps = rng.uniform(2.5, 6.0)
            col = rng.uniform(-0.07, 0.07, size=3)
            self.patches.append((px, py, ps, col))

    def height_and_grad(self, X, Y):
        # Smooth soft saturation on quadratic far away so Newton never diverges
        r2 = X * X + Y * Y
        damp = 1.0 / (1.0 + r2 / 900.0)
        ddamp_dr2 = -damp * damp / 900.0

        q = self.curv_xx * X * X + self.curv_xy * X * Y + self.curv_yy * Y * Y
        dq_dx = 2.0 * self.curv_xx * X + self.curv_xy * Y
        dq_dy = self.curv_xy * X + 2.0 * self.curv_yy * Y

        Z = self.z_mean + self.tilt_x * X + self.tilt_y * Y + q * damp
        dZx = self.tilt_x + dq_dx * damp + q * ddamp_dr2 * (2.0 * X)
        dZy = self.tilt_y + dq_dy * damp + q * ddamp_dr2 * (2.0 * Y)

        for kx, ky, amp, phi in self.folds:
            arg = kx * X + ky * Y + phi
            s = np.sin(arg)
            c = np.cos(arg)
            Z = Z + amp * s
            dZx = dZx + amp * kx * c
            dZy = dZy + amp * ky * c

        for bx, by, sigma, amp in self.bumps:
            dx = X - bx
            dy = Y - by
            inv_s2 = 1.0 / (sigma * sigma)
            g = amp * np.exp(-0.5 * (dx * dx + dy * dy) * inv_s2)
            Z = Z + g
            dZx = dZx - g * dx * inv_s2
            dZy = dZy - g * dy * inv_s2

        return Z, dZx, dZy

    def albedo(self, X, Y):
        rgb = np.empty(X.shape + (3,), dtype=np.float64)
        rgb[..., 0] = self.base_rgb[0]
        rgb[..., 1] = self.base_rgb[1]
        rgb[..., 2] = self.base_rgb[2]

        for kx, ky, amp, phi in self.tone_modes:
            v = np.cos(kx * X + ky * Y + phi)[..., None]
            rgb += v * amp

        for kx, ky, amp, phi in self.micro_modes:
            v = np.cos(kx * X + ky * Y + phi)[..., None]
            rgb += v * amp

        for px, py, ps, col in self.patches:
            w = np.exp(-0.5 * ((X - px) ** 2 + (Y - py) ** 2) / (ps * ps))[..., None]
            rgb += w * col

        # Hemoglobin absorption along curved vessel centerlines
        vessel_abs = np.zeros(X.shape, dtype=np.float64)
        for (c, s, x0, y0, a2, a1, w_amp, w_freq, w_phase,
             half_w, length, strength) in self.vessels:
            dx = X - x0
            dy = Y - y0
            u = c * dx + s * dy
            v = -s * dx + c * dy
            center_v = a2 * u * u + a1 * u + w_amp * np.sin(w_freq * u + w_phase)
            dist2 = (v - center_v) ** 2
            profile = np.exp(-0.5 * dist2 / (half_w * half_w))
            taper = np.exp(-0.5 * (u / length) ** 4)
            vessel_abs = np.maximum(vessel_abs, strength * profile * taper)

        # Dark crimson vessels absorb strongly in G, B and moderately in R
        rgb[..., 0] -= 0.14 * vessel_abs
        rgb[..., 1] -= 0.24 * vessel_abs
        rgb[..., 2] -= 0.21 * vessel_abs

        # Smooth compression strictly into [0.07, 0.86]
        return np.clip(rgb, 0.07, 0.86)


def _intersect_rays(surface, R, t, K, scan, h=H_EVAL, w=W_EVAL):
    """Vectorized exact ray-surface intersection for camera (R, t)."""
    xs, ys = np.meshgrid(np.arange(w, dtype=np.float64),
                         np.arange(h, dtype=np.float64), indexing="xy")
    rc = np.stack([(xs - K[0, 2]) / K[0, 0],
                   (ys - K[1, 2]) / K[1, 1],
                   np.ones_like(xs)], axis=-1)
    phase = 2 * ys / (h - 1) - 1
    C = -(t + np.stack([phase, phase**2], -1) @ scan) @ R
    dw = rc @ R   # (R^T rc^T)^T = rc @ R

    s = surface.z_mean - C[..., 2]
    for _ in range(14):
        Xw = C[..., 0] + s * dw[..., 0]
        Yw = C[..., 1] + s * dw[..., 1]
        Zw = C[..., 2] + s * dw[..., 2]
        F, dFx, dFy = surface.height_and_grad(Xw, Yw)
        g = Zw - F
        gp = dw[..., 2] - dFx * dw[..., 0] - dFy * dw[..., 1]
        step = g / np.where(np.abs(gp) > 1e-6, gp, np.sign(gp + 1e-12) * 1e-6)
        s = np.clip(s - step, 5.0, 120.0)
        if np.max(np.abs(g)) < 1e-10:
            break

    Xw = C[..., 0] + s * dw[..., 0]
    Yw = C[..., 1] + s * dw[..., 1]
    Zw = C[..., 2] + s * dw[..., 2]
    F, dFx, dFy = surface.height_and_grad(Xw, Yw)
    res = np.max(np.abs(Zw - F))
    if res > 1e-6:
        raise RuntimeError(f"Ray intersection failed to converge: max residual {res}")

    # Outward normal pointing toward camera 0 (negative Z_w)
    N_raw = np.stack([dFx, dFy, -np.ones_like(dFx)], axis=-1)
    N_w = N_raw / np.linalg.norm(N_raw, axis=-1, keepdims=True)
    # Check visibility / non-grazing
    dw_unit = dw / np.linalg.norm(dw, axis=-1, keepdims=True)
    cos_inc = np.sum(N_w * dw_unit, axis=-1)
    Pw = np.stack([Xw, Yw, Zw], axis=-1)
    return s, Pw, N_w, cos_inc


def _unit_var_correlated_noise(rng, shape, sigma_px):
    raw = rng.standard_normal(shape)
    if sigma_px <= 1e-6:
        return raw
    # Compute exact theoretical std of Gaussian filter on white noise via impulse response
    filt = gaussian_filter(raw, sigma=sigma_px, mode="reflect")
    imp = np.zeros((15, 15), dtype=np.float64)
    imp[7, 7] = 1.0
    k = gaussian_filter(imp, sigma=sigma_px, mode="constant")
    scale = np.sqrt(np.sum(k * k))
    return filt / max(scale, 1e-12)


# 12 distinct adversarial clinical/physical acquisition regimes
REGIMES = [
    {
        "name": "R01_nominal_sweep",
        "z_range": (33.0, 42.0),
        "relief": 1.0,
        "steep": False,
        "trans_mm": (2.5, 4.5),
        "rot_deg": (4.0, 7.0),
        "odo_pos_mm": 1.30,
        "odo_rot_deg": 1.35,
        "disp_bias": 3.8e-4,
        "disp_tilt": 2.4e-4,
        "disp_curv": 3.0e-4,
        "z_white_mm": 0.075,
        "z_corr_mm": 0.050,
        "z_corr_px": 1.4,
        "outlier_rate": 0.022,
        "outlier_cluster": False,
        "dropout_rate": 0.065,
        "f0_holes": 1,
        "f0_hole_rad": 2.6,
        "gain_span": 0.14,
        "black_span": 0.025,
        "glint_thresh": 0.994,
        "glint_gain": 0.70,
        "extra_glints": 1,
        "color_noise": 0.0075,
    },
    {
        "name": "R02_high_odometry_drift",
        "z_range": (32.0, 42.0),
        "relief": 1.05,
        "steep": False,
        "trans_mm": (3.0, 5.2),
        "rot_deg": (5.0, 8.0),
        "odo_pos_mm": 2.35,
        "odo_rot_deg": 2.45,
        "disp_bias": 3.4e-4,
        "disp_tilt": 2.2e-4,
        "disp_curv": 2.8e-4,
        "z_white_mm": 0.075,
        "z_corr_mm": 0.050,
        "z_corr_px": 1.4,
        "outlier_rate": 0.020,
        "outlier_cluster": False,
        "dropout_rate": 0.065,
        "f0_holes": 1,
        "f0_hole_rad": 2.5,
        "gain_span": 0.14,
        "black_span": 0.025,
        "glint_thresh": 0.995,
        "glint_gain": 0.65,
        "extra_glints": 1,
        "color_noise": 0.0075,
    },
    {
        "name": "R03_strong_disparity_bias",
        "z_range": (34.0, 44.0),
        "relief": 1.0,
        "steep": False,
        "trans_mm": (2.8, 4.8),
        "rot_deg": (4.5, 7.5),
        "odo_pos_mm": 1.40,
        "odo_rot_deg": 1.45,
        "disp_bias": 8.5e-4,
        "disp_tilt": 5.5e-4,
        "disp_curv": 3.2e-4,
        "z_white_mm": 0.075,
        "z_corr_mm": 0.050,
        "z_corr_px": 1.4,
        "outlier_rate": 0.022,
        "outlier_cluster": False,
        "dropout_rate": 0.07,
        "f0_holes": 1,
        "f0_hole_rad": 2.6,
        "gain_span": 0.15,
        "black_span": 0.028,
        "glint_thresh": 0.994,
        "glint_gain": 0.70,
        "extra_glints": 1,
        "color_noise": 0.0075,
    },
    {
        "name": "R04_severe_field_curvature",
        "z_range": (34.0, 44.0),
        "relief": 1.0,
        "steep": False,
        "trans_mm": (2.8, 4.8),
        "rot_deg": (4.5, 7.5),
        "odo_pos_mm": 1.40,
        "odo_rot_deg": 1.45,
        "disp_bias": 3.8e-4,
        "disp_tilt": 2.5e-4,
        "disp_curv": 8.2e-4,
        "z_white_mm": 0.075,
        "z_corr_mm": 0.050,
        "z_corr_px": 1.4,
        "outlier_rate": 0.022,
        "outlier_cluster": False,
        "dropout_rate": 0.07,
        "f0_holes": 1,
        "f0_hole_rad": 2.6,
        "gain_span": 0.14,
        "black_span": 0.025,
        "glint_thresh": 0.994,
        "glint_gain": 0.70,
        "extra_glints": 1,
        "color_noise": 0.0075,
    },
    {
        "name": "R05_heavy_specular_glints",
        "z_range": (32.0, 42.0),
        "relief": 1.05,
        "steep": False,
        "trans_mm": (3.0, 5.0),
        "rot_deg": (5.0, 8.0),
        "odo_pos_mm": 1.35,
        "odo_rot_deg": 1.40,
        "disp_bias": 3.8e-4,
        "disp_tilt": 2.2e-4,
        "disp_curv": 3.0e-4,
        "z_white_mm": 0.075,
        "z_corr_mm": 0.050,
        "z_corr_px": 1.4,
        "outlier_rate": 0.022,
        "outlier_cluster": False,
        "dropout_rate": 0.07,
        "f0_holes": 1,
        "f0_hole_rad": 2.5,
        "gain_span": 0.15,
        "black_span": 0.028,
        "glint_thresh": 0.992,
        "glint_gain": 1.05,
        "extra_glints": 4,
        "color_noise": 0.0075,
    },
    {
        "name": "R06_strong_radiometric_drift",
        "z_range": (33.0, 42.0),
        "relief": 1.0,
        "steep": False,
        "trans_mm": (2.8, 4.8),
        "rot_deg": (4.5, 7.5),
        "odo_pos_mm": 1.40,
        "odo_rot_deg": 1.45,
        "disp_bias": 3.8e-4,
        "disp_tilt": 2.4e-4,
        "disp_curv": 3.0e-4,
        "z_white_mm": 0.075,
        "z_corr_mm": 0.050,
        "z_corr_px": 1.4,
        "outlier_rate": 0.022,
        "outlier_cluster": False,
        "dropout_rate": 0.07,
        "f0_holes": 1,
        "f0_hole_rad": 2.6,
        "gain_span": 0.30,
        "black_span": 0.065,
        "glint_thresh": 0.993,
        "glint_gain": 0.78,
        "extra_glints": 2,
        "color_noise": 0.0080,
    },
    {
        "name": "R07_large_frame0_dropouts",
        "z_range": (33.0, 43.0),
        "relief": 1.0,
        "steep": False,
        "trans_mm": (2.8, 4.8),
        "rot_deg": (4.5, 7.5),
        "odo_pos_mm": 1.35,
        "odo_rot_deg": 1.40,
        "disp_bias": 4.2e-4,
        "disp_tilt": 2.6e-4,
        "disp_curv": 3.4e-4,
        "z_white_mm": 0.075,
        "z_corr_mm": 0.050,
        "z_corr_px": 1.4,
        "outlier_rate": 0.022,
        "outlier_cluster": False,
        "dropout_rate": 0.085,
        "f0_holes": 3,
        "f0_hole_rad": 4.4,
        "gain_span": 0.16,
        "black_span": 0.030,
        "glint_thresh": 0.994,
        "glint_gain": 0.72,
        "extra_glints": 1,
        "color_noise": 0.0075,
    },
    {
        "name": "R08_clustered_gross_outliers",
        "z_range": (33.0, 43.0),
        "relief": 1.0,
        "steep": False,
        "trans_mm": (2.8, 4.8),
        "rot_deg": (4.5, 7.5),
        "odo_pos_mm": 1.40,
        "odo_rot_deg": 1.45,
        "disp_bias": 4.0e-4,
        "disp_tilt": 2.4e-4,
        "disp_curv": 3.2e-4,
        "z_white_mm": 0.075,
        "z_corr_mm": 0.050,
        "z_corr_px": 1.4,
        "outlier_rate": 0.048,
        "outlier_cluster": True,
        "dropout_rate": 0.07,
        "f0_holes": 1,
        "f0_hole_rad": 2.6,
        "gain_span": 0.15,
        "black_span": 0.028,
        "glint_thresh": 0.994,
        "glint_gain": 0.72,
        "extra_glints": 1,
        "color_noise": 0.0075,
    },
    {
        "name": "R09_correlated_stereo_noise",
        "z_range": (33.0, 43.0),
        "relief": 1.0,
        "steep": False,
        "trans_mm": (3.0, 5.0),
        "rot_deg": (4.5, 7.5),
        "odo_pos_mm": 1.35,
        "odo_rot_deg": 1.40,
        "disp_bias": 4.0e-4,
        "disp_tilt": 2.4e-4,
        "disp_curv": 3.2e-4,
        "z_white_mm": 0.095,
        "z_corr_mm": 0.085,
        "z_corr_px": 1.9,
        "outlier_rate": 0.024,
        "outlier_cluster": False,
        "dropout_rate": 0.07,
        "f0_holes": 1,
        "f0_hole_rad": 2.6,
        "gain_span": 0.15,
        "black_span": 0.028,
        "glint_thresh": 0.994,
        "glint_gain": 0.70,
        "extra_glints": 1,
        "color_noise": 0.0085,
    },
    {
        "name": "R10_steep_folds_protrusions",
        "z_range": (34.0, 43.0),
        "relief": 1.25,
        "steep": True,
        "trans_mm": (2.6, 4.4),
        "rot_deg": (4.0, 7.0),
        "odo_pos_mm": 1.35,
        "odo_rot_deg": 1.40,
        "disp_bias": 4.0e-4,
        "disp_tilt": 2.4e-4,
        "disp_curv": 3.2e-4,
        "z_white_mm": 0.075,
        "z_corr_mm": 0.050,
        "z_corr_px": 1.4,
        "outlier_rate": 0.022,
        "outlier_cluster": False,
        "dropout_rate": 0.07,
        "f0_holes": 1,
        "f0_hole_rad": 2.6,
        "gain_span": 0.15,
        "black_span": 0.028,
        "glint_thresh": 0.993,
        "glint_gain": 0.75,
        "extra_glints": 1,
        "color_noise": 0.0075,
    },
    {
        "name": "R11_wide_motion_parallax",
        "z_range": (28.0, 36.0),
        "relief": 1.0,
        "steep": False,
        "trans_mm": (4.5, 6.4),
        "rot_deg": (7.0, 10.5),
        "odo_pos_mm": 1.65,
        "odo_rot_deg": 1.70,
        "disp_bias": 4.2e-4,
        "disp_tilt": 2.6e-4,
        "disp_curv": 3.5e-4,
        "z_white_mm": 0.070,
        "z_corr_mm": 0.048,
        "z_corr_px": 1.4,
        "outlier_rate": 0.024,
        "outlier_cluster": False,
        "dropout_rate": 0.07,
        "f0_holes": 1,
        "f0_hole_rad": 2.6,
        "gain_span": 0.16,
        "black_span": 0.030,
        "glint_thresh": 0.993,
        "glint_gain": 0.74,
        "extra_glints": 1,
        "color_noise": 0.0075,
    },
    {
        "name": "R12_combined_adversarial",
        "z_range": (32.0, 42.0),
        "relief": 1.15,
        "steep": True,
        "trans_mm": (3.2, 5.2),
        "rot_deg": (5.5, 8.5),
        "odo_pos_mm": 1.85,
        "odo_rot_deg": 1.90,
        "disp_bias": 6.5e-4,
        "disp_tilt": 4.2e-4,
        "disp_curv": 6.2e-4,
        "z_white_mm": 0.082,
        "z_corr_mm": 0.058,
        "z_corr_px": 1.5,
        "outlier_rate": 0.036,
        "outlier_cluster": True,
        "dropout_rate": 0.085,
        "f0_holes": 2,
        "f0_hole_rad": 3.4,
        "gain_span": 0.24,
        "black_span": 0.050,
        "glint_thresh": 0.9925,
        "glint_gain": 0.90,
        "extra_glints": 3,
        "color_noise": 0.0082,
    },
]


def generate_burst(regime, seed, boundary_mode=None):
    """Generate one synchronized 7-frame RGB-D endoscopic burst + ground truth."""
    rng = np.random.default_rng(seed)

    for attempt in range(40):
        # Intrinsics K (zero skew, realistic endoscope FOV ~55-68 deg)
        fx = rng.uniform(50.0, 60.0)
        fy = fx * rng.uniform(0.98, 1.02)
        cx = (W_EVAL - 1) / 2.0 + rng.uniform(-1.5, 1.5)
        cy = (H_EVAL - 1) / 2.0 + rng.uniform(-1.2, 1.2)
        K = np.array([[fx, 0.0, cx],
                      [0.0, fy, cy],
                      [0.0, 0.0, 1.0]], dtype=np.float64)

        if boundary_mode == "near_min_depth":
            z_mean = rng.uniform(22.5, 24.5)
            relief = 0.55
            steep = False
        elif boundary_mode == "near_max_depth":
            z_mean = rng.uniform(54.0, 57.0)
            relief = 0.85
            steep = False
        else:
            z_mean = rng.uniform(*regime["z_range"])
            relief = regime["relief"]
            steep = regime["steep"]

        surface = TissueSurface(rng, z_mean=z_mean, relief_scale=relief, steep_folds=steep)

        # Smooth 6-DoF endoscopic trajectory orbiting/inspecting the tissue patch
        # Keeps strong multi-view overlap while producing rich parallax + roll/pan/tilt
        t_param = np.linspace(0.0, 1.0, N_FRAMES)
        total_trans = rng.uniform(*regime["trans_mm"])
        if boundary_mode == "near_min_depth":
            total_trans = min(total_trans, 2.8)
        dir_xy = rng.normal(size=2)
        dir_xy /= np.linalg.norm(dir_xy) + 1e-12
        dir_z = rng.uniform(-0.35, 0.35)
        arc_dir = np.array([-dir_xy[1], dir_xy[0], rng.uniform(-0.25, 0.25)])
        arc_amp = rng.uniform(-0.40, 0.40) * total_trans

        # Camera centers in world (C_0 = 0)
        centers = np.zeros((N_FRAMES, 3), dtype=np.float64)
        for t in range(1, N_FRAMES):
            u = t_param[t]
            base = np.array([dir_xy[0], dir_xy[1], dir_z])
            base /= np.linalg.norm(base)
            c = u * total_trans * base + np.sin(np.pi * u) * arc_amp * arc_dir
            c += rng.normal(0.0, 0.12, size=3)
            centers[t] = c

        # Orbital look-toward-patch rotation + smooth roll & pan/tilt perturbation
        target_depth = z_mean * rng.uniform(0.85, 1.20)
        roll_total = np.deg2rad(rng.uniform(-1.0, 1.0) * 0.65 * regime["rot_deg"][1])
        extra_rot_rad = np.deg2rad(rng.uniform(0.15, 0.35) * regime["rot_deg"][1])
        extra_axis = rng.normal(size=3)
        extra_axis /= np.linalg.norm(extra_axis) + 1e-12

        poses_gt = np.zeros((N_FRAMES, 4, 4), dtype=np.float64)
        poses_gt[0] = np.eye(4, dtype=np.float64)
        ok_pose = True
        for t in range(1, N_FRAMES):
            u = t_param[t]
            # Look from centers[t] toward (0, 0, target_depth)
            z_axis = np.array([0.0, 0.0, target_depth]) - centers[t]
            z_axis /= np.linalg.norm(z_axis)
            down_ref = np.array([0.0, 1.0, 0.0])  # camera +Y points down
            x_axis = np.cross(down_ref, z_axis)
            x_axis /= np.linalg.norm(x_axis)
            y_axis = np.cross(z_axis, x_axis)
            R_orbit = np.vstack([x_axis, y_axis, z_axis])  # world -> cam
            R_roll = _axis_angle_to_rot(np.array([0.0, 0.0, 1.0]), u * roll_total)
            R_extra = _axis_angle_to_rot(extra_axis, np.sin(0.5 * np.pi * u) * extra_rot_rad)
            R_jit = _axis_angle_to_rot(rng.normal(size=3), np.deg2rad(rng.uniform(0.0, 0.35)))
            R = R_jit @ R_roll @ R_extra @ R_orbit
            T = _make_pose(R, centers[t])
            if np.max(np.abs(T[:3, 3])) > 8.2:
                ok_pose = False
                break
            poses_gt[t] = T
        if not ok_pose:
            continue

        # Encoder sample at mid-scan. A short arrest or reversal can occur
        # within an exposure train. Use independently varying scan curvature.
        scan = np.zeros((N_FRAMES, 2, 3))
        phase = np.linspace(-1., 1., H_EVAL)
        timeline = np.column_stack([phase, phase**2])
        sweep = np.diff(centers, axis=0)
        onset = rng.integers(2, 6)
        for j in range(1, N_FRAMES):
            scale = 1.25 if regime["steep"] or regime["outlier_cluster"] else 1.
            vibration = rng.normal(size=3) * (.32 if j < onset else .51)
            scan[j, 0] = np.clip(-.26 * poses_gt[j,:3,:3] @ sweep[j-1] + vibration, -1., 1.)
            scan[j, 1] = np.clip(rng.normal(size=3) * scale * (.12 if j < onset else .26), -.53, .53)
        # Ray-surface intersection for all 7 views
        depths_true = np.empty((N_FRAMES, H_EVAL, W_EVAL), dtype=np.float64)
        rgbs_true = np.empty((N_FRAMES, H_EVAL, W_EVAL, 3), dtype=np.float64)
        pws = np.empty((N_FRAMES, H_EVAL, W_EVAL, 3), dtype=np.float64)
        nws = np.empty((N_FRAMES, H_EVAL, W_EVAL, 3), dtype=np.float64)
        valid_geom = True
        try:
            for t in range(N_FRAMES):
                R = poses_gt[t, :3, :3]
                tv = poses_gt[t, :3, 3]
                s, Pw, Nw, cos_inc = _intersect_rays(surface, R, tv, K, scan[t])
                if np.min(s) < 19.5 or np.max(s) > 63.5 or np.max(cos_inc) > -0.22:
                    valid_geom = False
                    break
                depths_true[t] = s
                pws[t] = Pw
                nws[t] = Nw
                rgbs_true[t] = surface.albedo(Pw[..., 0], Pw[..., 1])
        except RuntimeError:
            valid_geom = False
        if not valid_geom:
            continue

        # Check canonical anchor depth strictly within (18, 65) with margin
        if np.min(depths_true[0]) < 19.5 or np.max(depths_true[0]) > 63.5:
            continue

        # Coarse odometry prior (frame 0 exact identity, frames 1..6 drift + jitter)
        prior = np.zeros((N_FRAMES, 4, 4), dtype=np.float64)
        prior[0] = np.eye(4, dtype=np.float64)
        drift_dir = rng.normal(size=3)
        drift_dir /= np.linalg.norm(drift_dir) + 1e-12
        rot_drift_axis = rng.normal(size=3)
        rot_drift_axis /= np.linalg.norm(rot_drift_axis) + 1e-12
        odo_ok = True
        for t in range(1, N_FRAMES):
            u = t_param[t]
            dp = (0.65 * u * regime["odo_pos_mm"] * drift_dir +
                  rng.normal(0.0, 0.55 * regime["odo_pos_mm"] / np.sqrt(3.0), size=3))
            drot_rad = np.deg2rad(0.65 * u * regime["odo_rot_deg"])
            R_drift = _axis_angle_to_rot(rot_drift_axis, drot_rad)
            R_jit = _axis_angle_to_rot(
                rng.normal(size=3),
                np.deg2rad(abs(rng.normal(0.0, 0.60 * regime["odo_rot_deg"])))
            )
            R_p = R_jit @ R_drift @ poses_gt[t, :3, :3]
            c_p = centers[t] + dp
            T_p = _make_pose(R_p, c_p)
            if np.max(np.abs(T_p[:3, 3])) > 9.5:
                odo_ok = False
                break
            prior[t] = T_p
        if not odo_ok:
            continue

        # Hidden inspection pose (within +/-1 mm translation, < 3 deg rotation)
        q_axis = rng.normal(size=3)
        q_angle = np.deg2rad(rng.uniform(1.0, 2.55))
        R_q = _axis_angle_to_rot(q_axis, q_angle)
        q_quat = _rot_to_quat(R_q)
        q_trans = rng.uniform(-0.88, 0.88, size=3)
        query = np.concatenate([q_quat, q_trans]).astype(np.float64)

        # Normalized image coords for smooth disparity calibration field
        xs, ys = np.meshgrid(np.arange(W_EVAL, dtype=np.float64),
                             np.arange(H_EVAL, dtype=np.float64), indexing="xy")
        un = (xs - cx) / (W_EVAL / 2.0)
        vn = (ys - cy) / (H_EVAL / 2.0)
        r2 = un * un + vn * vn

        # Per-frame smooth disparity calibration coefficients (ZERO at frame 0)
        disp_coeffs = np.zeros((N_FRAMES, 6), dtype=np.float64)
        base_c = np.array([
            rng.uniform(-1.0, 1.0) * regime["disp_bias"],
            rng.uniform(-1.0, 1.0) * regime["disp_tilt"],
            rng.uniform(-1.0, 1.0) * regime["disp_tilt"],
            rng.uniform(-1.0, 1.0) * regime["disp_curv"],
            rng.uniform(-0.6, 0.6) * regime["disp_curv"],
            rng.uniform(-0.6, 0.6) * regime["disp_curv"],
        ], dtype=np.float64)
        for t in range(1, N_FRAMES):
            u = t_param[t]
            wobble = np.array([
                rng.normal(0.0, 0.30 * regime["disp_bias"]),
                rng.normal(0.0, 0.30 * regime["disp_tilt"]),
                rng.normal(0.0, 0.30 * regime["disp_tilt"]),
                rng.normal(0.0, 0.30 * regime["disp_curv"]),
                rng.normal(0.0, 0.25 * regime["disp_curv"]),
                rng.normal(0.0, 0.25 * regime["disp_curv"]),
            ])
            disp_coeffs[t] = (0.35 + 0.65 * u) * base_c + wobble

        # Per-frame radiometric gain & black level (exact 1.0, 0.0 at frame 0)
        gains = np.ones(N_FRAMES, dtype=np.float64)
        blacks = np.zeros(N_FRAMES, dtype=np.float64)
        g_drift = rng.uniform(-regime["gain_span"], regime["gain_span"])
        b_drift = rng.uniform(-regime["black_span"], regime["black_span"])
        for t in range(1, N_FRAMES):
            u = t_param[t]
            gains[t] = np.clip(1.0 + u * g_drift + rng.normal(0.0, 0.25 * regime["gain_span"]),
                               0.68, 1.38)
            blacks[t] = np.clip(u * b_drift + rng.normal(0.0, 0.25 * regime["black_span"]),
                                -0.07, 0.09)

        # Ensure every scored-crop pixel is visible in at least 5 of 7 frames
        anchor_pts = pws[0].reshape(-1, 3)
        proj_u = np.empty((N_FRAMES, H_EVAL * W_EVAL), dtype=np.int32)
        proj_v = np.empty((N_FRAMES, H_EVAL * W_EVAL), dtype=np.int32)
        proj_inb = np.zeros((N_FRAMES, H_EVAL * W_EVAL), dtype=bool)
        for t in range(N_FRAMES):
            R = poses_gt[t, :3, :3]
            tv = poses_gt[t, :3, 3]
            mid = anchor_pts @ R.T + tv
            pc = mid
            # Solve for the acquisition row, including axial motion.
            for _ in range(10):
                row = K[1, 1] * pc[:, 1] / pc[:, 2] + K[1, 2]
                phase_at_row = np.clip(2*row/(H_EVAL-1)-1, -1, 1)
                pc = mid + np.column_stack([phase_at_row, phase_at_row**2]) @ scan[t]
            u = np.round(K[0, 0] * pc[:, 0] / pc[:, 2] + K[0, 2]).astype(np.int32)
            v = np.round(K[1, 1] * pc[:, 1] / pc[:, 2] + K[1, 2]).astype(np.int32)
            inb = (u >= 1) & (u < W_EVAL - 1) & (v >= 1) & (v < H_EVAL - 1) & (pc[:, 2] > 5.0)
            proj_u[t] = np.clip(u, 0, W_EVAL - 1)
            proj_v[t] = np.clip(v, 0, H_EVAL - 1)
            proj_inb[t] = inb

        fov_hits = proj_inb.sum(axis=0).reshape(H_EVAL, W_EVAL)[6:H_EVAL - 6, 6:W_EVAL - 6]
        if np.min(fov_hits) < 5:
            continue

        # Moving wet-tissue specular reflections + radiometric corruption + stereo corruption
        light_offset_cam = np.array([rng.uniform(-3.0, 3.0),
                                     rng.uniform(-3.0, 3.0),
                                     rng.uniform(-0.5, 0.5)], dtype=np.float64)
        light_sweep_cam = np.array([rng.uniform(-4.0, 4.0),
                                    rng.uniform(-4.0, 4.0),
                                    0.0], dtype=np.float64)
        extra_glint_centers = [(rng.uniform(-9.0, 9.0), rng.uniform(-7.0, 7.0),
                                rng.uniform(0.9, 1.45), rng.uniform(0.55, 0.95))
                               for _ in range(regime["extra_glints"])]
        extra_glint_vel = [(rng.choice([-1.0, 1.0]) * rng.uniform(2.5, 3.8),
                            rng.choice([-1.0, 1.0]) * rng.uniform(2.0, 3.2))
                           for _ in range(regime["extra_glints"])]

        spec_ints = np.zeros((N_FRAMES, H_EVAL, W_EVAL), dtype=np.float64)
        for t in range(N_FRAMES):
            R = poses_gt[t, :3, :3]
            C = -((poses_gt[t, :3, 3] + timeline @ scan[t]) @ R)[:, None, :]
            u_t = t_param[t] - 0.5
            L_pos = C + R.T @ (light_offset_cam + u_t * light_sweep_cam)

            V = C - pws[t]
            V /= np.linalg.norm(V, axis=-1, keepdims=True)
            L = L_pos - pws[t]
            L /= np.linalg.norm(L, axis=-1, keepdims=True)
            H_vec = V + L
            H_vec /= np.linalg.norm(H_vec, axis=-1, keepdims=True)
            spec_cos = np.sum(nws[t] * H_vec, axis=-1)

            cth = 1.0 - 0.42 * (1.0 - regime["glint_thresh"])
            lobe = np.maximum(0.0, (spec_cos - cth) / (1.0 - cth)) ** 2.2
            spec_int = regime["glint_gain"] * lobe

            for (gx, gy, gs, ga), (vx, vy) in zip(extra_glint_centers, extra_glint_vel):
                cx_t = gx + vx * (t - 2.5) * 0.55
                cy_t = gy + vy * (t - 2.5) * 0.55
                r2_g = (pws[t, ..., 0] - cx_t) ** 2 + (pws[t, ..., 1] - cy_t) ** 2
                blob = np.where(r2_g < (2.4 * gs) ** 2,
                                ga * np.exp(-0.5 * r2_g / (gs * gs)) - ga * np.exp(-2.88),
                                0.0)
                spec_int = np.maximum(spec_int, np.maximum(blob, 0.0))

            if boundary_mode == "extreme_glint_and_border" and t in (0, 3):
                r2_b = (xs - (24.0 + 4.0 * t)) ** 2 + (ys - 22.0) ** 2
                spec_int = np.maximum(spec_int, np.where(r2_b < 25.0, 0.95, 0.0))

            spec_ints[t] = spec_int

        # Constructively ensure no surface point is permanently occluded by specular across >3 views
        # (suppress specular on excess frames if a fold peak sat near specular cone for >=4 views)
        glint_frames = np.zeros((N_FRAMES, H_EVAL * W_EVAL), dtype=bool)
        for t in range(N_FRAMES):
            glint_frames[t] = proj_inb[t] & (spec_ints[t, proj_v[t], proj_u[t]] > 0.004)
        clean_cnt = (proj_inb & (~glint_frames)).sum(axis=0)
        bad_glint_pix = np.nonzero(clean_cnt < 4)[0]
        for idx in bad_glint_pix:
            # Clear specular in 3x3 neighborhood on frames >= 1 with weakest specular first
            cand_t = [t for t in range(1, N_FRAMES) if glint_frames[t, idx]]
            cand_t.sort(key=lambda t: spec_ints[t, proj_v[t, idx], proj_u[t, idx]])
            need = 4 - int(clean_cnt[idx])
            for t in cand_t[:need]:
                uu, vv = proj_u[t, idx], proj_v[t, idx]
                spec_ints[t, max(0, vv - 1):min(H_EVAL, vv + 2),
                          max(0, uu - 1):min(W_EVAL, uu + 2)] = 0.0

        depth_obs = np.zeros((N_FRAMES, H_EVAL, W_EVAL), dtype=np.float64)
        depth_clean_cal = np.zeros((N_FRAMES, H_EVAL, W_EVAL), dtype=np.float64)
        rgb_obs = np.zeros((N_FRAMES, H_EVAL, W_EVAL, 3), dtype=np.float64)
        outlier_masks = np.zeros((N_FRAMES, H_EVAL, W_EVAL), dtype=bool)
        drop_masks = np.zeros((N_FRAMES, H_EVAL, W_EVAL), dtype=bool)

        # Off-axis lamp shading changes when the exposure controller
        # switches operating point. Spatial gain is common to the channels.
        shading = np.stack([un, vn, r2-.65, un*vn, un*un-vn*vn], axis=-1)
        field = rng.normal(size=(2,5))
        balance = rng.normal(size=(2,3))
        switch = rng.integers(2, 6)
        for t in range(N_FRAMES):
            k = int(t >= switch)
            radiance = rgbs_true[t]
            if t:
                strength = 1.35 if regime['gain_span'] > .2 else 1.
                coeff = (field[k] + rng.normal(size=5)*.5) * [.075,.075,.060,.04,.04] * strength
                wb = np.clip(balance[k]*.055 + rng.normal(size=3)*.025, -.15, .15)
                radiance = radiance * np.exp(np.clip(shading @ coeff, -.48, .48)[...,None] + wb)
            spec_rgb = spec_ints[t, ..., None] * np.array([1.0, 0.98, 0.95])
            c_noise = rng.normal(0.0, regime["color_noise"], size=(H_EVAL, W_EVAL, 3))
            rgb_obs[t] = np.clip(gains[t] * radiance + blacks[t] + spec_rgb + c_noise,
                                 0.0, 1.0)

            # Disparity calibration + white + spatially correlated stereo noise
            c0, c1, c2, c3, c4, c5 = disp_coeffs[t]
            delta_d = c0 + c1 * un + c2 * vn + c3 * r2 + c4 * (un * un - vn * vn) + c5 * un * vn
            d_true = 1.0 / depths_true[t]
            z_ref2 = z_mean * z_mean
            eps_d = ((regime["z_white_mm"] / z_ref2) * rng.standard_normal((H_EVAL, W_EVAL)) +
                     (regime["z_corr_mm"] / z_ref2) * _unit_var_correlated_noise(
                         rng, (H_EVAL, W_EVAL), regime["z_corr_px"]))
            d_obs = np.clip(d_true + delta_d + eps_d, 1.0 / 110.0, 1.0 / 10.0)
            z_clean = 1.0 / d_obs
            depth_clean_cal[t] = z_clean
            z_t = z_clean.copy()

            # Gross stereo depth outliers
            out_mask = rng.random((H_EVAL, W_EVAL)) < regime["outlier_rate"]
            if regime["outlier_cluster"]:
                for _ in range(rng.integers(4, 8)):
                    ox = rng.integers(3, W_EVAL - 5)
                    oy = rng.integers(3, H_EVAL - 5)
                    bh = rng.integers(2, 4)
                    bw = rng.integers(2, 4)
                    out_mask[oy:oy + bh, ox:ox + bw] = True
            outlier_masks[t] = out_mask
            if np.any(out_mask):
                signs = rng.choice([-1.0, 1.0], size=int(out_mask.sum()))
                mags = rng.uniform(3.2, 10.5, size=int(out_mask.sum()))
                z_t[out_mask] = np.clip(z_t[out_mask] + signs * mags, 11.0, 82.0)

            # Missing depths (Z == 0): random sparse + specular-induced + localized holes
            drop_mask = rng.random((H_EVAL, W_EVAL)) < regime["dropout_rate"]
            drop_mask |= (spec_ints[t] > 0.35) & (rng.random((H_EVAL, W_EVAL)) < 0.65)
            n_holes = regime["f0_holes"] if t == 0 else (1 if rng.random() < 0.55 else 0)
            for _ in range(n_holes):
                hx = rng.uniform(10.0, W_EVAL - 11.0)
                hy = rng.uniform(9.0, H_EVAL - 10.0)
                hr = regime["f0_hole_rad"] if t == 0 else rng.uniform(1.8, 2.8)
                drop_mask |= ((xs - hx) ** 2 + (ys - hy) ** 2) <= hr * hr

            if boundary_mode == "extreme_glint_and_border" and t == 0:
                drop_mask[:2, :] = True
                drop_mask[-2:, :] = True
                drop_mask[:, :2] = True
                drop_mask[:, -2:] = True

            drop_masks[t] = drop_mask
            z_t[drop_mask] = 0.0
            depth_obs[t] = z_t

        # Constructively ensure every scored-crop surface point has >= 3 valid non-outlier depth views
        valid_frames = np.zeros((N_FRAMES, H_EVAL * W_EVAL), dtype=bool)
        for t in range(N_FRAMES):
            valid_frames[t] = (proj_inb[t]
                               & (~drop_masks[t, proj_v[t], proj_u[t]])
                               & (~outlier_masks[t, proj_v[t], proj_u[t]]))
        v_cnt = valid_frames.sum(axis=0)
        bad_depth_pix = np.nonzero(v_cnt < 3)[0]
        for idx in bad_depth_pix:
            # Restore clean calibrated depth on frames >= 1 (preserving frame-0 holes!)
            cand_t = [t for t in range(1, N_FRAMES) if proj_inb[t, idx] and not valid_frames[t, idx]]
            need = 3 - int(v_cnt[idx])
            for t in cand_t[:need]:
                uu, vv = proj_u[t, idx], proj_v[t, idx]
                depth_obs[t, vv, uu] = depth_clean_cal[t, vv, uu]

        return {
            "depth_obs": depth_obs.astype(np.float32),
            "rgb_obs": rgb_obs.astype(np.float32),
            "K": K.astype(np.float64),
            "prior": prior.astype(np.float64),
            "scan_gt": scan,
            "poses_gt": poses_gt.astype(np.float64),
            "depth_gt": depths_true[0].astype(np.float64),
            "rgb_gt": rgbs_true[0].astype(np.float64),
            "query": query.astype(np.float64),
            "disp_coeffs_gt": disp_coeffs.astype(np.float64),
            "gains_gt": gains.astype(np.float64),
            "blacks_gt": blacks.astype(np.float64),
        }

    raise RuntimeError(f"Failed to synthesize valid burst for regime {regime['name']} seed={seed}")


def _stratum(master_seed, with_boundaries=True):
    """Return 12 stress profiles x 4 independent bursts (48 total) + 3 boundary bursts."""
    ss = np.random.SeedSequence(master_seed)
    regime_children = ss.spawn(len(REGIMES) + 1)

    suite = []
    for r_idx, regime in enumerate(REGIMES):
        burst_seeds = regime_children[r_idx].spawn(4)
        bursts = []
        for b_idx, bss in enumerate(burst_seeds):
            seed_int = int(bss.generate_state(1)[0])
            burst = generate_burst(regime, seed_int)
            burst["regime"] = regime["name"]
            burst["burst_idx"] = b_idx
            bursts.append(burst)
        suite.append((regime["name"], bursts))

    if not with_boundaries:
        return suite, []
    b_seeds = regime_children[-1].spawn(3)
    boundary_specs = [
        ("B01_near_min_depth", REGIMES[0], "near_min_depth"),
        ("B02_near_max_depth", REGIMES[0], "near_max_depth"),
        ("B03_extreme_glint_and_border", REGIMES[4], "extreme_glint_and_border"),
    ]
    boundaries = []
    for (bname, reg, mode), bss in zip(boundary_specs, b_seeds):
        seed_int = int(bss.generate_state(1)[0])
        burst = generate_burst(reg, seed_int, boundary_mode=mode)
        burst["regime"] = bname
        burst["burst_idx"] = 0
        boundaries.append((bname, burst))

    return suite, boundaries


# Each acquisition regime covers two distinct sources of the same
# practical problem, with equal representation in both independent draws.
PAIRS = [
    ("R01_sweep_extent", 1, 11),
    ("R02_odometry_drift", 2, 12),
    ("R03_stereo_calibration", 3, 4),
    ("R04_reflection_and_light", 5, 6),
    ("R05_corrupted_support", 7, 8),
    ("R06_surface_normal_uncertainty", 9, 10),
]


def generate_suite(master_seed=2026123201):
    first, boundaries = _stratum(master_seed)
    second, _ = _stratum(master_seed ^ 0x517CC1B727220A95, with_boundaries=False)
    suite = []
    for name, a, b in PAIRS:
        group = []
        for draw in (first, second):
            for index in (a, b):
                for burst in draw[index-1][1]:
                    burst['profile'] = burst['regime']
                    burst['regime'] = name
                    burst['burst_idx'] = len(group)
                    group.append(burst)
        suite.append((name, group))
    return suite, boundaries
