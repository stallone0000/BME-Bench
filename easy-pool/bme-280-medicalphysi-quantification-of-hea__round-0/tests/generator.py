"""Blind independent 12-regime CBCT phantom generator strictly from CONTRACT.md."""
import numpy as np
from scipy.special import erfc

FX_ALL = np.array([1, 3, 5, 8, 10, 12, 15], dtype=np.int64)
HORIZONS = (5, 10, 15)
BASE_SEED = 73910000


def translate_and_intersect(Y, dx, dy):
    """Exact ray-polygon intersection after translating planning contour Y (Z, A) by (dx, dy)."""
    Z, A = Y.shape
    theta = 2.0 * np.pi * np.arange(A) / A
    ct, st = np.cos(theta), np.sin(theta)
    out = np.empty_like(Y, dtype=np.float64)
    for i in range(Z):
        qx = Y[i] * ct + dx
        qy = Y[i] * st + dy
        phi = np.mod(np.arctan2(qy, qx), 2.0 * np.pi)
        m0 = int(np.argmin(phi))
        phi_r = np.roll(phi, -m0)
        qx_r = np.roll(qx, -m0)
        qy_r = np.roll(qy, -m0)
        if not np.all(np.diff(phi_r) > 0):
            raise ValueError(f"Translated contour not star-shaped on slice {i}")
        phi_ext = np.concatenate(([phi_r[-1] - 2.0 * np.pi], phi_r, [phi_r[0] + 2.0 * np.pi]))
        qx_ext = np.concatenate(([qx_r[-1]], qx_r, [qx_r[0]]))
        qy_ext = np.concatenate(([qy_r[-1]], qy_r, [qy_r[0]]))
        idx = np.searchsorted(phi_ext, theta, side="right") - 1
        ax, ay = qx_ext[idx], qy_ext[idx]
        ex, ey = qx_ext[idx + 1] - ax, qy_ext[idx + 1] - ay
        denom = ct * ey - st * ex
        num = ax * ey - ay * ex
        out[i] = num / denom
    return out


def _smooth_field(rng, Z, A, z_modes=3, a_modes=4, scale=1.0, zero_mean=False):
    """Generate a smooth RMS-normalized random field periodic in azimuth and smooth in z."""
    z_norm = np.linspace(0.0, 1.0, Z)[:, None]
    theta = (2.0 * np.pi * np.arange(A) / A)[None, :]
    f = np.zeros((Z, A), dtype=np.float64)
    for kz in range(z_modes):
        gz = np.cos(np.pi * kz * z_norm) if kz % 2 == 0 else np.sin(np.pi * kz * z_norm)
        for ka in range(a_modes):
            if zero_mean and kz == 0 and ka == 0:
                continue
            w = 1.0 / ((1.0 + 0.7 * kz) * (1.0 + 0.6 * ka))
            if ka == 0:
                f += w * rng.normal() * gz
            else:
                f += w * (rng.normal() * np.cos(ka * theta) + rng.normal() * np.sin(ka * theta)) * gz
    if zero_mean:
        f = f - np.mean(f)
    rms = float(np.sqrt(np.mean(f * f)))
    if rms > 1e-12:
        f = f * (scale / rms)
    return f


def _ang_dist(theta, center):
    return np.mod(theta - center + np.pi, 2.0 * np.pi) - np.pi


REGIME_SPECS = [
    dict(
        name="R01_baseline_diffuse",
        diffuse=(1.8, 3.8), focal=(0.5, 1.8), swell=(0.0, 1.0), posture=(0.25, 0.55),
        mask_gap=(2.2, 4.0), shell_off=0.28, thickness=(1.9, 2.3), plastic_range=(0.55, 0.75), plastic_unc=0.05,
        ring_rms=(90.0, 150.0), ring_n=(3, 4), streak_n=(1, 2), streak_amp=(140.0, 240.0),
        sigma_range=(0.90, 1.10), sigma_var=0.04, noise=(80.0, 100.0),
        gain_std=0.025, shade_std=22.0, shift_max=1.6, bone_noise=0.16, bone_out=(3, 5), bone_bias=(2.5, 4.5),
        miss_sectors=(0, 1), miss_width=(2, 4), miss_scatter=0.02,
    ),
    dict(
        name="R02_tight_contact_shell",
        diffuse=(0.6, 2.4), focal=(0.5, 2.0), swell=(1.8, 4.0), posture=(0.30, 0.70),
        mask_gap=(0.4, 1.5), shell_off=0.32, thickness=(2.0, 2.5), plastic_range=(0.62, 0.82), plastic_unc=0.06,
        ring_rms=(110.0, 180.0), ring_n=(3, 5), streak_n=(1, 2), streak_amp=(140.0, 240.0),
        sigma_range=(0.92, 1.12), sigma_var=0.05, noise=(85.0, 105.0),
        gain_std=0.03, shade_std=25.0, shift_max=1.9, bone_noise=0.16, bone_out=(4, 6), bone_bias=(2.5, 4.8),
        miss_sectors=(1, 1), miss_width=(2, 4), miss_scatter=0.02,
    ),
    dict(
        name="R03_severe_concentric_rings",
        diffuse=(1.5, 3.6), focal=(1.0, 3.0), swell=(0.5, 1.8), posture=(0.30, 0.65),
        mask_gap=(1.5, 3.5), shell_off=0.30, thickness=(1.9, 2.4), plastic_range=(0.55, 0.78), plastic_unc=0.06,
        ring_rms=(210.0, 310.0), ring_n=(4, 6), streak_n=(1, 2), streak_amp=(150.0, 250.0),
        sigma_range=(0.90, 1.12), sigma_var=0.04, noise=(85.0, 105.0),
        gain_std=0.03, shade_std=25.0, shift_max=1.8, bone_noise=0.16, bone_out=(4, 6), bone_bias=(2.5, 5.0),
        miss_sectors=(1, 1), miss_width=(2, 4), miss_scatter=0.02,
    ),
    dict(
        name="R04_focal_deep_regression",
        diffuse=(1.5, 3.0), focal=(5.5, 8.8), swell=(0.0, 1.2), posture=(0.25, 0.60),
        mask_gap=(1.8, 3.5), shell_off=0.30, thickness=(1.9, 2.3), plastic_range=(0.55, 0.75), plastic_unc=0.05,
        ring_rms=(110.0, 180.0), ring_n=(3, 5), streak_n=(1, 2), streak_amp=(150.0, 240.0),
        sigma_range=(0.90, 1.10), sigma_var=0.04, noise=(80.0, 100.0),
        gain_std=0.03, shade_std=22.0, shift_max=1.8, bone_noise=0.16, bone_out=(4, 6), bone_bias=(2.5, 4.5),
        miss_sectors=(0, 1), miss_width=(2, 4), miss_scatter=0.02, focal_narrow=True,
    ),
    dict(
        name="R05_large_setup_and_bone_outliers",
        diffuse=(1.5, 3.5), focal=(1.2, 3.5), swell=(0.5, 2.0), posture=(0.30, 0.70),
        mask_gap=(1.2, 3.2), shell_off=0.32, thickness=(1.9, 2.4), plastic_range=(0.55, 0.78), plastic_unc=0.06,
        ring_rms=(120.0, 200.0), ring_n=(3, 5), streak_n=(1, 2), streak_amp=(150.0, 250.0),
        sigma_range=(0.90, 1.12), sigma_var=0.04, noise=(85.0, 105.0),
        gain_std=0.03, shade_std=25.0, shift_max=2.45, shift_min=1.35,
        bone_noise=0.16, bone_out=(6, 8), bone_bias=(3.5, 6.0),
        miss_sectors=(1, 1), miss_width=(2, 4), miss_scatter=0.02, high_ellipticity=True,
    ),
    dict(
        name="R06_heavy_missing_fov",
        diffuse=(1.5, 3.4), focal=(1.0, 2.8), swell=(0.5, 2.0), posture=(0.25, 0.55),
        mask_gap=(1.5, 3.5), shell_off=0.30, thickness=(1.9, 2.4), plastic_range=(0.55, 0.75), plastic_unc=0.06,
        ring_rms=(110.0, 180.0), ring_n=(3, 5), streak_n=(1, 2), streak_amp=(140.0, 240.0),
        sigma_range=(0.90, 1.10), sigma_var=0.04, noise=(80.0, 100.0),
        gain_std=0.03, shade_std=22.0, shift_max=1.8, bone_noise=0.16, bone_out=(4, 6), bone_bias=(2.5, 4.5),
        miss_sectors=(1, 2), miss_width=(4, 7), miss_scatter=0.045,
    ),
    dict(
        name="R07_oscillatory_streaks_and_shading",
        diffuse=(1.5, 3.5), focal=(1.2, 3.5), swell=(0.5, 1.8), posture=(0.30, 0.65),
        mask_gap=(1.4, 3.4), shell_off=0.32, thickness=(1.9, 2.4), plastic_range=(0.55, 0.78), plastic_unc=0.06,
        ring_rms=(130.0, 210.0), ring_n=(3, 5), streak_n=(4, 7), streak_amp=(260.0, 440.0),
        sigma_range=(0.90, 1.12), sigma_var=0.05, noise=(85.0, 105.0),
        gain_std=0.05, shade_std=42.0, shift_max=1.9, bone_noise=0.16, bone_out=(4, 6), bone_bias=(2.5, 5.0),
        miss_sectors=(1, 1), miss_width=(2, 4), miss_scatter=0.03,
    ),
    dict(
        name="R08_high_blur_low_snr",
        diffuse=(1.5, 3.6), focal=(1.0, 3.0), swell=(0.5, 1.8), posture=(0.25, 0.55),
        mask_gap=(1.4, 3.2), shell_off=0.32, thickness=(2.0, 2.5), plastic_range=(0.55, 0.78), plastic_unc=0.06,
        ring_rms=(120.0, 190.0), ring_n=(3, 5), streak_n=(1, 2), streak_amp=(150.0, 240.0),
        sigma_range=(1.15, 1.38), sigma_var=0.06, noise=(105.0, 122.0),
        gain_std=0.035, shade_std=28.0, shift_max=1.8, bone_noise=0.16, bone_out=(4, 6), bone_bias=(2.5, 4.5),
        miss_sectors=(1, 1), miss_width=(2, 4), miss_scatter=0.025,
    ),
    dict(
        name="R09_transient_swelling_reversal",
        diffuse=(2.2, 4.5), focal=(1.8, 4.5), swell=(2.8, 4.8), posture=(0.55, 1.10),
        mask_gap=(1.0, 2.6), shell_off=0.32, thickness=(1.9, 2.4), plastic_range=(0.55, 0.80), plastic_unc=0.06,
        ring_rms=(120.0, 190.0), ring_n=(3, 5), streak_n=(1, 2), streak_amp=(150.0, 250.0),
        sigma_range=(0.90, 1.12), sigma_var=0.05, noise=(85.0, 105.0),
        gain_std=0.035, shade_std=28.0, shift_max=1.9, bone_noise=0.16, bone_out=(4, 6), bone_bias=(2.5, 4.8),
        miss_sectors=(1, 1), miss_width=(2, 4), miss_scatter=0.025,
    ),
    dict(
        name="R10_variable_plastic_and_thick_shell",
        diffuse=(1.5, 3.6), focal=(1.2, 3.5), swell=(0.8, 2.6), posture=(0.30, 0.70),
        mask_gap=(1.2, 2.8), shell_off=0.40, thickness=(2.2, 2.8), plastic_range=(0.45, 0.82), plastic_unc=0.075,
        ring_rms=(130.0, 210.0), ring_n=(3, 5), streak_n=(1, 3), streak_amp=(160.0, 260.0),
        sigma_range=(0.92, 1.15), sigma_var=0.05, noise=(85.0, 108.0),
        gain_std=0.035, shade_std=28.0, shift_max=1.9, bone_noise=0.16, bone_out=(4, 6), bone_bias=(2.5, 4.8),
        miss_sectors=(1, 1), miss_width=(2, 4), miss_scatter=0.025,
    ),
    dict(
        name="R11_combined_contact_rings_focal",
        diffuse=(1.8, 3.5), focal=(4.0, 7.0), swell=(1.8, 3.5), posture=(0.35, 0.80),
        mask_gap=(0.7, 2.0), shell_off=0.36, thickness=(2.0, 2.5), plastic_range=(0.58, 0.80), plastic_unc=0.07,
        ring_rms=(190.0, 280.0), ring_n=(4, 6), streak_n=(2, 3), streak_amp=(200.0, 340.0),
        sigma_range=(0.92, 1.15), sigma_var=0.05, noise=(90.0, 110.0),
        gain_std=0.04, shade_std=30.0, shift_max=2.2, bone_noise=0.16, bone_out=(5, 7), bone_bias=(3.0, 5.5),
        miss_sectors=(1, 1), miss_width=(3, 5), miss_scatter=0.03, focal_narrow=True,
    ),
    dict(
        name="R12_extreme_grid_and_multi_stress",
        diffuse=(2.0, 4.2), focal=(2.8, 5.8), swell=(1.4, 3.2), posture=(0.45, 0.90),
        mask_gap=(0.9, 2.5), shell_off=0.38, thickness=(1.8, 2.7), plastic_range=(0.48, 0.82), plastic_unc=0.075,
        ring_rms=(170.0, 260.0), ring_n=(4, 6), streak_n=(2, 3), streak_amp=(200.0, 340.0),
        sigma_range=(0.90, 1.20), sigma_var=0.06, noise=(90.0, 112.0),
        gain_std=0.04, shade_std=30.0, shift_max=2.3, bone_noise=0.16, bone_out=(5, 7), bone_bias=(3.0, 5.5),
        miss_sectors=(1, 2), miss_width=(3, 5), miss_scatter=0.035,
    ),
]


def generate_course(spec, F, seed, force_Z=None, force_A=None, force_zero_shift=False, force_max_shift=False):
    rng = np.random.default_rng(seed)
    Z = int(force_Z) if force_Z is not None else int(rng.integers(16, 23))
    A = int(force_A) if force_A is not None else int(rng.choice([64, 72, 80, 88]))
    fx = FX_ALL[FX_ALL <= F].copy()
    T = len(fx)

    z_idx = np.arange(Z, dtype=np.float64)
    z_norm = z_idx / max(Z - 1, 1)
    theta = 2.0 * np.pi * np.arange(A) / A

    r0 = rng.uniform(55.0, 67.0)
    ellip = rng.uniform(6.5, 11.0) if spec.get("high_ellipticity") else rng.uniform(4.8, 8.8)
    ap_asym = rng.uniform(1.5, 4.0)
    taper = rng.uniform(-2.8, 2.8) * (z_norm - 0.5) + rng.uniform(1.5, 3.8) * (z_norm - 0.45) ** 2
    plan = (
        r0
        + taper[:, None]
        + ellip * np.cos(2.0 * theta + rng.uniform(-0.15, 0.15))[None, :]
        + ap_asym * np.sin(theta + rng.uniform(-0.2, 0.2))[None, :]
        + rng.uniform(0.8, 2.2) * np.cos(3.0 * theta + rng.uniform(0.0, 2.0 * np.pi))[None, :]
        + _smooth_field(rng, Z, A, z_modes=3, a_modes=4, scale=1.2)
    )
    plan = np.clip(plan, 42.0, 84.0)

    i_jaw = int(rng.integers(max(8, Z - 4), Z - 1))
    j_ant = int(round(0.75 * A)) % A
    jaw = np.array([[rng.uniform(-2.0, 2.0), -plan[i_jaw, j_ant] * 0.85, 3.0 * i_jaw]], dtype=np.float64)

    base_margin = rng.uniform(3.2, 6.2)
    bilat = np.abs(np.cos(theta))[None, :]
    margin = base_margin - 1.5 * bilat + _smooth_field(rng, Z, A, z_modes=2, a_modes=3, scale=0.8)
    margin = np.clip(margin, 1.8, 10.0)
    target = plan - margin

    gap_lo, gap_hi = spec["mask_gap"]
    nom_gap = rng.uniform(gap_lo, gap_hi) + _smooth_field(rng, Z, A, z_modes=2, a_modes=3, scale=0.40)
    nom_gap = np.clip(nom_gap, 0.3, 6.0)
    mask = plan + nom_gap

    thickness = np.array(rng.uniform(*spec["thickness"]), dtype=np.float64)
    p_lo, p_hi = spec["plastic_range"]
    plastic = np.clip(
        rng.uniform(p_lo + 0.05, p_hi - 0.05) + _smooth_field(rng, Z, A, z_modes=2, a_modes=3, scale=0.05),
        0.35,
        0.90,
    )
    pl_base_err = _smooth_field(rng, Z, A, z_modes=3, a_modes=5, scale=spec["plastic_unc"] * 0.8, zero_mean=True)

    diff_amp = rng.uniform(*spec["diffuse"])
    diff_pow = rng.uniform(0.85, 1.25)
    diff_spatial = np.clip(1.0 + _smooth_field(rng, Z, A, z_modes=2, a_modes=3, scale=0.22), 0.35, 1.65)

    n_focal = 2 if (spec["focal"][1] > 4.0 and rng.random() < 0.5) else 1
    focal_bumps = []
    for _ in range(n_focal):
        f_amp = rng.uniform(*spec["focal"])
        if rng.random() < 0.7:
            f_th = (0.0 if rng.random() < 0.5 else np.pi) + rng.uniform(-0.7, 0.7)
        else:
            f_th = rng.uniform(0.0, 2.0 * np.pi)
        f_z = rng.uniform(3.5, Z - 4.5)
        sig_th = rng.uniform(0.18, 0.28) if spec.get("focal_narrow") else rng.uniform(0.25, 0.45)
        sig_z = rng.uniform(2.0, 3.8)
        tau = rng.uniform(4.0, 9.0)
        dth = _ang_dist(theta[None, :], f_th)
        dz = z_idx[:, None] - f_z
        spatial = np.exp(-0.5 * (dth / sig_th) ** 2 - 0.5 * (dz / sig_z) ** 2)
        focal_bumps.append((f_amp, tau, spatial))

    sw_amp = rng.uniform(*spec["swell"])
    sw_peak = rng.uniform(3.0, 6.5)
    sw_w = rng.uniform(2.5, 4.5)
    sw_th = rng.uniform(0.0, 2.0 * np.pi)
    sw_z = rng.uniform(3.0, Z - 3.0)
    sw_spatial = np.exp(
        -0.5 * (_ang_dist(theta[None, :], sw_th) / rng.uniform(0.45, 0.95)) ** 2
        - 0.5 * ((z_idx[:, None] - sw_z) / rng.uniform(3.0, 5.5)) ** 2
    )

    Y = np.empty((T, Z, A), dtype=np.float64)
    for t_idx, f_val in enumerate(fx):
        d_diff = -diff_amp * ((f_val / 15.0) ** diff_pow) * diff_spatial
        d_foc = np.zeros((Z, A), dtype=np.float64)
        for f_amp, tau, spatial in focal_bumps:
            time_fac = (1.0 - np.exp(-f_val / tau)) / (1.0 - np.exp(-15.0 / tau))
            d_foc -= f_amp * time_fac * spatial
        sw_time = np.exp(-0.5 * ((f_val - sw_peak) / sw_w) ** 2) - np.exp(-0.5 * ((0.0 - sw_peak) / sw_w) ** 2)
        sw_time = max(0.0, sw_time) / max(1e-6, 1.0 - np.exp(-0.5 * ((0.0 - sw_peak) / sw_w) ** 2))
        d_sw = sw_amp * sw_time * sw_spatial
        p_amp = rng.uniform(*spec["posture"])
        d_post = _smooth_field(rng, Z, A, z_modes=2, a_modes=3, scale=p_amp * 0.45)

        delta = np.clip(d_diff + d_foc + d_sw + d_post, -10.8, 6.8)
        Y[t_idx] = np.clip(plan + delta, 25.0, 115.0)

    shift_min = spec.get("shift_min", 0.0)
    shift_max = spec["shift_max"]
    shifts = np.empty((T, 2), dtype=np.float64)
    bone = np.empty((T, 24, 2), dtype=np.float64)
    for t_idx in range(T):
        if force_zero_shift:
            dx, dy = 0.0, 0.0
        elif force_max_shift:
            dx = float(rng.choice([-2.5, 2.5]))
            dy = float(rng.choice([-2.5, 2.5]))
        else:
            while True:
                dx = rng.uniform(-shift_max, shift_max)
                dy = rng.uniform(-shift_max, shift_max)
                if max(abs(dx), abs(dy)) >= shift_min:
                    break
        shifts[t_idx] = [dx, dy]
        n_out = int(rng.integers(spec["bone_out"][0], spec["bone_out"][1] + 1))
        out_idx = rng.choice(24, size=n_out, replace=False)
        pts = shifts[t_idx][None, :] + rng.normal(0.0, spec["bone_noise"], size=(24, 2))
        b_ang = rng.uniform(0.0, 2.0 * np.pi)
        b_mag = rng.uniform(*spec["bone_bias"])
        bias_vec = np.array([b_mag * np.cos(b_ang), b_mag * np.sin(b_ang)])
        pts[out_idx] += bias_vec[None, :] + rng.normal(0.0, 0.30, size=(n_out, 2))
        bone[t_idx] = pts

    offset = np.arange(-16.0, 17.0, dtype=np.float64)
    s_abs = plan[:, :, None] + offset[None, None, :]
    sigma = rng.uniform(*spec["sigma_range"], size=T)
    hu = np.empty((T, Z, A, 33), dtype=np.float64)
    inv_sqrt2 = 1.0 / np.sqrt(2.0)

    for t_idx in range(T):
        r_scan = translate_and_intersect(Y[t_idx], shifts[t_idx, 0], shifts[t_idx, 1])
        shell_off = _smooth_field(rng, Z, A, z_modes=2, a_modes=3, scale=spec["shell_off"])
        r_shell_nom = mask + shell_off
        r_shell_in = np.maximum(r_shell_nom, r_scan)
        th_eff = float(thickness) * (1.0 + _smooth_field(rng, Z, A, z_modes=2, a_modes=2, scale=0.02, zero_mean=True))
        r_shell_out = r_shell_in + np.clip(th_eff, 1.0, 4.0)

        sig_eff = sigma[t_idx] * (
            1.0 + np.clip(_smooth_field(rng, Z, A, z_modes=2, a_modes=3, scale=spec["sigma_var"], zero_mean=True), -0.12, 0.12)
        )
        pl_eff = np.clip(
            plastic + pl_base_err + _smooth_field(rng, Z, A, z_modes=2, a_modes=4, scale=spec["plastic_unc"] * 0.4, zero_mean=True),
            0.20,
            0.95,
        )

        s_e = sig_eff[:, :, None]
        T_prof = 0.5 * erfc((s_abs - r_scan[:, :, None]) * inv_sqrt2 / s_e)
        S_prof = pl_eff[:, :, None] * 0.5 * (
            erfc((r_shell_in[:, :, None] - s_abs) * inv_sqrt2 / s_e)
            - erfc((r_shell_out[:, :, None] - s_abs) * inv_sqrt2 / s_e)
        )

        gain = 1.0 + np.clip(_smooth_field(rng, Z, A, z_modes=2, a_modes=3, scale=spec["gain_std"]), -0.10, 0.10)
        shade_dc = _smooth_field(rng, Z, A, z_modes=2, a_modes=3, scale=spec["shade_std"])
        shade_sl = _smooth_field(rng, Z, A, z_modes=2, a_modes=2, scale=1.0)
        shading = shade_dc[:, :, None] + shade_sl[:, :, None] * (offset[None, None, :] / 16.0)

        prof = -1000.0 + 1000.0 * gain[:, :, None] * (T_prof + S_prof) + shading

        n_rings = int(rng.integers(spec["ring_n"][0], spec["ring_n"][1] + 1))
        target_rms = rng.uniform(*spec["ring_rms"])
        weights = rng.dirichlet(np.ones(n_rings))
        ring_field = np.zeros((Z, A, 33), dtype=np.float64)
        for m in range(n_rings):
            lam = rng.uniform(3.2, 12.0)
            phase = rng.uniform(0.0, 2.0 * np.pi)
            a_z = (
                1.0
                + rng.uniform(-0.30, 0.30) * np.cos(np.pi * z_norm + rng.uniform(0.0, 2.0 * np.pi))
                + rng.uniform(-0.15, 0.15) * np.cos(2.0 * np.pi * z_norm + rng.uniform(0.0, 2.0 * np.pi))
            )
            amp_m = np.sqrt(2.0) * target_rms * np.sqrt(weights[m])
            ring_field += (amp_m * a_z[:, None, None]) * np.cos(2.0 * np.pi * s_abs / lam + phase)
        prof += ring_field

        n_streaks = int(rng.integers(spec["streak_n"][0], spec["streak_n"][1] + 1))
        for _ in range(n_streaks):
            st_amp = rng.uniform(*spec["streak_amp"])
            st_z = rng.uniform(0.0, Z - 1.0)
            st_th = rng.uniform(0.0, 2.0 * np.pi)
            st_wz = rng.uniform(0.8, 2.0)
            st_wth = rng.uniform(0.08, 0.18)
            st_lam = rng.uniform(2.5, 6.0)
            st_ph = rng.uniform(0.0, 2.0 * np.pi)
            st_env = np.exp(-0.5 * ((z_idx[:, None] - st_z) / st_wz) ** 2 - 0.5 * (_ang_dist(theta[None, :], st_th) / st_wth) ** 2)
            st_osc = np.cos(2.0 * np.pi * offset / st_lam + st_ph) * np.exp(-0.5 * (offset / 10.0) ** 2)
            prof += st_amp * st_env[:, :, None] * st_osc[None, None, :]

        noise_std = rng.uniform(*spec["noise"])
        prof += rng.normal(0.0, noise_std, size=prof.shape)

        miss = rng.random((Z, A)) < spec["miss_scatter"]
        n_sec = int(rng.integers(spec["miss_sectors"][0], spec["miss_sectors"][1] + 1))
        for _ in range(n_sec):
            w_ang = int(rng.integers(spec["miss_width"][0], spec["miss_width"][1] + 1))
            j0 = int(rng.integers(0, A))
            z_lo = int(rng.integers(0, max(1, Z // 3)))
            z_hi = int(rng.integers(max(z_lo + 4, 2 * Z // 3), Z + 1))
            cols = (j0 + np.arange(w_ang)) % A
            miss[z_lo:z_hi, cols] = True
        prof[miss, :] = np.nan
        hu[t_idx] = prof

    case = dict(
        plan=plan,
        target=target,
        mask=mask,
        jaw=jaw,
        fx=fx,
        bone=bone,
        offset=offset,
        hu=hu,
        sigma=sigma,
        thickness=thickness,
        plastic=plastic,
    )
    return case, Y


def iter_suite_courses():
    """Yield (regime_idx, regime_name, horizon_F, course_idx, case_id, case, Y) for all 144 courses."""
    for r_i, spec in enumerate(REGIME_SPECS):
        for f_i, F in enumerate(HORIZONS):
            for c_i in range(4):
                seed = BASE_SEED + r_i * 1000 + f_i * 100 + c_i
                case, Y = generate_course(spec, F, seed)
                case_id = f"{spec['name']}_F{F:02d}_c{c_i}"
                yield r_i, spec["name"], F, c_i, case_id, case, Y


def generate_boundary_cases():
    """Dedicated boundary/edge stress cases covering min/max grids, zero/max shifts, and deep protrusion."""
    cases = []
    # 1. Minimum grid Z=16, A=64, zero shift, F=5
    c1, y1 = generate_course(REGIME_SPECS[0], 5, BASE_SEED + 90001, force_Z=16, force_A=64, force_zero_shift=True)
    cases.append(("B01_min_grid_zero_shift", c1, y1))
    # 2. Maximum grid Z=22, A=88, max shift (±2.5, ±2.5), F=15
    c2, y2 = generate_course(REGIME_SPECS[4], 15, BASE_SEED + 90002, force_Z=22, force_A=88, force_max_shift=True)
    cases.append(("B02_max_grid_max_shift", c2, y2))
    # 3. Deep focal regression > 10 mm causing bilateral target protrusion, F=15
    c3, y3 = generate_course(REGIME_SPECS[3], 15, BASE_SEED + 90003, force_Z=18, force_A=72)
    cases.append(("B03_deep_protrusion_focal", c3, y3))
    # 4. Tight contact + severe rings on Z=20, A=80, F=10
    c4, y4 = generate_course(REGIME_SPECS[10], 10, BASE_SEED + 90004, force_Z=20, force_A=80)
    cases.append(("B04_tight_contact_rings_stress", c4, y4))
    return cases
