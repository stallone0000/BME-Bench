"""Independent blind hidden synthetic dataset generator strictly from CONTRACT.md."""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Dict, List, Tuple

import numpy as np
from scipy.special import expit

SHAPE = (17, 17, 15)
VOXEL_MM = 2.5
DT = 0.025
STEPS_FRAMES = (32, 40, 48)
NUM_GROUPS = 12
SUBJECTS_PER_GROUP = 24

BOUNDS_LO = np.array([5.0, 8.0, -12.0, -12.0, -12.0, 0.2, 0.5], dtype=np.float64)
BOUNDS_HI = np.array([19.0, 14.0, 12.0, 12.0, 12.0, 0.5, 0.8], dtype=np.float64)


def make_xyz(shape: Tuple[int, int, int] = SHAPE) -> np.ndarray:
    xyz = np.moveaxis(np.indices(shape), 0, -1).astype(np.float64)
    return VOXEL_MM * (xyz - (np.array(shape, dtype=np.float64) - 1.0) / 2.0)


XYZ_GRID = make_xyz(SHAPE)


def replay_pde(phi: np.ndarray, P: np.ndarray, theta: np.ndarray) -> np.ndarray:
    """Exact float64 forward Euler PDE replay defined by CONTRACT.md."""
    phi = np.asarray(phi, dtype=np.float64)
    P = np.asarray(P, dtype=np.float64)
    theta = np.asarray(theta, dtype=np.float64)
    D, R = float(theta[0]), float(theta[1])
    c = theta[2:5]

    xyz = XYZ_GRID if phi.shape == SHAPE else make_xyz(phi.shape)
    r2 = np.sum((xyz - c[None, None, None, :]) ** 2, axis=-1)
    u = 0.1 * np.exp(-0.1 * r2)

    inv_dx2 = 1.0 / (VOXEL_MM * VOXEL_MM)
    gx = np.minimum(phi[:-1, :, :], phi[1:, :, :]) * 0.5 * (P[:-1, :, :] + P[1:, :, :]) * inv_dx2
    gy = np.minimum(phi[:, :-1, :], phi[:, 1:, :]) * 0.5 * (P[:, :-1, :] + P[:, 1:, :]) * inv_dx2
    gz = np.minimum(phi[:, :, :-1], phi[:, :, 1:]) * 0.5 * (P[:, :, :-1] + P[:, :, 1:]) * inv_dx2
    d_over_phi = D / phi

    frames = np.empty((3, *phi.shape), dtype=np.float64)
    div = np.empty_like(u)
    for step in range(1, 49):
        div.fill(0.0)
        fx = gx * (u[1:, :, :] - u[:-1, :, :])
        div[:-1, :, :] += fx
        div[1:, :, :] -= fx

        fy = gy * (u[:, 1:, :] - u[:, :-1, :])
        div[:, :-1, :] += fy
        div[:, 1:, :] -= fy

        fz = gz * (u[:, :, 1:] - u[:, :, :-1])
        div[:, :, :-1] += fz
        div[:, :, 1:] -= fz

        u = u + DT * (d_over_phi * div + R * u * (1.0 - u))
        if step == 32:
            frames[0] = u
        elif step == 40:
            frames[1] = u
        elif step == 48:
            frames[2] = u
    return frames


def _reflect_indices(n: int, radius: int) -> np.ndarray:
    """Half-sample reflection: -1 -> 0, n -> n-1."""
    idx = np.arange(-radius, n + radius, dtype=np.int64)
    mod = np.mod(idx, 2 * n)
    return np.where(mod >= n, 2 * n - 1 - mod, mod)


def separable_gaussian_reflect(vol: np.ndarray, width: float) -> np.ndarray:
    """Unit-sum separable Gaussian with radius floor(4*width+0.5) and half-sample reflection."""
    radius = int(math.floor(4.0 * width + 0.5))
    k = np.arange(-radius, radius + 1, dtype=np.float64)
    ker = np.exp(-0.5 * (k / width) ** 2)
    ker /= ker.sum()

    out = vol.astype(np.float64, copy=True)
    for axis in range(3):
        n = out.shape[axis]
        ref = _reflect_indices(n, radius)
        padded = np.take(out, ref, axis=axis)
        acc = np.zeros_like(out)
        for m, w in enumerate(ker):
            sl = [slice(None)] * 3
            sl[axis] = slice(m, m + n)
            acc += w * padded[tuple(sl)]
        out = acc
    return out


def make_noise_component(
    rng: np.random.Generator,
    shape: Tuple[int, int, int],
    target_std: float,
    corr_frac: float,
    width: float,
    dist: str = "normal",
    df: float = 4.5,
) -> np.ndarray:
    """Exact mixed white/correlated noise generator from CONTRACT.md."""
    if dist == "normal":
        w1 = rng.standard_normal(shape)
        w2 = rng.standard_normal(shape)
    elif dist == "student_t":
        w1 = rng.standard_t(df, size=shape)
        w2 = rng.standard_t(df, size=shape)
    else:
        raise ValueError(f"Unknown noise distribution: {dist}")

    w2_s = separable_gaussian_reflect(w2, width)
    w1 = w1 / np.std(w1)
    w2_s = w2_s / np.std(w2_s)
    comb = math.sqrt(1.0 - corr_frac) * w1 + math.sqrt(corr_frac) * w2_s
    comb = comb * (target_std / np.std(comb))
    return comb


def scanner_blur(vol: np.ndarray, sigma: float) -> np.ndarray:
    """Zero-padded separable Gaussian blur with radius floor(3*sigma+0.5), unit-sum before truncation."""
    radius = int(math.floor(3.0 * sigma + 0.5))
    k = np.arange(-radius, radius + 1, dtype=np.float64)
    ker = np.exp(-0.5 * (k / sigma) ** 2)
    ker /= ker.sum()

    out = vol.astype(np.float64, copy=True)
    for axis in range(3):
        n = out.shape[axis]
        pad_width = [(0, 0)] * 3
        pad_width[axis] = (radius, radius)
        padded = np.pad(out, pad_width, mode="constant", constant_values=0.0)
        acc = np.zeros_like(out)
        for m, w in enumerate(ker):
            sl = [slice(None)] * 3
            sl[axis] = slice(m, m + n)
            acc += w * padded[tuple(sl)]
        out = acc
    return out


def trilinear_shift(vol: np.ndarray, delta: np.ndarray) -> np.ndarray:
    """Trilinear sampling at (output_index - delta) with zero exterior samples."""
    shape = vol.shape
    out = np.zeros(shape, dtype=np.float64)

    base = []
    weights = []
    for axis in range(3):
        shift = -float(delta[axis])
        i0 = int(math.floor(shift))
        f = shift - i0
        base.append(i0)
        weights.append((1.0 - f, f))

    for ox in (0, 1):
        wx = weights[0][ox]
        if wx == 0.0:
            continue
        sx0 = base[0] + ox
        x_src_start = max(0, sx0)
        x_src_end = min(shape[0], shape[0] + sx0)
        if x_src_start >= x_src_end:
            continue
        x_dst_start = x_src_start - sx0
        x_dst_end = x_src_end - sx0

        for oy in (0, 1):
            wy = weights[1][oy]
            if wy == 0.0:
                continue
            sy0 = base[1] + oy
            y_src_start = max(0, sy0)
            y_src_end = min(shape[1], shape[1] + sy0)
            if y_src_start >= y_src_end:
                continue
            y_dst_start = y_src_start - sy0
            y_dst_end = y_src_end - sy0

            for oz in (0, 1):
                wz = weights[2][oz]
                if wz == 0.0:
                    continue
                sz0 = base[2] + oz
                z_src_start = max(0, sz0)
                z_src_end = min(shape[2], shape[2] + sz0)
                if z_src_start >= z_src_end:
                    continue
                z_dst_start = z_src_start - sz0
                z_dst_end = z_src_end - sz0

                out[x_dst_start:x_dst_end, y_dst_start:y_dst_end, z_dst_start:z_dst_end] += (
                    (wx * wy * wz)
                    * vol[x_src_start:x_src_end, y_src_start:y_src_end, z_src_start:z_src_end]
                )
    return out


def nearest_voxel_index(c_mm: np.ndarray, shape: Tuple[int, int, int] = SHAPE) -> Tuple[int, int, int]:
    idx = np.rint(c_mm / VOXEL_MM + (np.array(shape, dtype=np.float64) - 1.0) / 2.0).astype(int)
    idx = np.clip(idx, 0, np.array(shape) - 1)
    return int(idx[0]), int(idx[1]), int(idx[2])


@dataclass
class HiddenSubject:
    subject_id: str
    group_idx: int
    group_name: str
    phi: np.ndarray
    P: np.ndarray
    flair: np.ndarray
    core: np.ndarray
    pet: np.ndarray
    valid: np.ndarray
    sigma: float
    theta_true: np.ndarray
    frames_true: np.ndarray


GROUP_SPECS: List[Dict] = [
    {
        "name": "G01_baseline_smooth",
        "P_mean": (0.54, 0.68),
        "P_std": (0.06, 0.14),
        "P_abrupt": False,
        "cavity": "mild",
        "D_range": (7.5, 15.5),
        "R_range": (9.2, 12.6),
        "c_radius": (0.5, 6.5),
        "alpha_range": (0.05, 0.35),
        "p_range": (1.5, 4.5),
        "sigma_range": (0.52, 0.72),
        "shift_range": (0.05, 0.25),
        "grad_range": (0.002, 0.007),
        "bg_range": (0.03, 0.08),
        "struct_s": (0.042, 0.058),
        "struct_dist": "normal",
        "flip_p": (0.0, 0.002),
        "dropout": "mild_voxel",
    },
    {
        "name": "G02_severe_necrotic_void",
        "P_mean": (0.50, 0.72),
        "P_std": (0.07, 0.18),
        "P_abrupt": False,
        "cavity": "mild",
        "D_range": (7.0, 16.5),
        "R_range": (9.0, 13.0),
        "c_radius": (1.0, 7.5),
        "alpha_range": (0.76, 0.94),
        "p_range": (1.05, 2.3),
        "sigma_range": (0.50, 0.80),
        "shift_range": (0.10, 0.40),
        "grad_range": (0.003, 0.011),
        "bg_range": (0.03, 0.10),
        "struct_s": (0.045, 0.070),
        "struct_dist": "normal",
        "flip_p": (0.001, 0.004),
        "dropout": "mild_voxel",
    },
    {
        "name": "G03_steep_nonlinear_saturation",
        "P_mean": (0.50, 0.72),
        "P_std": (0.06, 0.20),
        "P_abrupt": False,
        "cavity": "mild",
        "D_range": (7.0, 16.5),
        "R_range": (9.0, 13.0),
        "c_radius": (1.0, 7.5),
        "alpha_range": (0.65, 0.95),
        "p_range": (4.5, 8.0),
        "sigma_range": (0.50, 0.85),
        "shift_range": (0.10, 0.42),
        "grad_range": (0.004, 0.012),
        "bg_range": (0.04, 0.12),
        "struct_s": (0.045, 0.072),
        "struct_dist": "normal",
        "flip_p": (0.001, 0.004),
        "dropout": "mild_voxel",
    },
    {
        "name": "G04_large_scanner_shift",
        "P_mean": (0.50, 0.72),
        "P_std": (0.07, 0.18),
        "P_abrupt": False,
        "cavity": "mild",
        "D_range": (7.0, 16.5),
        "R_range": (9.0, 13.0),
        "c_radius": (1.0, 7.5),
        "alpha_range": (0.20, 0.65),
        "p_range": (1.5, 5.5),
        "sigma_range": (0.50, 0.82),
        "shift_range": (0.48, 0.76),
        "grad_range": (0.003, 0.011),
        "bg_range": (0.03, 0.11),
        "struct_s": (0.045, 0.070),
        "struct_dist": "normal",
        "flip_p": (0.001, 0.004),
        "dropout": "mild_voxel",
    },
    {
        "name": "G05_high_blur_gain_bg",
        "P_mean": (0.50, 0.72),
        "P_std": (0.07, 0.18),
        "P_abrupt": False,
        "cavity": "mild",
        "D_range": (7.0, 16.5),
        "R_range": (9.0, 13.0),
        "c_radius": (1.0, 7.5),
        "alpha_range": (0.15, 0.60),
        "p_range": (1.8, 6.0),
        "sigma_range": (0.86, 1.05),
        "shift_range": (0.15, 0.45),
        "grad_range": (0.012, 0.0178),
        "bg_range": (0.10, 0.165),
        "struct_s": (0.045, 0.068),
        "struct_dist": "normal",
        "flip_p": (0.001, 0.004),
        "dropout": "mild_voxel",
    },
    {
        "name": "G06_heavy_tail_struct_noise",
        "P_mean": (0.50, 0.72),
        "P_std": (0.07, 0.19),
        "P_abrupt": False,
        "cavity": "mild",
        "D_range": (7.0, 16.5),
        "R_range": (9.0, 13.0),
        "c_radius": (1.0, 7.5),
        "alpha_range": (0.15, 0.65),
        "p_range": (1.5, 5.5),
        "sigma_range": (0.50, 0.82),
        "shift_range": (0.10, 0.42),
        "grad_range": (0.003, 0.011),
        "bg_range": (0.03, 0.11),
        "struct_s": (0.072, 0.089),
        "struct_dist": "student_t",
        "flip_p": (0.004, 0.006),
        "dropout": "mild_voxel",
    },
    {
        "name": "G07_plane_and_voxel_missingness",
        "P_mean": (0.50, 0.72),
        "P_std": (0.07, 0.19),
        "P_abrupt": False,
        "cavity": "mild",
        "D_range": (7.0, 16.5),
        "R_range": (9.0, 13.0),
        "c_radius": (1.0, 7.5),
        "alpha_range": (0.15, 0.65),
        "p_range": (1.5, 5.5),
        "sigma_range": (0.50, 0.82),
        "shift_range": (0.12, 0.45),
        "grad_range": (0.003, 0.012),
        "bg_range": (0.03, 0.11),
        "struct_s": (0.048, 0.074),
        "struct_dist": "normal",
        "flip_p": (0.001, 0.004),
        "dropout": "heavy_planes",
    },
    {
        "name": "G08_cavity_barrier_asymmetry",
        "P_mean": (0.50, 0.72),
        "P_std": (0.08, 0.21),
        "P_abrupt": False,
        "cavity": "strong_adjacent",
        "D_range": (7.5, 17.0),
        "R_range": (9.0, 13.0),
        "c_radius": (1.5, 8.0),
        "alpha_range": (0.20, 0.70),
        "p_range": (1.5, 5.5),
        "sigma_range": (0.50, 0.85),
        "shift_range": (0.15, 0.48),
        "grad_range": (0.003, 0.012),
        "bg_range": (0.03, 0.11),
        "struct_s": (0.048, 0.074),
        "struct_dist": "normal",
        "flip_p": (0.001, 0.004),
        "dropout": "mild_voxel",
    },
    {
        "name": "G09_abrupt_wm_gm_interface",
        "P_mean": (0.49, 0.73),
        "P_std": (0.20, 0.305),
        "P_abrupt": True,
        "cavity": "mild",
        "D_range": (7.0, 17.0),
        "R_range": (9.0, 13.2),
        "c_radius": (1.0, 7.5),
        "alpha_range": (0.15, 0.65),
        "p_range": (1.5, 5.5),
        "sigma_range": (0.50, 0.85),
        "shift_range": (0.12, 0.45),
        "grad_range": (0.003, 0.012),
        "bg_range": (0.03, 0.11),
        "struct_s": (0.048, 0.075),
        "struct_dist": "normal",
        "flip_p": (0.001, 0.004),
        "dropout": "mild_voxel",
    },
    {
        "name": "G10_extreme_spread_balance",
        "P_mean": (0.50, 0.72),
        "P_std": (0.07, 0.20),
        "P_abrupt": False,
        "cavity": "mild",
        "D_range": (5.2, 18.8),
        "R_range": (8.2, 13.8),
        "extreme_dr": True,
        "c_radius": (1.0, 7.0),
        "alpha_range": (0.15, 0.65),
        "p_range": (1.5, 5.5),
        "sigma_range": (0.50, 0.85),
        "shift_range": (0.12, 0.45),
        "grad_range": (0.003, 0.012),
        "bg_range": (0.03, 0.11),
        "struct_s": (0.046, 0.072),
        "struct_dist": "normal",
        "flip_p": (0.001, 0.004),
        "dropout": "mild_voxel",
    },
    {
        "name": "G11_low_high_P_and_peripheral",
        "P_mean": (0.33, 0.80),
        "P_extreme_split": True,
        "P_std": (0.05, 0.22),
        "P_abrupt": True,
        "cavity": "mild",
        "D_range": (7.0, 17.0),
        "R_range": (9.0, 13.2),
        "c_radius": (5.5, 11.2),
        "alpha_range": (0.15, 0.65),
        "p_range": (1.5, 5.5),
        "sigma_range": (0.50, 0.85),
        "shift_range": (0.12, 0.45),
        "grad_range": (0.003, 0.012),
        "bg_range": (0.03, 0.11),
        "struct_s": (0.048, 0.074),
        "struct_dist": "normal",
        "flip_p": (0.001, 0.004),
        "dropout": "mild_voxel",
    },
    {
        "name": "G12_combined_multi_artifact",
        "P_mean": (0.49, 0.73),
        "P_std": (0.14, 0.27),
        "P_abrupt": True,
        "cavity": "strong_adjacent",
        "D_range": (6.5, 17.5),
        "R_range": (8.8, 13.4),
        "c_radius": (1.5, 8.0),
        "alpha_range": (0.45, 0.88),
        "p_range": (1.5, 6.5),
        "sigma_range": (0.68, 0.98),
        "shift_range": (0.30, 0.70),
        "grad_range": (0.008, 0.016),
        "bg_range": (0.06, 0.14),
        "struct_s": (0.058, 0.084),
        "struct_dist": "student_t",
        "flip_p": (0.002, 0.0055),
        "dropout": "moderate_planes",
    },
]


def _make_anatomy(
    rng: np.random.Generator,
    spec: Dict,
    sub_idx: int,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Generate (phi, P, c_mm) strictly satisfying CONTRACT.md anatomy constraints."""
    x = XYZ_GRID[..., 0]
    y = XYZ_GRID[..., 1]
    z = XYZ_GRID[..., 2]

    # Sample source center c_mm within [-11.5, 11.5]^3
    r_lo, r_hi = spec["c_radius"]
    for _ in range(50):
        vec = rng.standard_normal(3)
        vec /= np.linalg.norm(vec) + 1e-12
        rad = rng.uniform(r_lo, r_hi)
        c = vec * rad
        if np.all(np.abs(c) <= 11.5):
            break
    else:
        c = np.clip(c, -11.5, 11.5)

    # Diffuse ellipsoidal tissue envelope shifted gently
    center_e = rng.uniform(-2.0, 2.0, size=3)
    # Ensure envelope covers source well
    center_e = 0.65 * center_e + 0.35 * np.clip(c, -5.0, 5.0)
    ax = rng.uniform(16.5, 22.0)
    ay = rng.uniform(16.5, 22.0)
    az = rng.uniform(14.5, 19.0)
    r_ell = np.sqrt(((x - center_e[0]) / ax) ** 2 + ((y - center_e[1]) / ay) ** 2 + ((z - center_e[2]) / az) ** 2)
    slope = rng.uniform(4.5, 9.0)
    phi = 0.005 + 0.995 * expit(-slope * (r_ell - 1.0))

    # Add 1-2 local depressions/barriers/cavities
    n_cav = 2 if spec["cavity"] == "strong_adjacent" else rng.integers(1, 3)
    for k in range(n_cav):
        if spec["cavity"] == "strong_adjacent" and k == 0:
            # Place prominent cavity 6.5-10.5 mm away from source c
            dvec = rng.standard_normal(3)
            dvec /= np.linalg.norm(dvec) + 1e-12
            dist_c = rng.uniform(6.8, 10.5)
            cav_c = c + dvec * dist_c
            cav_r = rng.uniform(3.2, 5.0)
            depth = rng.uniform(0.82, 0.98)
            power = 3.0
        else:
            cav_c = rng.uniform([-12.0, -12.0, -9.0], [12.0, 12.0, 9.0])
            if np.linalg.norm(cav_c - c) < 5.5:
                dvec = (cav_c - c)
                nrm = np.linalg.norm(dvec)
                dvec = np.array([1.0, 0.0, 0.0]) if nrm < 1e-6 else dvec / nrm
                cav_c = c + dvec * 7.5
            cav_r = rng.uniform(2.5, 4.8)
            depth = rng.uniform(0.45, 0.85)
            power = 2.0
        dcav = np.sqrt((x - cav_c[0]) ** 2 + (y - cav_c[1]) ** 2 + (z - cav_c[2]) ** 2)
        # Protect immediate neighborhood of c so phi(nearest_c) >= 0.82
        dc_src = np.sqrt((x - c[0]) ** 2 + (y - c[1]) ** 2 + (z - c[2]) ** 2)
        protect = np.clip((dc_src - 2.2) / 2.8, 0.0, 1.0)
        att = 1.0 - depth * protect * np.exp(-((dcav / cav_r) ** power))
        phi = np.clip(phi * att, 0.005, 1.0)

    T = phi >= 0.5
    # Build relative diffusivity P = 0.1 + 0.9 * white_fraction
    if spec.get("P_extreme_split", False):
        if sub_idx % 2 == 0:
            target_mean = rng.uniform(0.33, 0.45)
        else:
            target_mean = rng.uniform(0.75, 0.805)
    else:
        target_mean = rng.uniform(*spec["P_mean"])
    target_std = rng.uniform(*spec["P_std"])

    # Base smooth anatomical pattern (radial + low-freq Fourier)
    k1 = rng.uniform(0.08, 0.22, size=3)
    k2 = rng.uniform(0.08, 0.22, size=3)
    ph1 = rng.uniform(0.0, 2.0 * math.pi)
    ph2 = rng.uniform(0.0, 2.0 * math.pi)
    raw = (
        0.55 * np.sin(k1[0] * x + k1[1] * y + k1[2] * z + ph1)
        + 0.45 * np.cos(k2[0] * x - k2[1] * y + k2[2] * z + ph2)
        - 0.35 * r_ell
    )

    if spec["P_abrupt"]:
        # Sharp white-matter / grey-matter interface slab or plane
        nrm_vec = rng.standard_normal(3)
        nrm_vec /= np.linalg.norm(nrm_vec) + 1e-12
        offset = rng.uniform(-5.0, 5.0)
        signed = nrm_vec[0] * x + nrm_vec[1] * y + nrm_vec[2] * z - offset
        sharp = rng.uniform(1.8, 4.0)
        step_field = expit(sharp * signed)
        if rng.random() < 0.5:
            # Tract band
            band_w = rng.uniform(4.5, 9.0)
            step_field = expit(sharp * (band_w - np.abs(signed)))
        raw = 0.25 * raw + 2.2 * (step_field - 0.5)

    # Fit linear map a * raw + b inside T, then clip to [0.1, 1.0] and iterate lightly
    t_vals = raw[T]
    if t_vals.size > 0 and np.std(t_vals) > 1e-8:
        z_raw = (raw - np.mean(t_vals)) / np.std(t_vals)
        P = np.clip(target_mean + target_std * z_raw, 0.1, 1.0)
        # Small refinement for clipping bias
        for _ in range(4):
            cur_m = float(np.mean(P[T]))
            cur_s = float(np.std(P[T]))
            if cur_s < 1e-6:
                break
            P = np.clip(target_mean + (target_std / cur_s) * (P - cur_m), 0.1, 1.0)
    else:
        P = np.full(SHAPE, target_mean, dtype=np.float64)

    return phi, P, c


def validate_subject(subj: HiddenSubject) -> Tuple[bool, str]:
    """Strictly verify all CONTRACT.md measurement-domain conditions on one subject."""
    phi, P, pet, valid = subj.phi, subj.P, subj.pet, subj.valid
    theta = subj.theta_true
    T = phi >= 0.5
    t_frac = float(np.mean(T))
    if not (0.20 <= t_frac <= 0.65):
        return False, f"T fraction {t_frac:.3f} outside [0.20, 0.65]"
    if float(np.min(phi)) < 0.005 - 1e-12 or float(np.max(phi)) > 1.0 + 1e-12:
        return False, "phi out of [0.005, 1]"
    idx_c = nearest_voxel_index(theta[2:5], phi.shape)
    if float(phi[idx_c]) < 0.75:
        return False, f"phi(nearest c)={phi[idx_c]:.3f} < 0.75"
    if float(np.min(P)) < 0.1 - 1e-12 or float(np.max(P)) > 1.0 + 1e-12:
        return False, "P out of [0.1, 1]"
    p_mean = float(np.mean(P[T]))
    p_std = float(np.std(P[T]))
    if not (0.30 <= p_mean <= 0.82):
        return False, f"mean(P[T])={p_mean:.3f} outside [0.30, 0.82]"
    if not (0.025 <= p_std <= 0.32):
        return False, f"std(P[T])={p_std:.3f} outside [0.025, 0.32]"
    if np.any(theta < BOUNDS_LO) or np.any(theta > BOUNDS_HI):
        return False, "theta out of bounds"

    w1 = phi * subj.frames_true[1]
    if float(np.max(w1)) < 0.85:
        return False, f"max(w1)={np.max(w1):.3f} < 0.85"
    n_low = int(np.sum(T & (w1 > theta[5])))
    n_high = int(np.sum(T & (w1 > theta[6])))
    if n_low < 90 or n_high < 40:
        return False, f"mask support ({n_low}, {n_high}) below (90, 40)"
    if float(np.mean(valid)) < 0.70:
        return False, f"valid fraction {np.mean(valid):.3f} < 0.70"
    n_pos = int(np.sum(valid & (pet > 0.0)))
    if n_pos < 70:
        return False, f"valid positive PET count {n_pos} < 70"
    if float(np.min(pet)) < 0.0 or float(np.max(pet)) > 1.0:
        return False, "pet outside [0, 1]"
    if np.any(pet[~valid] != 0.0):
        return False, "invalid pet entry nonzero"
    if not (0.45 <= subj.sigma <= 1.05):
        return False, "sigma outside [0.45, 1.05]"
    return True, "ok"


def _sample_subject_from_spec(
    rng: np.random.Generator,
    group_idx: int,
    sub_idx: int,
    spec: Dict,
) -> HiddenSubject:
    for attempt in range(400):
        phi, P, c = _make_anatomy(rng, spec, sub_idx)

        if spec.get("extreme_dr", False):
            if sub_idx % 2 == 0:
                D = rng.uniform(5.2, 8.2)
                R = rng.uniform(11.8, 13.8)
            else:
                D = rng.uniform(15.2, 18.8)
                R = rng.uniform(8.2, 10.4)
        else:
            D = rng.uniform(*spec["D_range"])
            R = rng.uniform(*spec["R_range"])

        th1 = rng.uniform(0.22, 0.48)
        th2 = rng.uniform(max(0.52, th1 + 0.14), 0.78)
        theta = np.array([D, R, c[0], c[1], c[2], th1, th2], dtype=np.float64)

        frames = replay_pde(phi, P, theta)
        T = phi >= 0.5
        w1 = phi * frames[1]
        if float(np.max(w1)) < 0.85:
            continue
        if int(np.sum(T & (w1 > th1))) < 90 or int(np.sum(T & (w1 > th2))) < 40:
            continue

        # Structural observations
        s_struct = rng.uniform(*spec["struct_s"])
        f_corr = rng.uniform(0.40, 0.55)
        dist = spec["struct_dist"]
        eps_sh = make_noise_component(rng, SHAPE, 0.58 * s_struct, f_corr, 0.6, dist=dist, df=4.5)
        eps_1 = make_noise_component(rng, SHAPE, 0.81 * s_struct, f_corr, 0.6, dist=dist, df=4.5)
        eps_2 = make_noise_component(rng, SHAPE, 0.81 * s_struct, f_corr, 0.6, dist=dist, df=4.5)

        flair = T & ((w1 + eps_sh + eps_1) > th1)
        core = T & ((w1 + eps_sh + eps_2) > th2)

        p_flip = rng.uniform(*spec["flip_p"])
        if p_flip > 0.0:
            band1 = T & (np.abs(w1 - th1) < 0.25)
            band2 = T & (np.abs(w1 - th2) < 0.25)
            flips1 = band1 & (rng.random(SHAPE) < p_flip)
            flips2 = band2 & (rng.random(SHAPE) < p_flip)
            flair = np.logical_xor(flair, flips1)
            core = np.logical_xor(core, flips2)

        # Tracer channel
        alpha = rng.uniform(*spec["alpha_range"])
        p_exp = rng.uniform(*spec["p_range"])
        activity = w1 * (1.0 - alpha * (w1 ** p_exp))

        sigma = rng.uniform(*spec["sigma_range"])
        blurred = scanner_blur(activity, sigma)

        sh_lo, sh_hi = spec["shift_range"]
        delta = rng.choice([-1.0, 1.0], size=3) * rng.uniform(sh_lo, sh_hi, size=3)
        delta = np.clip(delta, -0.79, 0.79)
        shifted = trilinear_shift(blurred, delta)

        g0 = rng.uniform(0.80, 1.20)
        gdir = rng.standard_normal(3)
        gdir /= np.linalg.norm(gdir) + 1e-12
        gnorm = rng.uniform(*spec["grad_range"])
        grad = gdir * gnorm
        gain = g0 + np.tensordot(XYZ_GRID, grad, axes=([-1], [0]))

        bg = rng.uniform(*spec["bg_range"])
        pet_std = rng.uniform(0.010, 0.015)
        pet_noise = make_noise_component(rng, SHAPE, pet_std, 0.35, 0.55, dist="normal")
        pet_full = np.clip(shifted * gain - bg + pet_noise, 0.0, 1.0)

        # Missingness independent of uptake
        valid = np.ones(SHAPE, dtype=bool)
        mode = spec["dropout"]
        if mode == "mild_voxel":
            drop_rate = rng.uniform(0.02, 0.12)
            valid = rng.random(SHAPE) >= drop_rate
        elif mode == "moderate_planes":
            axis = int(rng.integers(0, 3))
            n_planes = int(rng.integers(1, 3))
            planes = rng.choice(SHAPE[axis], size=n_planes, replace=False)
            for pl in planes:
                sl = [slice(None)] * 3
                sl[axis] = int(pl)
                valid[tuple(sl)] = False
            valid &= rng.random(SHAPE) >= rng.uniform(0.03, 0.10)
        elif mode == "heavy_planes":
            axis = int(rng.integers(0, 3))
            n_planes = int(rng.integers(2, 4))
            planes = rng.choice(SHAPE[axis], size=n_planes, replace=False)
            for pl in planes:
                sl = [slice(None)] * 3
                sl[axis] = int(pl)
                valid[tuple(sl)] = False
            valid &= rng.random(SHAPE) >= rng.uniform(0.04, 0.10)

        pet = np.where(valid, pet_full, 0.0)

        subj = HiddenSubject(
            subject_id=f"G{group_idx + 1:02d}_S{sub_idx + 1:02d}",
            group_idx=group_idx,
            group_name=spec["name"],
            phi=phi,
            P=P,
            flair=flair,
            core=core,
            pet=pet,
            valid=valid,
            sigma=float(sigma),
            theta_true=theta,
            frames_true=frames,
        )
        ok, _ = validate_subject(subj)
        if ok:
            return subj

    raise RuntimeError(f"Failed to sample valid subject for {spec['name']} #{sub_idx}")


def generate_hidden_cohort(master_seed: int = 2027010917) -> List[HiddenSubject]:
    """Generate all 12 groups x 24 subjects = 288 independent hidden subjects."""
    subjects: List[HiddenSubject] = []
    for g_idx, spec in enumerate(GROUP_SPECS):
        rng = np.random.default_rng(master_seed + 1009 * (g_idx + 1))
        for s_idx in range(SUBJECTS_PER_GROUP):
            subjects.append(_sample_subject_from_spec(rng, g_idx, s_idx, spec))

    # Enforce cohort-level CONTRACT.md constraint: >= 75% have mean(P[T]) in [0.48, 0.74]
    in_band = 0
    for subj in subjects:
        pm = float(np.mean(subj.P[subj.phi >= 0.5]))
        if 0.48 <= pm <= 0.74:
            in_band += 1
    frac = in_band / len(subjects)
    if frac < 0.75:
        raise RuntimeError(f"Cohort mean(P[T]) in [0.48,0.74] fraction {frac:.3f} < 0.75")
    return subjects


def generate_probe_subject(seed: int = 99887766) -> HiddenSubject:
    """Isolated strictly-interior probe subject for hook perturbation & replay checks."""
    rng = np.random.default_rng(seed)
    x, y, z = XYZ_GRID[..., 0], XYZ_GRID[..., 1], XYZ_GRID[..., 2]
    r_ell = np.sqrt((x / 19.0) ** 2 + (y / 19.0) ** 2 + (z / 16.5) ** 2)
    phi = np.clip(0.005 + 0.995 * expit(-6.0 * (r_ell - 1.0)), 0.005, 1.0)
    P = np.clip(0.60 + 0.12 * np.sin(0.14 * x) * np.cos(0.14 * y), 0.1, 1.0)

    # Strictly interior parameters with distinct D, R in [8, 14] so swapping stays in bounds
    theta = np.array([12.4, 9.6, 1.2, -1.5, 0.8, 0.33, 0.63], dtype=np.float64)
    frames = replay_pde(phi, P, theta)
    T = phi >= 0.5
    w1 = phi * frames[1]

    eps_sh = make_noise_component(rng, SHAPE, 0.58 * 0.05, 0.45, 0.6, dist="normal")
    eps_1 = make_noise_component(rng, SHAPE, 0.81 * 0.05, 0.45, 0.6, dist="normal")
    eps_2 = make_noise_component(rng, SHAPE, 0.81 * 0.05, 0.45, 0.6, dist="normal")
    flair = T & ((w1 + eps_sh + eps_1) > theta[5])
    core = T & ((w1 + eps_sh + eps_2) > theta[6])

    sigma = 0.65
    activity = w1 * (1.0 - 0.35 * (w1 ** 2.5))
    blurred = scanner_blur(activity, sigma)
    shifted = trilinear_shift(blurred, np.array([0.22, -0.18, 0.15]))
    gain = 1.02 + 0.005 * x - 0.004 * y + 0.003 * z
    pet_noise = make_noise_component(rng, SHAPE, 0.012, 0.35, 0.55, dist="normal")
    pet_full = np.clip(shifted * gain - 0.05 + pet_noise, 0.0, 1.0)
    valid = rng.random(SHAPE) >= 0.05
    pet = np.where(valid, pet_full, 0.0)

    subj = HiddenSubject(
        subject_id="PROBE_INTERIOR",
        group_idx=-1,
        group_name="probe",
        phi=phi,
        P=P,
        flair=flair,
        core=core,
        pet=pet,
        valid=valid,
        sigma=sigma,
        theta_true=theta,
        frames_true=frames,
    )
    ok, msg = validate_subject(subj)
    if not ok:
        raise RuntimeError(f"Probe subject invalid: {msg}")
    return subj
