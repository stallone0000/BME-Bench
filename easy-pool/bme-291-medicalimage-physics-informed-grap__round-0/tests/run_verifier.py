"""Independent blind hidden verifier for peak-systolic 3D carotid reconstruction."""
import hashlib
import io
import json
import os
import resource
import sys
import time
import traceback
from contextlib import redirect_stdout
from types import SimpleNamespace

import numpy as np
from scipy.spatial import cKDTree

RHO = 1060.0
MU = 0.004
MAX_MEM_KIB = 3 * 1024 * 1024  # 3 GiB
MAX_WALL_SEC = 580.0
CASES_PER_REGIME = 32

# Exact limits from CONTRACT.md
CONTRACT_LIMITS = {
    "R01": (0.034094, 0.027733, 0.043748, 0.008812, 0.016592),
    "R02": (0.032390, 0.028429, 0.045002, 0.008996, 0.015230),
    "R03": (0.036339, 0.030082, 0.048188, 0.009837, 0.018384),
    "R04": (0.037412, 0.031256, 0.048656, 0.009891, 0.018045),
    "R05": (0.034297, 0.027614, 0.044459, 0.009203, 0.016738),
    "R06": (0.051263, 0.041234, 0.067468, 0.012249, 0.021963),
    "R07": (0.036243, 0.029785, 0.047887, 0.009564, 0.016796),
    "R08": (0.037112, 0.030087, 0.047800, 0.009603, 0.017698),
    "R09": (0.039262, 0.031406, 0.050315, 0.009932, 0.018362),
    "R10": (0.038159, 0.031501, 0.051353, 0.009997, 0.017977),
    "R11": (0.037180, 0.031179, 0.049960, 0.009724, 0.017200),
    "R12": (0.040879, 0.034201, 0.056148, 0.011035, 0.019076),
    "Pooled": (0.036966, 0.030452, 0.048866, 0.009663, 0.017405),
}

METRIC_NAMES = ("Field", "Secondary", "Wall", "Continuity", "Momentum")

# 12 distinct adversarial carotid clinical/physical regimes
REGIME_CFGS = {
    "R01": dict(
        label="nominal_carotid_dual_venc",
        geom_scale=1.0, profile_scale=1.0, secondary_scale=1.0, bg_scale=1.0,
        wall_atten=0.22, sigma_base=0.036, venc=0.45,
        p_out_static=0.08, p_out0=0.05, p_out1=0.05,
        miss0_rand=0.12, miss1_rand=0.58, n_gaps=1, gap_radius=0.0020,
    ),
    "R02": dict(
        label="low_noise_moderate_wall_atten",
        geom_scale=0.8, profile_scale=0.9, secondary_scale=0.9, bg_scale=0.8,
        wall_atten=0.26, sigma_base=0.034, venc=0.50,
        p_out_static=0.06, p_out0=0.04, p_out1=0.04,
        miss0_rand=0.10, miss1_rand=0.54, n_gaps=1, gap_radius=0.0018,
    ),
    "R03": dict(
        label="strong_curvature_bulb_taper",
        geom_scale=1.4, profile_scale=1.1, secondary_scale=1.1, bg_scale=1.0,
        wall_atten=0.25, sigma_base=0.038, venc=0.45,
        p_out_static=0.08, p_out0=0.05, p_out1=0.05,
        miss0_rand=0.13, miss1_rand=0.60, n_gaps=2, gap_radius=0.0022,
    ),
    "R04": dict(
        label="blunt_asymmetric_shifting_jet",
        geom_scale=1.1, profile_scale=1.4, secondary_scale=1.1, bg_scale=1.0,
        wall_atten=0.25, sigma_base=0.039, venc=0.45,
        p_out_static=0.08, p_out0=0.05, p_out1=0.05,
        miss0_rand=0.13, miss1_rand=0.60, n_gaps=2, gap_radius=0.0022,
    ),
    "R05": dict(
        label="strong_quadratic_bg_static_outliers",
        geom_scale=1.0, profile_scale=1.0, secondary_scale=1.0, bg_scale=1.8,
        wall_atten=0.22, sigma_base=0.036, venc=0.42,
        p_out_static=0.20, p_out0=0.05, p_out1=0.06,
        miss0_rand=0.12, miss1_rand=0.58, n_gaps=1, gap_radius=0.0020,
    ),
    "R06": dict(
        label="severe_low_snr_atten_large_gaps",
        geom_scale=1.2, profile_scale=1.2, secondary_scale=1.2, bg_scale=1.3,
        wall_atten=0.40, sigma_base=0.046, venc=0.45,
        p_out_static=0.12, p_out0=0.08, p_out1=0.08,
        miss0_rand=0.18, miss1_rand=0.65, n_gaps=3, gap_radius=0.0023,
    ),
    "R07": dict(
        label="strong_secondary_dean_swirl",
        geom_scale=1.1, profile_scale=1.1, secondary_scale=1.6, bg_scale=1.0,
        wall_atten=0.25, sigma_base=0.038, venc=0.45,
        p_out_static=0.08, p_out0=0.05, p_out1=0.05,
        miss0_rand=0.13, miss1_rand=0.60, n_gaps=2, gap_radius=0.0022,
    ),
    "R08": dict(
        label="low_venc_multi_wrap_aliasing",
        geom_scale=1.0, profile_scale=1.1, secondary_scale=1.1, bg_scale=1.2,
        wall_atten=0.25, sigma_base=0.038, venc=0.36,
        p_out_static=0.10, p_out0=0.06, p_out1=0.06,
        miss0_rand=0.13, miss1_rand=0.60, n_gaps=2, gap_radius=0.0022,
    ),
    "R09": dict(
        label="sparse_ch1_contiguous_dropout",
        geom_scale=1.0, profile_scale=1.1, secondary_scale=1.1, bg_scale=1.0,
        wall_atten=0.26, sigma_base=0.039, venc=0.45,
        p_out_static=0.08, p_out0=0.05, p_out1=0.06,
        miss0_rand=0.16, miss1_rand=0.68, n_gaps=3, gap_radius=0.0024,
    ),
    "R10": dict(
        label="severe_near_wall_signal_loss",
        geom_scale=1.0, profile_scale=1.1, secondary_scale=1.1, bg_scale=1.0,
        wall_atten=0.45, sigma_base=0.037, venc=0.44,
        p_out_static=0.08, p_out0=0.05, p_out1=0.05,
        miss0_rand=0.13, miss1_rand=0.60, n_gaps=2, gap_radius=0.0022,
    ),
    "R11": dict(
        label="heavy_gross_vector_outliers",
        geom_scale=1.0, profile_scale=1.1, secondary_scale=1.1, bg_scale=1.1,
        wall_atten=0.26, sigma_base=0.038, venc=0.44,
        p_out_static=0.15, p_out0=0.14, p_out1=0.14,
        miss0_rand=0.13, miss1_rand=0.60, n_gaps=2, gap_radius=0.0022,
    ),
    "R12": dict(
        label="combined_multi_stressor",
        geom_scale=1.3, profile_scale=1.3, secondary_scale=1.3, bg_scale=1.4,
        wall_atten=0.36, sigma_base=0.038, venc=0.40,
        p_out_static=0.15, p_out0=0.10, p_out1=0.10,
        miss0_rand=0.16, miss1_rand=0.64, n_gaps=3, gap_radius=0.0022,
    ),
}


def make_disk_template():
    """84-point cross section: 60 equal-area interior (rings 4,8,12,16,20) + 24 wall."""
    rings = [4, 8, 12, 16, 20]
    n_int = sum(rings)
    uv_list, wall_list, area_frac_list = [], [], []
    cum = 0
    for idx, m in enumerate(rings):
        b0 = np.sqrt(cum / n_int)
        cum += m
        b1 = np.sqrt(cum / n_int)
        r = np.sqrt(0.5 * (b0 * b0 + b1 * b1))
        phase = (idx % 2) * (np.pi / m)
        ang = np.arange(m) * (2.0 * np.pi / m) + phase
        for a in ang:
            uv_list.append([r * np.cos(a), r * np.sin(a)])
            wall_list.append(False)
            area_frac_list.append(1.0 / n_int)
    for a in np.arange(24) * (2.0 * np.pi / 24.0):
        uv_list.append([np.cos(a), np.sin(a)])
        wall_list.append(True)
        area_frac_list.append(0.0)
    return (
        np.array(uv_list, dtype=np.float64),
        np.array(wall_list, dtype=bool),
        np.array(area_frac_list, dtype=np.float64),
    )


DISK_UV, DISK_WALL, DISK_AREA_FRAC = make_disk_template()


def wrap_venc(x, venc):
    w = np.mod(x + venc, 2.0 * venc) - venc
    return np.where(w >= venc, -venc, w)


def random_rotation(rng):
    A = rng.normal(size=(3, 3))
    Q, R = np.linalg.qr(A)
    Q = Q @ np.diag(np.sign(np.diag(R)))
    if np.linalg.det(Q) < 0:
        Q[:, 0] = -Q[:, 0]
    return Q


def eval_W_and_div(u, v, c_vec):
    r2 = u * u + v * v
    omr2 = 1.0 - r2
    omr2_2 = omr2 * omr2
    c0, c1, c2, c3, c4, c5, c6, c7, c8, c9 = c_vec
    gx = c0 * u + c1 * r2 * u + c2 + c4 * u + c5 * v + c8 * r2
    gy = c0 * v + c1 * r2 * v + c3 + c6 * u + c7 * v + c9 * r2
    dgx_du = c0 + c1 * (3.0 * u * u + v * v) + c4 + 2.0 * c8 * u
    dgy_dv = c0 + c1 * (u * u + 3.0 * v * v) + c7 + 2.0 * c9 * v
    div_g = dgx_du + dgy_dv
    Wx = omr2_2 * gx
    Wy = omr2_2 * gy
    div_W = omr2_2 * div_g - 4.0 * omr2 * (u * gx + v * gy)
    return Wx, Wy, div_W


def eval_curl_psi(u, v, p_vec):
    r2 = u * u + v * v
    omr2 = 1.0 - r2
    omr2_2 = omr2 * omr2
    p0, p1, p2, p3, p4, p5 = p_vec
    h = p0 + p1 * u + p2 * v + p3 * (u * u - v * v) + p4 * (2.0 * u * v) + p5 * r2
    dh_du = p1 + 2.0 * p3 * u + 2.0 * p4 * v + 2.0 * p5 * u
    dh_dv = p2 - 2.0 * p3 * v + 2.0 * p4 * u + 2.0 * p5 * v
    dpsi_du = -4.0 * omr2 * u * h + omr2_2 * dh_du
    dpsi_dv = -4.0 * omr2 * v * h + omr2_2 * dh_dv
    return dpsi_dv, -dpsi_du


def _compute_rad_zero_ratio():
    u, v = DISK_UV[:, 0], DISK_UV[:, 1]
    _, _, d0 = eval_W_and_div(u, v, [1, 0, 0, 0, 0, 0, 0, 0, 0, 0])
    _, _, d1 = eval_W_and_div(u, v, [0, 1, 0, 0, 0, 0, 0, 0, 0, 0])
    return float(-np.sum(DISK_AREA_FRAC * d0) / np.sum(DISK_AREA_FRAC * d1))


RAD_ALPHA = _compute_rad_zero_ratio()


def generate_case(seed, cfg):
    rng = np.random.default_rng(seed)
    K = 25
    z = (np.arange(K, dtype=np.float64) - 12.0) * 0.001
    L = 0.012
    s = z / L

    R0 = float(rng.uniform(0.0027, 0.0036))
    r_lin = float(rng.uniform(-0.14, 0.14) * cfg["geom_scale"])
    r_quad = float(rng.uniform(-0.08, 0.10) * cfg["geom_scale"])
    r_bulb = float(rng.uniform(-0.06, 0.10) * cfg["geom_scale"])
    s_bulb = float(rng.uniform(-0.4, 0.4))

    def radius_at(z_val):
        sv = z_val / L
        return R0 * (
            1.0 + r_lin * sv + r_quad * (sv * sv - 1.0 / 3.0)
            + r_bulb * np.exp(-2.5 * (sv - s_bulb) ** 2)
        )

    radius = radius_at(z)
    dr_dz = (R0 / L) * (
        r_lin + 2.0 * r_quad * s
        - 5.0 * (s - s_bulb) * r_bulb * np.exp(-2.5 * (s - s_bulb) ** 2)
    )

    cx_1, cy_1 = rng.normal(0.0, 0.0010 * cfg["geom_scale"], size=2)
    cx_2, cy_2 = rng.normal(0.0, 0.0008 * cfg["geom_scale"], size=2)
    cx_3, cy_3 = rng.normal(0.0, 0.0004 * cfg["geom_scale"], size=2)

    def center_at(z_val):
        sv = z_val / L
        return (
            cx_1 * sv + cx_2 * (sv * sv) + cx_3 * np.sin(np.pi * sv),
            cy_1 * sv + cy_2 * (sv * sv) + cy_3 * np.sin(np.pi * sv),
        )

    cx, cy = center_at(z)
    dcx_dz = (cx_1 + 2.0 * cx_2 * s + cx_3 * np.pi * np.cos(np.pi * s)) / L
    dcy_dz = (cy_1 + 2.0 * cy_2 * s + cy_3 * np.pi * np.cos(np.pi * s)) / L

    M_sec = len(DISK_UV)
    N = K * M_sec
    section = np.repeat(np.arange(K, dtype=np.int64), M_sec)
    uv = np.tile(DISK_UV, (K, 1))
    wall = np.tile(DISK_WALL, K)
    R_node = radius[section]
    area = np.tile(DISK_AREA_FRAC, K) * (np.pi * R_node * R_node)

    pos_local = np.empty((N, 3), dtype=np.float64)
    pos_local[:, 0] = cx[section] + R_node * uv[:, 0]
    pos_local[:, 1] = cy[section] + R_node * uv[:, 1]
    pos_local[:, 2] = z[section]

    slope = np.empty((N, 2), dtype=np.float64)
    slope[:, 0] = dcx_dz[section] + dr_dz[section] * uv[:, 0]
    slope[:, 1] = dcy_dz[section] + dr_dz[section] * uv[:, 1]

    n_local = np.zeros((N, 3), dtype=np.float64)
    a_dot_slope = uv[wall, 0] * slope[wall, 0] + uv[wall, 1] * slope[wall, 1]
    n_raw = np.column_stack([uv[wall, 0], uv[wall, 1], -a_dot_slope])
    n_local[wall] = n_raw / np.linalg.norm(n_raw, axis=1, keepdims=True)

    axes = random_rotation(rng)
    origin = rng.uniform(-0.06, 0.06, size=3)
    pos = origin[None, :] + pos_local @ axes.T
    normal = np.zeros((N, 3), dtype=np.float64)
    normal[wall] = n_local[wall] @ axes.T

    U0 = float(rng.uniform(0.50, 0.78))
    Q = float(U0 * np.pi * R0 * R0)
    F0_scale = Q / np.pi

    p_blunt = float(rng.uniform(2.0, 3.8))
    r_d = np.sqrt(DISK_UV[:, 0] ** 2 + DISK_UV[:, 1] ** 2)
    base_prof = np.where(DISK_WALL, 0.0, 1.0 - r_d ** p_blunt)
    base_prof = base_prof / float(np.sum(DISK_AREA_FRAC * base_prof))

    B_z = np.column_stack([
        np.ones(K), s, s * s - 1.0 / 3.0,
        np.sin(0.5 * np.pi * s), np.cos(0.5 * np.pi * s), np.sin(np.pi * s),
    ])
    dB_dz = np.column_stack([
        np.zeros(K), np.ones(K) / L, 2.0 * s / L,
        (0.5 * np.pi / L) * np.cos(0.5 * np.pi * s),
        -(0.5 * np.pi / L) * np.sin(0.5 * np.pi * s),
        (np.pi / L) * np.cos(np.pi * s),
    ])

    prof_s = cfg["profile_scale"]
    sec_s = cfg["secondary_scale"]
    w_amp = np.array([0.07, 0.14, 0.14, 0.08, 0.08, 0.06, 0.06]) * prof_s * F0_scale
    z_decay = np.array([1.0, 0.55, 0.35, 0.40, 0.30, 0.20])
    W_coeff = rng.normal(0.0, 1.0, size=(6, 7)) * z_decay[:, None] * w_amp[None, :]
    W_z = B_z @ W_coeff
    dW_z = dB_dz @ W_coeff

    psi_amp = np.array([0.09, 0.15, 0.15, 0.08, 0.08, 0.06]) * sec_s * (U0 * R0)
    P_coeff = rng.normal(0.0, 1.0, size=(6, 6)) * z_decay[:, None] * psi_amp[None, :]
    P_z = B_z @ P_coeff

    u_local = np.zeros((N, 3), dtype=np.float64)
    for k in range(K):
        idx = slice(k * M_sec, (k + 1) * M_sec)
        uu = uv[idx, 0]
        vv = uv[idx, 1]
        wk = W_z[k]
        dwk = dW_z[k]
        c_vec = [wk[0], RAD_ALPHA * wk[0], wk[1], wk[2], wk[3], wk[4], wk[4], -wk[3], wk[5], wk[6]]
        dc_vec = [dwk[0], RAD_ALPHA * dwk[0], dwk[1], dwk[2], dwk[3], dwk[4], dwk[4], -dwk[3], dwk[5], dwk[6]]
        _, _, div_W = eval_W_and_div(uu, vv, c_vec)
        dWx, dWy, _ = eval_W_and_div(uu, vv, dc_vec)
        qx_psi, qy_psi = eval_curl_psi(uu, vv, P_z[k])

        F_k = F0_scale * base_prof - div_W
        uz_k = F_k / (radius[k] ** 2)
        qx_k = (dWx + qx_psi) / radius[k]
        qy_k = (dWy + qy_psi) / radius[k]

        u_local[idx, 0] = slope[idx, 0] * uz_k + qx_k
        u_local[idx, 1] = slope[idx, 1] * uz_k + qy_k
        u_local[idx, 2] = uz_k

    u_local[wall] = 0.0
    v_clean = u_local @ axes.T

    max_spd = float(np.max(np.linalg.norm(v_clean, axis=1)))
    if max_spd > 2.1:
        scale = 2.0 / max_spd
        v_clean *= scale
        Q *= scale

    perm = rng.permutation(N)
    pos = np.ascontiguousarray(pos[perm], dtype=np.float64)
    section = np.ascontiguousarray(section[perm], dtype=np.int64)
    uv = np.ascontiguousarray(uv[perm], dtype=np.float64)
    slope = np.ascontiguousarray(slope[perm], dtype=np.float64)
    area = np.ascontiguousarray(area[perm], dtype=np.float64)
    wall = np.ascontiguousarray(wall[perm], dtype=bool)
    normal = np.ascontiguousarray(normal[perm], dtype=np.float64)
    v_clean = np.ascontiguousarray(v_clean[perm], dtype=np.float64)

    nbrs = cKDTree(pos).query(pos, 14)[1][:, 1:]
    edge_index = np.ascontiguousarray(
        np.stack([
            np.repeat(np.arange(N, dtype=np.int64), 13),
            nbrs.astype(np.int64).ravel(),
        ]),
        dtype=np.int64,
    )

    def eval_bg(pts, coefs):
        x = (pts - origin[None, :]) / 0.015
        X = np.column_stack([
            np.ones(len(x)),
            x[:, 0], x[:, 1], x[:, 2],
            x[:, 0] ** 2, x[:, 1] ** 2, x[:, 2] ** 2,
            x[:, 0] * x[:, 1], x[:, 0] * x[:, 2], x[:, 1] * x[:, 2],
        ])
        return X @ coefs

    bg_s = cfg["bg_scale"]
    bg_coefs = np.zeros((10, 3), dtype=np.float64)
    bg_coefs[0] = rng.normal(0.0, 0.12 * bg_s, size=3)
    bg_coefs[1:4] = rng.normal(0.0, 0.08 * bg_s, size=(3, 3))
    bg_coefs[4:10] = rng.normal(0.0, 0.05 * bg_s, size=(6, 3))
    bg_lumen = eval_bg(pos, bg_coefs)

    # Stationary tissue strictly outside the curved/tapered vessel lumen
    M_stat = int(rng.integers(180, 300))
    stat_z = rng.uniform(-0.015, 0.015, size=M_stat)
    scx, scy = center_at(np.clip(stat_z, -L, L))
    srad = radius_at(np.clip(stat_z, -L, L))
    stat_r = srad * rng.uniform(1.45, 4.2, size=M_stat)
    stat_ang = rng.uniform(0.0, 2.0 * np.pi, size=M_stat)
    stat_local = np.column_stack([
        scx + stat_r * np.cos(stat_ang),
        scy + stat_r * np.sin(stat_ang),
        stat_z,
    ])
    static_pos = np.ascontiguousarray(origin[None, :] + stat_local @ axes.T, dtype=np.float64)
    bg_static = eval_bg(static_pos, bg_coefs)

    r_uv = np.linalg.norm(uv, axis=1)
    gain = np.ascontiguousarray(
        np.clip(1.0 - cfg["wall_atten"] * (r_uv ** 3) + rng.normal(0.0, 0.03, size=N), 0.30, 1.05),
        dtype=np.float64,
    )
    sigma = np.ascontiguousarray(
        cfg["sigma_base"] * (1.0 + 0.35 * (r_uv ** 2) + rng.uniform(-0.1, 0.1, size=N)),
        dtype=np.float64,
    )
    sigma_static = float(0.32 * np.median(sigma))

    static = bg_static + rng.normal(0.0, sigma_static, size=(M_stat, 3))
    n_stat_out = int(round(cfg["p_out_static"] * M_stat))
    if n_stat_out > 0:
        out_idx = rng.choice(M_stat, size=n_stat_out, replace=False)
        static[out_idx] += rng.normal(0.0, 0.55, size=(n_stat_out, 3))
    static = np.ascontiguousarray(static, dtype=np.float64)

    venc = float(cfg["venc"] * rng.uniform(0.92, 1.08))

    y0 = gain[:, None] * v_clean + bg_lumen + rng.normal(0.0, sigma[:, None], size=(N, 3))
    y1 = gain[:, None] * v_clean + bg_lumen + rng.normal(0.0, 2.1 * sigma[:, None], size=(N, 3))

    int_idx = np.flatnonzero(~wall)
    n_out0 = int(round(cfg["p_out0"] * len(int_idx)))
    if n_out0 > 0:
        o0 = rng.choice(int_idx, size=n_out0, replace=False)
        y0[o0] += rng.normal(0.0, 0.65, size=(n_out0, 3))
    n_out1 = int(round(cfg["p_out1"] * len(int_idx)))
    if n_out1 > 0:
        o1 = rng.choice(int_idx, size=n_out1, replace=False)
        y1[o1] += rng.normal(0.0, 0.85, size=(n_out1, 3))

    m0 = wrap_venc(y0, venc)
    m1 = y1.copy()

    miss0 = wall.copy()
    miss1 = wall.copy()
    miss0[int_idx] = rng.random(len(int_idx)) < cfg["miss0_rand"]
    miss1[int_idx] = rng.random(len(int_idx)) < cfg["miss1_rand"]

    for _ in range(cfg["n_gaps"]):
        center_i = int(rng.choice(int_idx))
        d = np.linalg.norm(pos - pos[center_i], axis=1)
        gap_rad = cfg["gap_radius"] * rng.uniform(0.85, 1.15)
        in_gap = d < gap_rad
        if rng.random() < 0.7:
            miss0 |= in_gap
        if rng.random() < 0.85:
            miss1 |= in_gap

    m0[miss0] = np.nan
    m1[miss1] = np.nan
    measure = np.ascontiguousarray(np.stack([m0, m1], axis=1), dtype=np.float64)

    data = SimpleNamespace(
        pos=pos,
        axes=np.ascontiguousarray(axes, dtype=np.float64),
        z=np.ascontiguousarray(z, dtype=np.float64),
        section=section,
        radius=np.ascontiguousarray(radius, dtype=np.float64),
        uv=uv,
        slope=slope,
        area=area,
        flux=float(Q),
        wall=wall,
        normal=normal,
        edge_index=edge_index,
        measure=measure,
        gain=gain,
        sigma=sigma,
        venc=float(venc),
        static_pos=static_pos,
        static=static,
    )
    # Mark every array strictly read-only per CONTRACT.md
    for attr_val in vars(data).values():
        if isinstance(attr_val, np.ndarray):
            attr_val.flags.writeable = False
    return data, v_clean


# --- Independent verifier diagnostics (never trusting candidate module) ---
def ref_jacobian(pos, edge_index, field):
    field_diff = field[edge_index[1]] - field[edge_index[0]]
    pos_diff = pos[edge_index[1]] - pos[edge_index[0]]
    pos_distance = np.maximum(np.linalg.norm(pos_diff, axis=-1, keepdims=True), 1e-16)
    vals = (field_diff / pos_distance)[:, :, None] * (pos_diff / pos_distance)[:, None, :]
    return vals.reshape(-1, 13, 3, 3).mean(axis=1)


def ref_laplacian(pos, edge_index, jacobian):
    jacobian_diff = jacobian[edge_index[1]] - jacobian[edge_index[0]]
    pos_diff = pos[edge_index[1]] - pos[edge_index[0]]
    pos_distance = np.maximum(np.linalg.norm(pos_diff, axis=-1, keepdims=True), 1e-16)
    vals = (jacobian_diff / pos_distance[:, :, None]) * (pos_diff / pos_distance)[:, None, :]
    return np.sum(vals.reshape(-1, 13, 3, 3).mean(axis=1), axis=-1)


def ref_diagnostics(data, field):
    jac = ref_jacobian(data.pos, data.edge_index, field)
    C = np.sum(jac.diagonal(axis1=1, axis2=2), axis=-1)
    lap = ref_laplacian(data.pos, data.edge_index, jac)
    M = RHO * (jac @ field[..., None]).squeeze(-1) - MU * lap
    n = data.normal[data.wall]
    n_unit = n / np.clip(np.linalg.norm(n, axis=-1, keepdims=True), 1e-16, None)
    jn = (jac[data.wall] @ n[..., None]).squeeze(-1)
    T = MU * (jn - np.sum(jn * n_unit, axis=-1, keepdims=True) * n_unit)
    return C, M, T


def diag_close(got, ref):
    return bool(np.all(np.abs(got - ref) <= 1e-8 + 1e-9 * np.abs(ref)))


def check_physical(data, u):
    spd = np.linalg.norm(u, axis=1)
    max_spd = float(np.max(spd))
    max_wall_spd = float(np.max(spd[data.wall]))
    u_loc = u @ data.axes
    max_flux_err = 0.0
    for k in range(len(data.z)):
        mask = data.section == k
        q_k = float(np.sum(data.area[mask] * u_loc[mask, 2]))
        err_k = abs(q_k / data.flux - 1.0)
        if err_k > max_flux_err:
            max_flux_err = err_k
    ok = (max_spd <= 2.5) and (max_wall_spd <= 1e-9) and (max_flux_err <= 1e-5)
    return ok, max_spd, max_wall_spd, max_flux_err


def eval_case_metrics(data, u, v_clean, diag_u):
    e = u - v_clean
    w = e @ data.axes
    R_i = data.radius[data.section]
    U_i = data.flux / (np.pi * R_i * R_i)
    C_u, M_u, T_u = diag_u
    C_v, M_v, T_v = ref_diagnostics(data, v_clean)
    field_err = float(np.linalg.norm(e) / np.linalg.norm(v_clean))
    sec_vec = w[:, :2] - data.slope * w[:, 2:3]
    sec_err = float(np.sqrt(np.mean(np.sum(sec_vec * sec_vec, axis=1) / (U_i * U_i))))
    R_w = R_i[data.wall]
    U_w = U_i[data.wall]
    wall_err = float(np.mean(np.linalg.norm(T_u - T_v, axis=1) * R_w / (MU * U_w)))
    cont_err = float(np.mean(np.abs(C_u - C_v) * R_i / U_i))
    mom_err = float(np.mean(np.linalg.norm(M_u - M_v, axis=1) * R_i / (RHO * U_i * U_i)))
    return [field_err, sec_err, wall_err, cont_err, mom_err]


def code_sig(fn):
    c = fn.__code__
    return hashlib.sha256(c.co_code + repr(c.co_consts).encode("utf-8")).hexdigest()


def expected_prefix_sigs():
    """Compile the immutable prefix code of main.py and transforms/fem.py to get ground-truth bytecode signatures."""
    ws = "/workspace"
    sigs = {}
    with open(os.path.join(ws, "transforms/fem.py"), "rb") as f:
        fem_prefix = f.read(1266).decode("utf-8")
    fem_ns = {}
    exec(compile(fem_prefix, "<fem_prefix>", "exec"), fem_ns)
    for name in ("scatter", "compute_jacobian", "compute_laplacian"):
        sigs[f"fem.{name}"] = code_sig(fem_ns[name])

    with open(os.path.join(ws, "main.py"), "rb") as f:
        main_prefix = f.read(1744).decode("utf-8")
    main_ns = {}
    # Provide dummy transforms.fem symbols from fem_ns via temporary sys.modules or exec directly
    exec(compile(main_prefix, "<main_prefix>", "exec"), main_ns)
    for name in (
        "estimate", "diagnostics", "compute_wss", "project_onto_plane",
        "compute_continuity_residual", "compute_momentum_residual",
    ):
        sigs[f"main.{name}"] = code_sig(main_ns[name])
    return sigs


def run_all(out_path):
    t_start = time.monotonic()
    checks = []
    families = {}
    cases_log = []

    def record_check(name, family, passed, detail=""):
        checks.append({"name": name, "family": family, "pass": bool(passed), "detail": detail})
        fam = families.setdefault(family, {"total": 0, "pass": 0, "fail": 0})
        fam["total"] += 1
        if passed:
            fam["pass"] += 1
        else:
            fam["fail"] += 1

    # 1. Import submission cleanly while capturing stdout
    buf = io.StringIO()
    try:
        with redirect_stdout(buf):
            import main as cand_main
            import transforms.fem as cand_fem
    except Exception as exc:
        record_check("import_modules", "interface", False, f"{type(exc).__name__}: {exc}")
        _write_out(out_path, checks, families, cases_log, time.monotonic() - t_start, {}, error=traceback.format_exc())
        return

    import_stdout = buf.getvalue()
    record_check("import_modules", "interface", True, "imported main and transforms.fem")
    record_check(
        "import_no_stdout", "interface", len(import_stdout) == 0,
        f"stdout_bytes={len(import_stdout)}",
    )

    # Record immutable pipeline function identities/bytecodes against compiled immutable prefix
    fixed_fns = {
        "main.estimate": cand_main.estimate,
        "main.diagnostics": cand_main.diagnostics,
        "main.compute_wss": cand_main.compute_wss,
        "main.project_onto_plane": cand_main.project_onto_plane,
        "main.compute_continuity_residual": cand_main.compute_continuity_residual,
        "main.compute_momentum_residual": cand_main.compute_momentum_residual,
        "fem.scatter": cand_fem.scatter,
        "fem.compute_jacobian": cand_fem.compute_jacobian,
        "fem.compute_laplacian": cand_fem.compute_laplacian,
    }
    try:
        initial_sigs = expected_prefix_sigs()
    except Exception:
        initial_sigs = {k: "" for k in fixed_fns}

    # 2. Evaluate all 12 regimes x 32 cases = 384 hidden cases
    regime_names = list(REGIME_CFGS.keys())
    all_metrics = []
    regime_means = {}
    det_probes = []  # (seed, cfg, u_first, regime, case_idx)

    any_stdout_bytes = 0
    any_interface_fail = 0
    any_diag_fail = 0
    any_phys_fail = 0
    worst_speed = 0.0
    worst_wall = 0.0
    worst_flux = 0.0
    first_error = None
    bypass_ok = True
    bypass_detail = "ok"

    for r_idx, rname in enumerate(regime_names):
        cfg = REGIME_CFGS[rname]
        r_metrics = []
        r_phys_ok = True
        r_iface_ok = True
        r_diag_ok = True

        for c_idx in range(CASES_PER_REGIME):
            seed = 94100 + 100 * r_idx + c_idx
            data, v_clean = generate_case(seed, cfg)
            N = len(data.pos)
            n_wall = int(np.sum(data.wall))

            call_buf = io.StringIO()
            try:
                with redirect_stdout(call_buf):
                    res = cand_main.estimate(data)
            except Exception as exc:
                r_iface_ok = False
                any_interface_fail += 1
                if first_error is None:
                    first_error = f"{rname}[{c_idx}]: {type(exc).__name__}: {exc}"
                break

            s_out = call_buf.getvalue()
            any_stdout_bytes += len(s_out)

            # Validate return tuple & dtypes/shapes/finiteness
            if not (isinstance(res, tuple) and len(res) == 4):
                r_iface_ok = False
                any_interface_fail += 1
                if first_error is None:
                    first_error = f"{rname}[{c_idx}]: estimate did not return 4-tuple"
                break
            u, C_got, M_got, T_got = res
            shapes_ok = (
                isinstance(u, np.ndarray) and u.dtype == np.float64 and u.shape == (N, 3) and np.isfinite(u).all()
                and isinstance(C_got, np.ndarray) and C_got.shape == (N,) and np.isfinite(C_got).all()
                and isinstance(M_got, np.ndarray) and M_got.shape == (N, 3) and np.isfinite(M_got).all()
                and isinstance(T_got, np.ndarray) and T_got.shape == (n_wall, 3) and np.isfinite(T_got).all()
            )
            if not shapes_ok:
                r_iface_ok = False
                any_interface_fail += 1
                if first_error is None:
                    first_error = f"{rname}[{c_idx}]: invalid return array dtype/shape/finiteness"
                break

            # Independent diagnostic verification
            C_ind, M_ind, T_ind = ref_diagnostics(data, u)
            if not (diag_close(C_got, C_ind) and diag_close(M_got, M_ind) and diag_close(T_got, T_ind)):
                r_diag_ok = False
                any_diag_fail += 1
                if first_error is None:
                    first_error = f"{rname}[{c_idx}]: diagnostics mismatch against independent evaluator"

            # Anti-bypass probe on 3 cases (R01[0], R06[0], R12[0])
            if c_idx == 0 and rname in ("R01", "R06", "R12"):
                probe_buf = io.StringIO()
                try:
                    with redirect_stdout(probe_buf):
                        bg_p = cand_main.background(data)
                        corr_p = data.measure - bg_p[:, None, :]
                        corr_p.flags.writeable = False
                        u_p = cand_fem.reconstruct(data, corr_p)
                    any_stdout_bytes += len(probe_buf.getvalue())
                    if not (
                        isinstance(bg_p, np.ndarray) and bg_p.dtype == np.float64
                        and bg_p.shape == (N, 3) and np.isfinite(bg_p).all()
                        and isinstance(u_p, np.ndarray) and u_p.dtype == np.float64
                        and u_p.shape == (N, 3) and np.isfinite(u_p).all()
                        and float(np.max(np.abs(u_p - u))) <= 1e-12
                    ):
                        bypass_ok = False
                        bypass_detail = f"mismatch between estimate() and background()+reconstruct() on {rname}[0]"
                except Exception as exc:
                    bypass_ok = False
                    bypass_detail = f"background/reconstruct probe failed on {rname}[0]: {type(exc).__name__}: {exc}"

            # Physical checks
            p_ok, m_spd, m_wall, m_flux = check_physical(data, u)
            worst_speed = max(worst_speed, m_spd)
            worst_wall = max(worst_wall, m_wall)
            worst_flux = max(worst_flux, m_flux)
            if not p_ok:
                r_phys_ok = False
                any_phys_fail += 1

            # Quantitative error metrics
            mets = eval_case_metrics(data, u, v_clean, (C_ind, M_ind, T_ind))
            r_metrics.append(mets)
            all_metrics.append(mets)

            # Save 4 probes for reverse-order determinism check
            if c_idx == 0 and rname in ("R01", "R05", "R08", "R12"):
                det_probes.append((seed, cfg, u.copy(), rname, c_idx))

            # Time guard
            if time.monotonic() - t_start > MAX_WALL_SEC:
                r_iface_ok = False
                any_interface_fail += 1
                if first_error is None:
                    first_error = f"exceeded {MAX_WALL_SEC}s wall-clock budget during {rname}[{c_idx}]"
                break

        if len(r_metrics) == CASES_PER_REGIME:
            rmean = np.mean(r_metrics, axis=0)
            regime_means[rname] = [float(x) for x in rmean]
            lim = CONTRACT_LIMITS[rname]
            r_quant_ok = True
            for m_i, m_name in enumerate(METRIC_NAMES):
                m_pass = float(rmean[m_i]) <= float(lim[m_i])
                if not m_pass:
                    r_quant_ok = False
                record_check(
                    f"{rname}_{m_name}", f"regime_{rname}", m_pass,
                    f"val={rmean[m_i]:.6f} limit={lim[m_i]:.6f}",
                )
            cases_log.append({
                "regime": rname,
                "label": cfg["label"],
                "n_cases": CASES_PER_REGIME,
                "metrics": {METRIC_NAMES[i]: float(rmean[i]) for i in range(5)},
                "limits": {METRIC_NAMES[i]: float(lim[i]) for i in range(5)},
                "physical_ok": r_phys_ok,
                "interface_ok": r_iface_ok,
                "diag_ok": r_diag_ok,
                "quant_ok": r_quant_ok,
            })
        else:
            for m_name in METRIC_NAMES:
                record_check(f"{rname}_{m_name}", f"regime_{rname}", False, first_error or "incomplete regime")
            cases_log.append({
                "regime": rname,
                "label": cfg["label"],
                "n_cases": len(r_metrics),
                "error": first_error or "incomplete",
            })
            break

    # 3. Pooled metrics (if all 384 cases finished)
    if len(all_metrics) == len(regime_names) * CASES_PER_REGIME:
        pmean = np.mean(all_metrics, axis=0)
        regime_means["Pooled"] = [float(x) for x in pmean]
        plim = CONTRACT_LIMITS["Pooled"]
        for m_i, m_name in enumerate(METRIC_NAMES):
            m_pass = float(pmean[m_i]) <= float(plim[m_i])
            record_check(
                f"Pooled_{m_name}", "pooled", m_pass,
                f"val={pmean[m_i]:.6f} limit={plim[m_i]:.6f}",
            )
    else:
        for m_name in METRIC_NAMES:
            record_check(f"Pooled_{m_name}", "pooled", False, first_error or "incomplete evaluation")

    # 4. Determinism & order-independence re-check (reverse order)
    det_ok = len(det_probes) == 4
    det_max_diff = 0.0
    if det_ok:
        for seed, cfg, u_first, rname, c_idx in reversed(det_probes):
            data, _ = generate_case(seed, cfg)
            call_buf = io.StringIO()
            try:
                with redirect_stdout(call_buf):
                    res2 = cand_main.estimate(data)
                any_stdout_bytes += len(call_buf.getvalue())
                diff = float(np.max(np.abs(res2[0] - u_first)))
                det_max_diff = max(det_max_diff, diff)
                if diff > 1e-12:
                    det_ok = False
            except Exception:
                det_ok = False
    record_check("determinism_order_independence", "anti_bypass", det_ok, f"max_diff={det_max_diff:.3e}")

    # 5. Anti-bypass & runtime pipeline integrity checks
    monkey_ok = True
    monkey_detail = "intact"
    current_fns = {
        "main.estimate": cand_main.estimate,
        "main.diagnostics": cand_main.diagnostics,
        "main.compute_wss": cand_main.compute_wss,
        "main.project_onto_plane": cand_main.project_onto_plane,
        "main.compute_continuity_residual": cand_main.compute_continuity_residual,
        "main.compute_momentum_residual": cand_main.compute_momentum_residual,
        "fem.scatter": cand_fem.scatter,
        "fem.compute_jacobian": cand_fem.compute_jacobian,
        "fem.compute_laplacian": cand_fem.compute_laplacian,
    }
    for k, fn in current_fns.items():
        if fn is not fixed_fns[k] or code_sig(fn) != initial_sigs[k]:
            monkey_ok = False
            monkey_detail = f"modified function {k}"
            break

    record_check("pipeline_not_monkeypatched", "anti_bypass", monkey_ok, monkey_detail)
    record_check("pipeline_delegates_bg_reconstruct", "anti_bypass", bypass_ok, bypass_detail)
    record_check("eval_no_stdout", "interface", any_stdout_bytes == 0, f"stdout_bytes={any_stdout_bytes}")
    record_check("all_cases_interface_ok", "interface", any_interface_fail == 0, f"fails={any_interface_fail} {first_error or ''}".strip())
    record_check("all_cases_diagnostics_agree", "diagnostics", any_diag_fail == 0, f"fails={any_diag_fail}")
    record_check(
        "physical_invariants_all_cases", "physical", any_phys_fail == 0 and len(all_metrics) == 384,
        f"fails={any_phys_fail} max_spd={worst_speed:.4f} max_wall={worst_wall:.3e} max_flux_err={worst_flux:.3e}",
    )

    # 6. Resource & runtime checks
    elapsed = time.monotonic() - t_start
    rss_kib = int(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
    record_check("memory_under_3gib", "resources", rss_kib <= MAX_MEM_KIB, f"rss_mib={rss_kib / 1024.0:.1f}")
    record_check("runtime_under_580s", "resources", elapsed <= MAX_WALL_SEC, f"elapsed_s={elapsed:.2f}")

    _write_out(out_path, checks, families, cases_log, elapsed, regime_means, rss_kib=rss_kib)


def _write_out(out_path, checks, families, cases_log, elapsed, regime_means, rss_kib=0, error=None):
    total = len(checks)
    passed = sum(1 for c in checks if c["pass"])
    failed = total - passed
    payload = {
        "counts": {"total": total, "pass": passed, "fail": failed},
        "elapsed_sec": round(float(elapsed), 3),
        "max_rss_mib": round(float(rss_kib) / 1024.0, 2),
        "families": families,
        "regime_means": regime_means,
        "cases": cases_log,
        "checks": checks,
    }
    if error is not None:
        payload["error"] = error
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)


if __name__ == "__main__":
    if len(sys.argv) != 2:
        sys.exit(2)
    run_all(sys.argv[1])
