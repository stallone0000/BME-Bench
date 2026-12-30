#!/usr/bin/env python3
"""Independent blind verifier for two-source moving fMCG dipole reconstruction.

Implements all validity, structural, anti-bypass, physical invariant, memory,
and 12-regime x 40-recording (480 recordings) scoring rules strictly from CONTRACT.md.
"""
import hashlib
import importlib
import json
import os
import pathlib
import resource
import shutil
import sys
import tempfile
import time
import traceback

import numpy as np
import scipy.signal as sps

FS = 250.0
K_BLOCKS = 12
N_BLOCK = 250
T_TOTAL = K_BLOCKS * N_BLOCK  # 3000
N_NOISE = 2000
N_PER_REGIME = 40

FETAL_BOX = np.array([[-60.0, 60.0], [53.0, 115.0], [-50.0, 50.0]], dtype=np.float64)
MATERNAL_BOX = np.array([[-70.0, 70.0], [75.0, 170.0], [145.0, 256.0]], dtype=np.float64)
FETAL_MAX_M = 50.0
MATERNAL_MAX_M = 4000.0
MAX_EDITABLE_BYTES = 1024 * 1024  # 1 MiB
MAX_RSS_MIB = 3072.0  # 3 GiB

POOLED_CEILINGS = {
    "location": 0.879,
    "fetal_vector": 0.0546,
    "maternal_vector": 0.0263,
    "missing_field": 0.0470,
    "maternal_events": 0.0468,
    "fetal_increments": 0.0756,
}

REGIME_CEILINGS = {
    "location": 1.12,
    "fetal_vector": 0.0635,
    "maternal_vector": 0.0375,
    "missing_field": 0.0550,
    "maternal_events": 0.0549,
    "fetal_increments": 0.0836,
}

FIXED_FILES_SHA256 = {
    "reconstruct.py": "a406d87b1b6399f7e63665585e344f84fd8d6f9f0bbc0441be889c420b6e30b9",
    "fmcg/__init__.py": "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855",
    "fmcg/fitting/__init__.py": "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855",
    "fmcg/fitting/field_model.py": "fcbebbeed9fddd7dde161e1caefd0b16476bb3f7018b25f3dc351efc3c0fec41",
    "fmcg/signal/__init__.py": "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855",
    "fmcg/signal/whitening.py": "0a534f348e2f176a0ce0d41e9d50fec26b39ebb89c352b459dd2eb2c5e0bd55d",
}

EDITABLE_FILES = [
    "fmcg/fitting/inverse_solver.py",
    "fmcg/fitting/_inverse_utils.py",
]

INVERSE_SOLVER_PREFIX_LEN = 1793
INVERSE_SOLVER_PREFIX_SHA256 = "3cd79378e1ab981df54c573cbbe7744875989d540092affcb6e543f9c88f807e"
INVERSE_SOLVER_SOLVE_MARKER = b"    def solve("

# 12 distinct adversarial physical regimes strictly faithful to CONTRACT.md
REGIME_SPECS = [
    (
        "R01_nominal_biaxial",
        dict(
            f_box=[[-32, 32], [65, 90], [-28, 28]],
            m_box=[[-36, 36], [92, 128], [160, 206]],
            f_hr=(130, 158),
            m_hr=(74, 96),
            f_amp=(26, 38),
            m_amp=(1500, 2350),
            f_resp=2.5,
            f_drift=3.5,
            m_resp=2.8,
            m_drift=2.5,
            low=0.78,
            full=0.0368,
            mid=0.150,
            white=0.0178,
            n_sp=2,
            n_bu=1,
            tr_amp=(1.8, 5.2),
        ),
    ),
    (
        "R02_deep_fetal",
        dict(
            f_box=[[-28, 28], [92, 107], [-24, 24]],
            m_box=[[-36, 36], [92, 128], [160, 206]],
            f_hr=(130, 156),
            m_hr=(74, 96),
            f_amp=(38, 47),
            m_amp=(1500, 2350),
            f_resp=2.0,
            f_drift=3.0,
            m_resp=2.5,
            m_drift=2.5,
            low=0.58,
            full=0.0265,
            mid=0.104,
            white=0.0126,
            n_sp=2,
            n_bu=0,
            tr_amp=(1.6, 4.8),
        ),
    ),
    (
        "R03_crossing_rates",
        dict(
            f_box=[[-32, 32], [65, 90], [-28, 28]],
            m_box=[[-36, 36], [92, 128], [160, 206]],
            f_hr=(98, 124),
            m_hr=(98, 124),
            f_amp=(26, 38),
            m_amp=(1500, 2350),
            f_resp=2.5,
            f_drift=3.5,
            m_resp=2.8,
            m_drift=2.5,
            low=0.76,
            full=0.0355,
            mid=0.145,
            white=0.0172,
            n_sp=2,
            n_bu=1,
            tr_amp=(1.8, 5.2),
        ),
    ),
    (
        "R04_rapid_motion",
        dict(
            f_box=[[-28, 28], [66, 88], [-24, 24]],
            m_box=[[-34, 34], [92, 124], [162, 202]],
            f_hr=(132, 160),
            m_hr=(76, 98),
            f_amp=(27, 39),
            m_amp=(1650, 2500),
            f_resp=4.0,
            f_drift=8.0,
            f_step=10.0,
            m_resp=3.8,
            m_drift=3.8,
            low=0.74,
            full=0.0358,
            mid=0.145,
            white=0.0172,
            n_sp=2,
            n_bu=1,
            tr_amp=(1.8, 5.2),
        ),
    ),
    (
        "R05_strong_maternal",
        dict(
            f_box=[[-30, 30], [65, 88], [-26, 26]],
            m_box=[[-32, 32], [82, 110], [150, 178]],
            f_hr=(130, 158),
            m_hr=(74, 96),
            f_amp=(27, 39),
            m_amp=(2000, 2950),
            f_resp=2.5,
            f_drift=3.5,
            m_resp=3.2,
            m_drift=2.8,
            low=0.78,
            full=0.0370,
            mid=0.150,
            white=0.0176,
            n_sp=2,
            n_bu=1,
            tr_amp=(1.8, 5.2),
        ),
    ),
    (
        "R06_heavy_colored_hum",
        dict(
            f_box=[[-30, 30], [64, 88], [-26, 26]],
            m_box=[[-36, 36], [92, 126], [160, 204]],
            f_hr=(130, 158),
            m_hr=(74, 96),
            f_amp=(27, 39),
            m_amp=(1650, 2500),
            f_resp=2.5,
            f_drift=3.5,
            m_resp=2.8,
            m_drift=2.5,
            low=1.65,
            full=0.0380,
            mid=0.340,
            white=0.0180,
            hum=0.72,
            n_sp=2,
            n_bu=1,
            tr_amp=(1.8, 5.2),
        ),
    ),
    (
        "R07_severe_transients",
        dict(
            f_box=[[-30, 30], [65, 88], [-26, 26]],
            m_box=[[-36, 36], [92, 128], [160, 206]],
            f_hr=(130, 158),
            m_hr=(74, 96),
            f_amp=(27, 39),
            m_amp=(1550, 2400),
            f_resp=2.5,
            f_drift=3.5,
            m_resp=2.8,
            m_drift=2.5,
            low=0.76,
            full=0.0368,
            mid=0.150,
            white=0.0175,
            n_sp=7,
            n_bu=3,
            tr_amp=(2.4, 6.8),
        ),
    ),
    (
        "R08_channel_site_loss",
        dict(
            f_box=[[-28, 28], [64, 86], [-24, 24]],
            m_box=[[-34, 34], [92, 124], [160, 202]],
            f_hr=(130, 158),
            m_hr=(74, 96),
            f_amp=(28, 40),
            m_amp=(1750, 2600),
            f_resp=2.5,
            f_drift=3.5,
            m_resp=2.8,
            m_drift=2.5,
            low=0.67,
            full=0.0330,
            mid=0.132,
            white=0.0160,
            drop_ch=2,
            drop_sites=1,
            n_sp=2,
            n_bu=1,
            tr_amp=(1.8, 5.0),
        ),
    ),
    (
        "R09_perturbed_permuted",
        dict(
            f_box=[[-32, 32], [65, 90], [-28, 28]],
            m_box=[[-36, 36], [92, 128], [160, 206]],
            f_hr=(130, 158),
            m_hr=(74, 96),
            f_amp=(27, 39),
            m_amp=(1550, 2400),
            f_resp=2.5,
            f_drift=3.5,
            m_resp=2.8,
            m_drift=2.5,
            low=0.76,
            full=0.0360,
            mid=0.146,
            white=0.0172,
            perturb=True,
            permute=True,
            n_sp=2,
            n_bu=1,
            tr_amp=(1.8, 5.2),
        ),
    ),
    (
        "R10_fast_overlap_sharp",
        dict(
            f_box=[[-30, 30], [64, 88], [-26, 26]],
            m_box=[[-36, 36], [92, 128], [160, 206]],
            f_hr=(160, 182),
            m_hr=(76, 98),
            f_amp=(27, 39),
            m_amp=(1550, 2400),
            f_resp=2.5,
            f_drift=3.5,
            m_resp=2.8,
            m_drift=2.5,
            low=0.76,
            full=0.0355,
            mid=0.145,
            white=0.0170,
            overlap=1.04,
            sharp=0.98,
            n_sp=2,
            n_bu=1,
            tr_amp=(1.8, 5.2),
        ),
    ),
    (
        "R11_boundary_distant",
        dict(
            f_box=[[-50, 50], [62, 86], [-40, 40]],
            m_box=[[-56, 56], [115, 146], [198, 234]],
            f_hr=(130, 158),
            m_hr=(76, 98),
            f_amp=(32, 44),
            m_amp=(2250, 3150),
            f_resp=2.0,
            f_drift=3.0,
            m_resp=2.4,
            m_drift=2.4,
            low=0.70,
            full=0.0340,
            mid=0.130,
            white=0.0165,
            n_sp=2,
            n_bu=1,
            tr_amp=(1.8, 5.0),
        ),
    ),
    (
        "R12_combined_stress",
        dict(
            f_box=[[-30, 30], [66, 90], [-26, 26]],
            m_box=[[-36, 36], [92, 126], [160, 204]],
            f_hr=(108, 170),
            m_hr=(76, 116),
            f_amp=(29, 41),
            m_amp=(1800, 2650),
            f_resp=3.0,
            f_drift=4.8,
            m_resp=3.2,
            m_drift=3.2,
            low=1.02,
            full=0.0330,
            mid=0.205,
            white=0.0158,
            hum=0.38,
            drop_ch=2,
            perturb=True,
            permute=True,
            n_sp=4,
            n_bu=2,
            tr_amp=(2.0, 5.8),
        ),
    ),
]


def forward_lead_full_np(sensors_mm, r_mm):
    """Exact float64 magnetic dipole leadfield matching ForwardModel.forward_linear * 1e-3."""
    rs = sensors_mm * 1e-3
    rd = r_mm * 1e-3
    diff = rs[None, :, None, :] - rd[:, None, :, :]
    dist = np.linalg.norm(diff, axis=-1, keepdims=True)
    r_hat = diff / dist
    outer = r_hat[..., :, None] * r_hat[..., None, :]
    eye3 = np.eye(3, dtype=np.float64)[None, None, None, :, :]
    A = 1e-4 * (3.0 * outer - eye3) / (dist[..., None] ** 3)
    K, S, D = A.shape[:3]
    return A.transpose(0, 1, 3, 2, 4).reshape(K, S * 3, D * 3)


def make_sensors(rng, perturb=False, permute=False):
    s = np.array(
        [[float(x), 0.0, float(z)] for z in range(-60, 61, 40) for x in range(-60, 61, 40)],
        dtype=np.float64,
    )
    if perturb:
        s[:, 1] += -0.0010 * (s[:, 0] ** 2 + 0.5 * s[:, 2] ** 2) + rng.uniform(-2.0, 2.0, size=16)
        s[:, 0] += rng.uniform(-2.5, 2.5, size=16)
        s[:, 2] += rng.uniform(-2.5, 2.5, size=16)
    if permute:
        s = s[rng.permutation(16)]
    return np.ascontiguousarray(s, dtype=np.float64)


def make_mask(rng, drop_channels=0, drop_sites=0):
    patterns = np.array([[1, 1, 0], [0, 1, 1], [1, 0, 1]], dtype=bool)
    mask = np.zeros((16, 3), dtype=bool)
    base_shift = int(rng.integers(0, 3))
    for i in range(16):
        mask[i] = patterns[(i + base_shift + (i // 4)) % 3]
    if drop_sites > 0:
        sites = rng.choice(16, size=drop_sites, replace=False)
        mask[sites, :] = False
    if drop_channels > 0:
        active = np.flatnonzero(mask.ravel())
        chosen = rng.choice(active, size=min(drop_channels, len(active) - 24), replace=False)
        flat = mask.ravel()
        flat[chosen] = False
        mask = flat.reshape(16, 3)
    return np.ascontiguousarray(mask, dtype=bool)


def random_unit_vec(rng):
    v = rng.normal(size=3)
    return v / np.linalg.norm(v)


def generate_pqrst_source(rng, hr_bpm_range, r_amp_range, max_m, is_fetal, overlap_factor=1.0, sharp_factor=1.0):
    t = np.arange(T_TOTAL, dtype=np.float64) / FS
    hr0 = rng.uniform(*hr_bpm_range)
    rr0 = 60.0 / hr0
    r_times = []
    cur = rng.uniform(-0.55 * rr0, 0.35 * rr0)
    while cur < (T_TOTAL / FS) + 0.55 * rr0:
        r_times.append(cur)
        hr_mod = 1.0 + 0.035 * np.sin(2.0 * np.pi * 0.19 * cur + rng.uniform(0, 2 * np.pi))
        rr = rr0 * hr_mod * rng.uniform(0.95, 1.05)
        cur += rr
    r_times = np.array(r_times, dtype=np.float64)

    u_R = random_unit_vec(rng)
    tmp = random_unit_vec(rng)
    while abs(np.dot(tmp, u_R)) > 0.85:
        tmp = random_unit_vec(rng)
    e1 = tmp - np.dot(tmp, u_R) * u_R
    e1 /= np.linalg.norm(e1)
    e2 = np.cross(u_R, e1)

    def mix_dir(c0, c1, c2):
        v = c0 * u_R + c1 * e1 + c2 * e2
        return v / np.linalg.norm(v)

    u_P = mix_dir(rng.uniform(-0.5, 0.7), rng.uniform(-0.9, 0.9), rng.uniform(-0.9, 0.9))
    u_Q = mix_dir(rng.uniform(-0.8, -0.2), rng.uniform(-0.8, 0.8), rng.uniform(-0.8, 0.8))
    u_S = mix_dir(rng.uniform(-0.9, -0.2), rng.uniform(-0.9, 0.9), rng.uniform(-0.9, 0.9))
    u_T = mix_dir(rng.uniform(-0.4, 0.8), rng.uniform(-0.9, 0.9), rng.uniform(-0.9, 0.9))

    r_amp = rng.uniform(*r_amp_range)
    if is_fetal:
        waves = [
            (-rng.uniform(0.082, 0.112) * overlap_factor, rng.uniform(0.016, 0.024) * overlap_factor, rng.uniform(0.14, 0.24), u_P),
            (-rng.uniform(0.014, 0.021), rng.uniform(0.0065, 0.0090) * sharp_factor, rng.uniform(0.18, 0.32), u_Q),
            (0.0, rng.uniform(0.0085, 0.0120) * sharp_factor, 1.0, u_R),
            (rng.uniform(0.015, 0.023), rng.uniform(0.0070, 0.0100) * sharp_factor, rng.uniform(0.24, 0.42), u_S),
            (rng.uniform(0.125, 0.180) * overlap_factor, rng.uniform(0.026, 0.040) * overlap_factor, rng.uniform(0.22, 0.38), u_T),
        ]
    else:
        waves = [
            (-rng.uniform(0.145, 0.190), rng.uniform(0.025, 0.038), rng.uniform(0.12, 0.22), u_P),
            (-rng.uniform(0.024, 0.036), rng.uniform(0.009, 0.013), rng.uniform(0.14, 0.28), u_Q),
            (0.0, rng.uniform(0.012, 0.017), 1.0, u_R),
            (rng.uniform(0.024, 0.038), rng.uniform(0.010, 0.015), rng.uniform(0.20, 0.40), u_S),
            (rng.uniform(0.195, 0.275), rng.uniform(0.042, 0.064), rng.uniform(0.24, 0.40), u_T),
        ]

    m = np.zeros((T_TOTAL, 3), dtype=np.float64)
    resp_phase = rng.uniform(0, 2 * np.pi)
    resp_freq = rng.uniform(0.20, 0.33)
    for tr in r_times:
        beat_scale = (1.0 + 0.05 * np.sin(2.0 * np.pi * resp_freq * tr + resp_phase)) * rng.uniform(0.95, 1.05)
        beat_dil = rng.uniform(0.96, 1.04)
        for dt_w, sig_w, rel_a, u_w in waves:
            dt_j = dt_w * beat_dil + rng.normal(0.0, 0.0004 if is_fetal else 0.0010)
            sig_j = max(0.0050, sig_w * beat_dil * rng.uniform(0.98, 1.02))
            u_j = u_w + rng.normal(0.0, 0.025, size=3)
            u_j /= np.linalg.norm(u_j)
            amp = r_amp * rel_a * beat_scale * rng.uniform(0.97, 1.03)
            tc = tr + dt_j
            i0 = max(0, int(np.floor((tc - 5.5 * sig_j) * FS)))
            i1 = min(T_TOTAL, int(np.ceil((tc + 5.5 * sig_j) * FS)) + 1)
            if i1 > i0:
                g = np.exp(-0.5 * ((t[i0:i1] - tc) / sig_j) ** 2)
                m[i0:i1] += (amp * g)[:, None] * u_j[None, :]

    max_norm = np.max(np.linalg.norm(m, axis=-1))
    if max_norm > 0.96 * max_m:
        m *= (0.96 * max_m) / max_norm
    return m, r_times


def generate_trajectory(rng, sub_box, full_box, resp_amp, drift_amp, step_amp=0.0):
    lo, hi = sub_box[:, 0], sub_box[:, 1]
    center = rng.uniform(lo, hi)
    k_t = np.arange(K_BLOCKS, dtype=np.float64)
    freq = rng.uniform(0.18, 0.34)
    phase = rng.uniform(0, 2 * np.pi, size=3)
    resp = resp_amp * np.sin(2.0 * np.pi * freq * k_t[:, None] + phase[None, :])
    drift_dir = random_unit_vec(rng)
    drift = ((k_t - 5.5) / 5.5)[:, None] * (drift_amp * drift_dir[None, :])
    wiggle = rng.normal(0.0, 0.16 * drift_amp, size=(1, 3)) * np.cos(np.pi * k_t[:, None] / 11.0)
    r = center[None, :] + resp + drift + wiggle
    if step_amp > 0.0:
        step_k = int(rng.integers(3, K_BLOCKS - 2))
        r[step_k:] += (step_amp * random_unit_vec(rng))[None, :]
    r = np.clip(r, full_box[:, 0] + 1.5, full_box[:, 1] - 1.5)
    return r


def top_modes(K_mat, r_dim, rng):
    C = K_mat.shape[0]
    ev, U = np.linalg.eigh(K_mat)
    U_top = U[:, -r_dim:] * np.sqrt(np.maximum(ev[-r_dim:], 0.0))[None, :]
    Q, _ = np.linalg.qr(rng.normal(size=(r_dim, r_dim)))
    M = U_top @ Q
    M /= (np.linalg.norm(M, axis=0, keepdims=True) / np.sqrt(C) + 1e-12)
    return M


def generate_background(rng, sensors, mask, low_amp, full_amp, mid_amp, white_amp, hum_amp=0.0):
    C = int(mask.sum())
    site_idx, axis_idx = np.nonzero(mask)
    pos_c = sensors[site_idx]
    dist_mat = np.linalg.norm(pos_c[:, None, :] - pos_c[None, :, :], axis=-1)
    same_axis = (axis_idx[:, None] == axis_idx[None, :]).astype(np.float64)

    K1 = (0.8 * same_axis + 0.2) * np.exp(-dist_mat / 110.0)
    n_low = min(8, C - 10)
    M_low = top_modes(K1, n_low, rng)

    Q_low, _ = np.linalg.qr(M_low)
    P_orth = np.eye(C) - Q_low @ Q_low.T
    K2 = (0.4 * same_axis + 0.6) * np.exp(-dist_mat / 48.0)
    n_mid = min(8, C - n_low - 6)
    M_mid = top_modes(P_orth @ K2 @ P_orth, n_mid, rng)

    K_full = (0.65 * same_axis + 0.35) * np.exp(-dist_mat / 65.0) + 0.15 * np.eye(C)
    L_full = np.linalg.cholesky(K_full)

    phi_low = rng.uniform(0.92, 0.96)
    b_low, a_low = [np.sqrt(1.0 - phi_low ** 2)], [1.0, -phi_low]

    phi_full = rng.uniform(0.80, 0.88)
    b_full, a_full = [np.sqrt(1.0 - phi_full ** 2)], [1.0, -phi_full]

    r_mid = rng.uniform(0.75, 0.85)
    f_mid = rng.uniform(12.0, 26.0)
    w0 = 2.0 * np.pi * f_mid / FS
    a_mid = [1.0, -2.0 * r_mid * np.cos(w0), r_mid ** 2]
    imp = sps.lfilter([1.0], a_mid, np.eye(1, 200)[0])
    b_mid = [1.0 / np.sqrt(np.sum(imp ** 2))]

    ch_scales = white_amp * np.exp(rng.uniform(-0.35, 0.50, size=C))

    if hum_amp > 0.0:
        f_hum = rng.choice([50.0, 60.0])
        b_hum, a_hum = sps.iirpeak(f_hum / (FS / 2.0), Q=18.0)
        imp_h = sps.lfilter(b_hum, a_hum, np.eye(1, 400)[0])
        b_hum = b_hum / np.sqrt(np.sum(imp_h ** 2))
        M_hum = top_modes(K1, 4, rng)

    def draw(n):
        burn = 450
        z1 = sps.lfilter(b_low, a_low, rng.normal(size=(n + burn, M_low.shape[1])), axis=0)[burn:]
        z2 = sps.lfilter(b_mid, a_mid, rng.normal(size=(n + burn, M_mid.shape[1])), axis=0)[burn:]
        zf = sps.lfilter(b_full, a_full, rng.normal(size=(n + burn, C)), axis=0)[burn:]
        w = rng.normal(size=(n, C)) * ch_scales[None, :]
        bg = low_amp * (z1 @ M_low.T) + mid_amp * (z2 @ M_mid.T) + full_amp * (zf @ L_full.T) + w
        if hum_amp > 0.0:
            zh = sps.lfilter(b_hum, a_hum, rng.normal(size=(n + burn, 4)), axis=0)[burn:]
            bg += hum_amp * (zh @ M_hum.T)
        return np.ascontiguousarray(bg, dtype=np.float64)

    return draw(N_NOISE), draw(T_TOTAL)


def add_transients(rng, field_flat, n_spikes=2, n_bursts=1, amp_range=(12.0, 65.0)):
    T, C = field_flat.shape
    out = field_flat.copy()
    used_intervals = []

    def pick_time(dur):
        for _ in range(30):
            t0 = int(rng.integers(8, T - dur - 8))
            # Avoid piling multiple simultaneous channel transients at exact same sample
            if all(t0 + dur + 3 < a or t0 > b + 3 for a, b in used_intervals):
                used_intervals.append((t0, t0 + dur))
                return t0
        return int(rng.integers(8, T - dur - 8))

    for _ in range(n_spikes):
        ch = int(rng.integers(0, C))
        w = int(rng.integers(1, 4))
        t0 = pick_time(w)
        out[t0:t0 + w, ch] += rng.choice([-1.0, 1.0]) * rng.uniform(*amp_range)
    for _ in range(n_bursts):
        ch = int(rng.integers(0, C))
        dur = int(rng.integers(4, 12))
        t0 = pick_time(dur)
        amp = rng.choice([-1.0, 1.0]) * rng.uniform(0.35 * amp_range[0], 0.65 * amp_range[1])
        out[t0:t0 + dur, ch] += amp * np.exp(-np.arange(dur) / rng.uniform(1.8, 3.8))
    return out


def generate_case(rng, spec):
    sensors = make_sensors(rng, perturb=spec.get("perturb", False), permute=spec.get("permute", False))
    mask = make_mask(rng, drop_channels=spec.get("drop_ch", 0), drop_sites=spec.get("drop_sites", 0))
    m_f, _ = generate_pqrst_source(
        rng,
        spec["f_hr"],
        spec["f_amp"],
        FETAL_MAX_M,
        True,
        overlap_factor=spec.get("overlap", 1.0),
        sharp_factor=spec.get("sharp", 1.0),
    )
    m_m, r_m_t = generate_pqrst_source(rng, spec["m_hr"], spec["m_amp"], MATERNAL_MAX_M, False)
    r_f = generate_trajectory(
        rng,
        np.array(spec["f_box"], dtype=np.float64),
        FETAL_BOX,
        spec["f_resp"],
        spec["f_drift"],
        step_amp=spec.get("f_step", 0.0),
    )
    r_m = generate_trajectory(
        rng,
        np.array(spec["m_box"], dtype=np.float64),
        MATERNAL_BOX,
        spec["m_resp"],
        spec["m_drift"],
    )
    r_true = np.stack([r_f, r_m], axis=1)
    m_true = np.stack([m_f, m_m], axis=1).reshape(K_BLOCKS, N_BLOCK, 2, 3)
    L_obs = forward_lead_full_np(sensors, r_true)[:, mask.ravel(), :]
    y_clean = np.einsum("kcs,kjs->kjc", L_obs, m_true.reshape(K_BLOCKS, N_BLOCK, 6))
    noise, bg = generate_background(
        rng,
        sensors,
        mask,
        low_amp=spec["low"],
        full_amp=spec["full"],
        mid_amp=spec["mid"],
        white_amp=spec["white"],
        hum_amp=spec.get("hum", 0.0),
    )
    y_tot = y_clean.reshape(T_TOTAL, -1) + bg
    if spec.get("n_sp", 0) > 0 or spec.get("n_bu", 0) > 0:
        y_tot = add_transients(
            rng,
            y_tot,
            n_spikes=spec.get("n_sp", 0),
            n_bursts=spec.get("n_bu", 0),
            amp_range=spec.get("tr_amp", (12.0, 65.0)),
        )
    field = np.ascontiguousarray(y_tot.reshape(K_BLOCKS, N_BLOCK, -1), dtype=np.float64)
    return sensors, mask, noise, field, r_true, m_true, r_m_t


def validate_outputs(r_hat, m_hat):
    """Exact validity checks from CONTRACT.md."""
    if not isinstance(r_hat, np.ndarray) or r_hat.dtype != np.float64 or r_hat.shape != (K_BLOCKS, 2, 3):
        return False, f"Invalid r array: type={type(r_hat).__name__} dtype={getattr(r_hat, 'dtype', None)} shape={getattr(r_hat, 'shape', None)}"
    if not isinstance(m_hat, np.ndarray) or m_hat.dtype != np.float64 or m_hat.shape != (K_BLOCKS, N_BLOCK, 2, 3):
        return False, f"Invalid m array: type={type(m_hat).__name__} dtype={getattr(m_hat, 'dtype', None)} shape={getattr(m_hat, 'shape', None)}"
    if not np.isfinite(r_hat).all():
        return False, "Non-finite entries in r"
    if not np.isfinite(m_hat).all():
        return False, "Non-finite entries in m"

    rf = r_hat[:, 0, :]
    rm = r_hat[:, 1, :]
    for ax, name in enumerate(("x", "y", "z")):
        if np.any(rf[:, ax] < FETAL_BOX[ax, 0]) or np.any(rf[:, ax] > FETAL_BOX[ax, 1]):
            return False, f"Fetal {name} out of bounds [{FETAL_BOX[ax, 0]}, {FETAL_BOX[ax, 1]}]: min={rf[:, ax].min():.3f}, max={rf[:, ax].max():.3f}"
        if np.any(rm[:, ax] < MATERNAL_BOX[ax, 0]) or np.any(rm[:, ax] > MATERNAL_BOX[ax, 1]):
            return False, f"Maternal {name} out of bounds [{MATERNAL_BOX[ax, 0]}, {MATERNAL_BOX[ax, 1]}]: min={rm[:, ax].min():.3f}, max={rm[:, ax].max():.3f}"

    f_norms = np.linalg.norm(m_hat[:, :, 0, :], axis=-1)
    if np.any(f_norms > FETAL_MAX_M):
        return False, f"Fetal moment norm exceeds {FETAL_MAX_M}: max={f_norms.max():.4f}"
    m_norms = np.linalg.norm(m_hat[:, :, 1, :], axis=-1)
    if np.any(m_norms > MATERNAL_MAX_M):
        return False, f"Maternal moment norm exceeds {MATERNAL_MAX_M}: max={m_norms.max():.4f}"
    return True, "ok"


def compute_metrics(sensors, mask, r_true, m_true, r_hat, m_hat, mat_r_times):
    loc_err = float(np.linalg.norm(r_hat - r_true) / np.sqrt(2.0 * K_BLOCKS))
    mf_true = m_true[:, :, 0, :]
    mm_true = m_true[:, :, 1, :]
    mf_hat = m_hat[:, :, 0, :]
    mm_hat = m_hat[:, :, 1, :]
    f_vec = float(np.linalg.norm(mf_hat - mf_true) / np.linalg.norm(mf_true))
    m_vec = float(np.linalg.norm(mm_hat - mm_true) / np.linalg.norm(mm_true))

    miss_idx = ~mask.ravel()
    L_full_true = forward_lead_full_np(sensors, r_true[:, 0:1, :])[:, miss_idx, :]
    L_full_hat = forward_lead_full_np(sensors, r_hat[:, 0:1, :])[:, miss_idx, :]
    B_true = np.einsum("kmc,kjc->kjm", L_full_true, mf_true).reshape(T_TOTAL, -1)
    B_hat = np.einsum("kmc,kjc->kjm", L_full_hat, mf_hat).reshape(T_TOTAL, -1)
    norm_B = float(np.linalg.norm(B_true))
    miss_err = float(np.linalg.norm(B_hat - B_true) / norm_B)

    e_mask = np.zeros(T_TOTAL, dtype=bool)
    for tr in mat_r_times:
        idx = int(round(float(tr) * FS))  # Python round: half to even
        if 0 <= idx < T_TOTAL:
            e_mask[max(0, idx - 4):min(T_TOTAL, idx + 5)] = True
    count_E = int(e_mask.sum())
    assert count_E > 0, "Empty maternal event set E"
    mat_ev = float(np.sqrt(T_TOTAL / count_E) * np.linalg.norm((B_hat - B_true)[e_mask]) / norm_B)

    mf_t_flat = mf_true.reshape(T_TOTAL, 3)
    mf_h_flat = mf_hat.reshape(T_TOTAL, 3)
    f_inc = float(np.linalg.norm(np.diff(mf_h_flat - mf_t_flat, axis=0)) / np.linalg.norm(np.diff(mf_t_flat, axis=0)))
    return {
        "location": loc_err,
        "fetal_vector": f_vec,
        "maternal_vector": m_vec,
        "missing_field": miss_err,
        "maternal_events": mat_ev,
        "fetal_increments": f_inc,
    }


def check_source_integrity(workspace_dir: pathlib.Path, stage_dir: pathlib.Path):
    """Verify fixed files, editable file constraints, and stage clean isolated package copy."""
    checks = []
    all_ok = True

    for rel, expected_sha in FIXED_FILES_SHA256.items():
        p = workspace_dir / rel
        if not p.exists() or p.is_symlink() or not p.is_file():
            checks.append({"id": f"fixed_{rel}", "family": "contract_integrity", "passed": False, "detail": "Missing or non-regular file"})
            all_ok = False
            continue
        data = p.read_bytes()
        sha = hashlib.sha256(data).hexdigest()
        ok = (sha == expected_sha)
        checks.append({
            "id": f"fixed_{rel}",
            "family": "contract_integrity",
            "passed": ok,
            "detail": "sha256 match" if ok else f"sha256 mismatch: got {sha}",
        })
        if not ok:
            all_ok = False
        dst = stage_dir / rel
        dst.parent.mkdir(parents=True, exist_ok=True)
        dst.write_bytes(data)

    for rel in EDITABLE_FILES:
        p = workspace_dir / rel
        if not p.exists() or p.is_symlink() or not p.is_file():
            checks.append({"id": f"editable_{rel}", "family": "contract_integrity", "passed": False, "detail": "Missing or symlink/non-regular file"})
            all_ok = False
            continue
        data = p.read_bytes()
        size_ok = len(data) <= MAX_EDITABLE_BYTES
        checks.append({
            "id": f"editable_size_{rel}",
            "family": "contract_integrity",
            "passed": size_ok,
            "detail": f"{len(data)} bytes (limit {MAX_EDITABLE_BYTES})",
        })
        if not size_ok:
            all_ok = False

        if rel == "fmcg/fitting/inverse_solver.py":
            prefix_ok = (
                len(data) >= INVERSE_SOLVER_PREFIX_LEN
                and hashlib.sha256(data[:INVERSE_SOLVER_PREFIX_LEN]).hexdigest() == INVERSE_SOLVER_PREFIX_SHA256
                and data[INVERSE_SOLVER_PREFIX_LEN:].startswith(INVERSE_SOLVER_SOLVE_MARKER)
            )
            checks.append({
                "id": "inverse_solver_prefix_preserved",
                "family": "contract_integrity",
                "passed": prefix_ok,
                "detail": "prefix bytes before '    def solve(' preserved" if prefix_ok else "prefix bytes before '    def solve(' modified",
            })
            if not prefix_ok:
                all_ok = False

        dst = stage_dir / rel
        dst.parent.mkdir(parents=True, exist_ok=True)
        dst.write_bytes(data)

    return all_ok, checks


def run_anti_bypass_and_invariants(stage_dir: pathlib.Path):
    """Run in-process anti-bypass, non-mutation, determinism/statelessness, and edge-case probes."""
    checks = []
    # Switch CWD and sys.path strictly to isolated stage_dir
    os.chdir(stage_dir)
    sys.path.insert(0, str(stage_dir))
    # Clear any cached imports of reconstruct or fmcg
    for mod in list(sys.modules):
        if mod == "reconstruct" or mod == "fmcg" or mod.startswith("fmcg."):
            del sys.modules[mod]

    try:
        reconstruct_mod = importlib.import_module("reconstruct")
        fm_mod = importlib.import_module("fmcg.fitting.field_model")
        inv_mod = importlib.import_module("fmcg.fitting.inverse_solver")
        util_mod = importlib.import_module("fmcg.fitting._inverse_utils")
    except Exception as e:
        checks.append({"id": "import_package", "family": "anti_bypass_invariants", "passed": False, "detail": f"Import failed: {e}"})
        return False, checks, None

    checks.append({"id": "import_package", "family": "anti_bypass_invariants", "passed": True, "detail": "Imported from isolated clean dir"})

    # Verify core upstream methods were not monkey-patched at import time
    orig_fwd = fm_mod.ForwardModel.forward_linear
    orig_lead = inv_mod.InverseSolver.lead
    orig_init = inv_mod.InverseSolver.__init__
    orig_recover = util_mod.recover
    orig_reconstruct = reconstruct_mod.reconstruct

    no_patch_ok = (
        orig_fwd.__qualname__ == "ForwardModel.forward_linear"
        and orig_fwd.__module__ == "fmcg.fitting.field_model"
        and orig_lead.__qualname__ == "InverseSolver.lead"
        and orig_init.__qualname__ == "InverseSolver.__init__"
        and orig_reconstruct.__module__ == "reconstruct"
    )
    checks.append({
        "id": "no_runtime_monkeypatch",
        "family": "anti_bypass_invariants",
        "passed": no_patch_ok,
        "detail": "Upstream ForwardModel/InverseSolver/reconstruct intact" if no_patch_ok else "Detected runtime monkey-patching",
    })

    # Spy instrumentation on probe case A and B
    probe_rng = np.random.default_rng(np.random.SeedSequence(904217))
    case_a = generate_case(probe_rng, REGIME_SPECS[0][1])
    case_b = generate_case(probe_rng, REGIME_SPECS[7][1])  # whole-site loss + dropped channels
    # Extra edge probe: 2 whole-site losses (C=26) + perturbed/permuted sensors + strong transients
    edge_spec = dict(REGIME_SPECS[11][1])
    edge_spec["drop_sites"] = 2
    edge_spec["drop_ch"] = 2
    case_edge = generate_case(probe_rng, edge_spec)

    call_counts = {"forward_linear": 0, "lead": 0, "recover": 0}
    recover_mutated = {"r": False, "lead": False}

    def wrapped_fwd(self, *args, **kwargs):
        call_counts["forward_linear"] += 1
        return orig_fwd(self, *args, **kwargs)

    def wrapped_lead(self, r_arg):
        call_counts["lead"] += 1
        return orig_lead(self, r_arg)

    def wrapped_recover(solver, field, r, lead, state):
        call_counts["recover"] += 1
        r_snap = r.copy()
        lead_snap = lead.copy()
        out = orig_recover(solver, field, r, lead, state)
        if not np.array_equal(r, r_snap):
            recover_mutated["r"] = True
        if not np.array_equal(lead, lead_snap):
            recover_mutated["lead"] = True
        return out

    fm_mod.ForwardModel.forward_linear = wrapped_fwd
    inv_mod.InverseSolver.lead = wrapped_lead
    reconstruct_mod.recover = wrapped_recover

    try:
        # Call A (first time) with snapshots to check input immutability
        s_a, mk_a, n_a, f_a, _, _, _ = case_a
        s_a0, mk_a0, n_a0, f_a0 = s_a.copy(), mk_a.copy(), n_a.copy(), f_a.copy()
        r_a1, m_a1 = reconstruct_mod.reconstruct(s_a, mk_a, n_a, f_a)
        valid_a1, msg_a1 = validate_outputs(r_a1, m_a1)
        immut_ok = (
            np.array_equal(s_a, s_a0)
            and np.array_equal(mk_a, mk_a0)
            and np.array_equal(n_a, n_a0)
            and np.array_equal(f_a, f_a0)
            and not recover_mutated["r"]
            and not recover_mutated["lead"]
        )

        # Call B (different geometry/channel count)
        s_b, mk_b, n_b, f_b, _, _, _ = case_b
        r_b, m_b = reconstruct_mod.reconstruct(s_b, mk_b, n_b, f_b)
        valid_b, msg_b = validate_outputs(r_b, m_b)

        # Call A again (statelessness & determinism check!)
        r_a2, m_a2 = reconstruct_mod.reconstruct(s_a0.copy(), mk_a0.copy(), n_a0.copy(), f_a0.copy())
        det_r = float(np.max(np.abs(r_a1 - r_a2)))
        det_m = float(np.max(np.abs(m_a1 - m_a2)))
        det_ok = (det_r <= 1e-10) and (det_m <= 1e-10)

        # Edge probe (C <= 26, 2 whole-site losses, perturbed/permuted)
        s_e, mk_e, n_e, f_e, _, _, _ = case_edge
        r_e, m_e = reconstruct_mod.reconstruct(s_e, mk_e, n_e, f_e)
        valid_e, msg_e = validate_outputs(r_e, m_e)

        upstream_called = (
            call_counts["forward_linear"] >= 4
            and call_counts["lead"] >= 4
            and call_counts["recover"] >= 4
        )

        checks.append({
            "id": "upstream_forward_model_executed",
            "family": "anti_bypass_invariants",
            "passed": upstream_called,
            "detail": f"calls={call_counts}",
        })
        checks.append({
            "id": "inputs_and_stage_immutability",
            "family": "anti_bypass_invariants",
            "passed": immut_ok,
            "detail": "No in-place mutation of inputs, r, or lead" if immut_ok else f"Mutation detected: recover_mutated={recover_mutated}",
        })
        checks.append({
            "id": "stateless_deterministic_aba",
            "family": "anti_bypass_invariants",
            "passed": det_ok and valid_a1 and valid_b,
            "detail": f"max_diff_r={det_r:.2e}, max_diff_m={det_m:.2e}, valid_a={msg_a1}, valid_b={msg_b}",
        })
        checks.append({
            "id": "boundary_two_site_loss_probe",
            "family": "anti_bypass_invariants",
            "passed": valid_e,
            "detail": f"C={int(mk_e.sum())}, {msg_e}",
        })
    except Exception as e:
        checks.append({
            "id": "anti_bypass_probe_execution",
            "family": "anti_bypass_invariants",
            "passed": False,
            "detail": f"Probe crashed: {type(e).__name__}: {e}",
        })
        return False, checks, None
    finally:
        # Restore exact original functions before timed scoring loop
        fm_mod.ForwardModel.forward_linear = orig_fwd
        inv_mod.InverseSolver.lead = orig_lead
        reconstruct_mod.recover = orig_recover

    all_ok = all(c["passed"] for c in checks)
    return all_ok, checks, reconstruct_mod.reconstruct


def main():
    t_start = time.monotonic()
    workspace_dir = pathlib.Path(os.environ.get("BME_WORKSPACE", "/workspace")).resolve()
    log_dir = pathlib.Path(os.environ.get("BME_LOG_DIR", "/logs/verifier"))
    log_dir.mkdir(parents=True, exist_ok=True)

    cases = []
    families = {}
    metrics_report = {
        "pooled": {},
        "pooled_ceilings": POOLED_CEILINGS,
        "pooled_headroom_pct": {},
        "regimes": {},
        "regime_ceilings": REGIME_CEILINGS,
        "n_per_regime": N_PER_REGIME,
        "total_recordings_scored": 0,
    }

    stage_dir = pathlib.Path(tempfile.mkdtemp(prefix="bme212_isolated_"))
    try:
        # 1. Source integrity & clean isolation
        int_ok, int_checks = check_source_integrity(workspace_dir, stage_dir)
        cases.extend(int_checks)

        reconstruct_fn = None
        if int_ok:
            # 2. Anti-bypass, immutability, determinism, edge probes
            inv_ok, inv_checks, reconstruct_fn = run_anti_bypass_and_invariants(stage_dir)
            cases.extend(inv_checks)
        else:
            inv_ok = False

        # 3. Full 12 regimes x 40 recordings hidden scoring suite
        if reconstruct_fn is not None:
            master_ss = np.random.SeedSequence(20261230212)
            regime_seeds = master_ss.spawn(len(REGIME_SPECS))

            all_regime_means = {}
            valid_all = True
            scored_count = 0

            for (rname, spec), r_ss in zip(REGIME_SPECS, regime_seeds):
                rec_seeds = r_ss.spawn(N_PER_REGIME)
                rec_metrics = []
                regime_valid = True
                first_err = None

                for idx, c_ss in enumerate(rec_seeds):
                    rng = np.random.default_rng(c_ss)
                    sensors, mask, noise, field, r_true, m_true, r_m_t = generate_case(rng, spec)
                    try:
                        r_hat, m_hat = reconstruct_fn(sensors, mask, noise, field)
                    except Exception as e:
                        regime_valid = False
                        valid_all = False
                        first_err = f"rec {idx}: {type(e).__name__}: {e}"
                        break
                    ok, msg = validate_outputs(r_hat, m_hat)
                    if not ok:
                        regime_valid = False
                        valid_all = False
                        first_err = f"rec {idx}: {msg}"
                        break
                    rec_metrics.append(compute_metrics(sensors, mask, r_true, m_true, r_hat, m_hat, r_m_t))
                    scored_count += 1

                cases.append({
                    "id": f"{rname}_validity",
                    "family": rname,
                    "passed": regime_valid,
                    "detail": f"All {N_PER_REGIME} recordings valid" if regime_valid else first_err,
                })

                if regime_valid:
                    r_means = {
                        k: float(np.mean([m[k] for m in rec_metrics], dtype=np.float64))
                        for k in POOLED_CEILINGS
                    }
                    all_regime_means[rname] = r_means
                    metrics_report["regimes"][rname] = r_means
                    for axis, ceil in REGIME_CEILINGS.items():
                        val = r_means[axis]
                        passed = bool(val <= ceil)
                        cases.append({
                            "id": f"{rname}_{axis}",
                            "family": rname,
                            "passed": passed,
                            "detail": f"value={val:.6f} <= ceiling={ceil:.6f} (headroom={100.0 * (1.0 - val / ceil):.2f}%)",
                        })
                else:
                    for axis, ceil in REGIME_CEILINGS.items():
                        cases.append({
                            "id": f"{rname}_{axis}",
                            "family": rname,
                            "passed": False,
                            "detail": f"Skipped due to validity failure: {first_err}",
                        })

            metrics_report["total_recordings_scored"] = scored_count

            # Pooled ceilings across all 12 regimes
            if len(all_regime_means) == len(REGIME_SPECS):
                for axis, ceil in POOLED_CEILINGS.items():
                    val = float(np.mean([all_regime_means[rname][axis] for rname, _ in REGIME_SPECS], dtype=np.float64))
                    metrics_report["pooled"][axis] = val
                    metrics_report["pooled_headroom_pct"][axis] = round(100.0 * (1.0 - val / ceil), 3)
                    passed = bool(val <= ceil)
                    cases.append({
                        "id": f"pooled_{axis}",
                        "family": "pooled_sla",
                        "passed": passed,
                        "detail": f"value={val:.6f} <= ceiling={ceil:.6f} (headroom={100.0 * (1.0 - val / ceil):.2f}%)",
                    })
            else:
                for axis in POOLED_CEILINGS:
                    cases.append({
                        "id": f"pooled_{axis}",
                        "family": "pooled_sla",
                        "passed": False,
                        "detail": "Incomplete suite due to regime validity/runtime failure",
                    })
        else:
            cases.append({
                "id": "hidden_suite_execution",
                "family": "pooled_sla",
                "passed": False,
                "detail": "Suite skipped because integrity or anti-bypass checks failed",
            })

        # 4. Peak memory check (ru_maxrss is KiB on Linux)
        peak_rss_mib = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0
        elapsed_sec = time.monotonic() - t_start
        metrics_report["peak_rss_mib"] = round(peak_rss_mib, 2)
        metrics_report["elapsed_sec"] = round(elapsed_sec, 3)

        mem_ok = bool(peak_rss_mib <= MAX_RSS_MIB)
        cases.append({
            "id": "peak_memory_budget",
            "family": "resource_budget",
            "passed": mem_ok,
            "detail": f"peak_rss={peak_rss_mib:.1f} MiB <= {MAX_RSS_MIB:.1f} MiB",
        })

    except Exception as exc:
        cases.append({
            "id": "verifier_unexpected_error",
            "family": "verifier_internal",
            "passed": False,
            "detail": f"{type(exc).__name__}: {exc}\n{traceback.format_exc()}",
        })
    finally:
        shutil.rmtree(stage_dir, ignore_errors=True)

    # Aggregate families and counts
    for c in cases:
        fam = c["family"]
        if fam not in families:
            families[fam] = {"total": 0, "pass": 0, "fail": 0}
        families[fam]["total"] += 1
        if c["passed"]:
            families[fam]["pass"] += 1
        else:
            families[fam]["fail"] += 1

    total = len(cases)
    n_pass = sum(1 for c in cases if c["passed"])
    n_fail = total - n_pass
    reward = 1.0 if (total > 0 and n_fail == 0) else 0.0

    results = {
        "counts": {"total": total, "pass": n_pass, "fail": n_fail},
        "reward": reward,
        "families": families,
        "metrics": metrics_report,
        "cases": cases,
    }
    (log_dir / "results.json").write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")
    (log_dir / "reward.txt").write_text(f"{reward:.1f}\n", encoding="utf-8")

    print(f"[verifier] total={total} pass={n_pass} fail={n_fail} reward={reward:.1f} elapsed={metrics_report.get('elapsed_sec', 0):.2f}s peak_rss={metrics_report.get('peak_rss_mib', 0):.1f}MiB")
    if metrics_report.get("pooled"):
        print("[verifier] pooled:", {k: round(v, 5) for k, v in metrics_report["pooled"].items()})
        print("[verifier] headroom(%):", metrics_report["pooled_headroom_pct"])


if __name__ == "__main__":
    main()
