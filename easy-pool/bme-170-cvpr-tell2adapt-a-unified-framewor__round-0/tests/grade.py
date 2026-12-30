"""Independent hidden verifier for short-axis cardiac cine reconstruction."""
from __future__ import annotations

import hashlib
import importlib
import json
import math
import os
import resource
import shutil
import sys
import time
import traceback
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
from scipy import ndimage

# Canonical SHA-256 hashes of read-only files and pre-extension component prefix
SHA_CINE = "10278dd6b9b8f87d7d07fee82e119715e492bdd993ebc2928263173bc871111f"
SHA_PRIORS = "93b2031a5fbcf52d230dd884c766be60dd149582ad816acc2452dc195a3678ac"
SHA_COMP_PREFIX = "b1752acecb192f9d20224fab7bc1ca12ff1a59002fde42f2c6c9a3e42270bd4a"
EXT_MARKER = "# === CINE EXTENSION ==="

N_RAYS = 72
THETA = np.linspace(0.0, 2.0 * np.pi, N_RAYS, endpoint=False, dtype=np.float64)
COS_T = np.cos(THETA)
SIN_T = np.sin(THETA)

LIMITS_POOLED = {
    "lv_loss": 0.01355,
    "wall_loss": 0.0269,
    "wall_surf_mm": 0.226,
    "area_rate": 0.128,
    "sector_thick_mm": 0.408,
}
LIMITS_REGIME = {
    "lv_loss": 0.0236,
    "wall_loss": 0.0365,
    "wall_surf_mm": 0.316,
    "area_rate": 0.201,
    "sector_thick_mm": 0.650,
}

# 12 regimes: 11 x 36 + 1 highest-variance x 72 = 468 independent cines
REGIME_SPECS: List[Tuple[str, int]] = [
    ("baseline_clean_shift", 36),
    ("mimic_pulsating_cavity", 36),
    ("acquisition_replica_ghost", 36),
    ("prominent_papillary", 36),
    ("epicardial_fat_rim", 36),
    ("local_contrast_dropout", 36),
    ("focal_wall_thinning", 36),
    ("strong_bias_field", 36),
    ("high_noise_blur", 36),
    ("corrupted_priors_confidence", 36),
    ("rapid_motion_nonuniform", 36),
    ("combined_stress_multi_artifact", 72),
]

_WAVE_GRID = np.linspace(0.0, 2.0 * np.pi, 256, endpoint=False)
_WAVE_RAW = (
    0.50 * (1.0 - np.cos(_WAVE_GRID))
    + 0.065 * np.sin(2.0 * _WAVE_GRID)
    - 0.025 * np.cos(2.0 * _WAVE_GRID)
)
_WAVE_LO = float(_WAVE_RAW.min())
_WAVE_HI = float(_WAVE_RAW.max())


def _sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _wrap_angle(a: np.ndarray) -> np.ndarray:
    return (a + np.pi) % (2.0 * np.pi) - np.pi


def _cardiac_wave(tau: np.ndarray) -> np.ndarray:
    raw = (
        0.50 * (1.0 - np.cos(tau))
        + 0.065 * np.sin(2.0 * tau)
        - 0.025 * np.cos(2.0 * tau)
    )
    return (raw - _WAVE_LO) / (_WAVE_HI - _WAVE_LO)


class FourierContour:
    """Continuous star-shaped periodic contour R(t, phi) about latent LV center."""

    def __init__(
        self,
        r0: np.ndarray,
        a: np.ndarray,
        b: np.ndarray,
        thin_params: Optional[Tuple[float, float, np.ndarray]] = None,
    ):
        self.r0 = r0
        self.a = a
        self.b = b
        self.thin_params = thin_params

    def eval_trig(
        self,
        t: int,
        c1: np.ndarray,
        s1: np.ndarray,
        phi: Optional[np.ndarray] = None,
    ) -> np.ndarray:
        c2 = 2.0 * c1 * c1 - 1.0
        s2 = 2.0 * s1 * c1
        c3 = 4.0 * c1 * c1 * c1 - 3.0 * c1
        s3 = 3.0 * s1 - 4.0 * s1 * s1 * s1
        a = self.a[t]
        b = self.b[t]
        out = (
            self.r0[t]
            + a[0] * c1 + b[0] * s1
            + a[1] * c2 + b[1] * s2
            + a[2] * c3 + b[2] * s3
        )
        if self.thin_params is not None:
            phi_thin, sigma_thin, depth = self.thin_params
            if phi is None:
                phi = np.arctan2(s1, c1)
            dphi = _wrap_angle(phi - phi_thin)
            out = out - depth[t] * np.exp(-0.5 * (dphi / sigma_thin) ** 2)
        return out

    def eval(self, t: int, phi: np.ndarray) -> np.ndarray:
        return self.eval_trig(t, np.cos(phi), np.sin(phi), phi)


def ray_intersect(
    contour: FourierContour,
    t: int,
    c_true: Tuple[float, float],
    c_cand: Tuple[float, float],
    r_lo: float = 0.0,
    r_hi: float = 42.0,
) -> np.ndarray:
    """Exact continuous ray intersection along the 72 standard rays from c_cand."""
    cy_t, cx_t = c_true
    cy_c, cx_c = c_cand
    lo = np.full(N_RAYS, r_lo, dtype=np.float64)
    hi = np.full(N_RAYS, r_hi, dtype=np.float64)
    for _ in range(36):
        mid = 0.5 * (lo + hi)
        dy = (cy_c + mid * SIN_T) - cy_t
        dx = (cx_c + mid * COS_T) - cx_t
        rho = np.hypot(dy, dx)
        inv_rho = 1.0 / np.maximum(rho, 1e-12)
        c1 = dx * inv_rho
        s1 = dy * inv_rho
        phi = np.arctan2(dy, dx) if contour.thin_params is not None else None
        val = rho - contour.eval_trig(t, c1, s1, phi)
        lo = np.where(val < 0.0, mid, lo)
        hi = np.where(val >= 0.0, mid, hi)
    return 0.5 * (lo + hi)


def _smooth_spatiotemporal_field(
    rng: np.random.Generator,
    T: int,
    amp: float,
    dc_amp: float = 0.0,
    max_k: int = 2,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    tau = np.linspace(0.0, 2.0 * np.pi, T, endpoint=False)
    r0 = np.full(T, rng.uniform(-dc_amp, dc_amp), dtype=np.float64)
    for k in range(1, max_k + 1):
        r0 += (amp * 0.35 / k) * rng.normal() * np.cos(k * tau + rng.uniform(0, 2 * np.pi))
    a = np.zeros((T, 3), dtype=np.float64)
    b = np.zeros((T, 3), dtype=np.float64)
    for m in range(1, 4):
        scale = amp * 0.42 / (m ** 0.85)
        a[:, m - 1] = rng.normal(0.0, scale)
        b[:, m - 1] = rng.normal(0.0, scale)
        for k in range(1, max_k + 1):
            a[:, m - 1] += (scale * 0.38 / k) * rng.normal() * np.cos(k * tau + rng.uniform(0, 2 * np.pi))
            b[:, m - 1] += (scale * 0.38 / k) * rng.normal() * np.cos(k * tau + rng.uniform(0, 2 * np.pi))
    return r0, a, b


def _ensure_single_8cc(mask: np.ndarray) -> np.ndarray:
    lab, cnt = ndimage.label(mask, np.ones((3, 3), dtype=bool))
    if cnt <= 1:
        return mask
    sizes = np.bincount(lab.ravel())
    sizes[0] = 0
    return lab == int(np.argmax(sizes))


def _calibrate_prob_in_mask(prob: np.ndarray, mask: np.ndarray, target_mean: float) -> np.ndarray:
    vals = prob[mask]
    if vals.size == 0:
        return prob
    if abs(float(vals.mean()) - target_mean) < 3e-4:
        return prob
    p = np.clip(prob, 1e-4, 1.0 - 1e-4)
    logit_p = np.log(p / (1.0 - p))
    w = np.clip((prob - 0.03) / 0.25, 0.0, 1.0)
    lv_logit = logit_p[mask]
    lv_w = w[mask]
    if float(lv_w.mean()) < 0.85:
        w = np.maximum(w, 0.75 * ndimage.gaussian_filter(mask.astype(np.float32), sigma=1.0))
        lv_w = w[mask]
    lo, hi = -8.0, 10.0
    for _ in range(16):
        mid = 0.5 * (lo + hi)
        z = np.clip(lv_logit + mid * lv_w, -12.0, 12.0)
        m = float((1.0 / (1.0 + np.exp(-z))).mean())
        if m < target_mean:
            lo = mid
        else:
            hi = mid
    shift = 0.5 * (lo + hi)
    z_all = np.clip(logit_p + shift * w, -12.0, 12.0)
    return (1.0 / (1.0 + np.exp(-z_all))).astype(np.float32)


def generate_cine(
    regime: str,
    seed: int,
    override: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """Generate one synthetic cardiac MR cine obeying CONTRACT.md strictly."""
    rng = np.random.default_rng(seed)
    ov = override or {}

    flags: Dict[str, Any] = {
        "mimic": False,
        "mimic2": False,
        "replica": False,
        "papillary": "mild",
        "fat": False,
        "dropout": False,
        "thin_wall": False,
        "strong_bias": False,
        "high_noise": False,
        "corrupt_prior": False,
        "rapid_motion": False,
    }
    if regime == "baseline_clean_shift":
        flags["mimic"] = bool(rng.random() < 0.35)
    elif regime == "mimic_pulsating_cavity":
        flags["mimic"] = True
        flags["mimic2"] = bool(rng.random() < 0.30)
    elif regime == "acquisition_replica_ghost":
        flags["replica"] = True
        flags["mimic"] = bool(rng.random() < 0.35)
    elif regime == "prominent_papillary":
        flags["papillary"] = "strong"
        flags["mimic"] = bool(rng.random() < 0.30)
    elif regime == "epicardial_fat_rim":
        flags["fat"] = True
        flags["mimic"] = bool(rng.random() < 0.30)
    elif regime == "local_contrast_dropout":
        flags["dropout"] = True
        flags["mimic"] = bool(rng.random() < 0.30)
    elif regime == "focal_wall_thinning":
        flags["thin_wall"] = True
        flags["mimic"] = bool(rng.random() < 0.30)
    elif regime == "strong_bias_field":
        flags["strong_bias"] = True
        flags["mimic"] = bool(rng.random() < 0.35)
    elif regime == "high_noise_blur":
        flags["high_noise"] = True
        flags["mimic"] = bool(rng.random() < 0.35)
    elif regime == "corrupted_priors_confidence":
        flags["corrupt_prior"] = True
        flags["mimic"] = bool(rng.random() < 0.55)
    elif regime == "rapid_motion_nonuniform":
        flags["rapid_motion"] = True
        flags["mimic"] = bool(rng.random() < 0.35)
    elif regime == "combined_stress_multi_artifact":
        pool = [
            "mimic", "replica", "papillary", "fat", "dropout",
            "thin_wall", "strong_bias", "high_noise", "corrupt_prior", "rapid_motion",
        ]
        k = int(rng.integers(2, 4))
        for ch in rng.choice(pool, size=k, replace=False):
            if ch == "papillary":
                flags["papillary"] = "strong"
            else:
                flags[ch] = True
    elif regime == "boundary":
        for k_ov, v_ov in ov.get("flags", {}).items():
            flags[k_ov] = v_ov

    if flags["rapid_motion"]:
        T = int(ov.get("T", rng.integers(14, 19)))
        dt = float(ov.get("dt", rng.uniform(0.04, 0.065)))
    else:
        T = int(ov.get("T", rng.integers(10, 19)))
        dt = float(ov.get("dt", rng.uniform(0.045, 0.105)))

    spacing = float(ov.get("spacing", rng.uniform(1.25, 1.95)))

    has_extra = bool(flags["mimic"] or flags["replica"] or flags["mimic2"])
    if "H" in ov and "W" in ov:
        H, W = int(ov["H"]), int(ov["W"])
    elif flags["mimic2"] or (flags["mimic"] and flags["replica"]):
        H = int(rng.integers(128, 176))
        W = int(rng.integers(128, 176))
    elif has_extra:
        H = int(rng.integers(116, 168))
        W = int(rng.integers(116, 168))
    elif flags["rapid_motion"] and rng.random() < 0.4:
        H = int(rng.integers(72, 108))
        W = int(rng.integers(72, 108))
    else:
        H = int(rng.integers(88, 152))
        W = int(rng.integers(88, 152))

    phi0 = float(ov.get("phi0", rng.uniform(0.0, 2.0 * np.pi)))
    tau = phi0 + 2.0 * np.pi * np.arange(T, dtype=np.float64) / T
    wave = _cardiac_wave(tau)

    max_allowed_r = min(H, W) * 0.36
    r_ed_mm = rng.uniform(18.5, 24.5)
    r_ed = float(np.clip(r_ed_mm / spacing, 9.5, min(17.5, max_allowed_r - 7.0)))
    if min(H, W) <= 72:
        r_ed = float(np.clip(r_ed, 8.5, 12.5))
    fs = rng.uniform(0.22, 0.35)
    r0_in = r_ed * (1.0 - fs * wave)

    w_ed_mm = rng.uniform(6.5, 9.5)
    w_ed = float(np.clip(w_ed_mm / spacing, 4.2, min(6.8, max_allowed_r - r_ed - 1.5)))
    if min(H, W) <= 72:
        w_ed = float(np.clip(w_ed, 3.8, 5.2))
    area_wall0 = (r_ed + w_ed) ** 2 - r_ed ** 2
    tp_var = rng.uniform(-0.07, 0.07)
    w0 = np.sqrt(r0_in ** 2 + area_wall0 * (1.0 + tp_var * wave)) - r0_in

    a_in = np.zeros((T, 3), dtype=np.float64)
    b_in = np.zeros((T, 3), dtype=np.float64)
    a_w = np.zeros((T, 3), dtype=np.float64)
    b_w = np.zeros((T, 3), dtype=np.float64)

    ell_scale = 1.45 if flags["rapid_motion"] else 1.0
    for m in (2, 3):
        amp_m = (0.062 if m == 2 else 0.024) * r_ed * ell_scale
        ang_m = rng.uniform(0.0, 2.0 * np.pi)
        mod = 1.0 + rng.uniform(-0.25, 0.25) * wave
        a_in[:, m - 1] = amp_m * mod * np.cos(ang_m)
        b_in[:, m - 1] = amp_m * mod * np.sin(ang_m)

    for m in (1, 2):
        amp_w = (0.09 if m == 1 else 0.065) * w_ed
        ang_w = rng.uniform(0.0, 2.0 * np.pi)
        a_w[:, m - 1] = amp_w * np.cos(ang_w)
        b_w[:, m - 1] = amp_w * np.sin(ang_w)

    thin_params_out = None
    if flags["thin_wall"]:
        phi_thin = rng.uniform(0.0, 2.0 * np.pi)
        sigma_thin = rng.uniform(0.42, 0.62)
        min_w_now = float(np.min(w0) - np.sum(np.hypot(a_w, b_w), axis=1).max())
        min_floor = float(ov.get("thin_floor", 2.2))
        max_depth = max(0.7, min_w_now - min_floor)
        depth_ed = min(max_depth, rng.uniform(0.40, 0.54) * w_ed)
        depth_t = np.clip(depth_ed + 0.35 * (w0 - w0.min()), 0.5, max(0.6, min_w_now - min_floor))
        thin_params_out = (phi_thin, sigma_thin, depth_t)

    c_in = FourierContour(r0_in, a_in, b_in)
    c_out = FourierContour(r0_in + w0, a_in + a_w, b_in + b_w, thin_params=thin_params_out)

    max_r_true = float(np.max(r0_in + w0) + np.max(np.sum(np.hypot(a_in + a_w, b_in + b_w), axis=1)))
    mot_amp = rng.uniform(2.2, 3.8) if flags["rapid_motion"] else rng.uniform(0.6, 1.8)
    if min(H, W) <= 72:
        mot_amp = min(mot_amp, 1.5)

    border_margin = float(ov.get("border_margin", 6.0))
    pad = min(min(H, W) * 0.45, max_r_true + mot_amp + border_margin)
    if ov.get("near_border"):
        cy0 = float(max_r_true + 3.0)
        cx0 = float(W / 2.0)
        mot_amp = 0.6
    elif has_extra:
        side_y = rng.choice([-1, 0, 1])
        side_x = rng.choice([-1, 1]) if side_y == 0 else rng.choice([-1, 0, 1])
        cy0 = float(np.clip(H / 2.0 - side_y * rng.uniform(9.0, max(10.0, H / 2.0 - pad - 4.0)), pad, H - 1 - pad))
        cx0 = float(np.clip(W / 2.0 - side_x * rng.uniform(9.0, max(10.0, W / 2.0 - pad - 4.0)), pad, W - 1 - pad))
    else:
        lo_y, hi_y = pad, max(pad + 0.5, H - 1 - pad)
        lo_x, hi_x = pad, max(pad + 0.5, W - 1 - pad)
        cy0 = float(np.clip(rng.uniform(lo_y, hi_y), pad, H - 1 - pad))
        cx0 = float(np.clip(rng.uniform(lo_x, hi_x), pad, W - 1 - pad))

    py1, px1, py2, px2 = rng.uniform(0, 2 * np.pi, 4)
    ay = mot_amp * rng.uniform(0.4, 1.0)
    ax = mot_amp * rng.uniform(0.4, 1.0)
    safe_clip = max_r_true + (2.0 if ov.get("near_border") else 4.2)
    safe_clip = min(safe_clip, min(H, W) * 0.47)
    cy_true = np.clip(cy0 + ay * np.cos(tau + py1) + 0.22 * ay * np.cos(2 * tau + py2),
                      safe_clip, H - 1 - safe_clip)
    cx_true = np.clip(cx0 + ax * np.cos(tau + px1) + 0.22 * ax * np.cos(2 * tau + px2),
                      safe_clip, W - 1 - safe_clip)

    extras: List[Dict[str, Any]] = []

    def _place_extra(kind: str) -> Optional[Dict[str, Any]]:
        r_m_ed = r_ed * rng.uniform(0.72, 1.06)
        w_m_ed = w_ed * rng.uniform(0.70, 1.05)
        r_m_max = r_m_ed + w_m_ed + 2.5
        best_pos = None
        for attempt in range(90):
            if attempt > 60:
                r_m_ed *= 0.92
                w_m_ed *= 0.92
                r_m_max = r_m_ed + w_m_ed + 2.2
            ang = rng.uniform(0, 2 * np.pi)
            if kind == "replica":
                ang = rng.choice([0.0, np.pi / 2, np.pi, 3 * np.pi / 2]) + rng.uniform(-0.12, 0.12)
            dist = max_r_true + r_m_max + rng.uniform(4.2, 18.0)
            my = cy0 + dist * math.sin(ang)
            mx = cx0 + dist * math.cos(ang)
            if my < r_m_max + 3.5 or my > H - 1 - r_m_max - 3.5:
                continue
            if mx < r_m_max + 3.5 or mx > W - 1 - r_m_max - 3.5:
                continue
            if all(math.hypot(my - ex["cy0"], mx - ex["cx0"]) >= ex["r_max"] + r_m_max + 4.5 for ex in extras):
                best_pos = (my, mx)
                break
        if best_pos is None:
            return None
        my0, mx0 = best_pos
        phase_shift = rng.uniform(-0.4, 0.4) if kind == "replica" else rng.uniform(0.0, 2.0 * np.pi)
        w_ex = _cardiac_wave(tau + phase_shift)
        fs_m = rng.uniform(0.18, 0.34)
        r_m = r_m_ed * (1.0 - fs_m * w_ex)
        w_m = np.full(T, w_m_ed, dtype=np.float64) * (1.0 + 0.25 * w_ex)
        my_t = np.clip(my0 + 0.9 * np.cos(tau + rng.uniform(0, 2 * np.pi)), r_m_max + 3, H - 1 - r_m_max - 3)
        mx_t = np.clip(mx0 + 0.9 * np.cos(tau + rng.uniform(0, 2 * np.pi)), r_m_max + 3, W - 1 - r_m_max - 3)
        return {
            "kind": kind, "cy0": my0, "cx0": mx0, "r_max": r_m_max,
            "cy": my_t, "cx": mx_t, "r_in": r_m, "w": w_m,
            "ell": rng.uniform(0.04, 0.14), "ang": rng.uniform(0, 2 * np.pi),
            "int_scale": rng.uniform(0.76, 0.93) if kind == "replica" else rng.uniform(0.90, 1.08),
        }

    if flags["mimic"]:
        ex = _place_extra("mimic")
        if ex is not None:
            extras.append(ex)
    if flags["mimic2"] and len(extras) < 2:
        ex = _place_extra("mimic")
        if ex is not None:
            extras.append(ex)
    if flags["replica"] and len(extras) < 2:
        ex = _place_extra("replica")
        if ex is not None:
            extras.append(ex)

    I_blood = rng.uniform(138.0, 166.0)
    I_myo = rng.uniform(55.0, 71.0)
    I_ext = rng.uniform(98.0, 124.0)

    y_grid, x_grid = np.mgrid[0:H, 0:W].astype(np.float32)
    yn = (y_grid - np.float32(cy0)) / np.float32(max(H * 0.5, 32.0))
    xn = (x_grid - np.float32(cx0)) / np.float32(max(W * 0.5, 32.0))
    if flags["strong_bias"]:
        g_lin = rng.uniform(0.32, 0.48)
        g_quad = rng.uniform(0.08, 0.18)
    else:
        g_lin = rng.uniform(0.06, 0.16)
        g_quad = rng.uniform(0.02, 0.06)
    g_ang = rng.uniform(0, 2 * np.pi)
    bias_base = (
        1.0
        + np.float32(g_lin * math.cos(g_ang)) * xn
        + np.float32(g_lin * math.sin(g_ang)) * yn
        + np.float32(g_quad * rng.choice([-1.0, 1.0])) * (xn * xn - yn * yn)
    )
    bias_base = np.clip(bias_base, 0.55, 1.55)
    bias_base /= bias_base[int(round(cy0)), int(round(cx0))]
    bias_base *= np.float32(rng.uniform(0.95, 1.05))

    bg_tex = np.float32(5.5) * np.sin(
        np.float32(2 * np.pi / W) * x_grid + np.float32(rng.uniform(0, 6))
    ) * np.cos(
        np.float32(2 * np.pi / H) * y_grid + np.float32(rng.uniform(0, 6))
    )

    paps = []
    if flags["papillary"] != "none":
        n_pap = 2 if flags["papillary"] == "strong" else int(rng.integers(1, 3))
        base_ang = rng.uniform(0, 2 * np.pi)
        for p_idx in range(n_pap):
            ang_p = base_ang + p_idx * rng.uniform(1.8, 2.5)
            if flags["papillary"] == "strong":
                rad_frac = rng.uniform(0.60, 0.78)
                sa, sb = rng.uniform(2.2, 3.3), rng.uniform(1.6, 2.5)
            else:
                rad_frac = rng.uniform(0.52, 0.68)
                sa, sb = rng.uniform(1.4, 2.1), rng.uniform(1.2, 1.7)
            paps.append((ang_p, rad_frac, sa, sb, rng.uniform(0, np.pi), I_myo + rng.uniform(-3.0, 10.0)))

    fat_spec = None
    if flags["fat"]:
        fat_spec = (rng.uniform(0, 2 * np.pi), rng.uniform(0.68, 1.30),
                    rng.uniform(2.8, 5.8), rng.uniform(175.0, 222.0))

    drop_spec = None
    endo_drop_spec = None
    if flags["dropout"]:
        drop_spec = (rng.uniform(0, 2 * np.pi), rng.uniform(0.32, 0.48),
                     I_myo + rng.uniform(-5.0, 6.0))
        if rng.random() < 0.30:
            # Localized reduced blood-myo contrast over a narrow arc on half the cycle
            endo_drop_spec = (rng.uniform(0, 2 * np.pi), rng.uniform(0.24, 0.36),
                              rng.uniform(0, 2 * np.pi), rng.uniform(0.45, 0.65))

    if flags["high_noise"]:
        sigma_psf = rng.uniform(0.98, 1.20)
        sigma_noise = rng.uniform(8.5, 11.8)
    else:
        sigma_psf = rng.uniform(0.74, 1.02)
        sigma_noise = rng.uniform(4.5, 7.4)

    lbl_amp = rng.uniform(2.3, 3.6) if flags["corrupt_prior"] else rng.uniform(1.3, 2.2)
    lbl_dc = rng.uniform(0.6, 1.4) if flags["corrupt_prior"] else rng.uniform(0.2, 0.7)
    d_in_lbl_0, d_in_lbl_a, d_in_lbl_b = _smooth_spatiotemporal_field(rng, T, lbl_amp, lbl_dc)
    d_out_lbl_0, d_out_lbl_a, d_out_lbl_b = _smooth_spatiotemporal_field(rng, T, lbl_amp, lbl_dc)

    cnf_rel_amp = rng.uniform(0.7, 1.4)
    d_in_rel_0, d_in_rel_a, d_in_rel_b = _smooth_spatiotemporal_field(rng, T, cnf_rel_amp, 0.4)
    d_out_rel_0, d_out_rel_a, d_out_rel_b = _smooth_spatiotemporal_field(rng, T, cnf_rel_amp, 0.4)

    image = np.zeros((T, H, W), dtype=np.uint8)
    labels = np.zeros((T, H, W), dtype=np.uint8)
    confidence = np.zeros((T, 2, H, W), dtype=np.float32)

    mimic_favored = np.zeros(T, dtype=bool)
    if extras:
        n_fav = max(1, int(round(T * rng.uniform(0.18, 0.30))))
        if ov.get("favor_mimic_t0"):
            fav_idx = np.unique(np.concatenate([[0], rng.choice(np.arange(1, T), size=max(1, n_fav - 1), replace=False)]))
        else:
            fav_idx = rng.choice(T, size=n_fav, replace=False)
        mimic_favored[fav_idx] = True

    c_cand_true = np.zeros((T, 2), dtype=np.float64)
    gt_radii = np.zeros((T, 2, N_RAYS), dtype=np.float64)

    for t in range(T):
        cyt, cxt = float(cy_true[t]), float(cx_true[t])
        dy = y_grid - np.float32(cyt)
        dx = x_grid - np.float32(cxt)
        r = np.hypot(dy, dx)
        inv_r = np.float32(1.0) / np.maximum(r, np.float32(1e-6))
        c1 = dx * inv_r
        s1 = dy * inv_r
        need_phi = (
            (thin_params_out is not None)
            or (fat_spec is not None)
            or (drop_spec is not None)
            or (endo_drop_spec is not None)
        )
        phi = np.arctan2(dy, dx) if need_phi else None

        ri_px = c_in.eval_trig(t, c1, s1, phi).astype(np.float32)
        ro_px = c_out.eval_trig(t, c1, s1, phi).astype(np.float32)

        canvas = np.full((H, W), np.float32(I_ext), dtype=np.float32) + bg_tex

        if fat_spec is not None:
            f_ang, f_hw, f_th, f_int = fat_spec
            dphi_f = np.abs(_wrap_angle(phi - np.float32(f_ang)))
            f_prof = np.clip(1.0 - (dphi_f / np.float32(f_hw)) ** 2, 0.0, 1.0)
            fat_outer = ro_px + np.float32(f_th) * f_prof
            cov_fat = np.clip(0.5 + (r - ro_px), 0.0, 1.0) * np.clip(0.5 - (r - fat_outer), 0.0, 1.0)
            cov_fat *= (f_prof > 0.02)
            canvas = canvas + cov_fat * (np.float32(f_int) - canvas)

        if drop_spec is not None:
            d_ang, d_hw, d_int = drop_spec
            dphi_d = np.abs(_wrap_angle(phi - np.float32(d_ang)))
            w_drop = np.exp(-0.5 * (dphi_d / np.float32(d_hw)) ** 4) * np.exp(
                -0.5 * np.maximum(0.0, r - ro_px - 4.0) ** 2 / 16.0
            )
            cov_out = np.clip(0.5 + (r - ro_px), 0.0, 1.0)
            canvas = canvas + (cov_out * w_drop) * (np.float32(d_int) - canvas)

        for ex in extras:
            edy = y_grid - np.float32(ex["cy"][t])
            edx = x_grid - np.float32(ex["cx"][t])
            er = np.hypot(edy, edx)
            inv_er = np.float32(1.0) / np.maximum(er, np.float32(1e-6))
            ec1 = edx * inv_er
            es1 = edy * inv_er
            ca, sa_e = math.cos(2.0 * ex["ang"]), math.sin(2.0 * ex["ang"])
            c2e = 2.0 * ec1 * ec1 - 1.0
            s2e = 2.0 * es1 * ec1
            eri = np.float32(ex["r_in"][t]) * (1.0 + np.float32(ex["ell"]) * (c2e * ca + s2e * sa_e))
            ero = eri + np.float32(ex["w"][t])
            sc = np.float32(ex["int_scale"])
            out_main = np.clip(0.5 + (r - (ro_px + 1.0)), 0.0, 1.0)
            cov_ew = np.clip(0.5 - (er - ero), 0.0, 1.0) * out_main
            cov_ec = np.clip(0.5 - (er - eri), 0.0, 1.0) * out_main
            canvas = canvas + cov_ew * (np.float32(I_myo) * sc - canvas)
            canvas = canvas + cov_ec * (np.float32(I_blood) * sc - canvas)

        cov_ro = np.clip(0.5 - (r - ro_px), 0.0, 1.0)
        cov_ri = np.clip(0.5 - (r - ri_px), 0.0, 1.0)
        canvas = canvas + cov_ro * (np.float32(I_myo) - canvas)
        blood_val = np.full((H, W), np.float32(I_blood), dtype=np.float32)
        if endo_drop_spec is not None:
            e_ang, e_hw, e_ph, e_frac = endo_drop_spec
            t_wt = max(0.0, math.cos(tau[t] - e_ph))
            if t_wt > 0.1:
                dphi_e = np.abs(_wrap_angle(phi - np.float32(e_ang)))
                w_edrop = np.float32(e_frac * t_wt) * np.exp(-0.5 * (dphi_e / np.float32(e_hw)) ** 4) * np.exp(
                    -0.5 * np.maximum(0.0, ri_px - r - 2.5) ** 2 / 9.0
                )
                blood_val = blood_val - w_edrop * np.float32(I_blood - I_myo)
        canvas = canvas + cov_ri * (blood_val - canvas)

        for (ang_p, rad_frac, sa, sb, rot_p, I_pap) in paps:
            r_loc = float(c_in.eval(t, np.array([ang_p]))[0])
            dist_p = min(rad_frac * r_loc, max(1.5, r_loc - max(sa, sb) * 0.68 - 0.25))
            py = np.float32(cyt + dist_p * math.sin(ang_p))
            px = np.float32(cxt + dist_p * math.cos(ang_p))
            cr, sr = np.float32(math.cos(rot_p)), np.float32(math.sin(rot_p))
            u_p = (x_grid - px) * cr + (y_grid - py) * sr
            v_p = -(x_grid - px) * sr + (y_grid - py) * cr
            ell_d = np.hypot(u_p / np.float32(sa), v_p / np.float32(sb))
            px_d = (ell_d - 1.0) * np.float32(0.5 * (sa + sb))
            cov_pap = np.clip(0.5 - px_d, 0.0, 1.0) * np.clip(0.5 - (r - (ri_px - 0.20)), 0.0, 1.0)
            canvas = canvas + cov_pap * (np.float32(I_pap) - canvas)

        t_drift = np.float32(1.0 + (0.04 if flags["strong_bias"] else 0.01) * math.sin(tau[t]))
        img_f = canvas * (bias_base * t_drift)
        img_f = ndimage.gaussian_filter(img_f, sigma=sigma_psf, mode="nearest")

        nr = rng.normal(0.0, sigma_noise, size=(H, W)).astype(np.float32)
        ni = rng.normal(0.0, sigma_noise, size=(H, W)).astype(np.float32)
        img_noisy = np.hypot(img_f + nr, ni)
        image[t] = np.clip(np.rint(img_noisy), 0, 255).astype(np.uint8)

        # Coarse labels & distinct confidence maps
        c2 = 2.0 * c1 * c1 - 1.0
        s2 = 2.0 * s1 * c1
        c3 = 4.0 * c1 * c1 * c1 - 3.0 * c1
        s3 = 3.0 * s1 - 4.0 * s1 * s1 * s1

        def _eval_pert_fast(r0p: np.ndarray, ap: np.ndarray, bp: np.ndarray) -> np.ndarray:
            a_t, b_t = ap[t], bp[t]
            return (
                np.float32(r0p[t])
                + np.float32(a_t[0]) * c1 + np.float32(b_t[0]) * s1
                + np.float32(a_t[1]) * c2 + np.float32(b_t[1]) * s2
                + np.float32(a_t[2]) * c3 + np.float32(b_t[2]) * s3
            )

        if ov.get("force_centroid_shift"):
            # Shift coarse label center ~5.2 px (within 6.0 px contract limit)
            sh_y, sh_x = float(ov["force_centroid_shift"][0]), float(ov["force_centroid_shift"][1])
            r_sh = np.hypot(y_grid - np.float32(cyt + sh_y), x_grid - np.float32(cxt + sh_x))
            ri_lbl = np.full((H, W), np.float32(max(4.5, float(r0_in[t]) - 1.0)), dtype=np.float32)
            ro_lbl = ri_lbl + np.float32(max(3.0, float(w0[t])))
            lv_mask = _ensure_single_8cc(r_sh < ri_lbl)
            wall_mask = _ensure_single_8cc((r_sh >= ri_lbl) & (r_sh < ro_lbl))
        else:
            ri_lbl = np.maximum(np.float32(4.0), ri_px + _eval_pert_fast(d_in_lbl_0, d_in_lbl_a, d_in_lbl_b))
            ro_lbl = np.maximum(ri_lbl + np.float32(2.2), ro_px + _eval_pert_fast(d_out_lbl_0, d_out_lbl_a, d_out_lbl_b))
            if fat_spec is not None:
                f_ang, f_hw, f_th, _ = fat_spec
                dphi_f = np.abs(_wrap_angle(phi - np.float32(f_ang)))
                ro_lbl = ro_lbl + np.float32(0.65 * f_th) * np.clip(1.0 - (dphi_f / np.float32(f_hw)) ** 2, 0.0, 1.0)
            if flags["thin_wall"] and thin_params_out is not None:
                phi_thin, sigma_thin, depth_t = thin_params_out
                dphi_t = _wrap_angle(phi - np.float32(phi_thin))
                ro_lbl = ro_lbl + np.float32(0.85 * depth_t[t]) * np.exp(-0.5 * (dphi_t / np.float32(sigma_thin)) ** 2)

            max_lim = np.float32(min(cyt, H - 1 - cyt, cxt, W - 1 - cxt) - 1.5)
            ro_lbl = np.minimum(ro_lbl, max_lim)
            ri_lbl = np.minimum(ri_lbl, ro_lbl - np.float32(2.0))

            lv_mask = _ensure_single_8cc(r < ri_lbl)
            wall_mask = _ensure_single_8cc((r >= ri_lbl) & (r < ro_lbl))

        cy_c, cx_c = ndimage.center_of_mass(lv_mask)
        max_c_off = 5.85 if ov.get("force_centroid_shift") else 5.0
        if math.hypot(cy_c - cyt, cx_c - cxt) > max_c_off:
            ri_lbl = 0.5 * ri_px + 0.5 * ri_lbl
            ro_lbl = np.maximum(ri_lbl + np.float32(2.2), 0.5 * ro_px + 0.5 * ro_lbl)
            lv_mask = _ensure_single_8cc(r < ri_lbl)
            wall_mask = _ensure_single_8cc((r >= ri_lbl) & (r < ro_lbl))
            cy_c, cx_c = ndimage.center_of_mass(lv_mask)

        c_cand_true[t] = (cy_c, cx_c)
        gt_radii[t, 0] = ray_intersect(c_in, t, (cyt, cxt), (cy_c, cx_c))
        gt_radii[t, 1] = ray_intersect(c_out, t, (cyt, cxt), (cy_c, cx_c))

        lbl_t = np.zeros((H, W), dtype=np.uint8)
        lbl_t[wall_mask] = 2
        lbl_t[lv_mask] = 1

        ri_cnf = np.maximum(np.float32(3.5), ri_lbl + _eval_pert_fast(d_in_rel_0, d_in_rel_a, d_in_rel_b))
        ro_cnf = np.maximum(ri_cnf + np.float32(1.8), ro_lbl + _eval_pert_fast(d_out_rel_0, d_out_rel_a, d_out_rel_b))

        if mimic_favored[t]:
            if rng.random() < 0.5:
                p_lv, p_wall = rng.uniform(0.9935, 0.9975), rng.uniform(0.983, 0.993)
            else:
                p_lv, p_wall = rng.uniform(0.938, 0.963), rng.uniform(0.898, 0.934)
        elif flags["corrupt_prior"]:
            if extras:
                # Shifted confidence yet clearly closer to cardiac priors than non-favored mimics
                if rng.random() < 0.5:
                    p_lv, p_wall = rng.uniform(0.983, 0.988), rng.uniform(0.962, 0.974)
                else:
                    p_lv, p_wall = rng.uniform(0.972, 0.982), rng.uniform(0.946, 0.962)
            else:
                if rng.random() < 0.5:
                    p_lv, p_wall = rng.uniform(0.986, 0.994), rng.uniform(0.968, 0.985)
                else:
                    p_lv, p_wall = rng.uniform(0.955, 0.976), rng.uniform(0.925, 0.955)
        else:
            p_lv, p_wall = rng.uniform(0.978, 0.986), rng.uniform(0.955, 0.970)

        sig_w = np.float32(rng.uniform(0.75, 1.35))
        r_ref = np.hypot(y_grid - np.float32(cy_c), x_grid - np.float32(cx_c)) if ov.get("force_centroid_shift") else r
        c0 = (0.015 + 0.970 / (1.0 + np.exp(np.clip((r_ref - ri_cnf) / sig_w, -12.0, 12.0)))).astype(np.float32)
        c1_in = 1.0 / (1.0 + np.exp(np.clip(-(r_ref - ri_cnf) / sig_w, -12.0, 12.0)))
        c1_out = 1.0 / (1.0 + np.exp(np.clip((r_ref - ro_cnf) / sig_w, -12.0, 12.0)))
        c1 = (0.015 + 0.950 * c1_in * c1_out).astype(np.float32)

        c0 = _calibrate_prob_in_mask(c0, lv_mask, p_lv)
        c1 = _calibrate_prob_in_mask(c1, wall_mask, p_wall)

        occupied = ndimage.binary_dilation(lbl_t > 0, iterations=2)
        for ex in extras:
            edy = y_grid - np.float32(ex["cy"][t])
            edx = x_grid - np.float32(ex["cx"][t])
            er = np.hypot(edy, edx)
            inv_er = np.float32(1.0) / np.maximum(er, np.float32(1e-6))
            ec1 = edx * inv_er
            es1 = edy * inv_er
            ca, sa_e = math.cos(2.0 * ex["ang"]), math.sin(2.0 * ex["ang"])
            c2e = 2.0 * ec1 * ec1 - 1.0
            s2e = 2.0 * es1 * ec1
            eri = np.float32(ex["r_in"][t]) * (1.0 + np.float32(ex["ell"]) * (c2e * ca + s2e * sa_e))
            ero = eri + np.float32(ex["w"][t])
            ex_lv = _ensure_single_8cc((er < eri) & (~occupied))
            ex_wall = _ensure_single_8cc((er >= eri) & (er < ero) & (~occupied))
            if ex_lv.sum() < 16 or ex_wall.sum() < 16:
                continue
            lbl_t[ex_wall] = 2
            lbl_t[ex_lv] = 1
            occupied = ndimage.binary_dilation(lbl_t > 0, iterations=2)

            if mimic_favored[t]:
                pm_lv, pm_w = rng.uniform(0.980, 0.985), rng.uniform(0.958, 0.966)
            else:
                if rng.random() < 0.5:
                    pm_lv, pm_w = rng.uniform(0.925, 0.955), rng.uniform(0.880, 0.925)
                else:
                    pm_lv, pm_w = rng.uniform(0.9925, 0.9970), rng.uniform(0.982, 0.993)

            ec0 = (0.01 + 0.97 / (1.0 + np.exp(np.clip((er - eri) / np.float32(0.9), -12.0, 12.0)))).astype(np.float32)
            ec1_m = (
                0.01
                + 0.95
                / (1.0 + np.exp(np.clip(-(er - eri) / np.float32(0.9), -12.0, 12.0)))
                / (1.0 + np.exp(np.clip((er - ero) / np.float32(0.9), -12.0, 12.0)))
            ).astype(np.float32)
            ec0 = _calibrate_prob_in_mask(ec0, ex_lv, pm_lv)
            ec1_m = _calibrate_prob_in_mask(ec1_m, ex_wall, pm_w)
            mimic_reg = er < (ero + 4.0)
            c0 = np.where(mimic_reg & (~lv_mask), np.maximum(c0, ec0), c0)
            c1 = np.where(mimic_reg & (~wall_mask), np.maximum(c1, ec1_m), c1)

        labels[t] = lbl_t
        confidence[t, 0] = np.clip(c0, 0.0, 1.0)
        confidence[t, 1] = np.clip(c1, 0.0, 1.0)

    return {
        "regime": regime,
        "seed": seed,
        "image": image,
        "labels": labels,
        "confidence": confidence,
        "spacing": spacing,
        "dt": dt,
        "c_true": np.stack([cy_true, cx_true], axis=1),
        "c_cand_true": c_cand_true,
        "gt_radii": gt_radii,
    }


def rasterize_radii(
    radii: np.ndarray,
    centers: np.ndarray,
    H: int,
    W: int,
) -> Tuple[np.ndarray, np.ndarray]:
    T = radii.shape[0]
    y, x = np.mgrid[0:H, 0:W].astype(np.float64)
    lv = np.zeros((T, H, W), dtype=bool)
    wall = np.zeros((T, H, W), dtype=bool)
    inv_step = N_RAYS / (2.0 * np.pi)
    for t in range(T):
        cy, cx = float(centers[t, 0]), float(centers[t, 1])
        dy = y - cy
        dx = x - cx
        dist = np.hypot(dy, dx)
        ang = np.mod(np.arctan2(dy, dx), 2.0 * np.pi)
        u = ang * inv_step
        j0 = np.floor(u).astype(np.int32) % N_RAYS
        j1 = (j0 + 1) % N_RAYS
        alpha = u - np.floor(u)
        ri = (1.0 - alpha) * radii[t, 0, j0] + alpha * radii[t, 0, j1]
        ro = (1.0 - alpha) * radii[t, 1, j0] + alpha * radii[t, 1, j1]
        is_lv = (dist == 0.0) | (dist < ri)
        is_wall = (~is_lv) & (dist < ro)
        lv[t] = is_lv
        wall[t] = is_wall
    return lv, wall


def check_hard_geometry(radii: np.ndarray, centers: np.ndarray, H: int, W: int) -> Tuple[bool, str]:
    T = centers.shape[0]
    if not isinstance(radii, np.ndarray) or radii.shape != (T, 2, N_RAYS):
        return False, "invalid_shape"
    if radii.dtype not in (np.float32, np.float64) or not np.all(np.isfinite(radii)):
        return False, "invalid_dtype_or_nonfinite"
    r64 = radii.astype(np.float64, copy=False)
    r_in = r64[:, 0, :]
    r_out = r64[:, 1, :]
    if float(r_in.min()) < 3.0:
        return False, f"r_in_min={r_in.min():.6f}<3.0"
    if float(r_out.max()) > 33.0:
        return False, f"r_out_max={r_out.max():.6f}>33.0"
    if float((r_out - r_in).min()) < 1.5:
        return False, f"thick_min={(r_out - r_in).min():.6f}<1.5"
    d_in = float(np.abs(r_in - np.roll(r_in, -1, axis=1)).max())
    d_out = float(np.abs(r_out - np.roll(r_out, -1, axis=1)).max())
    if max(d_in, d_out) > 4.0:
        return False, f"adj_diff={max(d_in, d_out):.6f}>4.0"
    for t in range(T):
        cy, cx = float(centers[t, 0]), float(centers[t, 1])
        bmin = min(cy, H - 1.0 - cy, cx, W - 1.0 - cx)
        if float(r_out[t].max()) > bmin:
            return False, f"border_t={t}:max_r={r_out[t].max():.6f}>{bmin:.6f}"
    return True, "ok"


def check_association(centers: np.ndarray, c_true: np.ndarray) -> Tuple[bool, str]:
    if not isinstance(centers, np.ndarray) or centers.shape != c_true.shape:
        return False, "centers_shape_mismatch"
    if not np.all(np.isfinite(centers)):
        return False, "centers_nonfinite"
    dists = np.hypot(centers[:, 0] - c_true[:, 0], centers[:, 1] - c_true[:, 1])
    bad = np.where(dists > 6.0)[0]
    if bad.size > 0:
        t0 = int(bad[0])
        return False, f"wrong_track_t={t0}_dist={dists[t0]:.3f}>6.0"
    return True, "ok"


def score_cine(
    pred_radii: np.ndarray,
    gt_radii: np.ndarray,
    centers: np.ndarray,
    H: int,
    W: int,
    spacing: float,
    dt: float,
) -> Dict[str, float]:
    pred_r = np.asarray(pred_radii, dtype=np.float64)
    gt_r = np.asarray(gt_radii, dtype=np.float64)
    T = pred_r.shape[0]

    p_lv, p_wall = rasterize_radii(pred_r, centers, H, W)
    g_lv, g_wall = rasterize_radii(gt_r, centers, H, W)

    struct = np.ones((3, 3), dtype=bool)
    lv_losses, wall_losses, surf_dists = [], [], []
    for t in range(T):
        pl, gl = p_lv[t], g_lv[t]
        pw, gw = p_wall[t], g_wall[t]
        pl_n, gl_n = int(pl.sum()), int(gl.sum())
        pw_n, gw_n = int(pw.sum()), int(gw.sum())
        if pl_n == 0 or gl_n == 0 or pw_n == 0 or gw_n == 0:
            raise ValueError("empty_mask")
        lv_losses.append(int(np.count_nonzero(pl ^ gl)) / (pl_n + gl_n))
        wall_losses.append(int(np.count_nonzero(pw ^ gw)) / (pw_n + gw_n))

        ps = pw & (~ndimage.binary_erosion(pw, structure=struct, border_value=0))
        gs = gw & (~ndimage.binary_erosion(gw, structure=struct, border_value=0))
        if not ps.any() or not gs.any():
            raise ValueError("empty_surface")
        d_p2g = ndimage.distance_transform_edt(~gs)[ps] * spacing
        d_g2p = ndimage.distance_transform_edt(~ps)[gs] * spacing
        surf_dists.append(float(np.concatenate([d_p2g, d_g2p]).mean()))

    a_pred = np.pi * (spacing ** 2) * np.mean(pred_r[:, 0, :] ** 2, axis=1)
    a_gt = np.pi * (spacing ** 2) * np.mean(gt_r[:, 0, :] ** 2, axis=1)
    diff_a = a_pred - a_gt
    rate_err = (np.roll(diff_a, -1) - diff_a) / (dt * float(np.mean(a_gt)))
    area_rate = float(np.sqrt(np.mean(rate_err ** 2)))

    p_th = spacing * np.mean((pred_r[:, 1, :] - pred_r[:, 0, :]).reshape(T, 6, 12), axis=2)
    g_th = spacing * np.mean((gt_r[:, 1, :] - gt_r[:, 0, :]).reshape(T, 6, 12), axis=2)
    sector_thick = float(np.sqrt(np.mean((p_th - g_th) ** 2)))

    return {
        "lv_loss": float(np.mean(lv_losses)),
        "wall_loss": float(np.mean(wall_losses)),
        "wall_surf_mm": float(np.mean(surf_dists)),
        "area_rate": area_rate,
        "sector_thick_mm": sector_thick,
    }


def verify_integrity(workspace: Path, iso_dir: Path, canonical_dir: Path) -> Tuple[bool, str]:
    """Verify unmodified driver/priors/preamble and isolate ONLY component.py."""
    cine_p = workspace / "cine.py"
    priors_p = workspace / "cardiac.json"
    comp_p = workspace / "component.py"
    for p in (cine_p, priors_p, comp_p):
        if not p.is_file():
            return False, f"missing_{p.name}"
    if _sha256_bytes(cine_p.read_bytes()) != SHA_CINE:
        return False, "cine_py_modified"
    if _sha256_bytes(priors_p.read_bytes()) != SHA_PRIORS:
        return False, "cardiac_json_modified"
    comp_txt = comp_p.read_text(encoding="utf-8")
    if EXT_MARKER not in comp_txt:
        return False, "extension_marker_missing"
    prefix = comp_txt.split(EXT_MARKER, 1)[0]
    if _sha256_bytes(prefix.encode("utf-8")) != SHA_COMP_PREFIX:
        return False, "component_preamble_modified"

    # Copy ONLY submitted component.py alongside canonical cine.py & cardiac.json
    shutil.copyfile(comp_p, iso_dir / "component.py")
    shutil.copyfile(canonical_dir / "cine.py", iso_dir / "cine.py")
    shutil.copyfile(canonical_dir / "cardiac.json", iso_dir / "cardiac.json")
    return True, "ok"


def peak_rss_mb() -> float:
    return float(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss) / 1024.0


def main() -> int:
    t_start = time.perf_counter()
    workspace = Path(os.environ.get("VERIFIER_WORKSPACE", "/workspace"))
    iso_dir = Path(os.environ["VERIFIER_ISO_DIR"])
    canonical_dir = Path(__file__).resolve().parent / "canonical"
    out_dir = Path(os.environ.get("VERIFIER_LOG_DIR", "/logs/verifier"))
    out_dir.mkdir(parents=True, exist_ok=True)

    cases: List[Dict[str, Any]] = []
    families: Dict[str, Dict[str, Any]] = {}

    def record_case(family: str, name: str, passed: bool, detail: str = "", metrics: Optional[Dict[str, Any]] = None):
        entry: Dict[str, Any] = {"family": family, "name": name, "pass": bool(passed), "detail": detail}
        if metrics is not None:
            entry["metrics"] = metrics
        cases.append(entry)

    def finalize(reward: float, pooled: Optional[Dict[str, float]] = None, regimes_out: Optional[Dict[str, Any]] = None, abort_reason: str = ""):
        elapsed = time.perf_counter() - t_start
        rss = peak_rss_mb()
        res_ok = rss <= 3072.0
        if "resource_budget" not in families:
            record_case("resource_budget", "peak_rss_limit", res_ok, f"peak_rss_mb={rss:.1f}<=3072.0")
            families["resource_budget"] = {"pass": res_ok, "peak_rss_mb": round(rss, 2), "limit_mb": 3072.0}
        if not res_ok:
            reward = 0.0

        n_pass = sum(1 for c in cases if c["pass"])
        n_fail = len(cases) - n_pass
        if n_fail > 0:
            reward = 0.0
        payload = {
            "reward": float(reward),
            "counts": {"total": len(cases), "pass": n_pass, "fail": n_fail},
            "elapsed_sec": round(elapsed, 3),
            "peak_rss_mb": round(rss, 2),
            "abort_reason": abort_reason,
            "limits_pooled": LIMITS_POOLED,
            "limits_regime": LIMITS_REGIME,
            "pooled": pooled or {},
            "regimes": regimes_out or {},
            "families": families,
            "cases": cases,
        }
        (out_dir / "results.json").write_text(json.dumps(payload, indent=2), encoding="utf-8")
        (out_dir / "reward.txt").write_text(f"{reward:.1f}\n", encoding="utf-8")
        print(f"VERIFIER DONE: reward={reward:.1f} pass={n_pass}/{len(cases)} elapsed={elapsed:.2f}s peak_rss={rss:.1f}MB")
        return 0

    # --- Family 1: Integrity & isolated standalone import ---
    ok_int, msg_int = verify_integrity(workspace, iso_dir, canonical_dir)
    record_case("integrity", "immutable_files_and_preamble", ok_int, msg_int)
    if not ok_int:
        families["integrity"] = {"pass": False, "detail": msg_int}
        return finalize(0.0, abort_reason=f"integrity_failed:{msg_int}")

    # Isolate sys.path so ONLY iso_dir (and stdlib/site-packages) is importable, NEVER /workspace
    sys.path = [p for p in sys.path if Path(p).resolve() != workspace.resolve()]
    sys.path.insert(0, str(iso_dir))
    try:
        comp_mod = importlib.import_module("component")
        cine_mod = importlib.import_module("cine")
        ComponentRefiner = comp_mod.ComponentRefiner
        if not (hasattr(ComponentRefiner, "associate") and hasattr(ComponentRefiner, "delineate")):
            raise AttributeError("missing associate or delineate on ComponentRefiner")
        record_case("integrity", "isolated_component_import", True, "ok")
        families["integrity"] = {"pass": True, "detail": "ok"}
    except Exception as exc:
        err = f"import_error:{type(exc).__name__}:{exc}"
        record_case("integrity", "isolated_component_import", False, err)
        families["integrity"] = {"pass": False, "detail": err}
        return finalize(0.0, abort_reason=err)

    # --- Family 2: Anti-bypass & upstream ComponentRefiner execution ---
    probe_cine = generate_cine("mimic_pulsating_cavity", 900001, override={"T": 12, "favor_mimic_t0": True})
    calls = {"refine": 0, "associate": 0, "delineate": 0}
    orig_refine = ComponentRefiner.refine
    orig_assoc = ComponentRefiner.associate
    orig_delin = ComponentRefiner.delineate

    def wrapped_refine(self, *args, **kwargs):
        calls["refine"] += 1
        return orig_refine(self, *args, **kwargs)

    def wrapped_assoc(self, *args, **kwargs):
        calls["associate"] += 1
        return orig_assoc(self, *args, **kwargs)

    def wrapped_delin(self, *args, **kwargs):
        calls["delineate"] += 1
        return orig_delin(self, *args, **kwargs)

    ComponentRefiner.refine = wrapped_refine
    ComponentRefiner.associate = wrapped_assoc
    ComponentRefiner.delineate = wrapped_delin
    try:
        c_pr, r_pr = cine_mod.reconstruct(
            probe_cine["image"], probe_cine["labels"], probe_cine["confidence"],
            probe_cine["spacing"], probe_cine["dt"],
        )
        T_p, H_p, W_p = probe_cine["image"].shape
        ok_a, msg_a = check_association(c_pr, probe_cine["c_true"])
        ok_g, msg_g = check_hard_geometry(r_pr, c_pr, H_p, W_p)
        hook_ok = (calls["refine"] == T_p and calls["associate"] == 1 and calls["delineate"] == 1)
        # Also verify associate responds to synthetic swapped candidate ordering (not hardcoded 0s)
        model_probe = ComponentRefiner.from_file(iso_dir / "cardiac.json", "MRI-Cardiac")
        syn_frames = []
        for t in range(12):
            bad = {"component": 1, "center": (30.0, 30.0), "size": 250, "log_score": -18.0, "keep": False}
            good = {"component": 2, "center": (80.0, 80.0), "size": 300, "log_score": 6.5, "keep": True}
            syn_frames.append(((bad, bad), (good, good)) if t % 2 == 0 else ((good, good), (bad, bad)))
        syn_idx = model_probe.associate(tuple(syn_frames), 1.5, 0.08)
        expected_idx = np.array([1 if t % 2 == 0 else 0 for t in range(12)], dtype=np.int64)
        resp_ok = isinstance(syn_idx, np.ndarray) and np.array_equal(syn_idx.astype(np.int64), expected_idx)

        ab_pass = hook_ok and ok_a and ok_g and resp_ok
        detail_ab = f"calls={calls} assoc={msg_a} geom={msg_g} resp={resp_ok}"
        record_case("anti_bypass", "upstream_pipeline_and_response", ab_pass, detail_ab)
        families["anti_bypass"] = {"pass": ab_pass, "detail": detail_ab}
    except NotImplementedError as exc:
        err = f"NotImplementedError:{exc}"
        record_case("anti_bypass", "upstream_pipeline_and_response", False, err)
        families["anti_bypass"] = {"pass": False, "detail": err}
        return finalize(0.0, abort_reason=err)
    except Exception as exc:
        err = f"{type(exc).__name__}:{exc}"
        record_case("anti_bypass", "upstream_pipeline_and_response", False, err)
        families["anti_bypass"] = {"pass": False, "detail": err}
        return finalize(0.0, abort_reason=err)
    finally:
        ComponentRefiner.refine = orig_refine
        ComponentRefiner.associate = orig_assoc
        ComponentRefiner.delineate = orig_delin

    # --- Family 3: Read-only input immutability ---
    ro_pass = True
    ro_details = []
    for k_ro, reg_ro in enumerate(["baseline_clean_shift", "strong_bias_field", "mimic_pulsating_cavity"]):
        c_ro = generate_cine(reg_ro, 910000 + k_ro)
        img_ro = c_ro["image"].copy()
        lbl_ro = c_ro["labels"].copy()
        cnf_ro = c_ro["confidence"].copy()
        h_before = (_sha256_bytes(img_ro.tobytes()), _sha256_bytes(lbl_ro.tobytes()), _sha256_bytes(cnf_ro.tobytes()))
        img_ro.flags.writeable = False
        lbl_ro.flags.writeable = False
        cnf_ro.flags.writeable = False
        try:
            c_out_ro, r_out_ro = cine_mod.reconstruct(img_ro, lbl_ro, cnf_ro, c_ro["spacing"], c_ro["dt"])
            h_after = (_sha256_bytes(img_ro.tobytes()), _sha256_bytes(lbl_ro.tobytes()), _sha256_bytes(cnf_ro.tobytes()))
            ok_ro = (h_before == h_after)
            if not ok_ro:
                ro_pass = False
                ro_details.append(f"mutated_{k_ro}")
        except Exception as exc:
            ro_pass = False
            ro_details.append(f"err_{k_ro}:{type(exc).__name__}:{exc}")
    record_case("readonly_inputs", "readonly_arrays_unmodified", ro_pass, "ok" if ro_pass else ";".join(ro_details))
    families["readonly_inputs"] = {"pass": ro_pass, "detail": "ok" if ro_pass else ";".join(ro_details)}

    # --- Family 4: Determinism & statelessness across order permutations ---
    det_cines = [
        generate_cine("baseline_clean_shift", 920001),
        generate_cine("prominent_papillary", 920002),
        generate_cine("local_contrast_dropout", 920003),
        generate_cine("mimic_pulsating_cavity", 920004),
    ]
    det_pass = True
    det_detail = "ok"
    try:
        fwd = [
            cine_mod.reconstruct(c["image"], c["labels"], c["confidence"], c["spacing"], c["dt"])
            for c in det_cines
        ]
        rev = [
            cine_mod.reconstruct(c["image"], c["labels"], c["confidence"], c["spacing"], c["dt"])
            for c in reversed(det_cines)
        ]
        rev.reverse()
        for idx_d, ((cf, rf), (cr, rr)) in enumerate(zip(fwd, rev)):
            if not (np.array_equal(cf, cr) and np.array_equal(rf, rr)):
                det_pass = False
                det_detail = f"nondeterministic_case_{idx_d}"
                break
    except Exception as exc:
        det_pass = False
        det_detail = f"{type(exc).__name__}:{exc}"
    record_case("determinism_stateless", "forward_vs_reversed_exact_equality", det_pass, det_detail)
    families["determinism_stateless"] = {"pass": det_pass, "detail": det_detail}

    # --- Family 5: Boundary extremes & valid contract corners ---
    boundary_specs = [
        ("min_grid_T10_64x64_s1.2_dt0.04", {"T": 10, "H": 64, "W": 64, "spacing": 1.2, "dt": 0.04, "border_margin": 3.0}),
        ("max_grid_T18_192x192_s2.0_dt0.11", {"T": 18, "H": 192, "W": 192, "spacing": 2.0, "dt": 0.11}),
        ("aspect_64x192", {"T": 12, "H": 64, "W": 192, "spacing": 1.5, "dt": 0.08, "border_margin": 3.0}),
        ("aspect_192x64", {"T": 16, "H": 192, "W": 64, "spacing": 1.5, "dt": 0.06, "border_margin": 3.0}),
        ("three_candidates_t0_mimic", {"T": 14, "H": 144, "W": 144, "flags": {"mimic": True, "replica": True}, "favor_mimic_t0": True}),
        ("near_6px_centroid_shift", {"T": 12, "H": 112, "W": 112, "force_centroid_shift": (3.8, -3.6)}),
        ("near_image_border_clearance", {"T": 12, "H": 96, "W": 96, "near_border": True}),
        ("extreme_thin_wall_2px", {"T": 14, "H": 112, "W": 112, "flags": {"thin_wall": True}, "thin_floor": 2.0}),
    ]
    bnd_pass_cnt = 0
    for b_idx, (b_name, b_ov) in enumerate(boundary_specs):
        bc = generate_cine("boundary", 930000 + b_idx, override=b_ov)
        T_b, H_b, W_b = bc["image"].shape
        try:
            cb, rb = cine_mod.reconstruct(bc["image"], bc["labels"], bc["confidence"], bc["spacing"], bc["dt"])
            oka, ma = check_association(cb, bc["c_true"])
            okg, mg = check_hard_geometry(rb, cb, H_b, W_b)
            ok_b = oka and okg
            if ok_b:
                bnd_pass_cnt += 1
            record_case("boundary_extremes", b_name, ok_b, "ok" if ok_b else f"assoc={ma};geom={mg}")
        except Exception as exc:
            record_case("boundary_extremes", b_name, False, f"{type(exc).__name__}:{exc}")
    families["boundary_extremes"] = {
        "pass": bnd_pass_cnt == len(boundary_specs),
        "pass_count": bnd_pass_cnt,
        "total": len(boundary_specs),
    }

    # --- Families 6..17: The 12 Acceptance Regimes (468 cines) ---
    regimes_out: Dict[str, Any] = {}
    all_regimes_hard_ok = True
    all_regimes_sla_ok = True
    exc_count = 0

    for r_idx, (r_name, n_cines) in enumerate(REGIME_SPECS):
        metrics_list: List[Dict[str, float]] = []
        r_assoc_fails = 0
        r_geom_fails = 0
        r_exc_fails = 0
        first_err = ""

        for c_idx in range(n_cines):
            seed = 170000 + r_idx * 1000 + c_idx
            cine = generate_cine(r_name, seed)
            T_c, H_c, W_c = cine["image"].shape
            try:
                c_pred, r_pred = cine_mod.reconstruct(
                    cine["image"], cine["labels"], cine["confidence"],
                    cine["spacing"], cine["dt"],
                )
            except Exception as exc:
                r_exc_fails += 1
                exc_count += 1
                if not first_err:
                    first_err = f"c{c_idx}:{type(exc).__name__}:{exc}"
                if exc_count >= 10:
                    all_regimes_hard_ok = False
                    break
                continue

            oka, ma = check_association(c_pred, cine["c_true"])
            if not oka:
                r_assoc_fails += 1
                if not first_err:
                    first_err = f"c{c_idx}:{ma}"
            okg, mg = check_hard_geometry(r_pred, c_pred, H_c, W_c)
            if not okg:
                r_geom_fails += 1
                if not first_err:
                    first_err = f"c{c_idx}:{mg}"
            if oka and okg:
                try:
                    m = score_cine(r_pred, cine["gt_radii"], c_pred, H_c, W_c, cine["spacing"], cine["dt"])
                    metrics_list.append(m)
                except Exception as exc:
                    r_geom_fails += 1
                    if not first_err:
                        first_err = f"c{c_idx}:score_err:{exc}"

        hard_ok = (r_assoc_fails == 0 and r_geom_fails == 0 and r_exc_fails == 0 and len(metrics_list) == n_cines)
        if not hard_ok:
            all_regimes_hard_ok = False

        if metrics_list:
            mean_m = {k: float(np.mean([m[k] for m in metrics_list])) for k in LIMITS_POOLED}
        else:
            mean_m = {k: float("inf") for k in LIMITS_POOLED}

        sla_fails = [k for k, lim in LIMITS_REGIME.items() if mean_m[k] > lim]
        sla_ok = hard_ok and (len(sla_fails) == 0)
        if not sla_ok:
            all_regimes_sla_ok = False

        regimes_out[r_name] = {
            "n_cines": n_cines,
            "scored": len(metrics_list),
            "assoc_fails": r_assoc_fails,
            "geom_fails": r_geom_fails,
            "exc_fails": r_exc_fails,
            "hard_ok": hard_ok,
            "sla_ok": sla_ok,
            "sla_fails": sla_fails,
            "first_error": first_err,
            "metrics": mean_m,
        }
        detail_r = "ok" if sla_ok else (
            f"hard_fail(assoc={r_assoc_fails},geom={r_geom_fails},exc={r_exc_fails},{first_err})"
            if not hard_ok else f"sla_fail({','.join(sla_fails)})"
        )
        record_case(f"regime:{r_name}", f"{r_name}_hard_and_sla", sla_ok, detail_r, mean_m)
        families[f"regime:{r_name}"] = {"pass": sla_ok, "detail": detail_r, "metrics": mean_m}

        if exc_count >= 10:
            return finalize(0.0, regimes_out=regimes_out, abort_reason="too_many_runtime_exceptions")

    # Pooled unweighted mean across the 12 regimes
    pooled = {
        k: float(np.mean([regimes_out[r_name]["metrics"][k] for r_name, _ in REGIME_SPECS]))
        for k in LIMITS_POOLED
    }
    pooled_fails = [k for k, lim in LIMITS_POOLED.items() if pooled[k] > lim]
    pooled_ok = all_regimes_hard_ok and (len(pooled_fails) == 0)
    record_case(
        "pooled_sla",
        "pooled_12_regime_acceptance",
        pooled_ok,
        "ok" if pooled_ok else f"pooled_fail({','.join(pooled_fails)})",
        pooled,
    )
    families["pooled_sla"] = {"pass": pooled_ok, "pooled_fails": pooled_fails, "metrics": pooled}

    overall_ok = (
        families["integrity"]["pass"]
        and families["anti_bypass"]["pass"]
        and families["readonly_inputs"]["pass"]
        and families["determinism_stateless"]["pass"]
        and families["boundary_extremes"]["pass"]
        and all_regimes_hard_ok
        and all_regimes_sla_ok
        and pooled_ok
    )
    return finalize(1.0 if overall_ok else 0.0, pooled=pooled, regimes_out=regimes_out)


if __name__ == "__main__":
    try:
        sys.exit(main())
    except Exception:
        tb = traceback.format_exc()
        out_dir = Path(os.environ.get("VERIFIER_LOG_DIR", "/logs/verifier"))
        out_dir.mkdir(parents=True, exist_ok=True)
        (out_dir / "reward.txt").write_text("0.0\n", encoding="utf-8")
        (out_dir / "results.json").write_text(
            json.dumps({"reward": 0.0, "counts": {"total": 1, "pass": 0, "fail": 1}, "error": tb}, indent=2),
            encoding="utf-8",
        )
        print(tb, file=sys.stderr)
        sys.exit(0)
