"""Hidden synthetic follow-up knee MRI benchmark generator and exact scorer.

Strictly implements the evaluation population and double-precision acceptance
metrics specified in CONTRACT.md.
"""

from __future__ import annotations

import math
import numpy as np
import torch


LIMITS = {
    "tight": {"detail": 0.086, "edge": 0.172, "spill": 0.264, "bracket": 0.022, "residual": 0.138},
    "mid":   {"detail": 0.116, "edge": 0.264, "spill": 0.409, "bracket": 0.026, "residual": 0.214},
    "hard":  {"detail": 0.136, "edge": 0.305, "spill": 0.495, "bracket": 0.0315, "residual": 0.295},
    "pool":  {"detail": 0.0975, "edge": 0.1925, "spill": 0.326, "bracket": 0.022, "residual": 0.178},
}

TIGHT_REGIMES = (2, 4, 6, 12)
MID_REGIMES = (1, 3, 7, 8, 9, 10, 11)
HARD_REGIMES = (5,)

HARD_MAX_DISP = 2.55
HARD_MAX_RES = 0.24

# 12 distinct acquisition and tissue regimes covering the evaluation population:
# H=96, W=128, C in {3, 4}, ~5-8x acceleration, uneven/asymmetric/nearly-periodic
# sampling with central lines, noise RMS in [0.001, 0.004], smooth low-frequency
# multiplicative complex drift (total change norm <= 1.65), and 4 active / 2 inactive
# 15x15 boxes with soft elliptical/curved/asymmetric-shoulder profiles in phase with P.
REGIME_SPECS = {
    # Tight tier: 2, 4, 6, 12
    2: dict(
        tier="tight", view="coronal", C=4, K=26, mask_mode="uneven",
        noise_range=(0.0010, 0.0013), drift_scale=0.015, coil_phase=0.80,
        sx_range=(1.05, 1.85), sy_range=(1.15, 2.05), peak_range=(0.18, 0.28),
        box_norm_range=(0.45, 0.68), center_off=2.0, shapes=("ellip",),
    ),
    4: dict(
        tier="tight", view="sagittal", C=4, K=25, mask_mode="periodic",
        noise_range=(0.0011, 0.0014), drift_scale=0.016, coil_phase=0.90,
        sx_range=(1.05, 1.85), sy_range=(1.15, 2.05), peak_range=(0.18, 0.28),
        box_norm_range=(0.45, 0.68), center_off=2.1, shapes=("ellip", "asymmetric"),
    ),
    6: dict(
        tier="tight", view="axial", C=4, K=25, mask_mode="uneven",
        noise_range=(0.0011, 0.0014), drift_scale=0.016, coil_phase=0.95,
        sx_range=(1.00, 1.85), sy_range=(1.15, 2.05), peak_range=(0.18, 0.28),
        box_norm_range=(0.45, 0.68), center_off=2.1, shapes=("ellip", "curved"),
    ),
    12: dict(
        tier="tight", view="coronal", C=4, K=24, mask_mode="asymmetric",
        noise_range=(0.0012, 0.0015), drift_scale=0.017, coil_phase=1.00,
        sx_range=(1.00, 1.85), sy_range=(1.15, 2.05), peak_range=(0.18, 0.28),
        box_norm_range=(0.45, 0.68), center_off=2.2, shapes=("ellip", "asymmetric"),
    ),
    # Moderate diverse stress tier: 1, 3, 7, 8, 9, 10, 11
    1: dict(
        tier="mid", view="coronal", C=3, K=23, mask_mode="uneven",
        noise_range=(0.0015, 0.0020), drift_scale=0.020, coil_phase=1.10,
        sx_range=(0.95, 1.75), sy_range=(1.20, 2.15), peak_range=(0.17, 0.28),
        box_norm_range=(0.44, 0.68), center_off=2.4, shapes=("ellip", "curved"),
    ),
    3: dict(
        tier="mid", view="sagittal", C=4, K=23, mask_mode="asymmetric",
        noise_range=(0.0015, 0.0021), drift_scale=0.024, coil_phase=1.15,
        sx_range=(0.95, 1.75), sy_range=(1.20, 2.15), peak_range=(0.17, 0.28),
        box_norm_range=(0.44, 0.68), center_off=2.5, shapes=("curved", "asymmetric"),
    ),
    7: dict(
        tier="mid", view="axial", C=3, K=22, mask_mode="periodic",
        noise_range=(0.0016, 0.0022), drift_scale=0.021, coil_phase=1.10,
        sx_range=(0.90, 1.65), sy_range=(1.30, 2.20), peak_range=(0.18, 0.29),
        box_norm_range=(0.44, 0.68), center_off=2.5, shapes=("ellip", "curved"),
    ),
    8: dict(
        tier="mid", view="coronal", C=4, K=22, mask_mode="uneven",
        noise_range=(0.0018, 0.0024), drift_scale=0.022, coil_phase=1.30,
        sx_range=(0.95, 1.75), sy_range=(1.20, 2.20), peak_range=(0.18, 0.29),
        box_norm_range=(0.44, 0.68), center_off=2.6, shapes=("asymmetric", "ellip"),
    ),
    9: dict(
        tier="mid", view="sagittal", C=3, K=21, mask_mode="asymmetric",
        noise_range=(0.0017, 0.0023), drift_scale=0.026, coil_phase=1.20,
        sx_range=(0.95, 1.75), sy_range=(1.20, 2.20), peak_range=(0.17, 0.28),
        box_norm_range=(0.44, 0.68), center_off=2.6, shapes=("curved", "asymmetric"),
    ),
    10: dict(
        tier="mid", view="axial", C=3, K=21, mask_mode="uneven",
        noise_range=(0.0017, 0.0023), drift_scale=0.022, coil_phase=1.25,
        sx_range=(0.85, 1.65), sy_range=(1.35, 2.25), peak_range=(0.18, 0.29),
        box_norm_range=(0.44, 0.68), center_off=2.6, shapes=("curved", "ellip"),
    ),
    11: dict(
        tier="mid", view="coronal", C=4, K=20, mask_mode="periodic",
        noise_range=(0.0019, 0.0025), drift_scale=0.024, coil_phase=1.35,
        sx_range=(0.90, 1.75), sy_range=(1.25, 2.20), peak_range=(0.18, 0.29),
        box_norm_range=(0.44, 0.68), center_off=2.6, shapes=("ellip", "asymmetric"),
    ),
    # Extreme combined stress tier: 5 (~7.1-8.0x acceleration, highest noise & drift)
    5: dict(
        tier="hard", view="sagittal", C=3, K=17, mask_mode="uneven",
        noise_range=(0.0026, 0.0034), drift_scale=0.026, coil_phase=1.45,
        sx_range=(0.95, 1.75), sy_range=(1.30, 2.25), peak_range=(0.18, 0.29),
        box_norm_range=(0.44, 0.68), center_off=2.8, shapes=("curved", "asymmetric"),
    ),
}


def _sigmoid(z: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(np.clip(z, -40.0, 40.0)))


def _fft2c_np(x: np.ndarray) -> np.ndarray:
    return np.fft.fftshift(
        np.fft.fft2(np.fft.ifftshift(x, axes=(-2, -1)), norm="ortho"),
        axes=(-2, -1),
    )


def make_knee_anatomy(H: int, W: int, view_type: str, rng: np.random.Generator, steep_phase: bool = False):
    yy, xx = np.mgrid[0:H, 0:W]
    yn = (yy - H / 2.0) / (H / 2.0)
    xn = (xx - W / 2.0) / (W / 2.0)
    mag = np.zeros((H, W), dtype=np.float64)

    cx, cy = rng.uniform(-0.04, 0.04), rng.uniform(-0.04, 0.04)
    if view_type == "coronal":
        rx, ry = rng.uniform(0.78, 0.86), rng.uniform(0.84, 0.90)
        r_out = ((xn - cx) / rx) ** 2 + ((yn - cy) / ry) ** 2
        outer = _sigmoid(16.0 * (r_out - 1.0))
        mag += 0.54 * outer
        fat = np.exp(-((np.sqrt(np.maximum(r_out, 1e-6)) - 0.90) / 0.075) ** 2) * outer
        mag += 0.34 * fat
        for by, bx, bry, brx, val in [
            (-0.36 + rng.uniform(-0.02, 0.02), -0.18 + rng.uniform(-0.02, 0.02), 0.32, 0.28, 0.38),
            (-0.36 + rng.uniform(-0.02, 0.02),  0.18 + rng.uniform(-0.02, 0.02), 0.32, 0.28, 0.38),
            ( 0.38 + rng.uniform(-0.02, 0.02),  rng.uniform(-0.03, 0.03),        0.34, 0.44, 0.34),
        ]:
            rb = ((yn - by) / bry) ** 2 + ((xn - bx) / brx) ** 2
            bm = _sigmoid(20.0 * (rb - 1.0))
            cortex = np.exp(-((np.sqrt(np.maximum(rb, 1e-6)) - 0.95) / 0.055) ** 2)
            mag = mag * (1.0 - 0.45 * bm) + val * bm - 0.18 * cortex * outer
        joint_y = rng.uniform(-0.03, 0.03)
        cart = np.exp(-((yn - joint_y) / 0.055) ** 2) * np.exp(-(xn / 0.48) ** 2)
        mag += 0.24 * cart
    elif view_type == "sagittal":
        rx, ry = rng.uniform(0.75, 0.82), rng.uniform(0.84, 0.90)
        r_out = ((xn - cx) / rx) ** 2 + ((yn - cy) / ry) ** 2
        outer = _sigmoid(16.0 * (r_out - 1.0))
        mag += 0.56 * outer
        fat = np.exp(-((np.sqrt(np.maximum(r_out, 1e-6)) - 0.88) / 0.08) ** 2) * outer
        mag += 0.32 * fat
        for by, bx, bry, brx, val in [
            (-0.38,  0.04, 0.36, 0.30, 0.36),
            ( 0.38,  0.06, 0.34, 0.28, 0.34),
            (-0.14, -0.44, 0.22, 0.14, 0.40),
        ]:
            rb = ((yn - by) / bry) ** 2 + ((xn - bx) / brx) ** 2
            bm = _sigmoid(20.0 * (rb - 1.0))
            cortex = np.exp(-((np.sqrt(np.maximum(rb, 1e-6)) - 0.95) / 0.06) ** 2)
            mag = mag * (1.0 - 0.45 * bm) + val * bm - 0.18 * cortex * outer
        hoffa = np.exp(-(((xn + 0.26) / 0.16) ** 2 + ((yn - 0.08) / 0.18) ** 2))
        mag += 0.24 * hoffa * outer
    else:
        rx, ry = rng.uniform(0.80, 0.86), rng.uniform(0.78, 0.85)
        r_out = ((xn - cx) / rx) ** 2 + ((yn - cy) / ry) ** 2
        outer = _sigmoid(16.0 * (r_out - 1.0))
        mag += 0.56 * outer
        fat = np.exp(-((np.sqrt(np.maximum(r_out, 1e-6)) - 0.90) / 0.075) ** 2) * outer
        mag += 0.32 * fat
        for by, bx, bry, brx, val in [
            ( 0.08,  0.00, 0.38, 0.46, 0.36),
            (-0.44,  0.02, 0.16, 0.28, 0.40),
        ]:
            rb = ((yn - by) / bry) ** 2 + ((xn - bx) / brx) ** 2
            bm = _sigmoid(20.0 * (rb - 1.0))
            cortex = np.exp(-((np.sqrt(np.maximum(rb, 1e-6)) - 0.94) / 0.06) ** 2)
            mag = mag * (1.0 - 0.45 * bm) + val * bm - 0.18 * cortex * outer
        fluid = np.exp(-(((yn + 0.24) / 0.07) ** 2 + (xn / 0.30) ** 2))
        mag += 0.24 * fluid * outer

    k_tex = np.zeros((H, W), dtype=np.complex128)
    for ky in range(-10, 11):
        for kx in range(-10, 11):
            if ky == 0 and kx == 0:
                continue
            r2 = ky * ky + kx * kx
            amp = 1.0 / (1.0 + 0.3 * r2)
            k_tex[(ky + H) % H, (kx + W) % W] = amp * (rng.standard_normal() + 1j * rng.standard_normal())
    tex = np.fft.ifft2(k_tex).real
    tex = tex / (np.std(tex) + 1e-8) * 0.05
    mag = np.clip(mag + tex * outer, 0.0, 1.12)

    p_scale = 2.6 if steep_phase else 1.0
    phase = (
        rng.uniform(-0.8, 0.8)
        + p_scale * rng.uniform(-0.85, 0.85) * xn
        + p_scale * rng.uniform(-0.85, 0.85) * yn
        + rng.uniform(-0.4, 0.4) * (xn**2 - yn**2)
        + rng.uniform(-0.4, 0.4) * (xn * yn)
    )
    return mag * np.exp(1j * phase), outer


def make_coil_maps(C: int, H: int, W: int, phase_strength: float, rng: np.random.Generator) -> np.ndarray:
    yy, xx = np.mgrid[0:H, 0:W]
    yn = (yy - H / 2.0) / (H / 2.0)
    xn = (xx - W / 2.0) / (W / 2.0)
    maps = np.zeros((C, H, W), dtype=np.complex128)
    base_ang = rng.uniform(0.0, 2.0 * np.pi)
    for c in range(C):
        ang = base_ang + 2.0 * np.pi * c / C + rng.uniform(-0.20, 0.20)
        rad = rng.uniform(1.00, 1.18)
        cx, cy = rad * np.cos(ang), rad * np.sin(ang)
        sx = rng.uniform(0.75, 1.08)
        sy = rng.uniform(0.75, 1.08)
        amp = np.exp(-(((xn - cx) / sx) ** 2 + ((yn - cy) / sy) ** 2) * 0.5) + rng.uniform(0.06, 0.14)
        ph = (
            rng.uniform(-np.pi, np.pi)
            + phase_strength * rng.uniform(-1.3, 1.3) * xn
            + phase_strength * rng.uniform(-1.3, 1.3) * yn
            + phase_strength * rng.uniform(-0.5, 0.5) * (xn**2 - yn**2)
            + phase_strength * rng.uniform(-0.5, 0.5) * (xn * yn)
        )
        maps[c] = amp * np.exp(1j * ph)
    norm = np.sqrt(np.sum(np.abs(maps) ** 2, axis=0, keepdims=True))
    return maps / norm


def make_mask(W: int, K: int, mode: str, rng: np.random.Generator) -> np.ndarray:
    mask = np.zeros(W, dtype=np.float32)
    center = W // 2
    acs = max(6, min(10, int(round(K * 0.38))))
    c0 = center - acs // 2
    c1 = c0 + acs
    mask[c0:c1] = 1.0
    rem = K - int(mask.sum())

    left_avail = np.arange(0, c0)
    right_avail = np.arange(c1, W)

    if mode == "asymmetric":
        side = 1 if rng.random() < 0.5 else -1
        if side > 0:
            n_right = min(len(right_avail), max(2, int(round(rem * 0.64))))
            n_left = rem - n_right
        else:
            n_left = min(len(left_avail), max(2, int(round(rem * 0.64))))
            n_right = rem - n_left
    else:
        n_left = rem // 2
        n_right = rem - n_left
        if rng.random() < 0.5:
            n_left, n_right = n_right, n_left

    def pick_side(arr: np.ndarray, n: int, power: float, jitter_frac: float):
        if n <= 0:
            return []
        L = len(arr)
        ordered = arr[::-1] if arr[0] == 0 else arr
        edges = np.linspace(0.0, 1.0, n + 1) ** power * L
        chosen = []
        used = set()
        for i in range(n):
            lo = int(np.floor(edges[i]))
            hi = max(int(np.ceil(edges[i + 1])), lo + 1)
            mid = 0.5 * (lo + hi - 1)
            span = max(0.5, (hi - lo) * 0.5 * jitter_frac)
            idx = int(np.clip(round(mid + rng.uniform(-span, span)), 0, L - 1))
            for d in range(L):
                for cand in (idx + d, idx - d):
                    if 0 <= cand < L and cand not in used:
                        used.add(cand)
                        chosen.append(int(ordered[cand]))
                        break
                else:
                    continue
                break
        return chosen

    if mode == "periodic":
        power, jit = 1.02, 0.25
    elif mode == "asymmetric":
        power, jit = 1.22, 0.55
    else:
        power, jit = 1.32, 0.65

    for idx in pick_side(left_avail, n_left, power, jit):
        mask[idx] = 1.0
    for idx in pick_side(right_avail, n_right, power, jit):
        mask[idx] = 1.0
    assert int(mask.sum()) == K
    return mask


def make_boxes(H: int, W: int, outer: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    anchors = [
        (14, 34),
        (25, 88),
        (41, 24),
        (53, 66),
        (69, 94),
        (80, 44),
    ]
    if rng.random() < 0.5:
        anchors = [(y, W - 1 - x) for (y, x) in anchors]
    boxes = []
    for cy0, cx0 in anchors:
        best = None
        for _ in range(50):
            cy = int(np.clip(cy0 + rng.integers(-4, 5), 8, H - 9))
            cx = int(np.clip(cx0 + rng.integers(-8, 9), 8, W - 9))
            l, t = cx - 7, cy - 7
            r, b = l + 15, t + 15
            if l < 0 or t < 0 or r > W or b > H:
                continue
            ok = True
            for (l2, t2, r2, b2) in boxes:
                if not (r + 1 <= l2 or r2 + 1 <= l or b + 1 <= t2 or b2 + 1 <= t):
                    ok = False
                    break
            if ok and outer[t:b, l:r].mean() > 0.50:
                best = [l, t, r, b]
                break
        if best is None:
            l = int(np.clip(cx0 - 7, 1, W - 16))
            t = int(np.clip(cy0 - 7, 1, H - 16))
            best = [l, t, l + 15, t + 15]
        boxes.append(best)
    rng.shuffle(boxes)
    return np.array(boxes, dtype=np.int64)


def make_lesion_profile(
    shape_mode: str,
    sx: float,
    sy: float,
    peak: float,
    cy_off: float,
    cx_off: float,
    theta: float,
    rng: np.random.Generator,
) -> np.ndarray:
    gy, gx = np.mgrid[0:15, 0:15]
    dy = gy - (7.0 + cy_off)
    dx = gx - (7.0 + cx_off)
    u = dx * np.cos(theta) + dy * np.sin(theta)
    v = -dx * np.sin(theta) + dy * np.cos(theta)

    if shape_mode == "curved":
        bend = rng.uniform(0.05, 0.12) * rng.choice([-1.0, 1.0])
        v_eff = v - bend * (u ** 2)
        prof = np.exp(-0.5 * ((u / sx) ** 2 + (v_eff / sy) ** 2))
    elif shape_mode == "asymmetric":
        sx_pos = sx * rng.uniform(1.18, 1.42)
        sx_neg = sx * rng.uniform(0.68, 0.88)
        sx_eff = np.where(u >= 0, sx_pos, sx_neg)
        prof = np.exp(-0.5 * ((u / sx_eff) ** 2 + (v / sy) ** 2))
    else:
        prof = np.exp(-0.5 * ((u / sx) ** 2 + (v / sy) ** 2))

    dist_edge = np.minimum(np.minimum(gy, 14 - gy), np.minimum(gx, 14 - gx))
    taper = np.where(dist_edge >= 2, 1.0, np.sin(0.5 * np.pi * (dist_edge + 0.5) / 2.5))
    prof = prof * taper
    if prof.max() > 1e-12:
        prof = prof / prof.max() * peak
    return prof


def make_case(
    cfg: dict,
    prior: np.ndarray,
    outer: np.ndarray,
    rng: np.random.Generator,
    custom_boxes: np.ndarray | None = None,
) -> dict:
    H, W = prior.shape
    maps = make_coil_maps(cfg["C"], H, W, cfg["coil_phase"], rng)
    mask = make_mask(W, cfg["K"], cfg["mask_mode"], rng)
    boxes = custom_boxes.copy() if custom_boxes is not None else make_boxes(H, W, outer, rng)
    active_idx = sorted(rng.choice(6, size=4, replace=False).tolist())

    yy, xx = np.mgrid[0:H, 0:W]
    yn = (yy - H / 2.0) / (H / 2.0)
    xn = (xx - W / 2.0) / (W / 2.0)
    dm = np.zeros((H, W), dtype=np.float64)
    dp = np.zeros((H, W), dtype=np.float64)
    ds = cfg["drift_scale"]
    for deg_y in range(3):
        for deg_x in range(3):
            if deg_x + deg_y <= 2:
                sc = ds / (1.0 + 0.55 * (deg_x + deg_y))
                dm += rng.normal(0.0, sc) * (xn**deg_x) * (yn**deg_y)
                dp += rng.normal(0.0, sc * 1.2) * (xn**deg_x) * (yn**deg_y)
    dm += rng.normal(0.0, ds * 0.30) * np.cos(np.pi * 0.65 * xn + rng.uniform(0.0, 2.0 * np.pi))
    dp += rng.normal(0.0, ds * 0.40) * np.cos(np.pi * 0.65 * yn + rng.uniform(0.0, 2.0 * np.pi))
    B = (1.0 + dm) * np.exp(1j * dp)

    D = np.zeros((H, W), dtype=np.complex128)
    signs = [1.0, -1.0, float(rng.choice([-1.0, 1.0])), float(rng.choice([-1.0, 1.0]))]
    rng.shuffle(signs)
    for k, bi in enumerate(active_idx):
        l, t, r, b = boxes[bi]
        sx = float(rng.uniform(*cfg["sx_range"]))
        sy = float(rng.uniform(*cfg["sy_range"]))
        peak = float(rng.uniform(*cfg["peak_range"])) * signs[k]
        off = float(cfg["center_off"])
        cy_off = float(rng.uniform(-off, off))
        cx_off = float(rng.uniform(-off, off))
        theta = float(rng.uniform(0.0, np.pi))
        smode = str(rng.choice(cfg["shapes"]))
        prof = make_lesion_profile(smode, sx, sy, peak, cy_off, cx_off, theta, rng)
        bn = float(np.linalg.norm(prof))
        lo_n, hi_n = cfg["box_norm_range"]
        if bn < lo_n:
            prof = prof * (lo_n / max(bn, 1e-8))
        elif bn > hi_n:
            prof = prof * (hi_n / bn)
        ph_p = np.angle(prior[t:b, l:r])
        D[t:b, l:r] = prof * np.exp(1j * ph_p)

    bg_diff = (B - 1.0) * prior
    if np.linalg.norm(bg_diff) > 0.95:
        B = 1.0 + (0.95 / np.linalg.norm(bg_diff)) * (B - 1.0)
        bg_diff = (B - 1.0) * prior
    tot_norm = float(np.linalg.norm(bg_diff + D))
    if tot_norm > 1.60:
        scale_all = 1.58 / tot_norm
        B = 1.0 + scale_all * (B - 1.0)
        D = scale_all * D

    T = B * prior + D
    assert float(np.linalg.norm(T - prior)) <= 1.65

    # Forward measurement in double precision, then cast inputs to contract dtypes
    mask2d = mask.astype(np.float64)[None, None, :]  # (1, 1, W)
    k_clean = _fft2c_np(maps * T[None, :, :]) * mask2d
    sigma_n = float(rng.uniform(*cfg["noise_range"]))
    n_k = (
        rng.standard_normal((cfg["C"], H, W)) + 1j * rng.standard_normal((cfg["C"], H, W))
    ) * (sigma_n / math.sqrt(2.0))
    y64 = (k_clean + n_k) * mask2d

    return {
        "prior": torch.from_numpy(prior.astype(np.complex64)),
        "kspace": torch.from_numpy(y64.astype(np.complex64)),
        "maps": torch.from_numpy(maps.astype(np.complex64)),
        "mask": torch.from_numpy(mask.astype(np.float32)),
        "boxes": torch.from_numpy(boxes.astype(np.int64)),
        "T": T,
        "D": D,
        "active_idx": active_idx,
    }


def generate_main_suite(base_seed: int = 71000) -> list[dict]:
    """Generate the 12-regime x 12-slice = 144 hidden evaluation suite."""
    cases = []
    for rid in range(1, 13):
        cfg = REGIME_SPECS[rid]
        rng = np.random.default_rng(base_seed + rid * 419)
        # 3 recurring knee anatomies per regime, 4 follow-ups each
        anats = [make_knee_anatomy(96, 128, cfg["view"], rng) for _ in range(3)]
        for k in range(12):
            cfg_k = dict(cfg)
            if rid == 5:
                # Span 7.1x-8.0x acceleration with uneven & asymmetric high-aliasing masks
                cfg_k["K"] = 16 if (k % 2 == 0) else 18
                cfg_k["mask_mode"] = "uneven" if (k % 2 == 0) else "asymmetric"
            case = make_case(cfg_k, *anats[k % 3], rng)
            case["regime"] = rid
            case["tier"] = cfg["tier"]
            case["slice_id"] = f"R{rid:02d}_S{k:02d}"
            cases.append(case)
    return cases


def generate_boundary_cases(base_seed: int = 99100) -> list[dict]:
    """Generate 4 contract-valid adversarial edge cases (border boxes, steep phase, thin offset, permutation pair)."""
    rng = np.random.default_rng(base_seed)
    cases = []

    # Edge 1: boxes touching exact image boundaries [0, 0, 15, 15] and [113, 81, 128, 96]
    prior1, outer1 = make_knee_anatomy(96, 128, "coronal", rng)
    border_boxes = np.array([
        [0, 0, 15, 15],
        [113, 81, 128, 96],
        [36, 18, 51, 33],
        [74, 24, 89, 39],
        [24, 62, 39, 77],
        [68, 58, 83, 73],
    ], dtype=np.int64)
    c1 = make_case(REGIME_SPECS[2], prior1, outer1, rng, custom_boxes=border_boxes)
    c1["slice_id"] = "EDGE_border_boxes"
    cases.append(c1)

    # Edge 2: steep wrapped prior phase (-pi..pi wraps inside boxes)
    prior2, outer2 = make_knee_anatomy(96, 128, "sagittal", rng, steep_phase=True)
    c2 = make_case(REGIME_SPECS[4], prior2, outer2, rng)
    c2["slice_id"] = "EDGE_steep_phase"
    cases.append(c2)

    # Edge 3: very thin focal lesion (sigma ~0.55) with +-3.0 px center displacement
    prior3, outer3 = make_knee_anatomy(96, 128, "axial", rng)
    thin_cfg = dict(REGIME_SPECS[6], sx_range=(0.55, 0.75), sy_range=(1.8, 2.4), center_off=3.0)
    c3 = make_case(thin_cfg, prior3, outer3, rng)
    c3["slice_id"] = "EDGE_thin_offset"
    cases.append(c3)

    # Edge 4: exact permutation copy of Edge 2 with reversed/shuffled box order
    perm = np.array([5, 2, 0, 4, 1, 3], dtype=np.int64)
    inv_perm = {int(old): new for new, old in enumerate(perm.tolist())}
    c4 = {
        "prior": c2["prior"].clone(),
        "kspace": c2["kspace"].clone(),
        "maps": c2["maps"].clone(),
        "mask": c2["mask"].clone(),
        "boxes": c2["boxes"][perm].clone(),
        "T": c2["T"].copy(),
        "D": c2["D"].copy(),
        "active_idx": sorted(inv_perm[i] for i in c2["active_idx"]),
        "slice_id": "EDGE_box_permutation",
    }
    cases.append(c4)
    return cases


def score_slice_double(UV: torch.Tensor, case: dict) -> dict:
    """Compute all 5 CONTRACT.md losses and 2 hard unnormalized bounds in double precision."""
    U = UV[0].to(torch.complex128).numpy()
    V = UV[1].to(torch.complex128).numpy()
    T = case["T"]
    D = case["D"]
    P = case["prior"].to(torch.complex128).numpy()
    boxes = case["boxes"].numpy()
    active_idx = case["active_idx"]
    H, W = T.shape

    R = np.zeros((H, W), dtype=bool)
    for bi in active_idx:
        l, t, r, b = boxes[bi]
        R[t:b, l:r] = True

    E = 0.5 * (U + V) - T
    s = float(np.linalg.norm(D))
    detail = float(np.linalg.norm(E[R])) / s

    h_mask = R[:, :-1] & R[:, 1:]
    v_mask = R[:-1, :] & R[1:, :]
    ge_h = (E[:, 1:] - E[:, :-1])[h_mask]
    ge_v = (E[1:, :] - E[:-1, :])[v_mask]
    gd_h = (D[:, 1:] - D[:, :-1])[h_mask]
    gd_v = (D[1:, :] - D[:-1, :])[v_mask]
    edge = math.hypot(float(np.linalg.norm(ge_h)), float(np.linalg.norm(ge_v))) / math.hypot(
        float(np.linalg.norm(gd_h)), float(np.linalg.norm(gd_v))
    )

    spill = math.sqrt(
        0.5 * (float(np.sum(np.abs((U - T)[~R]) ** 2)) + float(np.sum(np.abs((V - T)[~R]) ** 2)))
    ) / s

    box_errs = []
    for bi in active_idx:
        l, t, r, b = boxes[bi]
        db = D[t:b, l:r]
        denom = float(np.sum(np.abs(db) ** 2))
        qu = float(np.real(np.sum(np.conj(db) * (U[t:b, l:r] - T[t:b, l:r])))) / denom
        qv = float(np.real(np.sum(np.conj(db) * (V[t:b, l:r] - T[t:b, l:r])))) / denom
        lo, hi = (qu, qv) if qu <= qv else (qv, qu)
        box_errs.append(max(abs(lo + 0.20), abs(hi - 0.20)))
    bracket = float(np.mean(box_errs)) + 0.10 * detail

    maps64 = case["maps"].to(torch.complex128).numpy()
    mask64 = case["mask"].to(torch.float64).numpy()[None, None, :]
    y64 = case["kspace"].to(torch.complex128).numpy() * mask64
    au = _fft2c_np(maps64 * U[None, :, :]) * mask64
    av = _fft2c_np(maps64 * V[None, :, :]) * mask64
    ru = float(np.linalg.norm(au - y64))
    rv = float(np.linalg.norm(av - y64))
    max_res = max(ru, rv)
    residual = max_res / s
    max_disp = max(float(np.linalg.norm(U - P)), float(np.linalg.norm(V - P)))

    return {
        "detail": detail,
        "edge": edge,
        "spill": spill,
        "bracket": bracket,
        "residual": residual,
        "max_res": max_res,
        "max_disp": max_disp,
    }
