"""Hidden synthetic follow-up knee MRI benchmark generator and exact scorer.

Strictly implements the evaluation population and double-precision acceptance
metrics specified in CONTRACT.md.
"""

from __future__ import annotations

import math

import numpy as np
import torch

METRICS = ("detail", "edge", "spill", "bracket", "residual")
LIMITS = {
    rid: dict(zip(METRICS, bounds, strict=True))
    for rid, bounds in {
        1: (0.0516, 0.1215, 0.244, 0.0405, 0.174),
        2: (0.0618, 0.1415, 0.236, 0.0338, 0.155),
        3: (0.0737, 0.164, 0.251, 0.0397, 0.228),
        4: (0.085, 0.183, 0.262, 0.039, 0.2),
        "pool": (0.0665, 0.149, 0.243, 0.0373, 0.185),
    }.items()
}
HARD_MAX_DISP = 2.49
HARD_MAX_RES = 0.258
N = 48

# View, channels, lines, trajectory, noise scale, motion, quadrature strength
STRATA = [
    ("coronal", 4, 25, "uneven", 0.00145, 0.62, 0.40),
    ("sagittal", 3, 22, "periodic", 0.00175, 0.78, 0.34),
    ("axial", 4, 20, "asymmetric", 0.00205, 0.48, 0.47),
    ("coronal", 3, 17, "uneven", 0.00245, 0.71, 0.43),
]


def _sigmoid(z: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(np.clip(z, -40.0, 40.0)))


def _fft2c_np(x: np.ndarray) -> np.ndarray:
    return np.fft.fftshift(
        np.fft.fft2(np.fft.ifftshift(x, axes=(-2, -1)), norm="ortho"),
        axes=(-2, -1),
    )


def make_knee_anatomy(
    H: int, W: int, view_type: str, rng: np.random.Generator, steep_phase: bool = False
):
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
        fat = np.exp(-(((np.sqrt(np.maximum(r_out, 1e-6)) - 0.90) / 0.075) ** 2)) * outer
        mag += 0.34 * fat
        for by, bx, bry, brx, val in [
            (-0.36 + rng.uniform(-0.02, 0.02), -0.18 + rng.uniform(-0.02, 0.02), 0.32, 0.28, 0.38),
            (-0.36 + rng.uniform(-0.02, 0.02), 0.18 + rng.uniform(-0.02, 0.02), 0.32, 0.28, 0.38),
            (0.38 + rng.uniform(-0.02, 0.02), rng.uniform(-0.03, 0.03), 0.34, 0.44, 0.34),
        ]:
            rb = ((yn - by) / bry) ** 2 + ((xn - bx) / brx) ** 2
            bm = _sigmoid(20.0 * (rb - 1.0))
            cortex = np.exp(-(((np.sqrt(np.maximum(rb, 1e-6)) - 0.95) / 0.055) ** 2))
            mag = mag * (1.0 - 0.45 * bm) + val * bm - 0.18 * cortex * outer
        joint_y = rng.uniform(-0.03, 0.03)
        cart = np.exp(-(((yn - joint_y) / 0.055) ** 2)) * np.exp(-((xn / 0.48) ** 2))
        mag += 0.24 * cart
    elif view_type == "sagittal":
        rx, ry = rng.uniform(0.75, 0.82), rng.uniform(0.84, 0.90)
        r_out = ((xn - cx) / rx) ** 2 + ((yn - cy) / ry) ** 2
        outer = _sigmoid(16.0 * (r_out - 1.0))
        mag += 0.56 * outer
        fat = np.exp(-(((np.sqrt(np.maximum(r_out, 1e-6)) - 0.88) / 0.08) ** 2)) * outer
        mag += 0.32 * fat
        for by, bx, bry, brx, val in [
            (-0.38, 0.04, 0.36, 0.30, 0.36),
            (0.38, 0.06, 0.34, 0.28, 0.34),
            (-0.14, -0.44, 0.22, 0.14, 0.40),
        ]:
            rb = ((yn - by) / bry) ** 2 + ((xn - bx) / brx) ** 2
            bm = _sigmoid(20.0 * (rb - 1.0))
            cortex = np.exp(-(((np.sqrt(np.maximum(rb, 1e-6)) - 0.95) / 0.06) ** 2))
            mag = mag * (1.0 - 0.45 * bm) + val * bm - 0.18 * cortex * outer
        hoffa = np.exp(-(((xn + 0.26) / 0.16) ** 2 + ((yn - 0.08) / 0.18) ** 2))
        mag += 0.24 * hoffa * outer
    else:
        rx, ry = rng.uniform(0.80, 0.86), rng.uniform(0.78, 0.85)
        r_out = ((xn - cx) / rx) ** 2 + ((yn - cy) / ry) ** 2
        outer = _sigmoid(16.0 * (r_out - 1.0))
        mag += 0.56 * outer
        fat = np.exp(-(((np.sqrt(np.maximum(r_out, 1e-6)) - 0.90) / 0.075) ** 2)) * outer
        mag += 0.32 * fat
        for by, bx, bry, brx, val in [
            (0.08, 0.00, 0.38, 0.46, 0.36),
            (-0.44, 0.02, 0.16, 0.28, 0.40),
        ]:
            rb = ((yn - by) / bry) ** 2 + ((xn - bx) / brx) ** 2
            bm = _sigmoid(20.0 * (rb - 1.0))
            cortex = np.exp(-(((np.sqrt(np.maximum(rb, 1e-6)) - 0.94) / 0.06) ** 2))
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
            k_tex[(ky + H) % H, (kx + W) % W] = amp * (
                rng.standard_normal() + 1j * rng.standard_normal()
            )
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


def make_coil_maps(
    C: int, H: int, W: int, phase_strength: float, rng: np.random.Generator
) -> np.ndarray:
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


def make_boxes(H, W, outer, rng):
    # Several plausible sites share a readout, with near-periodic foldover.
    boxes = []
    for cy in (24, 48, 71):
        for side in (-1, 1):
            x = W // 2 + side * rng.integers(14, 32)
            y = cy + rng.integers(-4, 5)
            boxes.append([x - 7, y - 7, x + 8, y + 8])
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
        v_eff = v - bend * (u**2)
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


def scaled(z, norm):
    return norm * z / np.linalg.norm(z)


def make_case(rid, prior, outer, rng, count=4, custom_boxes=None, thin=False):
    _, c, k, mode, noise, motion, quad = STRATA[rid - 1]
    H, W = prior.shape
    maps = make_coil_maps(c, H, W, rng.uniform(0.85, 1.45), rng)
    mask = make_mask(W, k, mode, rng)
    boxes = custom_boxes if custom_boxes is not None else make_boxes(H, W, outer, rng)
    active_idx = sorted(rng.choice(6, size=count, replace=False).tolist())
    y, x = np.mgrid[-1 : 1 : H * 1j, -1 : 1 : W * 1j]

    def field():
        low = sum(rng.normal() * term for term in (1, y, x, x * x, x * y, y * y))
        return low + 0.27 * np.sin(rng.uniform(-2, 2) * x + rng.uniform(-2, 2) * y + rng.uniform(-3, 3))

    # Linearized subpixel registration error and smooth scanner bias
    motion_image = sum(g * field() for g in np.gradient(prior))
    drift = prior * (field() + 1j * field())
    background = scaled(motion_image, motion * rng.uniform(0.85, 1.05)) + scaled(
        drift, rng.uniform(0.51, 0.79)
    )
    D = np.zeros_like(prior)
    Q = np.zeros_like(prior)
    phase = np.exp(1j * np.angle(prior))

    def focus(width, length, scale):
        kind = rng.choice(["ellip", "curved", "asymmetric"])
        patch = make_lesion_profile(
            kind,
            width,
            length,
            rng.choice([-1.0, 1.0]),
            *rng.uniform(-2.8, 2.8, 2),
            rng.uniform(0, np.pi),
            rng,
        )
        return scaled(patch, scale)

    for j, (l, t, r, b) in enumerate(boxes):
        u = np.s_[t:b, l:r]
        # Local off-resonance is present even in contrast-stable tissue.
        Q[u] = (
            1j
            * phase[u]
            * focus(rng.uniform(1.1, 1.6), rng.uniform(1.3, 2.1), quad * rng.uniform(0.67, 1.06))
        )
        if j in active_idx:
            D[u] = phase[u] * focus(
                0.56 if thin else rng.uniform(0.91, 1.47),
                rng.uniform(1.38, 2.1),
                rng.uniform(0.42, 0.58),
            )
    scale = min(1.0, 1.83 / np.linalg.norm(background + D + Q))
    D *= scale
    T = prior + scale * (background + Q) + D
    assert np.linalg.norm(T - prior) <= 1.831
    # Receiver noise is nonstationary across acquired phase encodes.
    sigma = noise * rng.uniform(0.92, 1.08) * np.ones(W)
    sigma[rng.choice(np.flatnonzero(mask), 2, replace=False)] *= rng.uniform(2.0, 3.0)
    shape = maps.shape
    n = (rng.standard_normal(shape) + 1j * rng.standard_normal(shape)) * sigma / np.sqrt(2.0)
    y64 = (_fft2c_np(maps * T) + n) * mask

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


def generate_main_suite(base_seed: int = 53458132) -> list[dict]:
    cases = []
    for rid, (view, *_) in enumerate(STRATA, 1):
        rng = np.random.default_rng(base_seed + rid * 479)
        for k in range(N):
            anatomy = make_knee_anatomy(96, 128, view, rng)
            case = make_case(rid, *anatomy, rng, count=3 + k % 3)
            case.update(regime=rid, slice_id=f"R{rid:02d}_S{k:02d}")
            cases.append(case)
    return cases


def generate_boundary_cases(base_seed: int = 60680371) -> list[dict]:
    """Generate 4 contract-valid adversarial edge cases (border boxes, steep phase, thin offset, permutation pair)."""
    rng = np.random.default_rng(base_seed)
    cases = []

    # Edge 1: boxes touching exact image boundaries [0, 0, 15, 15] and [113, 81, 128, 96]
    prior1, outer1 = make_knee_anatomy(96, 128, "coronal", rng)
    border_boxes = np.array(
        [
            [0, 0, 15, 15],
            [113, 81, 128, 96],
            [36, 18, 51, 33],
            [74, 24, 89, 39],
            [24, 62, 39, 77],
            [68, 58, 83, 73],
        ],
        dtype=np.int64,
    )
    c1 = make_case(1, prior1, outer1, rng, custom_boxes=border_boxes)
    c1["slice_id"] = "EDGE_border_boxes"
    cases.append(c1)

    # Edge 2: steep wrapped prior phase (-pi..pi wraps inside boxes)
    prior2, outer2 = make_knee_anatomy(96, 128, "sagittal", rng, steep_phase=True)
    c2 = make_case(2, prior2, outer2, rng)
    c2["slice_id"] = "EDGE_steep_phase"
    cases.append(c2)

    # Edge 3: very thin focal lesion (sigma ~0.56) with a displaced center
    prior3, outer3 = make_knee_anatomy(96, 128, "axial", rng)
    c3 = make_case(3, prior3, outer3, rng, thin=True)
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

    spill = (
        math.sqrt(
            0.5 * (float(np.sum(np.abs((U - T)[~R]) ** 2)) + float(np.sum(np.abs((V - T)[~R]) ** 2)))
        )
        / s
    )

    box_errs = []
    for bi in active_idx:
        l, t, r, b = boxes[bi]
        db = D[t:b, l:r]
        denom = float(np.sum(np.abs(db) ** 2))
        qu = float(np.real(np.sum(np.conj(db) * (U[t:b, l:r] - T[t:b, l:r])))) / denom
        qv = float(np.real(np.sum(np.conj(db) * (V[t:b, l:r] - T[t:b, l:r])))) / denom
        lo, hi = (qu, qv) if qu <= qv else (qv, qu)
        spread = 0.5 * (U[t:b, l:r] - V[t:b, l:r])
        shape = min(np.linalg.norm(spread - 0.20 * db), np.linalg.norm(spread + 0.20 * db))
        box_errs.append(max(abs(lo + 0.20), abs(hi - 0.20)) + 0.15 * float(shape) / math.sqrt(denom))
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
