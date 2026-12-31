"""Independent hidden benchmark suite generator strictly from CONTRACT.md."""

import math
from types import SimpleNamespace
import numpy as np
import torch


H_EVAL = 96
W_EVAL = 128
BOX_SIZE = 15
N_STRATA = 4
SLICES_PER_STRATUM = 48


def _fft2c_np(x):
    """Centered orthonormal 2D FFT over the last two dimensions."""
    x = np.fft.ifftshift(x, axes=(-2, -1))
    x = np.fft.fft2(x, axes=(-2, -1), norm="ortho")
    return np.fft.fftshift(x, axes=(-2, -1))


def _make_knee_prior(rng, H=H_EVAL, W=W_EVAL, wrapped_phase=False):
    yy, xx = np.meshgrid(
        np.linspace(-1.0, 1.0, H, dtype=np.float64),
        np.linspace(-1.0, 1.0, W, dtype=np.float64),
        indexing="ij",
    )
    cx = rng.uniform(-0.05, 0.05)
    cy = rng.uniform(-0.05, 0.05)
    rx = rng.uniform(0.76, 0.85)
    ry = rng.uniform(0.78, 0.86)
    r_outer = ((xx - cx) / rx) ** 2 + ((yy - cy) / ry) ** 2
    outer = 1.0 / (1.0 + np.exp(np.clip(18.0 * (r_outer - 1.0), -40.0, 40.0)))

    # Soft tissue baseline + bright subcutaneous fat rim
    mag = outer * rng.uniform(0.44, 0.57)
    fat_rim = np.exp(-((np.sqrt(np.maximum(r_outer, 1e-6)) - 0.90) / 0.075) ** 2) * outer
    mag += rng.uniform(0.28, 0.42) * fat_rim

    # Femoral condyle, tibial plateau, patellar-like compartments with dark cortex + bright marrow
    bones = [
        (
            cx - 0.16 + rng.uniform(-0.04, 0.04),
            cy - 0.18 + rng.uniform(-0.04, 0.04),
            rng.uniform(0.24, 0.30),
            rng.uniform(0.20, 0.26),
            rng.uniform(-0.25, 0.25),
            rng.uniform(0.38, 0.52),
        ),
        (
            cx + 0.18 + rng.uniform(-0.04, 0.04),
            cy + 0.20 + rng.uniform(-0.04, 0.04),
            rng.uniform(0.22, 0.29),
            rng.uniform(0.18, 0.24),
            rng.uniform(-0.25, 0.25),
            rng.uniform(0.35, 0.49),
        ),
        (
            cx - 0.31 + rng.uniform(-0.03, 0.03),
            cy + 0.25 + rng.uniform(-0.03, 0.03),
            rng.uniform(0.13, 0.18),
            rng.uniform(0.10, 0.14),
            rng.uniform(-0.30, 0.30),
            rng.uniform(0.28, 0.42),
        ),
    ]
    for bx, by, brx, bry, ang, marrow_amp in bones:
        dx = xx - bx
        dy = yy - by
        ca, sa = math.cos(ang), math.sin(ang)
        xr = dx * ca + dy * sa
        yr = -dx * sa + dy * ca
        rb = (xr / brx) ** 2 + (yr / bry) ** 2
        inside = 1.0 / (1.0 + np.exp(np.clip(22.0 * (rb - 1.0), -40.0, 40.0)))
        cortex = np.exp(-((np.sqrt(np.maximum(rb, 1e-6)) - 0.98) / 0.055) ** 2)
        mag = mag * (1.0 - 0.60 * cortex) + marrow_amp * inside * (1.0 - 0.65 * cortex)

    # Fine articular cartilage / meniscus / fascial bands
    for _ in range(5):
        fx = rng.uniform(-0.45, 0.45)
        fy = rng.uniform(-0.45, 0.45)
        th = rng.uniform(0.0, math.pi)
        dx = xx - fx
        dy = yy - fy
        u = dx * math.cos(th) + dy * math.sin(th)
        v = -dx * math.sin(th) + dy * math.cos(th)
        curve = rng.uniform(-0.45, 0.45) * (u ** 2)
        band = np.exp(
            -(u / rng.uniform(0.12, 0.28)) ** 2
            - ((v - curve) / rng.uniform(0.028, 0.055)) ** 2
        )
        mag += rng.uniform(-0.15, 0.21) * band * outer

    # Smooth trabecular/tissue texture
    tex = np.zeros((H, W), dtype=np.float64)
    for _ in range(6):
        kx = rng.uniform(1.5, 5.0) * math.pi
        ky = rng.uniform(1.5, 5.0) * math.pi
        ph = rng.uniform(0.0, 2.0 * math.pi)
        tex += rng.uniform(0.012, 0.028) * np.cos(kx * xx + ky * yy + ph)
    mag = np.clip(mag + tex * outer, 0.0, None)

    p95 = np.percentile(mag[outer > 0.5], 95)
    if p95 > 1e-6:
        mag *= rng.uniform(0.92, 1.05) / p95
    mag[r_outer > 1.32] = 0.0

    # Background B0 / receive phase
    if wrapped_phase:
        # Multi-cycle phase ramp crossing +/- pi cleanly inside reader boxes
        phase = (
            rng.uniform(4.8, 6.8) * xx
            + rng.uniform(-5.4, 5.4) * yy
            + rng.uniform(-2.2, 2.2) * (xx ** 2 - yy ** 2)
            + rng.uniform(-math.pi, math.pi)
        )
    else:
        phase = (
            rng.uniform(-1.1, 1.1) * xx
            + rng.uniform(-1.1, 1.1) * yy
            + rng.uniform(-0.5, 0.5) * (xx ** 2)
            + rng.uniform(-0.5, 0.5) * (yy ** 2)
            + rng.uniform(-0.4, 0.4) * (xx * yy)
            + rng.uniform(-math.pi, math.pi)
        )

    P = (mag * np.exp(1j * phase)).astype(np.complex64).astype(np.complex128)
    tissue = mag > 0.15
    return P, tissue


def _make_coil_maps(rng, C, H=H_EVAL, W=W_EVAL):
    yy, xx = np.meshgrid(
        np.linspace(-1.0, 1.0, H, dtype=np.float64),
        np.linspace(-1.0, 1.0, W, dtype=np.float64),
        indexing="ij",
    )
    maps = np.zeros((C, H, W), dtype=np.complex128)
    base_ang = rng.uniform(0.0, 2.0 * math.pi)
    for c in range(C):
        ang = base_ang + 2.0 * math.pi * c / C + rng.uniform(-0.18, 0.18)
        cx = 1.05 * math.cos(ang)
        cy = 1.05 * math.sin(ang)
        dist2 = (xx - cx) ** 2 + (yy - cy) ** 2
        amp = np.exp(-dist2 / rng.uniform(0.82, 1.32)) + 0.08
        ph = (
            rng.uniform(1.6, 2.6) * (xx * math.cos(ang) + yy * math.sin(ang))
            + rng.uniform(-0.8, 0.8) * (xx * math.sin(ang) - yy * math.cos(ang))
            + rng.uniform(-math.pi, math.pi)
        )
        maps[c] = amp * np.exp(1j * ph)
    maps /= np.maximum(np.sqrt(np.sum(np.abs(maps) ** 2, axis=0, keepdims=True)), 1e-12)
    maps_c64 = maps.astype(np.complex64)
    # Re-normalize in float32 precision so sum(|S|^2) == 1 up to float32 roundoff
    nrm32 = np.sqrt(np.sum(np.abs(maps_c64) ** 2, axis=0, keepdims=True)).astype(np.float32)
    maps_c64 = (maps_c64 / np.maximum(nrm32, np.float32(1e-12))).astype(np.complex64)
    return maps_c64.astype(np.complex128)


def _make_mask(rng, W, n_lines, acs, mode):
    center = W // 2
    mask = np.zeros(W, dtype=np.float64)
    half = acs // 2
    start = center - half
    mask[start : start + acs] = 1.0
    rem = n_lines - int(mask.sum())
    avail_L = np.where((mask == 0) & (np.arange(W) < center))[0]
    avail_R = np.where((mask == 0) & (np.arange(W) >= center))[0]

    if mode == "uneven":
        nL = rem // 2
        nR = rem - nL
        if rng.random() < 0.5:
            nL, nR = nR, nL
        for av, cnt in [(avail_L, nL), (avail_R, nR)]:
            dist = np.abs(av - center) / (W / 2.0)
            w = 1.0 / (0.20 + dist ** 1.2)
            w /= w.sum()
            mask[rng.choice(av, size=cnt, replace=False, p=w)] = 1.0
    elif mode == "asymmetric":
        # Genuine asymmetric partial-Fourier-biased sampling (~60% one side, ~40% other)
        n_maj = int(round(rem * rng.uniform(0.57, 0.66)))
        n_min = rem - n_maj
        nL, nR = (n_maj, n_min) if rng.random() < 0.5 else (n_min, n_maj)
        for av, cnt in [(avail_L, nL), (avail_R, nR)]:
            dist = np.abs(av - center) / (W / 2.0)
            w = 1.0 / (0.22 + dist ** 1.15)
            w /= w.sum()
            mask[rng.choice(av, size=cnt, replace=False, p=w)] = 1.0
    elif mode == "nearly_periodic":
        stride = max(4, int(round((W - acs) / max(rem, 1))))
        offset = int(rng.integers(0, stride))
        cand = []
        for idx in range(offset, W, stride):
            j = int(np.clip(idx + rng.integers(-1, 2), 0, W - 1))
            if mask[j] == 0:
                cand.append(j)
        cand = list(dict.fromkeys(cand))
        rng.shuffle(cand)
        for j in cand[:rem]:
            mask[j] = 1.0
        still = n_lines - int(mask.sum())
        if still > 0:
            avail2 = np.where(mask == 0)[0]
            mask[rng.choice(avail2, size=still, replace=False)] = 1.0
    else:
        raise ValueError(f"Unknown mask mode {mode}")

    assert 17 <= int(mask.sum()) <= 25
    assert mask[center] == 1.0
    return mask


def _make_boxes(rng, H, W, tissue_mask, overlap_level="moderate", boundary_probe=False):
    bs = BOX_SIZE
    if boundary_probe:
        # Nonoverlapping boxes touching all four borders (left=0, top=0, right=W, bottom=H)
        cand = [
            (0, 0, bs, bs),
            (W - bs, 0, W, bs),
            (0, H - bs, bs, H),
            (W - bs, H - bs, W, H),
            (W // 2 - 7, 0, W // 2 + 8, bs),
            (W // 2 - 7, H - bs, W // 2 + 8, H),
        ]
        rng.shuffle(cand)
        return np.array(cand, dtype=np.int64)

    for _ in range(600):
        boxes = []
        if overlap_level == "heavy":
            y_bands = [int(rng.integers(18, 32)), int(rng.integers(48, 62))]
            row_targets = [y_bands[0]] * 3 + [y_bands[1]] * 3
        elif overlap_level == "high":
            y_bands = [int(rng.integers(15, 28)), int(rng.integers(38, 52)), int(rng.integers(58, 70))]
            row_targets = [y_bands[0], y_bands[0], y_bands[1], y_bands[1], y_bands[2], y_bands[2]]
        else:
            y_bands = [int(rng.integers(14, 28)), int(rng.integers(36, 52)), int(rng.integers(56, 70))]
            row_targets = [y_bands[0], y_bands[0], y_bands[1], y_bands[1], y_bands[2], int(rng.integers(16, 68))]

        ok = True
        for yt in row_targets:
            placed = False
            for _try in range(100):
                t = int(np.clip(yt + rng.integers(-4, 5), 6, H - bs - 6))
                l = int(rng.integers(14, W - bs - 14))
                r, b = l + bs, t + bs
                if tissue_mask[t:b, l:r].mean() < 0.72:
                    continue
                if all(r <= bl or l >= br or b <= bt or t >= bb for (bl, bt, br, bb) in boxes):
                    boxes.append((l, t, r, b))
                    placed = True
                    break
            if not placed:
                ok = False
                break
        if ok:
            rng.shuffle(boxes)
            return np.array(boxes, dtype=np.int64)
    raise RuntimeError("Failed to place 6 nonoverlapping boxes")


def _make_local_focus(
    rng,
    sigma_range=(0.95, 2.05),
    norm_range=(0.40, 0.60),
    signed=True,
    curved=True,
    thin_sigma=None,
):
    bs = BOX_SIZE
    yy, xx = np.meshgrid(
        np.arange(bs, dtype=np.float64) - 7.0,
        np.arange(bs, dtype=np.float64) - 7.0,
        indexing="ij",
    )
    ox = rng.uniform(-3.0, 3.0)
    oy = rng.uniform(-3.0, 3.0)
    th = rng.uniform(0.0, math.pi)
    dx = xx - ox
    dy = yy - oy
    ct, st = math.cos(th), math.sin(th)
    u = dx * ct + dy * st
    v = -dx * st + dy * ct

    if thin_sigma is not None:
        su = thin_sigma
        sv = rng.uniform(1.1, 1.8)
    else:
        su = rng.uniform(*sigma_range)
        sv = rng.uniform(*sigma_range)

    if curved:
        kappa = rng.uniform(-0.08, 0.08)
        v_eff = v - kappa * (u ** 2)
        asym = rng.uniform(-0.18, 0.18)
        su_eff = su * (1.0 + asym * np.tanh(u / max(su, 0.4)))
    else:
        v_eff = v
        su_eff = su

    g = np.exp(-0.5 * ((u / su_eff) ** 2 + (v_eff / sv) ** 2))
    # Smoothly confine inside the 15x15 box
    ed = np.minimum(
        np.minimum(np.arange(bs)[:, None], bs - 1 - np.arange(bs)[:, None]),
        np.minimum(np.arange(bs)[None, :], bs - 1 - np.arange(bs)[None, :]),
    )
    g = g * np.clip(ed / 1.5, 0.0, 1.0)
    nrm = float(np.linalg.norm(g))
    if nrm < 1e-12:
        g[7, 7] = 1.0
        nrm = 1.0
    target = rng.uniform(*norm_range)
    sign = (1.0 if rng.random() < 0.5 else -1.0) if signed else 1.0
    return sign * (target / nrm) * g


def _make_smooth_field(rng, H, W, scale, complex_field=False):
    yy, xx = np.meshgrid(
        np.linspace(-1.0, 1.0, H, dtype=np.float64),
        np.linspace(-1.0, 1.0, W, dtype=np.float64),
        indexing="ij",
    )
    basis = [
        np.ones_like(xx),
        xx,
        yy,
        xx ** 2 - 1.0 / 3.0,
        yy ** 2 - 1.0 / 3.0,
        xx * yy,
    ]
    if complex_field:
        out = np.zeros((H, W), dtype=np.complex128)
        for k, b in enumerate(basis):
            out += (1.0 / (1.0 + 0.5 * k)) * (rng.standard_normal() + 1j * rng.standard_normal()) * b
    else:
        out = np.zeros((H, W), dtype=np.float64)
        for k, b in enumerate(basis):
            out += (1.0 / (1.0 + 0.5 * k)) * rng.standard_normal() * b
    rms = float(np.sqrt(np.mean(np.abs(out) ** 2)))
    if rms > 1e-12:
        out *= scale / rms
    return out


def _dc_residual_norm_torch(T_np, maps_np, mask_np, y_np):
    """Check irreducible ||A(DC(T)) - y|| in double precision."""
    H, W = T_np.shape
    maps_t = torch.from_numpy(maps_np.astype(np.complex64)).unsqueeze(0)
    mask_t = torch.from_numpy(mask_np.astype(np.float32)).expand(H, W).reshape(1, 1, H, W)
    y_t = torch.from_numpy(y_np.astype(np.complex64)).unsqueeze(0) * mask_t
    T_t = torch.from_numpy(T_np.astype(np.complex64)).reshape(1, 1, H, W)

    # Inline exact DC from physics/engine
    def fft2c_t(x):
        return torch.fft.fftshift(torch.fft.fft2(torch.fft.ifftshift(x, dim=(-2, -1)), dim=(-2, -1), norm="ortho"), dim=(-2, -1))

    def ifft2c_t(x):
        return torch.fft.fftshift(torch.fft.ifft2(torch.fft.ifftshift(x, dim=(-2, -1)), dim=(-2, -1), norm="ortho"), dim=(-2, -1))

    def fwd(x, use_mask=True):
        k = fft2c_t(maps_t * x)
        return k * mask_t if use_mask else k

    def adj(k, use_mask=True):
        if use_mask:
            k = k * mask_t
        return torch.sum(torch.conj(maps_t) * ifft2c_t(k), dim=1, keepdim=True)

    zf = adj(y_t)
    def nop(z):
        return z + 12.0 * adj(fwd(z))

    x = T_t.clone()
    b = x + 12.0 * zf
    r = b - nop(x)
    if r.norm() >= 1e-5:
        p = r
        rs_old = torch.vdot(r.flatten(), r.flatten()).real
        for _ in range(5):
            Ap = nop(p)
            alpha = rs_old / torch.vdot(p.flatten(), Ap.flatten()).real
            x = x + alpha * p
            r = r - alpha * Ap
            rs_new = torch.vdot(r.flatten(), r.flatten()).real
            if torch.abs(torch.sqrt(rs_new)) < 1e-5:
                break
            p = r + (rs_new / rs_old) * p
            rs_old = rs_new
    k_rep = torch.where(mask_t.bool(), y_t, fwd(x, use_mask=False))
    z_out = adj(k_rep, use_mask=False)[0, 0].to(torch.complex128).numpy()
    res = _fft2c_np(maps_np * z_out[None, :, :]) * mask_np[None, None, :] - y_np * mask_np[None, None, :]
    return float(np.linalg.norm(res))


def generate_slice(stratum, slice_idx, seed_offset=20260501):
    """Deterministically generate one evaluation slice for stratum in {1, 2, 3, 4}."""
    rng = np.random.default_rng(seed_offset + stratum * 10000 + slice_idx)
    H, W = H_EVAL, W_EVAL
    P, tissue = _make_knee_prior(rng, H, W, wrapped_phase=False)

    if stratum == 1:
        # Stratum 1: 4 coils, 22-25 uneven lines, moderate overlap, mild-moderate noise
        C = 4
        n_lines = int(rng.integers(22, 26))
        acs = int(rng.integers(9, 11))
        mode = "uneven"
        n_active = int(rng.choice([3, 4]))
        overlap = "moderate"
        drift_rms = rng.uniform(0.004, 0.008)
        disp_rms = rng.uniform(0.015, 0.032)
        d_norm = (0.44, 0.58)
        q_norm = (0.22, 0.38)
        sig_range = (1.20, 2.05)
        rms = rng.uniform(0.00140, 0.00180)
        n_out = int(rng.choice([0, 1]))
        out_mult = (1.5, 2.1)
    elif stratum == 2:
        # Stratum 2: asymmetric partial-Fourier, 4-5 active boxes, stronger Q, lower noise
        C = 4 if rng.random() < 0.70 else 3
        n_lines = int(rng.integers(20, 24))
        acs = int(rng.integers(8, 10))
        mode = "asymmetric"
        n_active = int(rng.choice([4, 5]))
        overlap = "high"
        drift_rms = rng.uniform(0.005, 0.010)
        disp_rms = rng.uniform(0.020, 0.042)
        d_norm = (0.46, 0.59)
        q_norm = (0.26, 0.45)
        sig_range = (1.15, 2.00)
        rms = rng.uniform(0.00130, 0.00158)
        n_out = int(rng.choice([1, 2]))
        out_mult = (1.5, 2.0)
    elif stratum == 3:
        # Stratum 3: severe heteroscedastic line-corrupted low-SNR acquisition
        C = 4 if rng.random() < 0.80 else 3
        n_lines = int(rng.integers(19, 23))
        acs = int(rng.integers(7, 9))
        mode = "uneven" if rng.random() < 0.55 else "asymmetric"
        n_active = int(rng.choice([3, 4]))
        overlap = "high"
        drift_rms = rng.uniform(0.006, 0.012)
        disp_rms = rng.uniform(0.024, 0.050)
        d_norm = (0.42, 0.56)
        q_norm = (0.26, 0.45)
        sig_range = (1.05, 1.90)
        rms = rng.uniform(0.00180, 0.00225)
        n_out = int(rng.choice([2, 3]))
        out_mult = (2.0, 2.8)
    elif stratum == 4:
        # Stratum 4: 3 coils, 17-20 nearly-periodic lines, heavy multi-box row folding
        C = 3
        n_lines = int(rng.integers(17, 21))
        acs = int(rng.integers(6, 8))
        mode = "nearly_periodic"
        n_active = int(rng.choice([3, 4, 5]))
        overlap = "heavy"
        drift_rms = rng.uniform(0.007, 0.013)
        disp_rms = rng.uniform(0.028, 0.058)
        d_norm = (0.42, 0.56)
        q_norm = (0.28, 0.48)
        sig_range = (0.95, 1.80)
        rms = rng.uniform(0.00185, 0.00235)
        n_out = int(rng.choice([1, 2]))
        out_mult = (1.8, 2.7)
    else:
        raise ValueError(f"Invalid stratum {stratum}")

    maps = _make_coil_maps(rng, C, H, W)
    mask = _make_mask(rng, W, n_lines, acs, mode)
    boxes = _make_boxes(rng, H, W, tissue, overlap_level=overlap, boundary_probe=False)

    absP = np.abs(P)
    phi = np.where(absP > 0.0, P / np.where(absP > 0.0, absP, 1.0), 1.0 + 0j)
    gy, gx = np.gradient(P, axis=(0, 1))
    bg = (
        _make_smooth_field(rng, H, W, drift_rms, complex_field=True) * P
        + _make_smooth_field(rng, H, W, disp_rms, complex_field=False) * gy
        + _make_smooth_field(rng, H, W, disp_rms, complex_field=False) * gx
    )

    active_idx = set(rng.choice(6, size=n_active, replace=False).tolist())
    Q = np.zeros((H, W), dtype=np.complex128)
    D = np.zeros((H, W), dtype=np.complex128)
    for bi, (l, t, r, b) in enumerate(boxes):
        Q[t:b, l:r] = 1j * phi[t:b, l:r] * _make_local_focus(rng, sig_range, q_norm, True, True)
        if bi in active_idx:
            D[t:b, l:r] = phi[t:b, l:r] * _make_local_focus(rng, sig_range, d_norm, True, True)

    delta = bg + Q + D
    nrm = float(np.linalg.norm(delta))
    if nrm > 1.78:
        sc = 1.78 / nrm
        bg *= sc
        Q *= sc
        D *= sc
        delta = bg + Q + D
    T = P + delta
    assert float(np.linalg.norm(T - P)) <= 1.831

    y_clean = _fft2c_np(maps * T[None, :, :]) * mask[None, None, :]
    sampled = np.where(mask > 0.5)[0]

    # Sample heteroscedastic noise ensuring irreducible DC(T) residual stays comfortably below 0.258
    for _attempt in range(25):
        line_rms = np.full(W, rms, dtype=np.float64)
        if n_out > 0:
            oc = rng.choice(sampled, size=min(n_out, len(sampled)), replace=False)
            line_rms[oc] = rms * rng.uniform(*out_mult, size=len(oc))
        eta = (
            rng.standard_normal((C, H, W)) + 1j * rng.standard_normal((C, H, W))
        ) / math.sqrt(2.0)
        eta *= line_rms[None, None, :] * mask[None, None, :]
        y = (y_clean + eta).astype(np.complex64).astype(np.complex128)
        if _dc_residual_norm_torch(T, maps, mask, y) <= 0.205:
            break
        rms *= 0.94

    return {
        "slice_id": f"s{stratum}_{slice_idx:02d}",
        "stratum": stratum,
        "index": slice_idx,
        "prior": P.astype(np.complex64),
        "kspace": y.astype(np.complex64),
        "maps": maps.astype(np.complex64),
        "mask": mask.astype(np.float32),
        "boxes": boxes.astype(np.int64),
        "T": T,
        "D": D,
    }


def generate_main_suite():
    """Return 192 main slices (4 strata x 48 slices)."""
    slices = []
    for st in range(1, N_STRATA + 1):
        for i in range(SLICES_PER_STRATUM):
            slices.append(generate_slice(st, i))
    return slices


def generate_extra_probes(main_slices):
    """Generate the four extra probes specified in CONTRACT.md."""
    probes = []
    H, W = H_EVAL, W_EVAL

    # Probe 1: boxes touching all four image boundaries
    rng1 = np.random.default_rng(20269001)
    P, tissue = _make_knee_prior(rng1, H, W, wrapped_phase=False)
    maps = _make_coil_maps(rng1, 4, H, W)
    mask = _make_mask(rng1, W, 22, 8, "uneven")
    boxes = _make_boxes(rng1, H, W, tissue, boundary_probe=True)
    absP = np.abs(P)
    phi = np.where(absP > 0.0, P / np.where(absP > 0.0, absP, 1.0), 1.0 + 0j)
    gy, gx = np.gradient(P, axis=(0, 1))
    bg = (
        _make_smooth_field(rng1, H, W, 0.006, True) * P
        + _make_smooth_field(rng1, H, W, 0.025, False) * gy
        + _make_smooth_field(rng1, H, W, 0.025, False) * gx
    )
    Q = np.zeros((H, W), dtype=np.complex128)
    D = np.zeros((H, W), dtype=np.complex128)
    for bi, (l, t, r, b) in enumerate(boxes):
        Q[t:b, l:r] = 1j * phi[t:b, l:r] * _make_local_focus(rng1, (1.1, 1.8), (0.25, 0.40), True, True)
        if bi in {0, 2, 4, 5}:
            D[t:b, l:r] = phi[t:b, l:r] * _make_local_focus(rng1, (1.1, 1.8), (0.42, 0.55), True, True)
    delta = bg + Q + D
    if np.linalg.norm(delta) > 1.75:
        sc = 1.75 / np.linalg.norm(delta)
        delta *= sc
        D *= sc
    T = P + delta
    y = (_fft2c_np(maps * T[None]) * mask[None, None, :] + (
        (rng1.standard_normal((4, H, W)) + 1j * rng1.standard_normal((4, H, W))) / math.sqrt(2.0) * 0.0016 * mask[None, None, :]
    )).astype(np.complex64).astype(np.complex128)
    probes.append({
        "slice_id": "probe_boundary_boxes",
        "prior": P.astype(np.complex64),
        "kspace": y.astype(np.complex64),
        "maps": maps.astype(np.complex64),
        "mask": mask.astype(np.float32),
        "boxes": boxes.astype(np.int64),
        "T": T,
        "D": D,
    })

    # Probe 2: wrapped phase crossing +/- pi across boxes
    rng2 = np.random.default_rng(20269002)
    P, tissue = _make_knee_prior(rng2, H, W, wrapped_phase=True)
    maps = _make_coil_maps(rng2, 4, H, W)
    mask = _make_mask(rng2, W, 21, 8, "asymmetric")
    boxes = _make_boxes(rng2, H, W, tissue, overlap_level="high")
    absP = np.abs(P)
    phi = np.where(absP > 0.0, P / np.where(absP > 0.0, absP, 1.0), 1.0 + 0j)
    gy, gx = np.gradient(P, axis=(0, 1))
    bg = (
        _make_smooth_field(rng2, H, W, 0.007, True) * P
        + _make_smooth_field(rng2, H, W, 0.030, False) * gy
        + _make_smooth_field(rng2, H, W, 0.030, False) * gx
    )
    Q = np.zeros((H, W), dtype=np.complex128)
    D = np.zeros((H, W), dtype=np.complex128)
    for bi, (l, t, r, b) in enumerate(boxes):
        Q[t:b, l:r] = 1j * phi[t:b, l:r] * _make_local_focus(rng2, (1.0, 1.8), (0.28, 0.44), True, True)
        if bi in {1, 2, 3, 5}:
            D[t:b, l:r] = phi[t:b, l:r] * _make_local_focus(rng2, (1.0, 1.8), (0.42, 0.56), True, True)
    delta = bg + Q + D
    if np.linalg.norm(delta) > 1.75:
        sc = 1.75 / np.linalg.norm(delta)
        delta *= sc
        D *= sc
    T = P + delta
    y = (_fft2c_np(maps * T[None]) * mask[None, None, :] + (
        (rng2.standard_normal((4, H, W)) + 1j * rng2.standard_normal((4, H, W))) / math.sqrt(2.0) * 0.0017 * mask[None, None, :]
    )).astype(np.complex64).astype(np.complex128)
    probes.append({
        "slice_id": "probe_wrapped_phase",
        "prior": P.astype(np.complex64),
        "kspace": y.astype(np.complex64),
        "maps": maps.astype(np.complex64),
        "mask": mask.astype(np.float32),
        "boxes": boxes.astype(np.int64),
        "T": T,
        "D": D,
    })

    # Probe 3: thin focus of width ~0.56 px
    rng3 = np.random.default_rng(20269003)
    P, tissue = _make_knee_prior(rng3, H, W, wrapped_phase=False)
    maps = _make_coil_maps(rng3, 3, H, W)
    mask = _make_mask(rng3, W, 20, 7, "nearly_periodic")
    boxes = _make_boxes(rng3, H, W, tissue, overlap_level="high")
    absP = np.abs(P)
    phi = np.where(absP > 0.0, P / np.where(absP > 0.0, absP, 1.0), 1.0 + 0j)
    gy, gx = np.gradient(P, axis=(0, 1))
    bg = (
        _make_smooth_field(rng3, H, W, 0.006, True) * P
        + _make_smooth_field(rng3, H, W, 0.028, False) * gy
        + _make_smooth_field(rng3, H, W, 0.028, False) * gx
    )
    Q = np.zeros((H, W), dtype=np.complex128)
    D = np.zeros((H, W), dtype=np.complex128)
    for bi, (l, t, r, b) in enumerate(boxes):
        Q[t:b, l:r] = 1j * phi[t:b, l:r] * _make_local_focus(rng3, (1.0, 1.7), (0.25, 0.42), True, True)
        if bi == 0:
            # Thin focus of width ~0.56 px
            D[t:b, l:r] = phi[t:b, l:r] * _make_local_focus(rng3, norm_range=(0.42, 0.54), signed=True, curved=False, thin_sigma=0.56)
        elif bi in {2, 4}:
            D[t:b, l:r] = phi[t:b, l:r] * _make_local_focus(rng3, (1.0, 1.7), (0.42, 0.54), True, True)
    delta = bg + Q + D
    if np.linalg.norm(delta) > 1.75:
        sc = 1.75 / np.linalg.norm(delta)
        delta *= sc
        D *= sc
    T = P + delta
    y = (_fft2c_np(maps * T[None]) * mask[None, None, :] + (
        (rng3.standard_normal((3, H, W)) + 1j * rng3.standard_normal((3, H, W))) / math.sqrt(2.0) * 0.0018 * mask[None, None, :]
    )).astype(np.complex64).astype(np.complex128)
    probes.append({
        "slice_id": "probe_thin_focus",
        "prior": P.astype(np.complex64),
        "kspace": y.astype(np.complex64),
        "maps": maps.astype(np.complex64),
        "mask": mask.astype(np.float32),
        "boxes": boxes.astype(np.int64),
        "T": T,
        "D": D,
    })

    # Probe 4: box reordering of a main slice
    base = main_slices[25]
    perm = np.array([3, 5, 0, 4, 1, 2], dtype=np.int64)
    probes.append({
        "slice_id": "probe_box_reordering",
        "prior": base["prior"].copy(),
        "kspace": base["kspace"].copy(),
        "maps": base["maps"].copy(),
        "mask": base["mask"].copy(),
        "boxes": base["boxes"][perm].copy(),
        "T": base["T"].copy(),
        "D": base["D"].copy(),
    })

    return probes
