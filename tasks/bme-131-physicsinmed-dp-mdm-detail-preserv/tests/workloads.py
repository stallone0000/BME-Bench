"""Hidden synthetic multi-echo MR train generator and contract evaluator."""
import numpy as np
from scipy.ndimage import gaussian_laplace

TIMES = np.array([0.0, 0.75, 1.5, 2.0], dtype=np.float64) / 220.0
PROTOCOLS = ("staggered", "periodic", "late", "bursts")
METRICS = ("Detail", "Unseen", "Decay", "Calibration", "Inlier")

LIMITS = {
    "pooled": {
        "Detail": 0.00840,
        "Unseen": 0.00868,
        "Decay": 0.00456,
        "Calibration": 0.00295,
        "Inlier": 0.01105,
    },
    "staggered": {
        "Detail": 0.00995,
        "Unseen": 0.00940,
        "Decay": 0.00490,
        "Calibration": 0.00310,
        "Inlier": 0.01110,
    },
    "periodic": {
        "Detail": 0.00971,
        "Unseen": 0.00945,
        "Decay": 0.00545,
        "Calibration": 0.00350,
        "Inlier": 0.01345,
    },
    "late": {
        "Detail": 0.00905,
        "Unseen": 0.01260,
        "Decay": 0.00555,
        "Calibration": 0.00324,
        "Inlier": 0.01140,
    },
    "bursts": {
        "Detail": 0.01165,
        "Unseen": 0.01270,
        "Decay": 0.00645,
        "Calibration": 0.00418,
        "Inlier": 0.01600,
    },
}

# 24 independent trains (6 per protocol), spanning even H,W in [56,96], C in [4,12], S in [2,9]
SPECS = [
    # protocol, (H, W, C, S, variant, target_inlier_floor)
    ("staggered", (64, 64,  8, 5, 0, 0.0074)),
    ("staggered", (72, 64,  6, 4, 1, 0.0072)),
    ("staggered", (80, 80,  8, 7, 2, 0.0075)),
    ("staggered", (64, 80, 10, 6, 3, 0.0078)),
    ("staggered", (88, 80,  8, 9, 4, 0.0074)),
    ("staggered", (56, 64,  4, 3, 5, 0.0066)),

    ("periodic",  (64, 72,  8, 5, 0, 0.0080)),
    ("periodic",  (72, 72,  8, 6, 1, 0.0082)),
    ("periodic",  (80, 64, 10, 4, 2, 0.0070)),
    ("periodic",  (64, 64,  6, 2, 3, 0.0074)),
    ("periodic",  (88, 88, 12, 8, 4, 0.0072)),
    ("periodic",  (72, 80,  8, 7, 5, 0.0080)),

    ("late",      (64, 64,  8, 5, 0, 0.0072)),
    ("late",      (72, 80,  8, 6, 1, 0.0074)),
    ("late",      (80, 72, 10, 7, 2, 0.0076)),
    ("late",      (64, 72,  6, 4, 3, 0.0068)),
    ("late",      (96, 80, 10, 8, 4, 0.0076)),
    ("late",      (56, 56,  6, 3, 5, 0.0068)),

    ("bursts",    (64, 64,  8, 5, 0, 0.0102)),
    ("bursts",    (72, 64,  8, 6, 1, 0.0102)),
    ("bursts",    (80, 80, 10, 7, 2, 0.0106)),
    ("bursts",    (64, 80,  6, 4, 3, 0.0094)),
    ("bursts",    (96, 96, 12, 9, 4, 0.0110)),
    ("bursts",    (72, 72,  8, 5, 5, 0.0102)),
]

BASE_SEED = 20260413


def make_basis(h, w):
    y, x = np.mgrid[:h, :w]
    return np.stack([
        np.ones((h, w), dtype=np.float64),
        -2.0 * np.pi * (y - h // 2) / h,
        -2.0 * np.pi * (x - w // 2) / w,
    ], axis=-1)


def fft2c_f64(x):
    h, w, c = x.shape
    fctr = np.sqrt(float(h * w))
    out = np.empty((h, w, c), dtype=np.complex128)
    for ci in range(c):
        out[:, :, ci] = np.fft.fftshift(np.fft.fft2(x[:, :, ci])) / fctr
    return out


def make_sens(h, w, c, rng):
    yy, xx = np.mgrid[:h, :w]
    yn = (yy - (h - 1) / 2.0) / (h / 2.0)
    xn = (xx - (w - 1) / 2.0) / (w / 2.0)
    base_angle = rng.uniform(0.0, 2.0 * np.pi)
    angles = base_angle + 2.0 * np.pi * np.arange(c) / c + rng.uniform(-0.10, 0.10, size=c)
    radii = rng.uniform(1.06, 1.24, size=c)
    sens = np.empty((h, w, c), dtype=np.complex128)
    for ci in range(c):
        cy = radii[ci] * np.sin(angles[ci])
        cx = radii[ci] * np.cos(angles[ci])
        dy = yn - cy
        dx = xn - cx
        dist2 = dx * dx + dy * dy
        r0 = rng.uniform(0.36, 0.50)
        amp = 1.0 / (dist2 + r0 * r0) ** 0.90
        p0 = rng.uniform(-np.pi, np.pi)
        gx = rng.uniform(-1.35, 1.35)
        gy = rng.uniform(-1.35, 1.35)
        q = rng.uniform(-0.5, 0.5)
        ang = np.arctan2(dy, dx)
        phase = p0 + gx * xn + gy * yn + q * (xn * yn) + 0.65 * np.sin(ang - angles[ci])
        sens[:, :, ci] = amp * np.exp(1j * phase)
    sos = np.sqrt(np.sum(np.abs(sens) ** 2, axis=-1, keepdims=True))
    sens = (sens / sos).astype(np.complex64)
    sos32 = np.sqrt(np.sum(np.abs(sens.astype(np.complex128)) ** 2, axis=-1, keepdims=True))
    sens = (sens.astype(np.complex128) / sos32).astype(np.complex64)
    assert np.max(np.abs(np.sum(np.abs(sens) ** 2, axis=-1) - 1.0)) < 1e-5
    return sens


def make_phantom(h, w, variant, rng):
    """Piecewise-smooth compact-support slice with thin features, mixed voxels, sharp R transitions."""
    ss = 4
    yys, xxs = np.mgrid[:h * ss, :w * ss]
    yns = (yys + 0.5) / (h * ss) * 2.0 - 1.0
    xns = (xxs + 0.5) / (w * ss) * 2.0 - 1.0

    ang = rng.uniform(-0.22, 0.22)
    ca, sa = np.cos(ang), np.sin(ang)
    sx = rng.uniform(-0.04, 0.04)
    sy = rng.uniform(-0.04, 0.04)
    xr = ca * (xns - sx) - sa * (yns - sy)
    yr = sa * (xns - sx) + ca * (yns - sy)

    rx = rng.uniform(0.72, 0.80)
    ry = rng.uniform(0.66, 0.76)
    body = (xr / rx) ** 2 + (yr / ry) ** 2 <= 1.0
    fat_thick = rng.uniform(0.08, 0.13)
    inner = (xr / (rx - fat_thick)) ** 2 + (yr / (ry - fat_thick)) ** 2 <= 1.0
    subcut = body & (~inner)

    W0s = np.zeros_like(xns)
    F0s = np.zeros_like(xns)
    Rs = np.zeros_like(xns)

    shade1 = 0.06 * np.cos(1.8 * xr + 0.5) * np.cos(1.5 * yr - 0.3)
    shade2 = 0.05 * np.sin(2.1 * xr - 1.4 * yr)

    W0s[inner] = np.clip(0.58 + shade1[inner], 0.42, 0.75)
    F0s[inner] = np.clip(0.08 + 0.03 * np.sin(2.0 * xr[inner]), 0.02, 0.16)
    Rs[inner] = rng.uniform(18.0, 32.0)

    W0s[subcut] = rng.uniform(0.04, 0.10)
    F0s[subcut] = np.clip(rng.uniform(0.70, 0.84) + shade2[subcut], 0.58, 0.88)
    Rs[subcut] = rng.uniform(24.0, 40.0)

    n_organs = 4 + (variant % 2)
    for oi in range(n_organs):
        ox = rng.uniform(-0.34, 0.34)
        oy = rng.uniform(-0.30, 0.30)
        orx = rng.uniform(0.11, 0.27)
        ory = rng.uniform(0.10, 0.25)
        oa = rng.uniform(0.0, np.pi)
        dx = np.cos(oa) * (xr - ox) - np.sin(oa) * (yr - oy)
        dy = np.sin(oa) * (xr - ox) + np.cos(oa) * (yr - oy)
        reg = ((dx / orx) ** 2 + (dy / ory) ** 2 <= 1.0) & inner

        if oi == 0:
            w_val = rng.uniform(0.36, 0.46)
            f_val = rng.uniform(0.36, 0.46)
            W0s[reg] = np.clip(w_val + 0.04 * dx[reg], 0.26, 0.50)
            F0s[reg] = np.clip(f_val - 0.04 * dy[reg], 0.26, 0.50)
            Rs[reg] = rng.uniform(34.0, 56.0)
        elif oi == 1:
            W0s[reg] = np.clip(rng.uniform(0.76, 0.88) + 0.04 * dx[reg], 0.65, 0.92)
            F0s[reg] = rng.uniform(0.01, 0.05)
            Rs[reg] = rng.uniform(3.0, 14.0)
        elif oi == 2:
            W0s[reg] = rng.uniform(0.12, 0.24)
            F0s[reg] = rng.uniform(0.58, 0.74)
            Rs[reg] = rng.uniform(30.0, 50.0)
        else:
            W0s[reg] = rng.uniform(0.58, 0.78)
            F0s[reg] = rng.uniform(0.04, 0.16)
            Rs[reg] = rng.uniform(75.0, 114.0)

    for li in range(3):
        lx = rng.uniform(-0.36, 0.36)
        ly = rng.uniform(-0.32, 0.32)
        lr = rng.uniform(0.045, 0.095)
        les = ((xr - lx) ** 2 + (yr - ly) ** 2 <= lr * lr) & inner
        if li == 0:
            W0s[les] = rng.uniform(0.68, 0.84)
            F0s[les] = rng.uniform(0.02, 0.08)
            Rs[les] = rng.uniform(82.0, 116.0)
        elif li == 1:
            W0s[les] = rng.uniform(0.08, 0.16)
            F0s[les] = rng.uniform(0.68, 0.82)
            Rs[les] = rng.uniform(22.0, 44.0)
        else:
            W0s[les] = rng.uniform(0.82, 0.94)
            F0s[les] = 0.02
            Rs[les] = rng.uniform(4.0, 12.0)

    freq1 = rng.uniform(2.5, 4.2)
    amp1 = rng.uniform(0.14, 0.28)
    off1 = rng.uniform(-0.18, 0.18)
    vessel1 = (np.abs(yr - off1 - amp1 * np.sin(freq1 * xr)) < rng.uniform(0.018, 0.028)) & inner
    W0s[vessel1] = rng.uniform(0.84, 0.94)
    F0s[vessel1] = 0.02
    Rs[vessel1] = rng.uniform(6.0, 16.0)

    off2 = rng.uniform(-0.18, 0.18)
    slope2 = rng.uniform(-0.35, 0.35)
    septum1 = (np.abs(xr - off2 - slope2 * yr) < rng.uniform(0.016, 0.026)) & inner
    W0s[septum1] = rng.uniform(0.08, 0.16)
    F0s[septum1] = rng.uniform(0.66, 0.78)
    Rs[septum1] = rng.uniform(28.0, 48.0)

    ring_r = rng.uniform(0.32, 0.44)
    ring_dist = np.sqrt((xr / 1.05) ** 2 + (yr / 0.92) ** 2)
    ring = (np.abs(ring_dist - ring_r) < 0.018) & inner
    W0s[ring] = rng.uniform(0.24, 0.34)
    F0s[ring] = rng.uniform(0.04, 0.10)
    Rs[ring] = rng.uniform(52.0, 82.0)

    W0 = W0s.reshape(h, ss, w, ss).mean(axis=(1, 3))
    F0 = F0s.reshape(h, ss, w, ss).mean(axis=(1, 3))
    sig_s = W0s + F0s
    num_R = (Rs * sig_s).reshape(h, ss, w, ss).sum(axis=(1, 3))
    den_R = sig_s.reshape(h, ss, w, ss).sum(axis=(1, 3))
    R = np.where(den_R > 1e-6, num_R / np.maximum(den_R, 1e-6), 0.0)

    body_px = (W0 + F0) > 0.25
    yy, xx = np.mgrid[:h, :w]
    yn = (yy - (h - 1) / 2.0) / (h / 2.0)
    xn = (xx - (w - 1) / 2.0) / (w / 2.0)
    r_line = int(h // 2 + rng.integers(-h // 6, h // 6 + 1))
    c_line = int(w // 2 + rng.integers(-w // 6, w // 6 + 1))
    m_h = (yy == r_line) & body_px & (np.abs(xn) < 0.48)
    W0[m_h] = 0.88
    F0[m_h] = 0.03
    R[m_h] = 12.0
    m_v = (xx == c_line) & body_px & (np.abs(yn) < 0.42)
    W0[m_v] = 0.12
    F0[m_v] = 0.72
    R[m_v] = 36.0

    air = (W0 + F0) < 0.01
    W0[air] = 0.0
    F0[air] = 0.0
    R[air] = 0.0
    tot = W0 + F0
    scale = np.where(tot > 0.98, 0.98 / np.maximum(tot, 1e-12), 1.0)
    W0 = np.clip(W0 * scale, 0.0, 1.0)
    F0 = np.clip(F0 * scale, 0.0, 1.0)
    R = np.clip(R, 0.0, 120.0)

    c_phi = rng.uniform(-2.6, 2.6, size=6)
    phi = (
        c_phi[0]
        + c_phi[1] * xn
        + c_phi[2] * yn
        + 0.7 * c_phi[3] * (xn * xn - 0.5 * yn * yn)
        + 0.6 * c_phi[4] * (xn * yn)
        + 0.5 * c_phi[5] * np.sin(1.4 * xn + 1.1 * yn)
    )
    if (phi.max() - phi.min()) < 4.5:
        phi = phi * (5.2 / max(phi.max() - phi.min(), 0.5))

    f_raw = (
        rng.uniform(-1.0, 1.0) * xn
        + rng.uniform(-1.0, 1.0) * yn
        + rng.uniform(-0.7, 0.7) * (xn * xn - yn * yn)
        + rng.uniform(-0.6, 0.6) * xn * yn
        + rng.uniform(-0.4, 0.4) * (xn * xn * xn - 3.0 * xn * yn * yn)
        + rng.uniform(-0.35, 0.35) * np.cos(1.3 * xn - 1.1 * yn)
    )
    for _ in range(2):
        bx = rng.uniform(-0.45, 0.45)
        by = rng.uniform(-0.45, 0.45)
        bw = rng.uniform(0.45, 0.75)
        ba = rng.uniform(-0.7, 0.7)
        f_raw = f_raw + ba * np.exp(-((xn - bx) ** 2 + (yn - by) ** 2) / (2.0 * bw * bw))
    f_peak = rng.uniform(95.0, 146.0)
    f = np.clip(f_raw * (f_peak / max(np.max(np.abs(f_raw)), 1e-6)), -150.0, 150.0)

    X = np.stack([
        (W0 + F0 * np.exp(-2j * np.pi * 220.0 * t)) * np.exp(1j * phi + (2j * np.pi * f - R) * t)
        for t in TIMES
    ], axis=0)

    assert np.all(W0 >= 0.0) and np.all(F0 >= 0.0) and np.all(W0 + F0 <= 1.0 + 1e-12)
    assert np.all((R >= 0.0) & (R <= 120.0))
    assert np.all(np.abs(f) <= 150.0)
    assert np.any(np.abs(X[0]) >= 0.2)
    return X


def make_sampling_and_shots(protocol, h, w, s_count, c_count, rng, variant):
    shot = np.full((4, h, w), -1, dtype=np.int16)
    ref_r = slice(h // 2 - 4, h // 2 + 5)
    ref_c = slice(w // 2 - 4, w // 2 + 5)
    ref_mask = np.zeros((h, w), dtype=bool)
    ref_mask[ref_r, ref_c] = True

    yy, xx = np.mgrid[:h, :w]
    n_periph_shots = s_count - 1
    v = (yy - h // 2) / h
    u = (xx - w // 2) / w
    rad = np.sqrt(v * v + u * u) / np.sqrt(0.5)

    if protocol == "staggered":
        slope_m = 1 + (variant % 2)
        for e in range(4):
            if c_count <= 4:
                keep = ((yy + slope_m * xx + e) % 3 != 0)
            elif variant % 3 == 0:
                keep = ((yy + slope_m * xx + e) % 2 == 0)
            elif variant % 3 == 1:
                keep = ((yy + slope_m * xx + e) % 3 != 0)
                outer = (rad > 0.52) & (rng.random((h, w)) < 0.25)
                keep = keep & (~outer)
            else:
                keep = ((yy - slope_m * xx + e) % 2 == 0) | ((rad < 0.36) & ((yy + xx + e) % 3 != 0))
            periph = keep & (~ref_mask)
            s_assign = 1 + ((yy + (slope_m + 1) * xx + e) % n_periph_shots)
            shot[e, periph] = s_assign[periph].astype(np.int16)

    elif protocol == "periodic":
        axis_col = (variant % 2 == 1)
        accel = 3 if (variant in (2, 4) and c_count >= 10) else 2
        for e in range(4):
            coord = xx if axis_col else yy
            off = e % accel
            keep = (coord % accel == off)
            periph = keep & (~ref_mask)
            line_idx = coord // accel
            s_assign = 1 + ((line_idx + e) % n_periph_shots)
            shot[e, periph] = s_assign[periph].astype(np.int16)

    elif protocol == "late":
        echo_targets = [0.66, 0.58, 0.46, 0.34]
        for e in range(4):
            p_base = echo_targets[e]
            decay_pow = 1.4 if e < 2 else (1.9 if e == 2 else 2.5)
            prob = np.clip(
                p_base * (1.40 - 0.85 * (rad ** (1.0 / (0.65 + 0.12 * e)))) * np.exp(-0.30 * decay_pow * rad * rad) * 1.35,
                0.10,
                0.96,
            )
            cur_mean = prob[~ref_mask].mean()
            prob = np.clip(prob * (p_base / max(cur_mean, 1e-6)), 0.08, 0.96)
            keep = (rng.random((h, w)) < prob) & (~ref_mask)
            ang_idx = np.floor((np.arctan2(v, u) + np.pi) / (2.0 * np.pi) * n_periph_shots).astype(np.int64) % n_periph_shots
            s_assign = 1 + ((ang_idx + (yy + xx) + e) % n_periph_shots)
            shot[e, keep] = s_assign[keep].astype(np.int16)

    elif protocol == "bursts":
        for e in range(4):
            p_keep = rng.uniform(0.56, 0.64)
            keep = (rng.random((h, w)) < p_keep) & (~ref_mask)
            s_assign = rng.integers(1, s_count, size=(h, w), dtype=np.int16)
            shot[e, keep] = s_assign[keep]
    else:
        raise ValueError(f"Unknown protocol: {protocol}")

    shot[:, ref_r, ref_c] = 0
    for s in range(1, s_count):
        if np.sum(shot == s) < 12:
            for e in range(4):
                cand = np.argwhere(shot[e] > 0)
                if len(cand) > 0:
                    picks = rng.choice(len(cand), size=min(6, len(cand)), replace=False)
                    for idx in picks:
                        shot[e, cand[idx, 0], cand[idx, 1]] = s

    # Verify exact central 9x9 shot-0 invariant
    for e in range(4):
        assert np.array_equal(shot[e] == 0, ref_mask)
        assert np.all((shot[e] >= -1) & (shot[e] < s_count))
    return shot


def make_drift_params(s_count, rng):
    P = np.zeros((4, s_count, 3), dtype=np.float64)
    if s_count <= 1:
        return P
    frac = TIMES / TIMES[3]
    for s in range(1, s_count):
        p0 = np.array([rng.uniform(-1.35, 1.35), rng.uniform(-1.80, 1.80), rng.uniform(-1.80, 1.80)])
        dp = np.array([rng.uniform(-0.85, 0.85), rng.uniform(-1.10, 1.10), rng.uniform(-1.10, 1.10)])
        if np.linalg.norm(dp) < 0.25:
            dp += np.array([0.35, -0.45, 0.40])
        p3 = np.clip(p0 + dp, [-1.48, -1.96, -1.96], [1.48, 1.96, 1.96])
        for e in range(4):
            P[e, s] = (1.0 - frac[e]) * p0 + frac[e] * p3
    assert np.all(P[:, 0, :] == 0.0)
    assert np.all(np.abs(P) <= np.array([1.5, 2.0, 2.0]))
    return P


def add_interference(protocol, y_clean, shot, noise, rng):
    e_cnt, h, w, c_cnt = y_clean.shape
    outlier_mask = np.zeros((e_cnt, h, w, c_cnt), dtype=bool)
    interf = np.zeros((e_cnt, h, w, c_cnt), dtype=np.complex128)

    for e in range(e_cnt):
        periph_pts = np.argwhere(shot[e] > 0)
        if len(periph_pts) == 0:
            continue
        if protocol == "bursts":
            n_clusters = max(12, int(0.022 * len(periph_pts) * c_cnt / 4.5))
            for _ in range(n_clusters):
                center = periph_pts[rng.integers(len(periph_pts))]
                bh = int(rng.integers(2, 5))
                bw = int(rng.integers(2, 6))
                r0 = max(0, center[0] - bh // 2)
                r1 = min(h, r0 + bh)
                c0 = max(0, center[1] - bw // 2)
                c1 = min(w, c0 + bw)
                n_coils_hit = int(rng.integers(1, min(4, c_cnt)))
                coils = rng.choice(c_cnt, size=n_coils_hit, replace=False)
                amp_mult = rng.uniform(25.0, 90.0) if rng.random() < 0.4 else rng.uniform(120.0, 750.0)
                base_phase = rng.uniform(0.0, 2.0 * np.pi)
                for ci in coils:
                    sub = shot[e, r0:r1, c0:c1] > 0
                    if not np.any(sub):
                        continue
                    sigma = noise[e, ci]
                    rr, cc = np.where(sub)
                    amps = amp_mult * sigma * rng.uniform(0.6, 1.4, size=len(rr))
                    phases = base_phase + rng.uniform(-0.8, 0.8, size=len(rr))
                    interf[e, r0 + rr, c0 + cc, ci] += amps * np.exp(1j * phases)
                    outlier_mask[e, r0 + rr, c0 + cc, ci] = True
        else:
            n_events = max(8, int(0.014 * len(periph_pts) * c_cnt / 2.2))
            for _ in range(n_events):
                center = periph_pts[rng.integers(len(periph_pts))]
                if rng.random() < 0.5:
                    bh, bw = 1, int(rng.integers(1, 4))
                else:
                    bh, bw = int(rng.integers(1, 4)), 1
                r0 = max(0, center[0] - bh // 2)
                r1 = min(h, r0 + bh)
                c0 = max(0, center[1] - bw // 2)
                c1 = min(w, c0 + bw)
                n_coils_hit = 1 if rng.random() < 0.7 else 2
                coils = rng.choice(c_cnt, size=min(n_coils_hit, c_cnt), replace=False)
                amp_mult = rng.uniform(30.0, 450.0)
                for ci in coils:
                    sub = shot[e, r0:r1, c0:c1] > 0
                    if not np.any(sub):
                        continue
                    sigma = noise[e, ci]
                    rr, cc = np.where(sub)
                    amps = amp_mult * sigma * rng.uniform(0.7, 1.3, size=len(rr))
                    phases = rng.uniform(0.0, 2.0 * np.pi, size=len(rr))
                    interf[e, r0 + rr, c0 + cc, ci] += amps * np.exp(1j * phases)
                    outlier_mask[e, r0 + rr, c0 + cc, ci] = True

    # Ensure zero interference on central reference and absent bins
    assert not np.any(outlier_mask[shot <= 0])
    return y_clean + interf, outlier_mask


def generate_train(idx):
    protocol, spec = SPECS[idx]
    h, w, c, s, variant, target_inlier_floor = spec
    rng = np.random.default_rng(BASE_SEED + idx * 1009)
    X = make_phantom(h, w, variant, rng)
    sens = make_sens(h, w, c, rng)
    basis = make_basis(h, w)
    shot = make_sampling_and_shots(protocol, h, w, s, c, rng, variant)
    P = make_drift_params(s, rng)

    K = np.stack([fft2c_f64(X[e, :, :, None] * sens.astype(np.complex128)) for e in range(4)], axis=0)

    y_clean = np.zeros_like(K)
    for e in range(4):
        active = shot[e] >= 0
        ang = np.einsum("ij,ij->i", basis[active], P[e, shot[e, active]])
        y_clean[e, active] = K[e, active] * np.exp(1j * ang)[:, None]

    rel_scale = rng.uniform(0.82, 1.18, size=(4, c))
    acq_counts = np.array([np.sum(shot[e] >= 0) for e in range(4)], dtype=np.float64)
    K_active_norm = np.linalg.norm(K[shot >= 0])
    unit_noise_norm = np.sqrt(2.0 * np.sum(acq_counts[:, None] * (rel_scale ** 2)))
    base_sigma = target_inlier_floor * K_active_norm / unit_noise_norm
    noise = base_sigma * rel_scale

    y_noisy = np.zeros_like(K)
    for e in range(4):
        active = shot[e] >= 0
        n_act = int(np.sum(active))
        sig = noise[e][None, :]
        y_noisy[e, active] = y_clean[e, active] + (
            rng.standard_normal((n_act, c)) + 1j * rng.standard_normal((n_act, c))
        ) * sig

    y_final, outlier_mask = add_interference(protocol, y_noisy, shot, noise, rng)
    y_final[shot == -1] = 0.0

    nav_r = slice(h // 2 - 2, h // 2 + 3)
    nav_c = slice(w // 2 - 2, w // 2 + 3)
    nav_basis = basis[nav_r, nav_c]
    nav_noise = rng.uniform(0.012, 0.026, size=4)
    nav = np.empty((4, s, 5, 5, c), dtype=np.complex128)
    for e in range(4):
        K_nav = K[e, nav_r, nav_c]
        for si in range(s):
            ang = np.einsum("ijk,k->ij", nav_basis, P[e, si])
            mod = np.exp(1j * ang)[:, :, None]
            nav[e, si] = K_nav * mod + (
                rng.standard_normal((5, 5, c)) + 1j * rng.standard_normal((5, 5, c))
            ) * nav_noise[e]

    train = {
        "times": TIMES.copy(),
        "sens": np.ascontiguousarray(sens, dtype=np.complex64),
        "shot": np.ascontiguousarray(shot, dtype=np.int16),
        "y": np.ascontiguousarray(y_final, dtype=np.complex64),
        "nav": np.ascontiguousarray(nav, dtype=np.complex64),
        "noise": np.ascontiguousarray(noise, dtype=np.float64),
        "nav_noise": np.ascontiguousarray(nav_noise, dtype=np.float64),
    }
    truth = {
        "index": idx,
        "protocol": protocol,
        "shape": (h, w, c, s),
        "X": X,
        "K": K,
        "P": P,
        "basis": basis,
        "outlier_mask": outlier_mask,
    }
    return train, truth


def evaluate_metrics(Z_c64, p_f64, train, truth):
    """Exact double-precision evaluation strictly matching CONTRACT.md."""
    Z = np.ascontiguousarray(Z_c64, dtype=np.complex64).astype(np.complex128)
    p = np.ascontiguousarray(p_f64, dtype=np.float64)
    X = truth["X"]
    K = truth["K"]
    P = truth["P"]
    basis = truth["basis"]
    sens = train["sens"].astype(np.complex128)
    shot = train["shot"]
    y = train["y"].astype(np.complex128)
    outlier_mask = truth["outlier_mask"]

    L = np.stack([fft2c_f64(Z[e, :, :, None] * sens) for e in range(4)], axis=0)

    DZ = np.stack([gaussian_laplace(np.abs(Z[e]), sigma=0.85, mode="reflect", truncate=4.0) for e in range(4)])
    DX = np.stack([gaussian_laplace(np.abs(X[e]), sigma=0.85, mode="reflect", truncate=4.0) for e in range(4)])
    detail = float(np.linalg.norm(DZ - DX) / np.linalg.norm(DX))

    U = (shot == -1)
    unseen = float(np.linalg.norm((L - K)[U]) / np.linalg.norm(K[U]))

    sel = np.abs(X[0]) >= 0.2
    QZ = np.log(np.maximum(np.abs(Z[0, sel]), 1e-6) / np.maximum(np.abs(Z[3, sel]), 1e-6))
    QX = np.log(np.maximum(np.abs(X[0, sel]), 1e-6) / np.maximum(np.abs(X[3, sel]), 1e-6))
    decay = float(np.sqrt(np.mean((QZ - QX) ** 2)))

    E = float(np.linalg.norm(Z - X) / np.linalg.norm(X))
    dp = p[:, 1:, :] - P[:, 1:, :]
    phase_err = np.einsum("hwk,esk->eshw", basis, dp)
    J = float(np.sqrt(np.mean(phase_err ** 2)))
    calib = float(np.sqrt(E * E + 0.5 * J * J))

    Yhat = np.zeros_like(L)
    for e in range(4):
        active = shot[e] >= 0
        ang = np.einsum("ij,ij->i", basis[active], p[e, shot[e, active]])
        Yhat[e, active] = L[e, active] * np.exp(1j * ang)[:, None]
    I_mask = (shot[:, :, :, None] >= 0) & (~outlier_mask)
    inlier = float(np.linalg.norm((Yhat - y)[I_mask]) / np.linalg.norm(K[I_mask]))

    return {
        "Detail": detail,
        "Unseen": unseen,
        "Decay": decay,
        "Calibration": calib,
        "Inlier": inlier,
        "E": E,
        "J": J,
    }
