"""Independent hidden workload generator for multicoil MRI calibration verification.

Generates 96 deterministic scans across six acquisition regimes (16 scans each)
plus one independent probe scan, strictly adhering to CONTRACT.md.
"""
import math
import numpy as np
from scipy.ndimage import gaussian_filter
import torch
import engine

N = 32
L = 20
C = 8
J = 5
E = 5
SCANS_PER_REGIME = 16

REGIMES = (
    "Respiratory",
    "Reposition",
    "Susceptibility",
    "LateEcho",
    "Coupling",
    "Intermittent",
)

# Deterministic private seeds per regime (disjoint from any public smoke check)
_REGIME_BASE_SEEDS = {
    "Respiratory": 710100,
    "Reposition": 720200,
    "Susceptibility": 730300,
    "LateEcho": 740400,
    "Coupling": 750500,
    "Intermittent": 760600,
}

BASE = 28103490
PROBE_SEED = BASE + 99991


def make_grid(n=N):
    idx = np.arange(n, dtype=np.float64)
    coord = (idx - n / 2.0) / n
    y, x = np.meshgrid(coord, coord, indexing="ij")
    return np.stack([x, y], axis=-1)


def _make_anatomy(rng, xy):
    """Synthesize a crisp complex cross-sectional phantom with fine detail and tissue phase."""
    x, y = xy[..., 0], xy[..., 1]
    ang = rng.uniform(-0.28, 0.28)
    cx, cy = rng.uniform(-0.028, 0.028), rng.uniform(-0.028, 0.028)
    xr = (x - cx) * math.cos(ang) + (y - cy) * math.sin(ang)
    yr = -(x - cx) * math.sin(ang) + (y - cy) * math.cos(ang)

    rx = rng.uniform(0.267, 0.298)
    ry = rng.uniform(0.31, 0.345)
    r2 = (xr / rx) ** 2 + (yr / ry) ** 2
    inside = r2 <= 1.0

    mag = np.zeros_like(x)
    # Outer cortex shell, subcortical white matter, and deep central tissue
    mag[inside] = rng.uniform(0.84, 1.06)
    mag[r2 <= 0.76] = rng.uniform(0.46, 0.66)
    mag[r2 <= 0.48] = rng.uniform(0.76, 0.96)

    # Paired dark CSF / ventricular cavities
    v_sep = rng.uniform(0.050, 0.072)
    v_rx = rng.uniform(0.032, 0.045)
    v_ry = rng.uniform(0.090, 0.120)
    v_val = rng.uniform(0.18, 0.32)
    for sgn in (-1.0, 1.0):
        vr2 = ((xr - sgn * v_sep) / v_rx) ** 2 + ((yr + 0.01) / v_ry) ** 2
        mag[vr2 <= 1.0] = v_val

    # Focal compartments, small lesions, and sharp vessel-like edges
    n_comp = int(rng.integers(10, 16))
    for _ in range(n_comp):
        bx = rng.uniform(-0.18, 0.18)
        by = rng.uniform(-0.22, 0.22)
        srx = rng.uniform(0.024, 0.058)
        sry = rng.uniform(0.024, 0.058)
        ba = rng.uniform(0.0, math.pi)
        dx = (xr - bx) * math.cos(ba) + (yr - by) * math.sin(ba)
        dy = -(xr - bx) * math.sin(ba) + (yr - by) * math.cos(ba)
        m_el = ((dx / srx) ** 2 + (dy / sry) ** 2) <= 1.0
        mag[inside & m_el] = np.clip(
            mag[inside & m_el] + rng.uniform(-0.42, 0.48), 0.14, 1.50
        )

    # Weak high-frequency spatial detail (sulcal striations / fine texture)
    k1x, k1y = rng.uniform(7.0, 11.0), rng.uniform(6.0, 10.0)
    k2x, k2y = rng.uniform(-10.0, -6.0), rng.uniform(6.0, 11.0)
    ph1, ph2 = rng.uniform(0.0, 2.0 * math.pi, size=2)
    mag[inside] = np.clip(
        mag[inside]
        + rng.uniform(0.13, 0.19) * np.sin(2.0 * math.pi * (k1x * xr[inside] + k1y * yr[inside]) + ph1)
        + rng.uniform(0.11, 0.17) * np.cos(2.0 * math.pi * (k2x * xr[inside] + k2y * yr[inside]) + ph2),
        0.14,
        1.50,
    )

    # Complex anatomical phase (B1+ transmit phase + compartment susceptibility contrast)
    phase = (
        rng.uniform(-math.pi, math.pi)
        + rng.uniform(-12.0, 12.0) * x
        + rng.uniform(-12.0, 12.0) * y
        + rng.uniform(-6.0, 6.0) * (x ** 2 - y ** 2)
        + rng.uniform(-5.5, 5.5) * x * y
        + rng.uniform(0.8, 1.3) * np.where(r2 <= 0.50, 1.0, 0.0)
        + 0.70 * np.sin(2.0 * math.pi * (6.0 * xr - 5.5 * yr) + rng.uniform(0.0, 2.0 * math.pi))
    )
    X = mag * np.exp(1j * phase)
    rms_in = float(np.sqrt(np.mean(np.abs(X[inside]) ** 2)))
    X = X * (rng.uniform(1.025, 1.115) / max(rms_in, 1e-8))
    return X.astype(np.complex128)


def _make_scout(rng, X, xy):
    """Low-resolution reference contrast with blur, gain variation, common phase, and noise."""
    x, y = xy[..., 0], xy[..., 1]
    gain = rng.uniform(0.88, 1.12) * (
        1.0
        + rng.uniform(-0.12, 0.12) * x
        + rng.uniform(-0.12, 0.12) * y
        + rng.uniform(-0.10, 0.10) * (x ** 2 - y ** 2)
    )
    cph = (
        rng.uniform(-math.pi, math.pi)
        + rng.uniform(-0.30, 0.30) * x
        + rng.uniform(-0.30, 0.30) * y
    )
    sig_b = rng.uniform(0.85, 1.15)
    blurred = (
        gaussian_filter(X.real, sig_b, mode="constant")
        + 1j * gaussian_filter(X.imag, sig_b, mode="constant")
    )
    nz_rms = rng.uniform(0.015, 0.028)
    nz = (rng.normal(size=X.shape) + 1j * rng.normal(size=X.shape)) * (nz_rms / math.sqrt(2.0))
    return (blurred * gain * np.exp(1j * cph) + nz).astype(np.complex128)


def _make_coils(rng, x, y, theta, tx, ty):
    """Generate unit-sum-of-squares complex receive maps at reference and moving poses."""
    angs = (
        rng.uniform(0.0, 2.0 * math.pi)
        + np.linspace(0.0, 2.0 * math.pi, C, endpoint=False)
        + rng.uniform(-0.08, 0.08, size=C)
    )
    radii = rng.uniform(0.54, 0.62, size=C)
    cx = radii * np.cos(angs)
    cy = radii * np.sin(angs)
    w = rng.uniform(0.28, 0.35, size=C)
    p0 = rng.uniform(-math.pi, math.pi, size=C)
    px = rng.uniform(-2.6, 2.6, size=C)
    py = rng.uniform(-2.6, 2.6, size=C)
    pq = rng.uniform(-1.4, 1.4, size=C)

    def _eval(xx, yy):
        dx = xx[None, :, :] - cx[:, None, None]
        dy = yy[None, :, :] - cy[:, None, None]
        r2 = dx * dx + dy * dy
        mag = np.exp(-0.5 * r2 / (w[:, None, None] ** 2)) + 0.05 / (r2 + 0.10)
        ph = (
            p0[:, None, None]
            + px[:, None, None] * dx
            + py[:, None, None] * dy
            + pq[:, None, None] * dx * dy
        )
        m = mag * np.exp(1j * ph)
        norm = np.sqrt(np.sum(np.abs(m) ** 2, axis=0, keepdims=True))
        return (m / np.maximum(norm, 1e-12)).astype(np.complex128)

    reference = _eval(x, y)
    moving = np.zeros((L, C, N, N), dtype=np.complex128)
    for l in range(L):
        ct, st = math.cos(theta[l]), math.sin(theta[l])
        moving[l] = _eval(ct * x - st * y + tx[l], st * x + ct * y + ty[l])
    return reference, moving


def _make_cov(rng, strong=False):
    """Build Hermitian positive-definite complex noise correlation matrix with unit diagonal."""
    idx = np.arange(C)
    dist = np.minimum(
        np.abs(idx[:, None] - idx[None, :]),
        C - np.abs(idx[:, None] - idx[None, :]),
    )
    rho = rng.uniform(0.78, 0.88) if strong else rng.uniform(0.18, 0.36)
    ph = rng.uniform(-0.65, 0.65, size=C)
    M = (rho ** dist) * np.exp(1j * (ph[:, None] - ph[None, :]))
    if strong:
        U = rng.normal(size=(C, 2)) + 1j * rng.normal(size=(C, 2))
        gram = U @ U.conj().T
        M = 0.56 * M + 0.44 * gram / float(np.mean(np.real(np.diag(gram)))) + 0.025 * np.eye(C)
    else:
        M = M + 0.18 * np.eye(C)
    M = 0.5 * (M + M.conj().T)
    d = np.sqrt(np.real(np.diag(M)))
    cov = M / np.outer(d, d)
    cov = 0.5 * (cov + cov.conj().T)
    np.fill_diagonal(cov, 1.0 + 0.0j)
    return cov.astype(np.complex128)


def _stratified_nav_types(rng, obs, p5_target):
    """Assign each observed site to all-5 echoes, pair (0,3), or pair (1,4).

    Guarantees spatially distributed 5-echo anchors while strictly keeping
    >50% of observed sites as 2-echo pairs (matching CONTRACT.md).
    """
    h, w = obs.shape
    is_all5 = np.zeros_like(obs)
    for by in range(0, h, 2):
        for bx in range(0, w, 2):
            ys, xs = np.where(obs[by : by + 2, bx : bx + 2])
            m = len(ys)
            if m == 0:
                continue
            prob1 = min(0.96, m * p5_target)
            if rng.random() < prob1:
                pick = int(rng.integers(0, m))
                is_all5[by + ys[pick], bx + xs[pick]] = True
                rem = m * p5_target - prob1
                if m > 1 and rem > 0.0 and rng.random() < rem:
                    others = [idx for idx in range(m) if idx != pick]
                    pick2 = int(rng.choice(others))
                    is_all5[by + ys[pick2], bx + xs[pick2]] = True

    n_obs = int(np.sum(obs))
    n_5 = int(np.sum(is_all5))
    max_5 = max(1, int(0.45 * n_obs))
    if n_5 > max_5:
        y5, x5 = np.where(is_all5)
        drop = rng.choice(len(y5), size=n_5 - max_5, replace=False)
        is_all5[y5[drop], x5[drop]] = False

    pair_obs = obs & (~is_all5)
    u = rng.random(obs.shape)
    is_03 = pair_obs & (u < 0.5)
    is_14 = pair_obs & (u >= 0.5)
    return is_all5, is_03, is_14


def generate_scan(regime, seed):
    """Generate one deterministic hidden scan and its ground-truth evaluation pack."""
    # Block by protocol and receive array. The patient and acquisition
    # noise, including the transient states, use an independent stream.
    rng = np.random.default_rng(seed)
    slot = (seed-BASE-_REGIME_BASE_SEEDS[regime]) % SCANS_PER_REGIME
    protocol = np.random.default_rng(_REGIME_BASE_SEEDS[regime]+slot)
    def stratified(low,high,stride,offset):
        pos = (slot*stride+offset) % SCANS_PER_REGIME
        return low+(high-low)*(pos+rng.random())/SCANS_PER_REGIME
    xy = make_grid(N)
    x, y = xy[..., 0], xy[..., 1]

    X = _make_anatomy(rng, xy)
    scout = _make_scout(rng, X, xy)

    # 20 nominal ky phase encodes in arbitrary shuffled order
    mode = slot % 3
    if mode == 0:
        ky_lines = np.arange(-10, 10, dtype=np.float64)
    elif mode == 1:
        ky_lines = np.array(
            [-12, -10, -9, -8, -7, -6, -5, -4, -3, -2, -1, 0, 1, 2, 3, 4, 5, 6, 8, 10],
            dtype=np.float64,
        )
    else:
        ky_lines = np.array(
            [-10, -8, -6, -5, -4, -3, -2, -1, 0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 12],
            dtype=np.float64,
        )
    rng.shuffle(ky_lines)
    kx_line = np.arange(-N // 2, N // 2, dtype=np.float64)

    # Shot-by-shot rigid pose trajectories (rotation theta, translation tx, ty)
    t_shot = np.linspace(0.0, 1.0, L)
    if regime == "Respiratory":
        cyc = rng.uniform(1.5, 3.0)
        ph = rng.uniform(0.0, 2.0 * math.pi)
        w_r = np.sin(2.0 * math.pi * cyc * t_shot + ph)
        theta = np.deg2rad(stratified(3.8,6.2,3,1)) * w_r + np.deg2rad(rng.normal(0.0, 0.35, L))
        tx = rng.uniform(0.020, 0.040) * w_r
        ty = rng.uniform(0.030, 0.055) * w_r
    elif regime == "Reposition":
        n_st = int(rng.integers(3, 5))
        breaks = np.sort(rng.choice(np.arange(3, L - 2), size=n_st - 1, replace=False))
        sid = np.searchsorted(breaks, np.arange(L))
        theta = np.deg2rad(rng.uniform(-8.5, 8.5, size=n_st))[sid] + np.deg2rad(rng.normal(0.0, 0.4, L))
        tx = rng.uniform(-0.060, 0.060, size=n_st)[sid] + rng.normal(0.0, 0.003, L)
        ty = rng.uniform(-0.060, 0.060, size=n_st)[sid] + rng.normal(0.0, 0.003, L)
    elif regime == "Susceptibility":
        theta = np.deg2rad(rng.uniform(-5.0, 5.0, L))
        tx = rng.uniform(-0.032, 0.032, L)
        ty = rng.uniform(-0.032, 0.032, L)
    elif regime == "LateEcho":
        theta = np.deg2rad(rng.uniform(-4.2, 4.2, L))
        tx = rng.uniform(-0.028, 0.028, L)
        ty = rng.uniform(-0.028, 0.028, L)
    elif regime == "Coupling":
        theta = np.deg2rad(rng.uniform(-5.0, 5.0, L))
        tx = rng.uniform(-0.032, 0.032, L)
        ty = rng.uniform(-0.032, 0.032, L)
    else:  # Intermittent
        theta = np.deg2rad(rng.uniform(-6.0, 6.0, L))
        tx = rng.uniform(-0.042, 0.042, L)
        ty = rng.uniform(-0.042, 0.042, L)

    reference, moving = _make_coils(protocol, x, y, theta, tx, ty)

    k_unrounded = np.zeros((N, L, 2), dtype=np.float64)
    for l in range(L):
        ct, st = math.cos(theta[l]), math.sin(theta[l])
        k_unrounded[:, l, 0] = ct * kx_line + st * ky_lines[l]
        k_unrounded[:, l, 1] = -st * kx_line + ct * ky_lines[l]

    src_inds, src_vecs, targets_t = engine.geometry(
        torch.from_numpy(k_unrounded.astype(np.float32))
    )
    targets = targets_t.numpy().astype(np.float32)
    offsets = src_vecs.numpy().astype(np.float32)

    # Off-resonance field F[l, y, x] in [-65, 65] Hz
    F = np.zeros((L, N, N), dtype=np.float64)
    c0_b = rng.uniform(-16.0, 16.0)
    g_scale = 4.2 if regime == "LateEcho" else 7.2
    q_scale = 4.8 if regime == "LateEcho" else 8.0
    cx_b, cy_b = protocol.uniform(-g_scale, g_scale), protocol.uniform(-g_scale, g_scale)
    cxx_b = protocol.uniform(-q_scale, q_scale)
    cyy_b = protocol.uniform(-q_scale, q_scale)
    cxy_b = protocol.uniform(-q_scale, q_scale)
    F_static = c0_b + cx_b * x + cy_b * y + cxx_b * x ** 2 + cyy_b * y ** 2 + cxy_b * x * y

    lobes = []
    if regime == "Susceptibility":
        # Two localized susceptibility lobes (strongly non-polynomial, well-posed for 5-tap kernel)
        ang0 = protocol.uniform(0.0, 2.0 * math.pi)
        for k_l in range(2):
            ak = ang0 + k_l * math.pi + protocol.uniform(-0.35, 0.35)
            rk = protocol.uniform(0.11, 0.18)
            lx, ly = rk * math.cos(ak), rk * math.sin(ak)
            ls = protocol.uniform(0.160, 0.190)
            la = protocol.uniform(6.2, 8.6) * (1.0 if k_l == 0 else -1.0) * protocol.choice([-1.0, 1.0])
            lobes.append((lx, ly, ls, la))
    elif regime == "LateEcho":
        lx, ly = protocol.uniform(-0.15, 0.15), protocol.uniform(-0.17, 0.17)
        lobes.append((lx, ly, protocol.uniform(0.19, 0.23), protocol.uniform(2.5, 4.2) * protocol.choice([-1.0, 1.0])))
    else:
        lx, ly = protocol.uniform(-0.16, 0.16), protocol.uniform(-0.18, 0.18)
        lobes.append((lx, ly, protocol.uniform(0.18, 0.22), protocol.uniform(3.8, 6.2) * protocol.choice([-1.0, 1.0])))

    # Independently vary location, width and amplitude within a severity band.
    lobes = [(a+rng.uniform(-.025,.025), b+rng.uniform(-.025,.025),
              c*rng.uniform(.95,1.05), d*rng.uniform(.93,1.07)) for a,b,c,d in lobes]
    F_static += rng.normal()*x+rng.normal()*y
    for l in range(L):
        if regime == "Respiratory":
            w = math.sin(2.0 * math.pi * 2.0 * t_shot[l] + 0.4)
            dF = (rng.uniform(-4.0, 4.0) + 25.0 * w) + 5.5 * w * y + 4.5 * w * x
        elif regime == "Reposition":
            dF = rng.uniform(-35.0, 35.0) + rng.uniform(-6.5, 6.5) * x + rng.uniform(-6.5, 6.5) * y
        elif regime == "LateEcho":
            dF = rng.uniform(-35.0, 35.0) + rng.uniform(-3.2, 3.2) * x + rng.uniform(-3.2, 3.2) * y
        else:
            dF = rng.uniform(-32.0, 32.0) + rng.uniform(-6.0, 6.0) * x + rng.uniform(-6.0, 6.0) * y
        Fl = F_static + dF
        for lx, ly, ls, la in lobes:
            mod = 1.0 + (0.14 * rng.uniform(-1.0, 1.0) if regime == "Susceptibility" else 0.08 * rng.uniform(-1.0, 1.0))
            Fl = Fl + (la * mod) * np.exp(-0.5 * (((x - lx) / ls) ** 2 + ((y - ly) / ls) ** 2))
        F[l] = np.clip(Fl, -63.0, 63.0)

    # Electronic receiver gain G[l, c] with exact zero-sum principal complex log per shot
    if regime == "Respiratory":
        a_base = rng.uniform(-0.22, 0.22, size=(1, C))
        a_amp = rng.uniform(-0.14, 0.14, size=(1, C))
        p_base = rng.uniform(-0.50, 0.50, size=(1, C))
        p_amp = rng.uniform(-0.30, 0.30, size=(1, C))
        log_mag = a_base + a_amp * np.sin(2.0 * math.pi * 1.5 * t_shot[:, None]) + rng.normal(0.0, 0.02, (L, C))
        log_ph = p_base + p_amp * np.cos(2.0 * math.pi * 1.5 * t_shot[:, None]) + rng.normal(0.0, 0.04, (L, C))
    else:
        log_mag = rng.uniform(-0.34, 0.34, size=(L, C))
        log_ph = rng.uniform(-0.76, 0.76, size=(L, C))
    log_mag -= log_mag.mean(axis=1, keepdims=True)
    log_ph -= log_ph.mean(axis=1, keepdims=True)
    log_mag = np.clip(log_mag, -0.38, 0.38)
    log_ph = np.clip(log_ph, -0.84, 0.84)
    log_mag -= log_mag.mean(axis=1, keepdims=True)
    log_ph -= log_ph.mean(axis=1, keepdims=True)
    log_mag *= np.minimum(1., .399 / np.max(abs(log_mag), axis=1, keepdims=True))
    log_ph *= np.minimum(1., .869 / np.max(abs(log_ph), axis=1, keepdims=True))
    G = np.exp(log_mag + 1j * log_ph)

    # Bipolar navigator times and observations on even-indexed grid
    base_times = np.array([0.002, 0.006, 0.0125, 0.0252, 0.038], dtype=np.float64)
    times = base_times + rng.uniform(-0.00032, 0.00032, size=E)

    x_e, y_e, X_e = x[::2, ::2], y[::2, ::2], X[::2, ::2]
    inside_e = np.abs(X_e) > 0.08
    # Navigator amplitude
    amp_scale = 0.78 if regime == "LateEcho" else (0.72 if regime == "Intermittent" else 0.74)
    nav_env = np.where(
        inside_e,
        amp_scale * rng.uniform(0.88, 1.12, size=X_e.shape) * (0.75 + 0.30 * np.clip(np.abs(X_e), 0.3, 1.2)),
        rng.uniform(0.0, 0.06, size=X_e.shape),
    )
    nav = np.zeros((L, E, N // 2, N // 2), dtype=np.complex128)
    nav_noise_rms = float(stratified(0.082, 0.098,5,1))

    if regime == "LateEcho":
        p5_frac, miss_frac, out_frac, n_holes, hole_sz = 0.36, 0.04, 0.03, 1, 2
    elif regime == "Intermittent":
        p5_frac, miss_frac, out_frac, n_holes, hole_sz = 0.28, 0.14, 0.08, 2, 2
    elif regime == "Susceptibility":
        p5_frac, miss_frac, out_frac, n_holes, hole_sz = 0.36, 0.05, 0.04, 1, 2
    else:
        p5_frac, miss_frac, out_frac, n_holes, hole_sz = 0.32, 0.07, 0.045, 1, 2

    # Transient field shift during navigator excitation only
    B = rng.uniform(-8,8,(L,1,1)) + rng.uniform(-14,14,(L,1,1))*x + rng.uniform(-14,14,(L,1,1))*y
    P = np.empty((L,N//2,N//2))
    for l in range(L):
        p0 = float(rng.uniform(-3.2, 3.2))
        px = float(rng.uniform(-5.1, 5.1))
        py = float(rng.uniform(-5.1, 5.1))
        P_l = p0 + px * x_e + py * y_e
        a_l = nav_env * rng.uniform(0.90, 1.10, size=X_e.shape)
        b_l = rng.uniform(-math.pi, math.pi, size=X_e.shape)
        d_l = rng.uniform(4.5, 14.5, size=X_e.shape)
        P[l] = P_l
        F_e = (F[l] + B[l])[::2, ::2]

        obs = rng.random(X_e.shape) >= miss_frac
        for _ in range(n_holes):
            hy = int(rng.integers(3, N // 2 - 3 - hole_sz))
            hx = int(rng.integers(3, N // 2 - 3 - hole_sz))
            obs[hy : hy + hole_sz, hx : hx + hole_sz] = False

        is_all5, is_03, is_14 = _stratified_nav_types(rng, obs, p5_frac)

        err_ph = np.zeros((E, N // 2, N // 2), dtype=np.float64)
        corrupt = obs & (rng.random(X_e.shape) < out_frac)
        for py_i, px_i in zip(*np.where(corrupt)):
            if is_all5[py_i, px_i]:
                ee = int(rng.integers(0, E))
            elif is_03[py_i, px_i]:
                ee = int(rng.choice([0, 3]))
            else:
                ee = int(rng.choice([1, 4]))
            err_ph[ee, py_i, px_i] = float(rng.uniform(-math.pi, math.pi))

        for e in range(E):
            if e in (0, 3):
                emask = is_all5 | is_03
            elif e in (1, 4):
                emask = is_all5 | is_14
            else:
                emask = is_all5
            ph = b_l + 2.0 * math.pi * times[e] * F_e + (e % 2) * P_l + err_ph[e]
            sig = a_l * np.exp(-d_l * times[e]) * np.exp(1j * ph)
            nz = (rng.normal(size=X_e.shape) + 1j * rng.normal(size=X_e.shape)) * (
                nav_noise_rms / math.sqrt(2.0)
            )
            nav[l, e] = np.where(emask, sig + nz, 0.0 + 0.0j)

    # Low-flip coil pilot with Gaussian noise, sporadic 0.32-RMS impulses, and contiguous holes
    pilot = np.zeros((L, C, N // 2, N // 2), dtype=np.complex128)
    pilot_noise_rms = float(stratified(0.025, 0.033,9,3))
    delay = rng.uniform(.016,.021,L)
    p_miss = 0.17 if regime == "Intermittent" else 0.065
    p_imp = 0.095 if regime == "Intermittent" else 0.045
    for l in range(L):
        u_mag = np.where(
            inside_e,
            rng.uniform(0.75, 1.25, size=X_e.shape) * (0.60 + 0.50 * np.clip(np.abs(X_e), 0.2, 1.2)),
            rng.uniform(0.0, 0.05, size=X_e.shape),
        )
        u_l = u_mag * np.exp(1j * rng.uniform(-math.pi, math.pi, size=X_e.shape))
        p_obs = rng.random(X_e.shape) >= p_miss
        hs = 3 if regime == "Intermittent" else 2
        hy = int(rng.integers(3, N // 2 - 3 - hs))
        hx = int(rng.integers(3, N // 2 - 3 - hs))
        p_obs[hy : hy + hs, hx : hx + hs] = False
        # Even phase encodes on echo zero, odd on echo one (demodulated).
        a = u_l * G[l,:,None,None] * moving[l,:,::2,::2]
        b = a * np.exp(-rng.uniform(6,17,X_e.shape)*delay[l] +
                       1j*(P[l]+2*np.pi*delay[l]*F[l,::2,::2]))
        h = N//4
        sig = np.concatenate([a[:,:h]+a[:,h:], b[:,:h]-b[:,h:]], axis=1)
        nz = (rng.normal(size=sig.shape) + 1j * rng.normal(size=sig.shape)) * (
            pilot_noise_rms / math.sqrt(2.0)
        )
        imp_mask = rng.random(sig.shape) < p_imp
        imp = np.where(
            imp_mask,
            (rng.normal(size=sig.shape) + 1j * rng.normal(size=sig.shape)) * (0.32 / math.sqrt(2.0)),
            0.0 + 0.0j,
        )
        pilot[l] = np.where(p_obs[None, :, :], sig + nz + imp, 0.0 + 0.0j)

    # Imaging TE, correlated noise covariance, and noise RMS sigma (aligned to smoke.py 0.005-0.012 scale)
    if regime == "LateEcho":
        te = stratified(0.024, 0.033,7,4)
        sigma = stratified(0.0085, 0.0110,11,0)
    elif regime == "Coupling":
        te = stratified(0.012, 0.017,7,4)
        sigma = stratified(0.0105, 0.0135,11,0)
    elif regime == "Susceptibility":
        te = stratified(0.012, 0.017,7,4)
        sigma = stratified(0.0080, 0.0105,11,0)
    elif regime == "Intermittent":
        te = stratified(0.015, 0.021,7,4)
        sigma = stratified(0.0095, 0.0125,11,0)
    elif regime == "Reposition":
        te = stratified(0.012, 0.017,7,4)
        sigma = stratified(0.0085, 0.0115,11,0)
    else:  # Respiratory
        te = stratified(0.012, 0.017,7,4)
        sigma = stratified(0.0085, 0.0115,11,0)

    cov = _make_cov(protocol, strong=(regime == "Coupling"))
    L_cov = np.linalg.cholesky(cov)
    dwell = rng.uniform(.00015,.00026,L)
    beta = rng.uniform(.48,.74,L) * np.exp(1j*rng.uniform(-np.pi,np.pi,L))
    noise = np.empty((C,N,L),complex)

    # Forward simulate acquired Y (unrounded float64 k) and clean target T (integer g)
    r_f = xy.reshape(-1, 2)
    X_f = X.reshape(-1)
    ref_f = reference.reshape(C, -1)
    Y = np.zeros((C, N, L), dtype=np.complex128)
    T = np.zeros((C, N, L), dtype=np.complex128)

    for l in range(L):
        g_l = targets[:, l, :].astype(np.float64)
        exp_t = np.exp(-2j * math.pi * (g_l @ r_f.T)) / N
        T[:, :, l] = (ref_f * X_f[None, :]) @ exp_t.T

        k_l = k_unrounded[:, l, :]
        exp_y = np.exp(-2j * math.pi * (k_l @ r_f.T)) / N
        mov_l = moving[l].reshape(C, -1) * G[l, :, None]
        exp_y *= np.exp(2j*np.pi*(te+dwell[l]*kx_line[:,None])*F[l].reshape(-1))
        Y_sig = (mov_l * X_f) @ exp_y.T
        z = (rng.normal(size=(C, N)) + 1j * rng.normal(size=(C, N))) * (sigma / math.sqrt(2.0))
        for i in range(1,N):
            z[:,i] = beta[l]*z[:,i-1] + np.sqrt(1-abs(beta[l])**2)*z[:,i]
        noise[:,:,l] = L_cov @ z
        Y[:, :, l] = Y_sig + noise[:,:,l]

    scan = dict(
        xy=xy, delay=delay, dwell=dwell, beta=beta,
        reference=reference,
        moving=moving,
        scout=scout,
        times=times,
        nav=nav,
        pilot=pilot,
        cov=cov,
        te=np.array(te, dtype=np.float64),
        targets=targets,
        offsets=offsets,
        sigma=np.array(sigma, dtype=np.float64),
    )
    truth = dict(
        X=X, P=P, B=B, noise=noise,
        F=F,
        G=G,
        Y=Y,
        T=T,
        src_inds=src_inds,
    )
    return scan, truth


def build_suite_manifest():
    """Return a deterministic interleaved schedule of all 96 (regime, idx, seed) tuples."""
    entries = []
    for k in range(SCANS_PER_REGIME):
        for regime in REGIMES:
            entries.append((regime, k, BASE + _REGIME_BASE_SEEDS[regime] + k))
    rng = np.random.default_rng(BASE)
    order = rng.permutation(len(entries))
    return [entries[int(i)] for i in order]


def generate_probe_scan():
    """Generate one independent full-size scan for the Calibration.estimate invocation probe."""
    scan, _ = generate_scan("Respiratory", PROBE_SEED)
    return scan
