"""Hidden scanner simulator for the calibration suite (verifier side only).

Every scan is a deterministic function of (regime, index).  The simulator follows
the public contract: rigidly moving object relative to the receive array, an
imaging field F, a transient navigator-only affine shift B, a shared affine
polarity phase P, per-shot electronic gains G, folded dual-echo pilot, sparse
navigator contamination, missing calibration data and correlated imaging noise.
"""
import numpy as np

N, L, C, J, E = 32, 20, 8, 5, 5
REGIMES = ("Respiratory", "Reposition", "Susceptibility", "LateEcho", "Coupling", "Intermittent")
SCANS_PER_REGIME = 16
MASTER_SEED = 0x2880B5
NAV_TIMES_MS = np.array([2.0, 6.0, 12.5, 25.2, 38.0])

# Unspecified (hidden) distribution knobs.  Tuned only inside the contract ranges.
KNOBS = dict(
    sigma=(0.0050, 0.0080),
    nav_amp=(0.9, 1.3),
    pilot_amp=(0.85, 1.25),
    grad=10.0,        # Hz/FOV
    curv=25.0,        # Hz/FOV^2
    lobe=(4.0, 9.0, 8.0, 15.0),  # Hz: normal lo/hi, focal lo/hi
)


def _grid():
    p, q = np.mgrid[0:N, 0:N]
    return (q - N / 2) / N, (p - N / 2) / N


def _ellipse(x, y, cx, cy, a, b, th):
    c, s = np.cos(th), np.sin(th)
    u = ((x - cx) * c + (y - cy) * s) / a
    v = (-(x - cx) * s + (y - cy) * c) / b
    return u * u + v * v


def _smooth_field(rng, x, y, order=2, scale=1.0):
    out = np.zeros_like(x)
    for a in range(order + 1):
        for b in range(order + 1 - a):
            out += rng.normal() * (x * 2) ** a * (y * 2) ** b
    return scale * out / np.sqrt((order + 1) * (order + 2) / 2)


def _blur(img, s):
    f = np.fft.fftfreq(N)
    g = np.exp(-2 * (np.pi * s) ** 2 * (f[:, None] ** 2 + f[None, :] ** 2))
    return np.fft.ifft2(np.fft.fft2(img) * g)


def _anatomy(rng, x, y):
    cx, cy = rng.uniform(-0.04, 0.04, 2)
    a, b = rng.uniform(0.31, 0.40), rng.uniform(0.27, 0.36)
    th = rng.uniform(0, np.pi)
    q = _ellipse(x, y, cx, cy, a, b, th)
    inside = q <= 1.0
    mag = np.where(inside, rng.uniform(0.50, 0.70), 0.0)
    rim = inside & (q > rng.uniform(0.74, 0.82))
    mag[rim] = rng.uniform(0.85, 1.0)
    for _ in range(rng.integers(3, 6)):
        ex, ey = cx + rng.uniform(-0.6, 0.6) * a, cy + rng.uniform(-0.6, 0.6) * b
        m = (_ellipse(x, y, ex, ey, rng.uniform(0.04, 0.13), rng.uniform(0.04, 0.13), rng.uniform(0, np.pi)) <= 1) & inside & ~rim
        mag[m] = rng.uniform(0.25, 1.0)
    for _ in range(rng.integers(1, 3)):
        ex, ey = cx + rng.uniform(-0.3, 0.3) * a, cy + rng.uniform(-0.3, 0.3) * b
        m = (_ellipse(x, y, ex, ey, rng.uniform(0.03, 0.08), rng.uniform(0.05, 0.12), rng.uniform(0, np.pi)) <= 1) & inside & ~rim
        mag[m] = rng.uniform(0.14, 0.22)
    for _ in range(rng.integers(3, 7)):
        idx = np.argwhere(inside & ~rim)
        p0, q0 = idx[rng.integers(len(idx))]
        mag[p0, q0] = rng.uniform(0.95, 1.15)
        if rng.random() < 0.5:
            mag[p0, min(q0 + 1, N - 1)] = mag[p0, q0] * inside[p0, min(q0 + 1, N - 1)]
    mag = mag * (1 + 0.08 * _smooth_field(rng, x, y, 2))
    mag[~inside] = 0.0
    mag[inside] = np.maximum(mag[inside], 0.12)
    phase = rng.uniform(-np.pi, np.pi) + _smooth_field(rng, x, y, 2, 0.9)
    return mag * np.exp(1j * phase)


def _coils(rng):
    rad = rng.uniform(0.55, 0.75)
    ang = 2 * np.pi * np.arange(C) / C + rng.uniform(0, 2 * np.pi) + rng.uniform(-0.15, 0.15, C)
    pos = rad * np.stack([np.cos(ang), np.sin(ang)], -1)
    width = rng.uniform(0.25, 0.40, C)
    ph0 = rng.uniform(-np.pi, np.pi, C)
    kap = rng.uniform(-0.6, 0.6, (C, 2))

    def evaluate(px, py):
        s = np.empty((C,) + px.shape, complex)
        for c in range(C):
            d2 = (px - pos[c, 0]) ** 2 + (py - pos[c, 1]) ** 2
            s[c] = np.exp(-d2 / (2 * width[c] ** 2)) * np.exp(1j * (ph0[c] + 2 * np.pi * (kap[c, 0] * px + kap[c, 1] * py)))
        return s / np.sqrt((np.abs(s) ** 2).sum(0))

    return evaluate


def _poses(rng, regime):
    t = np.arange(L)
    if regime == "Respiratory":
        per = rng.uniform(4.0, 8.0)
        ph = rng.uniform(0, 2 * np.pi)
        w = np.sin(2 * np.pi * t / per + ph)
        th = np.deg2rad(rng.uniform(1.0, 3.5)) * w * rng.choice([-1, 1])
        tx = rng.uniform(-0.015, 0.015) * w
        ty = rng.uniform(0.03, 0.06) * w * rng.choice([-1, 1])
    elif regime == "Reposition":
        th, tx, ty = np.zeros(L), np.zeros(L), np.zeros(L)
        cur = np.array([0.0, 0.0, 0.0])
        jumps = set(rng.choice(np.arange(2, L - 1), rng.integers(2, 5), replace=False))
        for l in range(L):
            if l in jumps:
                cur = np.array([np.deg2rad(rng.uniform(-10, 10)), rng.uniform(-0.06, 0.06), rng.uniform(-0.06, 0.06)])
            th[l], tx[l], ty[l] = cur + rng.normal(0, [np.deg2rad(0.2), 0.002, 0.002])
    else:
        th = np.cumsum(rng.normal(0, np.deg2rad(0.6), L))
        tx = np.cumsum(rng.normal(0, 0.004, L))
        ty = np.cumsum(rng.normal(0, 0.004, L))
        th, tx, ty = th - th.mean(), tx - tx.mean(), ty - ty.mean()
    return th, tx, ty


def _gains(rng):
    alpha = rng.uniform(-0.25, 0.25, C) + np.cumsum(rng.normal(0, 0.04, (L, C)), 0)
    phi = rng.uniform(-0.55, 0.55, C) + np.cumsum(rng.normal(0, 0.06, (L, C)), 0)
    for l in range(L):
        if rng.random() < 0.12:
            alpha[l:] += rng.normal(0, 0.08, C)
            phi[l:] += rng.normal(0, 0.2, C)
    alpha -= alpha.mean(1, keepdims=True)
    phi -= phi.mean(1, keepdims=True)
    for arr, lim in ((alpha, 0.39), (phi, 0.86)):
        m = np.abs(arr).max(1, keepdims=True)
        arr *= np.minimum(1.0, lim / np.maximum(m, 1e-12))
    return np.exp(alpha + 1j * phi)


def _field(rng, regime, x, y, xmag, kn):
    t = np.arange(L)
    gs, ls = kn['grad'], kn['lobe']
    base = rng.uniform(-40, 40)
    if regime == "Respiratory":
        f0 = base + rng.uniform(5, 12) * np.sin(2 * np.pi * t / rng.uniform(4, 8) + rng.uniform(0, 6.3)) + rng.normal(0, 0.8, L)
    else:
        f0 = base + np.cumsum(rng.normal(0, 1.2, L))
    gx = rng.uniform(-gs, gs) + np.cumsum(rng.normal(0, 0.4, L))
    gy = rng.uniform(-gs, gs) + np.cumsum(rng.normal(0, 0.4, L))
    for l in range(1, L):
        if rng.random() < 0.15:
            f0[l:] += rng.uniform(-8, 8)
        if rng.random() < 0.15:
            gx[l:] += rng.uniform(-0.4, 0.4) * gs
        if rng.random() < 0.15:
            gy[l:] += rng.uniform(-0.4, 0.4) * gs
    if regime == "Reposition":
        f0 += rng.uniform(-3, 3)
    curv = rng.uniform(-1, 1, 3) * kn['curv']
    camp = 1 + np.cumsum(rng.normal(0, 0.03, L))
    tissue = np.argwhere(xmag > 0.08)
    if regime == "Susceptibility":
        nl, amp, wid = rng.integers(2, 4), (ls[2], ls[3]), (0.060, 0.095)
    else:
        nl, amp, wid = rng.integers(1, 3), (ls[0], ls[1]), (0.080, 0.130)
    lobes = []
    for _ in range(nl):
        p0, q0 = tissue[rng.integers(len(tissue))]
        lobes.append((x[p0, q0], y[p0, q0], rng.uniform(*amp) * rng.choice([-1, 1]), rng.uniform(*wid)))
    lamp = 1 + np.cumsum(rng.normal(0, 0.04, (L, nl)), 0)
    F = np.empty((L, N, N))
    for l in range(L):
        f = f0[l] + gx[l] * x + gy[l] * y
        f += camp[l] * (curv[0] * x * x + curv[1] * y * y + curv[2] * x * y)
        for k, (lx, ly, a, w) in enumerate(lobes):
            f += lamp[l, k] * a * np.exp(-((x - lx) ** 2 + (y - ly) ** 2) / (2 * w * w))
        F[l] = f
    m = np.abs(F).max()
    if m > 62:
        F *= 62 / m
    return F


def _cov(rng, regime):
    if regime == "Coupling":
        rho = rng.uniform(0.62, 0.82)
        phs = rng.uniform(-np.pi, np.pi)
        d = np.arange(C)[:, None] - np.arange(C)[None, :]
        dd = np.minimum(np.abs(d), C - np.abs(d))
        base = rho ** dd * np.exp(1j * phs * np.sign(d) * (dd > 0))
        base = (base + base.conj().T) / 2
        A = rng.normal(size=(C, C)) + 1j * rng.normal(size=(C, C))
        S = A @ A.conj().T / (2 * C)
        cov = 0.8 * base + 0.2 * S
    else:
        lam = rng.uniform(0.08, 0.35)
        A = rng.normal(size=(C, C)) + 1j * rng.normal(size=(C, C))
        S = A @ A.conj().T / (2 * C)
        cov = (1 - lam) * np.eye(C) + lam * S
    cov = (cov + cov.conj().T) / 2
    w, V = np.linalg.eigh(cov)
    w = np.maximum(w, 0.03 * w.max())
    cov = (V * w) @ V.conj().T
    d = np.sqrt(np.real(np.diag(cov)))
    cov = cov / d[:, None] / d[None, :]
    cov = (cov + cov.conj().T) / 2
    np.fill_diagonal(cov, 1.0)
    return cov


def _site_masks(rng, regime):
    """Per shot navigator echo masks on the 16x16 site grid (L,E,m,m)."""
    m = N // 2
    if regime == "Intermittent":
        pr = np.array([0.34, 0.08, 0.29, 0.29])
        nblk = (1, 4)
        bsz = (3, 7)
    else:
        pr = np.array([0.12, 0.12, 0.38, 0.38])
        nblk = (0, 2)
        bsz = (2, 5)
    mask = np.zeros((L, E, m, m), bool)
    for l in range(L):
        cat = rng.choice(4, size=(m, m), p=pr)
        for _ in range(rng.integers(nblk[0], nblk[1] + 1)):
            h, w = rng.integers(*bsz), rng.integers(*bsz)
            r0, c0 = rng.integers(0, m - h + 1), rng.integers(0, m - w + 1)
            cat[r0:r0 + h, c0:c0 + w] = 0
        mask[l, :, cat == 1] = True
        for e in (0, 3):
            mask[l, e][cat == 2] = True
        for e in (1, 4):
            mask[l, e][cat == 3] = True
    return mask


def _rot(th, x, y):
    c, s = np.cos(th), np.sin(th)
    return c * x - s * y, s * x + c * y


def generate(regime, index, knobs=None):
    kn = dict(KNOBS)
    if knobs:
        kn.update(knobs)
    rid = REGIMES.index(regime)
    rng = np.random.default_rng([MASTER_SEED, rid, index])
    x, y = _grid()
    X = _anatomy(rng, x, y)
    xmag = np.abs(X)
    coil = _coils(rng)
    th, tx, ty = _poses(rng, regime)
    reference = coil(x, y)
    moving = np.empty((L, C, N, N), complex)
    for l in range(L):
        px, py = _rot(th[l], x, y)
        moving[l] = coil(px + tx[l], py + ty[l])
    G = _gains(rng)
    F = _field(rng, regime, x, y, xmag, kn) * kn.get('field_scale', 1.0)

    # timing
    if regime == "LateEcho":
        te = rng.uniform(0.027, 0.033)
        dwell = rng.uniform(0.00021, 0.00026, L)
    else:
        te = rng.uniform(0.012, 0.026)
        dwell = rng.uniform(0.00015, 0.00026, L)
    delay = rng.uniform(0.016, 0.021, L)
    times = (NAV_TIMES_MS + rng.uniform(-0.36, 0.36, E)) * 1e-3

    # trajectory: one ky line per shot, any order, rotated by the inverse pose
    lines = np.concatenate([np.arange(-4, 4), rng.choice(np.r_[np.arange(-16, -4), np.arange(4, 16)], L - 8, replace=False)])
    rng.shuffle(lines)
    kx_err = rng.uniform(-0.35, 0.35, L)
    ky_err = rng.uniform(-0.15, 0.15, L)
    kn_x = (np.arange(N) - N / 2)[:, None] + kx_err[None, :]
    kn_y = np.broadcast_to(lines[None, :] + ky_err[None, :], (N, L))
    kx, ky = _rot(-th[None, :], kn_x, kn_y)
    k = np.stack([kx, ky], -1)  # (N,L,2) float64 unrounded
    trj = k.astype(np.float32)
    targets = np.round(trj).astype(np.float32)
    hh = np.clip(np.arange(N)[:, None] + np.arange(J)[None, :] - 2, 0, N - 1)
    offsets = (trj[hh] - targets[:, None]).transpose(0, 2, 1, 3).astype(np.float32)  # (N,L,J,2)

    # imaging noise model
    cov = _cov(rng, regime)
    if regime == "Coupling":
        bmag = rng.uniform(0.40, 0.75, L)
    else:
        bmag = rng.uniform(0.0, 0.60, L)
    beta = bmag * np.exp(1j * rng.uniform(-np.pi, np.pi, L))
    sigma = rng.uniform(*kn["sigma"])

    # navigator
    m = N // 2
    nmask = _site_masks(rng, regime)
    sx, sy = x[::2, ::2], y[::2, ::2]
    nav_sigma = rng.uniform(0.08, 0.10)
    contam = rng.uniform(0.08, 0.13) if regime == "Intermittent" else rng.uniform(0.015, 0.04)
    nav = np.zeros((L, E, m, m), complex)
    nav_amp = rng.uniform(*kn["nav_amp"])
    bmap = rng.uniform(-np.pi, np.pi) + _smooth_field(rng, sx, sy, 2, 1.2)
    Bs, Ps = [], []
    for l in range(L):
        Bc = (rng.uniform(-8, 8), rng.uniform(-14, 14), rng.uniform(-14, 14))
        Pc = (rng.uniform(-3.4, 3.4), rng.uniform(-5.4, 5.4), rng.uniform(-5.4, 5.4))
        Bs.append(Bc)
        Ps.append(Pc)
        Bm = Bc[0] + Bc[1] * sx + Bc[2] * sy
        Pm = Pc[0] + Pc[1] * sx + Pc[2] * sy
        a = nav_amp * xmag[::2, ::2] * (1 + 0.1 * _smooth_field(rng, sx, sy, 1))
        a = np.maximum(a, 0)
        d = np.clip(9.5 + 3.0 * _smooth_field(rng, sx, sy, 1) + rng.normal(0, 0.8, (m, m)), 4.0, 15.0)
        b = bmap + rng.uniform(-np.pi, np.pi) + 0.15 * rng.normal(size=(m, m))
        Fs = F[l, ::2, ::2]
        err = np.zeros((E, m, m))
        obs = nmask[l].any(0)
        hit = obs & (rng.random((m, m)) < contam)
        for (p0, q0) in np.argwhere(hit):
            es = np.flatnonzero(nmask[l, :, p0, q0])
            err[rng.choice(es), p0, q0] = rng.uniform(-np.pi, np.pi)
        for e in range(E):
            sig = a * np.exp(-d * times[e]) * np.exp(1j * (b + 2 * np.pi * times[e] * (Fs + Bm) + (e % 2) * Pm + err[e]))
            noise = nav_sigma * (rng.normal(size=(m, m)) + 1j * rng.normal(size=(m, m))) / np.sqrt(2)
            nav[l, e] = np.where(nmask[l, e], sig + noise, 0)

    # pilot
    H = m // 2
    pilot = np.zeros((L, C, m, m), complex)
    psig = rng.uniform(0.025, 0.033)
    pimp = rng.uniform(0.012, 0.025) if regime == "Intermittent" else rng.uniform(0.002, 0.006)
    pmiss = rng.uniform(0.15, 0.25) if regime == "Intermittent" else rng.uniform(0.02, 0.07)
    pamp = rng.uniform(*kn["pilot_amp"])
    psi0 = _smooth_field(rng, x, y, 2, 1.0)
    for l in range(L):
        u = pamp * xmag * (1 + 0.1 * _smooth_field(rng, x, y, 1)) * np.exp(1j * (psi0 + rng.uniform(-np.pi, np.pi) + 0.2 * _smooth_field(rng, x, y, 1)))
        dp = np.clip(11.5 + 3.5 * _smooth_field(rng, x, y, 1) + rng.normal(0, 1.0, (N, N)), 6.0, 17.0)
        Pc = Ps[l]
        Pm = Pc[0] + Pc[1] * x + Pc[2] * y
        A = G[l][:, None, None] * moving[l] * u[None]
        A2 = A * np.exp(-dp * delay[l] + 1j * (Pm + 2 * np.pi * delay[l] * F[l]))[None]
        r0 = (slice(0, m, 2), slice(0, N, 2))
        r1 = (slice(m, N, 2), slice(0, N, 2))
        e1 = A[:, r0[0], r0[1]] + A[:, r1[0], r1[1]]
        e2 = A2[:, r0[0], r0[1]] - A2[:, r1[0], r1[1]]
        packed = np.concatenate([e1, e2], 1)  # (C, m, m)
        packed = packed + psig * (rng.normal(size=packed.shape) + 1j * rng.normal(size=packed.shape)) / np.sqrt(2)
        imp = rng.random(packed.shape) < pimp
        packed = packed + imp * 0.32 * (rng.normal(size=packed.shape) + 1j * rng.normal(size=packed.shape)) / np.sqrt(2)
        for half in (0, 1):
            miss = rng.random((H, m)) < pmiss
            if regime == "Intermittent" and rng.random() < 0.5:
                h_, w_ = rng.integers(2, 4), rng.integers(2, 6)
                r_, c_ = rng.integers(0, H - h_ + 1), rng.integers(0, m - w_ + 1)
                miss[r_:r_ + h_, c_:c_ + w_] = True
            packed[:, half * H:(half + 1) * H][:, miss] = 0
        pilot[l] = packed

    # scout
    sblur = rng.uniform(1.0, 1.6)
    scout = _blur(X, sblur) * (1 + 0.12 * _smooth_field(rng, x, y, 2)) * np.exp(1j * rng.uniform(-np.pi, np.pi))
    scout = scout + rng.uniform(0.01, 0.02) * (rng.normal(size=(N, N)) + 1j * rng.normal(size=(N, N))) / np.sqrt(2)

    # imaging data Y (C,N,L) with correlated noise; clean target T
    rvec = np.stack([x.ravel(), y.ravel()], -1)
    Xf = X.ravel()
    tt = te + (np.arange(N)[:, None] - N / 2) * dwell[None, :]  # (N,L)
    Y = np.empty((C, N, L), complex)
    T = np.empty((C, N, L), complex)
    Lc = np.linalg.cholesky(cov)
    refm = reference.reshape(C, -1)
    for l in range(L):
        ph = np.exp(2j * np.pi * (tt[:, l, None] * F[l].ravel()[None, :] - k[:, l] @ rvec.T))  # (N, NN)
        src = (G[l][:, None] * moving[l].reshape(C, -1)) * Xf[None]
        Y[:, :, l] = src @ ph.T / N
        g = targets[:, l].astype(np.float64)
        pt = np.exp(-2j * np.pi * (g @ rvec.T))
        T[:, :, l] = (refm * Xf[None]) @ pt.T / N
        w = (rng.normal(size=(N, C)) + 1j * rng.normal(size=(N, C))) / np.sqrt(2)
        ar = np.empty((N, C), complex)
        ar[0] = w[0]
        s = np.sqrt(1 - abs(beta[l]) ** 2)
        for i in range(1, N):
            ar[i] = beta[l] * ar[i - 1] + s * w[i]
        Y[:, :, l] += sigma * (ar @ Lc.T).T

    scan = dict(
        xy=np.stack([x, y], -1).astype(np.float64),
        reference=reference.astype(np.complex128),
        moving=moving.astype(np.complex128),
        scout=scout.astype(np.complex128),
        times=times.astype(np.float64),
        nav=nav.astype(np.complex128),
        pilot=pilot.astype(np.complex128),
        cov=cov.astype(np.complex128),
        delay=delay.astype(np.float64),
        te=np.array(te, dtype=np.float64),
        dwell=dwell.astype(np.float64),
        beta=beta.astype(np.complex128),
        targets=targets,
        offsets=offsets,
        sigma=np.array(sigma, dtype=np.float64),
    )
    truth = dict(X=X, F=F, G=G, Y=Y, T=T, B=np.array(Bs), P=np.array(Ps), mask=xmag > 0.08,
                 pose=np.stack([th, tx, ty], -1))
    return scan, truth


def suite():
    for r in REGIMES:
        for i in range(SCANS_PER_REGIME):
            yield r, i
