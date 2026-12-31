"""Independent hidden cohort generator (Role B, round 3).

Implements the recording model of CONTRACT.md literally. All unobserved
distributions are verifier choices.
"""
from __future__ import annotations

import numpy as np

NS = 200
NW = 16
NE = 16
R_REF = np.array([8.0, 8.0, 8.0, 5.0, 5.0, 5.0])
BANDS = (np.arange(8, 13), np.arange(18, 23))
PILOT_F = (31, 37, 43, 49)
J = np.arange(NS)

REGIMES = ("wet", "motion", "overlap", "rapid")

# regime parameters (hidden verifier choices within the contract envelope)
P = {
    "wet": dict(pairs=(3, 6), keep=0.5, hmax=0.30, fw=(0.95, 1.45), signed=0.15, ock=(0.9, 1.6),
                interf=1.0, burst=0.10, up=0.15, flam=0.6, fdur=(1, 3), jit=0.02, jump=0.18,
                step=0.25, sbase=(-0.55, 0.45), dur=(3, 8), sig=(1.65, 1.80), tilt=0.6, post=0.75),
    "motion": dict(pairs=(0, 3), keep=0.5, hmax=0.34, fw=(0.95, 1.45), signed=0.15, ock=(0.9, 1.6),
                   interf=1.1, burst=0.25, up=0.6, flam=2.2, fdur=(1, 6), jit=0.045, jump=0.30,
                   step=0.45, sbase=(-0.55, 0.45), dur=(3, 8), sig=(1.70, 1.90), tilt=0.6, post=0.8),
    "overlap": dict(pairs=(0, 3), keep=0.5, hmax=0.52, fw=(1.30, 1.90), signed=0.2, ock=(0.45, 0.9),
                    interf=1.5, burst=0.15, up=0.2, flam=0.6, fdur=(1, 3), jit=0.02, jump=0.15,
                    step=0.25, sbase=(-0.55, 0.45), dur=(3, 8), sig=(1.65, 1.85), tilt=0.6, post=0.8),
    "rapid": dict(pairs=(1, 4), keep=0.5, hmax=0.45, fw=(0.95, 1.55), signed=0.75, ock=(0.8, 1.5),
                  interf=1.0, burst=0.15, up=0.25, flam=0.9, fdur=(1, 3), jit=0.025, jump=0.18,
                  step=0.3, sbase=(-0.95, 0.05), dur=(2, 3), sig=(1.85, 2.00), tilt=0.6, post=0.75),
}


def pilot():
    W = np.array([[1.0]])
    for _ in range(3):
        W = np.block([[W, W], [W, -W]])
    v = []
    for k in PILOT_F:
        v.append(np.cos(2 * np.pi * k * J / NS))
        v.append(np.sin(2 * np.pi * k * J / NS))
    v = np.stack(v)  # 8 x 200
    Pm = np.zeros((NE, NS))
    for e in range(NE):
        r, c = divmod(e, 4)
        Pm[e] = 2.25 * np.sqrt(2 / 8) * (W[(r + 2 * c) % 5] @ v)
    return Pm


PILOT = pilot()
BASIS = []
for fr in BANDS:
    BASIS.append(np.stack([np.stack([np.cos(2 * np.pi * k * J / NS), np.sin(2 * np.pi * k * J / NS)]) for k in fr]))
# BASIS[b]: 5 freq x 2 x 200

RC = np.array([divmod(e, 4) for e in range(NE)], float)  # (16,2) row, col
EDGES = []
for e in range(NE):
    r, c = divmod(e, 4)
    if c < 3:
        EDGES.append((e, e + 1))
    if r < 3:
        EDGES.append((e, e + 4))


def band_wave(rng, shape, b, rms, peak=None, bw=None):
    """Random band-limited waveform(s) with exact RMS. shape: leading dims."""
    fr = BANDS[b]
    if peak is None:
        peak = rng.uniform(fr[0], fr[-1], shape)
    if bw is None:
        bw = rng.uniform(0.8, 2.5, shape)
    w = np.exp(-((fr - peak[..., None]) ** 2) / (2 * bw[..., None] ** 2))
    w = w * np.exp(rng.normal(0, 0.3, w.shape))
    ph = rng.uniform(0, 2 * np.pi, w.shape)
    a = np.sqrt(w)
    coef = np.stack([a * np.cos(ph), a * np.sin(ph)], -1)  # (...,5,2)
    cur = np.sqrt((coef ** 2).sum((-1, -2)) / 2)
    coef = coef * (rms / cur)[..., None, None]
    return np.einsum("...kc,kcj->...j", coef, BASIS[b])


def gblob(r0, c0, s):
    return np.exp(-((RC[:, 0] - r0) ** 2 + (RC[:, 1] - c0) ** 2) / (2 * s * s))


def make_maps(rng, p):
    while True:
        cols = []
        for c0lo, c0hi in ((0.2, 1.0), (1.25, 1.75), (2.0, 2.8)):
            r0 = rng.uniform(0.9, 2.1)
            c0 = rng.uniform(c0lo, c0hi)
            f = gblob(r0, c0, rng.uniform(*p["fw"]))
            if rng.random() < p["signed"]:
                f = f - rng.uniform(0.25, 0.7) * gblob(r0 + rng.choice([-1, 1]) * rng.uniform(1.2, 2.2),
                                                      c0 + rng.uniform(-0.6, 0.6), rng.uniform(0.8, 1.3))
                if rng.random() < 0.3:
                    f = -f
            cols.append(f)
        k = rng.uniform(*p["ock"])
        oc = np.exp(-k * RC[:, 0]) * (1 + rng.uniform(-0.3, 0.3) * (RC[:, 1] - 1.5) / 1.5)
        if rng.random() < p["signed"]:
            oc = oc - rng.uniform(0.1, 0.4)
        cols.append(oc)
        r0 = rng.uniform(0.8, 2.2)
        wl, wr = rng.uniform(0.4, 1.0, 2)
        if rng.random() < p["signed"]:
            wr = -wr
        mu = wl * gblob(r0, -0.2, 0.85) + wr * gblob(r0 + rng.uniform(-0.4, 0.4), 3.2, 0.85)
        cols.append(mu)
        M = np.stack(cols, 1)
        M = M + rng.normal(0, 0.02, M.shape)
        M = M / np.abs(M).max(0, keepdims=True)
        if np.linalg.cond(M) < 30:
            return M


def make_CS(rng, p):
    S = np.clip(rng.uniform(*p["sbase"]) + rng.normal(0, 0.18, 6) + np.array([0, 0, 0, 1, 1, 1]) * rng.normal(0, 0.12),
                -1.0, 0.8)
    C = np.zeros((NW, 6))
    kind = rng.choice(5, p=[0.3, 0.3, 0.2, 0.12, 0.08])  # left, right, central, bilateral, none
    lo, hi = p["dur"]

    def env(on, d):
        e = np.zeros(NW)
        for w in range(on, min(on + d, 14)):
            e[w] = 1.0
        if d >= 4:
            e[on] = rng.uniform(0.4, 0.8)
            if on + d - 1 <= 13:
                e[on + d - 1] = rng.uniform(0.4, 0.9)
        return e

    if kind < 4:
        D = rng.uniform(0.45, 1.3)
        on_lo = int(rng.integers(3, 9))
        d_lo = int(rng.integers(lo, hi + 1))
        on_hi = int(np.clip(on_lo + rng.integers(-2, 3), 3, 12))
        d_hi = int(rng.integers(lo, hi + 1))
        for band, (on, d, depth) in enumerate(((on_lo, d_lo, D), (on_hi, d_hi, D * rng.uniform(0.5, 1.1)))):
            def frac():
                return 0.0 if rng.random() < 0.4 else rng.uniform(0.05, 0.35)
            if kind == 0:      # left hand -> right hemisphere stronger
                fr = (frac(), rng.uniform(0.15, 0.6), 1.0)
            elif kind == 1:
                fr = (1.0, rng.uniform(0.15, 0.6), frac())
            elif kind == 2:
                fr = (rng.uniform(0.25, 0.6), 1.0, rng.uniform(0.25, 0.6))
            else:
                fr = (rng.uniform(0.7, 1.0), rng.uniform(0.2, 0.7), rng.uniform(0.7, 1.0))
            e = env(on, d)
            for i in range(3):
                if fr[i] > 0:
                    v = -depth * fr[i] * e
                    v = v + (e > 0) * rng.normal(0, 0.04, NW)
                    C[:, band * 3 + i] += v
            if band == 1 and rng.random() < 0.5:
                st = on + d
                if st <= 13:
                    rd = int(rng.integers(1, 4))
                    amp = rng.uniform(0.2, 0.8)
                    for i in range(3):
                        if fr[i] > 0.3:
                            for w in range(st, min(st + rd, 14)):
                                C[w, 3 + i] += amp * fr[i]
    if rng.random() < 0.4:
        dsel = int(rng.integers(0, 6))
        on = int(rng.integers(3, 13))
        dd = int(rng.integers(1, 4))
        amp = rng.choice([-1, 1]) * rng.uniform(0.2, 0.6)
        for w in range(on, min(on + dd, 14)):
            C[w, dsel] += amp
    C = np.clip(C, -1.4, 0.9)
    C[:3] = 0
    C[14:] = 0
    return C, S


def make_cohort_shared(rng, regime):
    p = P[regime]
    starts = [0, int(rng.integers(3, 6)), int(rng.integers(7, 10)), int(rng.integers(11, 14))]
    nom = rng.permutation(np.array([-0.16, -0.07, 0.07, 0.16]))
    lev = np.stack([nom + rng.uniform(-0.03, 0.03, 4), -nom + rng.uniform(-0.03, 0.03, 4)])  # (2,4)
    fb = np.zeros((2, NW))
    for i, s in enumerate(starts):
        fb[:, s:] = lev[:, i:i + 1]
    sigma = rng.uniform(*p["sig"])
    return dict(logf=fb, sigma=sigma, starts=starts)


def matching(rng, n, avoid=()):
    used = set()
    for a, b in avoid:
        used.add(a)
        used.add(b)
    out = []
    for idx in rng.permutation(len(EDGES)):
        if len(out) >= n:
            break
        a, b = EDGES[idx]
        if a in used or b in used:
            continue
        used.add(a)
        used.add(b)
        out.append((a, b))
    return out


def trial_states(rng, p):
    """Hidden per-trial instrument states."""
    st = {}
    # posture-dependent projections H_w (16,3,2)
    hm = p["hmax"]
    H0 = rng.uniform(-hm, hm, (3, 2))
    off = np.repeat(H0[None], NW, 0)
    if rng.random() < p["post"]:
        pb = int(rng.integers(4, 13))
        H1 = np.where(rng.random((3, 2)) < 0.35, H0, rng.uniform(-hm, hm, (3, 2)))
        off[pb:] = H1
    walk = np.cumsum(np.concatenate([np.zeros((1, 3, 2)), rng.normal(0, 0.009, (NW - 1, 3, 2))]), 0)
    st["H"] = np.clip(off + walk, -0.52, 0.52)
    # private tilt
    t = np.zeros(NW)
    if rng.random() < p["tilt"]:
        ln = int(rng.integers(2, 7))
        s0 = int(rng.integers(3, min(11, 14 - ln) + 1))
        lev = rng.choice([-1, 1]) * rng.uniform(0.115, 0.255)
        t[s0:s0 + ln] = lev + rng.uniform(-0.018, 0.018, ln)
    st["t"] = t
    # bridges
    cw = int(rng.integers(4, 13))
    n1 = int(rng.integers(p["pairs"][0], p["pairs"][1] + 1))
    pr1 = [(a, b, rng.uniform(0.13, 0.36)) for a, b in matching(rng, n1)]
    keep = [x for x in pr1 if rng.random() < p["keep"]]
    n2 = int(rng.integers(p["pairs"][0], p["pairs"][1] + 1))
    extra = matching(rng, max(0, n2 - len(keep)), avoid=[(a, b) for a, b, _ in keep])
    pr2 = keep + [(a, b, rng.uniform(0.13, 0.36)) for a, b in extra]
    L = np.repeat(np.eye(NE)[None], NW, 0)
    for w in range(NW):
        for a, b, h in (pr1 if w < cw else pr2):
            L[w, a, a] = L[w, b, b] = 1 - h
            L[w, a, b] = L[w, b, a] = h
    st["L"] = L
    # gains
    ww = np.arange(NW)
    lg = (rng.uniform(-0.4, 0.4) + rng.normal(0, 0.2, NE)[None, :]
          + rng.uniform(-0.15, 0.15, NE)[None, :] * ((ww[:, None] - 7.5) / 7.5)
          + 0.05 * np.sin(2 * np.pi * ww[:, None] / NW * rng.uniform(0.5, 1.5) + rng.uniform(0, 6.3, NE)[None, :])
          + rng.normal(0, p["jit"], (NW, NE)))
    if rng.random() < 0.5:
        lg = lg + (ww[:, None] >= cw) * (rng.random(NE) < 0.3) * rng.normal(0, p["jump"], NE)
    if rng.random() < 0.6:
        sw = int(rng.integers(3, 14))
        lg = lg + (ww[:, None] >= sw) * rng.choice([-1, 1]) * rng.uniform(0.05, p["step"])
    st["g"] = np.exp(np.clip(lg, -1, 1))
    return st


def make_faults(rng, p, y):
    """y: (16w,16e,200) in place replacement."""
    nep = rng.poisson(p["flam"])
    cnt = np.zeros(NW, int)
    for _ in range(nep):
        e0 = int(rng.integers(0, NE))
        els = [e0]
        if rng.random() < 0.4:
            nb = [b for a, b in EDGES if a == e0] + [a for a, b in EDGES if b == e0]
            els += list(rng.choice(nb, size=min(len(nb), int(rng.integers(1, 3))), replace=False))
        w0 = int(rng.integers(0, NW))
        dur = int(rng.integers(p["fdur"][0], p["fdur"][1] + 1))
        typ = int(rng.integers(0, 3))
        base = rng.uniform(-200, 200)
        sd = rng.uniform(10, 60)
        for w in range(w0, min(NW, w0 + dur)):
            for e in els:
                if cnt[w] >= 6:
                    break
                if typ == 0:
                    row = np.full(NS, base)
                elif typ == 1:
                    row = base + rng.normal(0, sd, NS)
                else:
                    row = base + np.cumsum(rng.normal(0, sd / 6, NS))
                if rng.random() < 0.5:
                    j0 = int(rng.integers(20, 181))
                    row[j0:] += rng.choice([-1, 1]) * rng.uniform(25, 110)
                y[w, e] = row
                cnt[w] += 1


def gen_trials(rng, regime, shared, n):
    p = P[regime]
    eeg = np.zeros((n, NW, NE, NS), np.float32)
    maps = np.zeros((n, NE, 5), np.float32)
    Cs = np.zeros((n, NW, 6), np.float32)
    Ss = np.zeros((n, 6), np.float32)
    sig = shared["sigma"]
    for i in range(n):
        M = make_maps(rng, p).astype(np.float32)
        C, S = make_CS(rng, p)
        C = C.astype(np.float32)
        S = S.astype(np.float32)
        Z = S.astype(np.float64)[None] + np.exp(0.5 * S.astype(np.float64))[None] * C.astype(np.float64)
        A = R_REF * np.exp(Z)  # (16,6)
        st = trial_states(rng, p)
        Md = M.astype(np.float64)
        F, N = Md[:, :3], Md[:, 3:]
        # sources per band (16w, 5, 200)
        X = []
        for b in range(2):
            cort = band_wave(rng, (NW, 3), b, A[:, 3 * b:3 * b + 3],
                             peak=np.repeat(rng.uniform(BANDS[b][0], BANDS[b][-1], 3)[None], NW, 0)
                             + rng.normal(0, 0.3, (NW, 3)),
                             bw=np.repeat(rng.uniform(0.8, 2.5, 3)[None], NW, 0))
            if b == 0:
                orms = p["interf"] * rng.uniform(2, 9) * np.ones(NW)
                mrms = p["interf"] * rng.uniform(1, 4) * np.ones(NW)
            else:
                orms = p["interf"] * rng.uniform(1, 4) * np.ones(NW)
                mrms = p["interf"] * rng.uniform(2, 9) * np.ones(NW)
            X.append([cort, orms, mrms])
        # shared amplitude modulation and bursts for both bands
        mod = np.exp(rng.normal(0, 0.25, (NW, 2)))
        burst = np.where(rng.random((NW, 2)) < p["burst"], rng.uniform(2, 4, (NW, 2)), 1.0)
        Xtot = np.zeros((NW, 5, NS))
        for b in range(2):
            cort, orms, mrms = X[b]
            ir = np.stack([orms, mrms], 1) * mod * burst
            nu = band_wave(rng, (NW, 2), b, ir)
            scale = np.exp(shared["logf"][b] + (1 if b == 0 else -1) * st["t"])  # (16,)
            Xtot += scale[:, None, None] * np.concatenate([cort, nu], 1)
        Ma = np.concatenate([np.repeat(F[None], NW, 0), N[None] + F[None] @ st["H"]], 2)  # (16w,16e,5)
        x = Ma @ Xtot + PILOT[None]
        y = st["g"][:, :, None] * (st["L"] @ x)
        q = band_wave(rng, (NW,), 0, rng.uniform(5, 9, NW)) + band_wave(rng, (NW,), 1, rng.uniform(5, 9, NW))
        y += q[:, None, :]
        for w in range(NW):
            if rng.random() < p["up"]:
                e = int(rng.integers(0, NE))
                y[w, e] += band_wave(rng, (), 0, rng.uniform(4, 22)) + band_wave(rng, (), 1, rng.uniform(4, 22))
        y += rng.normal(0, sig, y.shape)
        make_faults(rng, p, y)
        eeg[i] = y.astype(np.float32)
        maps[i] = M
        Cs[i] = C
        Ss[i] = S
    return eeg, maps, Cs, Ss


def make_cohort(seed, regime, K=96, B=512):
    rng = np.random.default_rng(seed)
    shared = make_cohort_shared(rng, regime)
    ce, cm, cc, cs = gen_trials(np.random.default_rng([seed, 1]), regime, shared, K)
    qe, qm, qc, qs = gen_trials(np.random.default_rng([seed, 2]), regime, shared, B)
    return dict(eeg=qe, maps=qm, cal=(ce, cm, cc, cs), C=qc, S=qs)
