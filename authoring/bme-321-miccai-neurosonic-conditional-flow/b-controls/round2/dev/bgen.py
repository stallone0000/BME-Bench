"""Role B blind generator (draft) built strictly from CONTRACT.md sensor model."""
import numpy as np

N_DEF = 3072

BASE = dict(
    gap=(4.0, 9.0), seg=(48, 160), pause=(14, 44), amp=(0.35, 1.05), bandvar=0.08,
    sr=(0.9, 1.8), sfr=(1.15, 1.9),
    tau=(0.6, 1.4), lat=(0, 3), biph=(0.0, 0.35), hgain=(0.5, 2.2),
    dfreq=(0.008, 0.12), damp=(0.35, 0.9), nd=3,
    gscale=(2.0, 5.0), hrel=(0.25, 0.6), bscale=(3.0, 10.0),
    sig=(0.6, 1.6), sigmis=(0.9, 1.25), rho=(0.15, 0.45),
    miss=0.03, missburst=(5, 60), dead=0, art_rate=0.004, art_amp=(8, 40), art_len=(2, 25),
    blink_rate=0.01, blink_amp=(4, 15), alpha=(0.5, 2.0), badcontact=0,
    edge_events=False, wcap=(2.2, 3.6),
)


def _shape(t, c, sr, sf):
    z = t - c
    return np.where(z < 0, np.exp(-0.5 * (z / sr) ** 2), np.exp(-0.5 * (z / sf) ** 2))


def make_x(rng, cfg, N, vowels):
    t = np.arange(N, dtype=float)
    acc = np.zeros((4, N))
    events = []
    pos = rng.uniform(-3, 8) if cfg['edge_events'] else rng.uniform(4, 20)
    while pos < N + (3 if cfg['edge_events'] else -6):
        seg_end = pos + rng.uniform(*cfg['seg'])
        while pos < min(seg_end, N + (2 if cfg['edge_events'] else -6)):
            sr = rng.uniform(*cfg['sr'])
            sf = min(sr * rng.uniform(*cfg['sfr']), 3.3)
            a = rng.uniform(*cfg['amp'])
            v = vowels[rng.integers(6)]
            hts = a * v * np.exp(cfg['bandvar'] * rng.standard_normal(4))
            acc += hts[:, None] * _shape(t, pos, sr, sf)[None]
            events.append((pos, sr, sf, *hts))
            pos += rng.uniform(*cfg['gap'])
        pos += rng.uniform(*cfg['pause'])
    x = np.minimum(acc, 1.3)
    return x, events


def make_h(rng, cfg):
    k = np.arange(13, dtype=float)
    h = np.zeros((4, 13))
    for b in range(4):
        L = rng.integers(cfg['lat'][0], cfg['lat'][1] + 1)
        tau = rng.uniform(*cfg['tau'])
        z = np.clip(k - L, 0, None)
        g1 = np.where(k >= L, z * np.exp(-z / tau), 0.0) + np.where(k == L, 0.35, 0.0)
        g1 /= g1.sum()
        tau2 = tau * rng.uniform(1.8, 3.0)
        g2 = np.where(k >= L, z ** 2 * np.exp(-z / tau2), 0.0)
        g2 /= max(g2.sum(), 1e-12)
        hb = g1 - rng.uniform(*cfg['biph']) * g2
        hb *= rng.uniform(*cfg['hgain']) / np.abs(hb).max() * rng.choice([1.0, 1.0, 1.0, -1.0])
        h[b] = hb
    return h


def make_drift(rng, cfg, N):
    t = np.arange(N) / 32.0
    d = np.zeros(N)
    for _ in range(cfg['nd']):
        f = rng.uniform(*cfg['dfreq'])
        d += rng.uniform(0.3, 1.0) * np.sin(2 * np.pi * f * t + rng.uniform(0, 2 * np.pi))
    d += rng.uniform(-0.5, 0.5)
    d = d - d.mean() + rng.uniform(-0.2, 0.2)
    d *= rng.uniform(*cfg['damp']) / np.abs(d).max()
    return np.clip(d, -0.98, 0.98)


def warp(u, d):
    N = u.shape[1]
    s = np.arange(N) - d
    i = np.floor(s).astype(int)
    f = s - i
    up = np.concatenate([np.zeros((u.shape[0], 1)), u, np.zeros((u.shape[0], 2))], axis=1)
    w = (1 - f) * up[:, i + 1] + f * up[:, np.clip(i + 2, 0, N + 2)]
    w[:, 0] = 0
    w[:, -1] = 0
    return w


def conv(h, x):
    N = x.shape[1]
    u = np.zeros_like(x)
    for b in range(4):
        u[b] = np.convolve(x[b], h[b])[:N]
    return u


def ar1(rng, shape, rho):
    e = rng.standard_normal(shape)
    out = np.empty(shape)
    out[..., 0] = e[..., 0]
    s = np.sqrt(1 - rho ** 2)
    for t in range(1, shape[-1]):
        out[..., t] = rho * out[..., t - 1] + s * e[..., t]
    return out


def make_nuisance(rng, cfg, N):
    t = np.arange(N) / 32.0
    n = ar1(rng, (3, N), 0.97) * 0.7
    n[1] += rng.uniform(*cfg['alpha']) * np.sin(2 * np.pi * rng.uniform(8.5, 12) * t + rng.uniform(0, 6.3)) \
        * (1 + 0.5 * np.sin(2 * np.pi * 0.1 * t))
    # blinks on trace 0, muscle bursts on trace 2
    nb = rng.poisson(cfg['blink_rate'] * N)
    for _ in range(nb):
        c = rng.uniform(0, N)
        n[0] += rng.uniform(*cfg['blink_amp']) * np.exp(-0.5 * ((np.arange(N) - c) / rng.uniform(2, 5)) ** 2)
    for _ in range(rng.poisson(0.003 * N)):
        c = int(rng.uniform(0, N - 20))
        L = int(rng.integers(5, 20))
        n[2, c:c + L] += rng.uniform(2, 6) * rng.standard_normal(L)
    return n


def make_record(seed, cfg_over=None, N=N_DEF):
    cfg = dict(BASE)
    if cfg_over:
        cfg.update(cfg_over)
    rng = np.random.default_rng(seed)
    vowels = rng.uniform(0.2, 1.0, (6, 4))
    vowels /= vowels.max(1, keepdims=True)
    x, events = make_x(rng, cfg, N, vowels)
    h = make_h(rng, cfg)
    d = make_drift(rng, cfg, N)
    u = conv(h, x)
    um = np.abs(u).max(1)
    for b in range(4):
        cap = rng.uniform(*cfg['wcap'])
        if um[b] > cap:
            h[b] *= cap / um[b]
    u = conv(h, x)
    w = warp(u, d)
    gs = rng.uniform(*cfg['gscale'], 4)
    G = rng.standard_normal((28, 4)) * gs
    H = rng.standard_normal((28, 4)) * gs * rng.uniform(*cfg['hrel'], 4)
    B = rng.standard_normal((28, 3)) * rng.uniform(*cfg['bscale'], 3)
    sigma = rng.uniform(*cfg['sig'], 28)
    nu = make_nuisance(rng, cfg, N)
    true_sig = sigma * rng.uniform(*cfg['sigmis'], 28)
    err = ar1(rng, (28, N), rng.uniform(*cfg['rho'])) * true_sig[:, None]
    for _ in range(cfg['badcontact']):
        c = int(rng.integers(28)); a = int(rng.uniform(0, N * 0.6)); L = int(rng.uniform(N * 0.1, N * 0.4))
        err[c, a:a + L] *= rng.uniform(6, 15)
    for _ in range(rng.poisson(cfg['art_rate'] * N)):
        c = int(rng.integers(28)); a = int(rng.uniform(0, N)); L = int(rng.integers(*cfg['art_len']))
        kind = rng.integers(3)
        amp = rng.uniform(*cfg['art_amp']) * sigma[c] * rng.choice([-1, 1])
        seg = np.arange(min(L, N - a))
        if kind == 0:
            err[c, a:a + L] += amp
        elif kind == 1:
            err[c, a:a + L] += amp * np.exp(-seg / max(L / 3, 1))
        else:
            err[c, a:a + L] += amp * 0.5 * rng.standard_normal(len(seg))
    eeg = np.einsum('ctb,bt->ct', G[:, None, :] + d[None, :, None] * H[:, None, :], w) + B @ nu + err
    valid = np.ones((28, N), bool)
    for _ in range(rng.poisson(cfg['miss'] * 28 * N / np.mean(cfg['missburst']))):
        c = int(rng.integers(28)); a = int(rng.uniform(0, N)); L = int(rng.integers(*cfg['missburst']))
        valid[c, a:a + L] = False
    for c in rng.choice(28, cfg['dead'], replace=False) if cfg['dead'] else []:
        valid[c] = False
    eeg = np.where(valid, eeg, 0.0)
    noise = rng.standard_normal((N // 8, 32))
    p = dict(eeg=eeg, valid=valid, G=G, H=H, B=B, sigma=sigma, h=h, vowels=vowels, noise=noise)
    truth = dict(x=x, d=d, w=w, events=events)
    return p, truth
