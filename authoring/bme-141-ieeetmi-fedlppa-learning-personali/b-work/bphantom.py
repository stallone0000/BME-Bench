"""Independent hidden acquisition-family generator (Role B).

Synthetic registered polar fundus crops following the public acquisition family.
"""
import numpy as np
from scipy.special import ndtr
from scipy.ndimage import gaussian_filter

N_EYES, N_ANG, N_RAD = 8, 96, 64

NOMINAL = dict(
    sig0=(0.9, 1.6), sig1=(1.1, 1.9),
    noise=(0.012, 0.022), tex=(0.010, 0.020), field=(0.10, 0.25),
    gain=(0.75, 1.25), gvar=0.10, att=(0.0, 0.35), att_w=(0.4, 0.9),
    cres_p=0.5, cres_amp=(0.2, 0.5),
    vessels=(4, 8), vdepth=(0.3, 0.9), vleak=(0.15, 0.45), cross=0.20,
    off=0.85, dist=0.55, eps=0.03, coef=0.30, het=0.35, upl=0.10,
    styles=(0, 1, 2), lab_p=(0.6, 1.0), notch_n=(0, 1), notch_d=(0.4, 1.1),
    ecc=2.5, ratio=(0.85, 1.0), wob=0.20,
)


def _cfg(**kw):
    c = dict(NOMINAL)
    c.update(kw)
    return c


REGIMES = [
    ('R01_nominal', _cfg()),
    ('R02_heavy_blur', _cfg(sig0=(1.7, 2.3), sig1=(1.9, 2.6))),
    ('R03_low_snr', _cfg(noise=(0.026, 0.036), tex=(0.018, 0.028))),
    ('R04_crescent', _cfg(cres_p=1.0, cres_amp=(0.5, 0.9))),
    ('R05_vascular_crosstalk', _cfg(vessels=(10, 16), vdepth=(0.6, 1.4), vleak=(0.5, 0.9), cross=0.35)),
    ('R06_sector_attenuation', _cfg(att=(0.45, 0.65), att_w=(0.6, 1.2), gain=(0.6, 0.9))),
    ('R07_registration_distortion', _cfg(dist=0.95, off=0.55)),
    ('R08_checkpoint_drift', _cfg(coef=0.55, het=0.6, off=0.75, dist=0.45)),
    ('R09_sparse_points', _cfg(styles=(0,), lab_p=(0.3, 0.7))),
    ('R10_dense_support', _cfg(styles=(1, 2), lab_p=(0.9, 1.0))),
    ('R11_cup_notches', _cfg(notch_n=(1, 3), notch_d=(0.6, 1.5))),
    ('R12_eccentric_fields', _cfg(ecc=4.5, ratio=(0.75, 0.9), field=(0.3, 0.6), gvar=0.2, wob=0.3)),
]


def _angdist(t, c):
    return np.angle(np.exp(1j * (t - c)))


def ellipse_radius(theta, cx, cy, a, b, psi):
    ux, uy = np.cos(theta), np.sin(theta)
    cp, sp = np.cos(psi), np.sin(psi)
    u1 = cp * ux + sp * uy
    u2 = -sp * ux + cp * uy
    c1 = cp * cx + sp * cy
    c2 = -sp * cx + cp * cy
    qa = (u1 / a) ** 2 + (u2 / b) ** 2
    qb = -2.0 * (u1 * c1 / a ** 2 + u2 * c2 / b ** 2)
    qc = (c1 / a) ** 2 + (c2 / b) ** 2 - 1.0
    return (-qb + np.sqrt(qb ** 2 - 4 * qa * qc)) / (2 * qa)


def _u(rng, lo_hi):
    return rng.uniform(*lo_hi)


def truth(rng, cfg, A, R):
    th = np.arange(A) * 2 * np.pi / A
    while True:
        scale = R / 64.0
        a0 = rng.uniform(20, 28) * scale
        b0 = a0 * _u(rng, cfg['ratio'])
        ang = rng.uniform(0, 2 * np.pi)
        rad = rng.uniform(0, cfg['ecc']) * scale
        cx, cy = rad * np.cos(ang), rad * np.sin(ang)
        disc = ellipse_radius(th, cx, cy, a0, b0, rng.uniform(0, np.pi))
        for m in (3, 4, 5):
            disc += cfg['wob'] * rng.normal() / m * np.cos(m * th - rng.uniform(0, 2 * np.pi))
        k = rng.uniform(*cfg.get('cupk', (0.38, 0.62)))
        a1 = a0 * k
        b1 = a1 * rng.uniform(0.85, 1.0)
        co = cfg.get('cupoff', 1.2)
        cup = ellipse_radius(th, cx + rng.uniform(-co, co) * scale, cy + rng.uniform(-co, co) * scale,
                             a1, b1, rng.uniform(0, np.pi))
        for m in (3, 4):
            cup += 0.5 * cfg['wob'] * rng.normal() / m * np.cos(m * th - rng.uniform(0, 2 * np.pi))
        notch = np.zeros(A)
        for _ in range(rng.integers(cfg['notch_n'][0], cfg['notch_n'][1] + 1)):
            c = rng.uniform(0, 2 * np.pi)
            wdt = rng.uniform(1.5, 3.0) * 2 * np.pi / A
            notch += _u(rng, cfg['notch_d']) * np.exp(-0.5 * (_angdist(th, c) / wdt) ** 2)
        if (np.min(disc - cup - notch) >= cfg.get('rim', 3.0) and np.max(disc) <= R - 12 and np.min(cup) >= 3.0):
            return np.stack([disc, cup + notch], -1), np.stack([disc, cup], -1)


def make_image(rng, cfg, T, mixing, sigma, R):
    n, A, _ = T.shape
    th = np.arange(A) * 2 * np.pi / A
    r = np.arange(R) + 0.5
    rn = r / R
    lat = np.zeros((n, A, R, 3))
    lat[..., 0] = ndtr((T[..., 0, None] - r) / sigma[0])
    lat[..., 1] = ndtr((T[..., 1, None] - r) / sigma[1])
    for e in range(n):
        if rng.uniform() < cfg['cres_p']:
            c = rng.uniform(0, 2 * np.pi)
            wd = rng.uniform(0.6, 1.2)
            prof = _u(rng, cfg['cres_amp']) * np.exp(-0.5 * (_angdist(th, c) / wd) ** 2)
            mu = 4.0 + rng.uniform(-0.25, 0.25)
            sd = 2.0 * rng.uniform(0.92, 1.08)
            lat[e, ..., 0] += prof[:, None] * np.exp(-0.5 * ((r - T[e, :, 0, None] - mu) / sd) ** 2)
        ves = np.zeros((A, R))
        for _ in range(rng.integers(cfg['vessels'][0], cfg['vessels'][1] + 1)):
            t0 = rng.uniform(0, 2 * np.pi)
            curv = rng.normal(0, 0.5)
            wig = rng.normal(0, 0.05)
            path = t0 + curv * rn ** 2 + wig * np.sin(6 * rn + rng.uniform(0, 6))
            width = rng.uniform(0.7, 1.6)
            depth = _u(rng, cfg['vdepth'])
            arc = _angdist(th[:, None], path[None]) * np.maximum(r, 3.0)[None]
            start = rng.uniform(1.0, 6.0)
            ves -= depth * np.exp(-0.5 * (arc / width) ** 2) * (r > start)[None]
        lat[e, ..., 2] = ves
        g0 = _u(rng, cfg['gain'])
        smooth = (rng.normal() * np.cos(th - rng.uniform(0, 6))[:, None] * rn[None]
                  + rng.normal() * np.cos(2 * th - rng.uniform(0, 6))[:, None] * rn[None] ** 2
                  + rng.normal() * (rn[None] - 0.5) ** 2 + rng.normal() * 0.5 * rn[None])
        att = 1.0 - _u(rng, cfg['att']) * np.exp(-0.5 * (_angdist(th, rng.uniform(0, 6.3)) / _u(rng, cfg['att_w'])) ** 2)
        gain = g0 * np.exp(cfg['gvar'] * smooth) * att[:, None]
        lat[e] *= gain[..., None]
        for ch in range(3):
            fa = _u(rng, cfg['field'])
            cc = rng.normal(size=6)
            field = fa * (cc[0] + cc[1] * rn[None] + cc[2] * rn[None] ** 2
                          + cc[3] * np.cos(th)[:, None] + cc[4] * np.sin(th)[:, None]
                          + cc[5] * rn[None] * np.cos(th - rng.uniform(0, 6))[:, None])
            tex = gaussian_filter(rng.normal(size=(A, R)), sigma=(1.0, 1.5), mode=('wrap', 'reflect'))
            tex /= tex.std() + 1e-12
            lat[e, ..., ch] += field + _u(rng, cfg['tex']) * tex
    img = np.einsum('ck,nark->narc', mixing, lat)
    img += _u(rng, cfg['noise']) * rng.normal(size=img.shape)
    return img


def make_mixing(rng, cfg):
    while True:
        M = np.eye(3) + rng.uniform(-cfg['cross'], cfg['cross'], size=(3, 3))
        M[:, 2] = rng.uniform(*cfg['vleak'], size=3) * rng.choice([-1, 1], size=3)
        M[2, 2] = rng.uniform(0.8, 1.2)
        M = M * rng.uniform(0.7, 1.3, size=(3, 1))
        if np.linalg.cond(M) < 8.0:
            return M


def make_labels(rng, cfg, T, style, R):
    n, A, _ = T.shape
    r = np.arange(R) + 0.5
    lab = np.full((n, A, 2, R), -1, dtype=np.int8)
    p_lab = _u(rng, cfg['lab_p'])
    for e in range(n):
        if rng.uniform() > p_lab:
            continue
        for j in range(2):
            t = T[e, :, j]
            if style == 0:
                for _ in range(rng.integers(2, 9)):
                    a = rng.integers(A)
                    q = int(np.floor(t[a] + rng.uniform(-6, 6)))
                    if 0 <= q < R:
                        if r[q] <= t[a] - 0.05:
                            lab[e, a, j, q] = 1
                        elif r[q] >= t[a] + 0.05:
                            lab[e, a, j, q] = 0
            elif style == 1:
                for _ in range(rng.integers(1, 4)):
                    a0 = rng.integers(A)
                    if rng.uniform() < 0.5:
                        m = rng.uniform(0.05, 2.0)
                        if rng.uniform() < 0.5:
                            sel = (r <= t[a0] - m) & (r >= t[a0] - m - rng.uniform(2, 8))
                            lab[e, a0, j, sel] = 1
                        else:
                            sel = (r >= t[a0] + m) & (r <= t[a0] + m + rng.uniform(2, 8))
                            lab[e, a0, j, sel] = 0
                    else:
                        ln = rng.integers(3, 12)
                        aa = (a0 + np.arange(ln)) % A
                        off = rng.uniform(0.6, 3.0) * rng.choice([-1, 1])
                        q = int(np.floor(np.mean(t[aa]) + off))
                        q = min(max(q, 0), R - 1)
                        for a in aa:
                            if r[q] <= t[a] - 0.05:
                                lab[e, a, j, q] = 1
                            elif r[q] >= t[a] + 0.05:
                                lab[e, a, j, q] = 0
            else:
                mf = rng.uniform(0.5, 2.5)
                span = rng.integers(A // 2, A + 1)
                aa = (rng.integers(A) + np.arange(span)) % A
                for a in aa:
                    lab[e, a, j, r <= t[a] - mf] = 1
                span = rng.integers(A // 4, A // 2)
                aa = (rng.integers(A) + np.arange(span)) % A
                mo = rng.uniform(0.8, 3.0)
                for a in aa:
                    lab[e, a, j, (r >= t[a] + mo) & (r <= t[a] + mo + 5)] = 0
    if not (lab >= 0).any():
        e, a = rng.integers(n), rng.integers(A)
        q = int(np.floor(T[e, a, 1] - 1.0))
        lab[e, a, 1, q] = 1
    return lab


def make_federation(seed, cfg, features, broadcast, n_sites=5, N=N_EYES, A=N_ANG, R=N_RAD):
    """Return list of (case, T) for every site of one federation."""
    rng = np.random.default_rng(seed)
    pa, pr = A // 4, R // 8
    common = rng.normal(size=(pa, pr))
    protos = rng.normal(size=(2, pa, pr))
    cl = rng.integers(0, 2, size=n_sites)
    bank = protos[cl] + 0.6 * rng.normal(size=(n_sites, pa, pr))
    scale = np.array([1.0] + [0.6] * 4 + [0.4] * 8)
    c_pop = rng.normal(size=(2, 13)) * scale
    shift = rng.normal(size=(2, 2, 13)) * scale * cfg['het']
    c_site = c_pop[None] + shift[cl] + 0.5 * cfg['het'] * rng.normal(size=(n_sites, 2, 13)) * scale
    upload = c_site + cfg['upl'] * rng.normal(size=c_site.shape) * scale
    counts = rng.integers(20, 200, size=n_sites).astype(float)
    styles = np.array([rng.choice(cfg['styles']) for _ in range(n_sites)])
    out = []
    for s in range(n_sites):
        remote = broadcast(common, bank, upload, counts, s)
        local = c_site[s][None] + cfg['coef'] * rng.normal(size=(2, 2, 13)) * scale
        mixing = make_mixing(rng, cfg)
        sigma = np.array([_u(rng, cfg['sig0']), _u(rng, cfg['sig1'])])
        Ts, Tsm = [], []
        for e in range(N):
            t, ts = truth(rng, cfg, A, R)
            Ts.append(t)
            Tsm.append(ts)
        T = np.stack(Ts)
        Tsm = np.stack(Tsm)
        image = make_image(rng, cfg, T, mixing, sigma, R)
        labels = make_labels(rng, cfg, T, int(styles[s]), R)
        x = features(image, common, bank[s], int(styles[s]))
        th = np.arange(A) * 2 * np.pi / A
        off = cfg['off'] * rng.normal(size=(N, 1, 2))
        dc = cfg['dist'] * rng.normal(size=(N, 4)) / np.sqrt(2)
        dist = (dc[:, 0, None] * np.sin(th) + dc[:, 1, None] * np.cos(th)
                + dc[:, 2, None] * np.sin(2 * th) + dc[:, 3, None] * np.cos(2 * th))
        eps = cfg['eps'] * rng.normal(size=(N, A, 2))
        base = Tsm - np.einsum('jk,nak->naj', c_site[s], x) + off + dist[..., None] + eps
        case = dict(image=image, mixing=mixing, sigma=sigma, labels=labels, x=np.ascontiguousarray(x),
                    base=base, local=local, remote=np.asarray(remote, dtype=np.float64))
        out.append((case, T))
    return out


def _one_site(seed, cfg, features, broadcast, N=N_EYES, A=N_ANG, R=N_RAD, site=0):
    return make_federation(seed, cfg, features, broadcast, N=N, A=A, R=R)[site]


def boundary_small(seed, features, broadcast):
    """Interface-sized batch (N=1, A=16, R=32) with degenerate endpoints on some entries."""
    case, T = _one_site(seed, _cfg(cres_p=0.0, vessels=(1, 3)), features, broadcast, N=1, A=16, R=32, site=1)
    case['remote'][:, :, 5:9] = case['local'][:, :, 5:9]
    return case


def boundary_single_observation(seed, features, broadcast):
    rng = np.random.default_rng(seed)
    case, T = _one_site(seed, _cfg(styles=(1,), lab_p=(1.0, 1.0)), features, broadcast, site=2)
    idx = np.argwhere(case['labels'] >= 0)
    keep = idx[rng.integers(len(idx))]
    lab = np.full_like(case['labels'], -1)
    lab[tuple(keep)] = case['labels'][tuple(keep)]
    case['labels'] = lab
    return case


def boundary_saturated(seed, features, broadcast):
    """Grossly wrong local head bias with dense support: gates must saturate at the box."""
    rng = np.random.default_rng(seed)
    case, T = _one_site(seed, _cfg(styles=(2,), lab_p=(1.0, 1.0)), features, broadcast, site=3)
    case['local'] = case['local'].copy()
    case['local'][:, :, 0] += rng.choice([-1, 1], size=(2, 2)) * rng.uniform(6, 9, size=(2, 2))
    case['local'][:, :, 1:5] += rng.normal(0, 2.0, size=(2, 2, 4))
    return case


def boundary_tight(seed, features, broadcast):
    """Thin rims and marks placed at the reliability margin: narrow feasible intervals."""
    case, T = _one_site(seed, _cfg(cupk=(0.68, 0.78), cupoff=2.5, rim=2.08, notch_n=(1, 2)), features,
                        broadcast, site=4)
    lab = case['labels'].copy()
    N, A, _, R = lab.shape
    r = np.arange(R) + 0.5
    for n in range(N):
        for j in range(2):
            for a in range(0, A, 2):
                t = T[n, a, j]
                qi = np.nonzero(r <= t - 0.05)[0]
                qo = np.nonzero(r >= t + 0.05)[0]
                if len(qi):
                    lab[n, a, j, qi[-1]] = 1
                if len(qo):
                    lab[n, a, j, qo[0]] = 0
    case['labels'] = lab
    return case
