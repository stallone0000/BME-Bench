"""Independent B-mode phantom of one open myocardial wall over one cardiac cycle.

Everything is generated deterministically from integer seeds.  The image model is
a coherent point-scatterer simulation with an analytic complex point spread
function, evaluated at integer pixel centres (x right, y down), followed by
envelope detection, electronic noise, gain and log compression to 8 bit.
"""
import numpy as np

H = W = 128
N = 31
SEED = 732911

# ---------------------------------------------------------------------------
# Regime table.  Every knob is a range (lo, hi) or a scalar.
# ---------------------------------------------------------------------------
BASE = dict(
    noise=(0.05, 0.08),        # electronic noise std relative to tissue speckle
    gamma=(0.965, 0.98),       # per-frame complex correlation of tissue scatterers
    drift_px=(0.5, 2.0),       # probe translation over the cycle
    drift_deg=(0.0, 1.5),      # probe rotation over the cycle
    wobble_px=0.0,             # sinusoidal probe jitter amplitude
    eps_mean=(0.14, 0.19),     # mean local longitudinal shortening at end systole
    eps_var=0.035,             # spatial variation amplitude of shortening
    hypo=0,                    # number of hypokinetic patches
    hyper=0,                   # number of hyperkinetic patches
    delay=(0.0, 0.03),         # regional activation delay spread (fraction of cycle)
    tes=(0.34, 0.42),          # end-systole time (fraction of cycle)
    wall=(7.0, 9.0),           # end-diastolic wall thickness (px)
    a=(23.0, 28.0),            # half width of midwall (px)
    b=(62.0, 70.0),            # apex to base length of midwall (px)
    dropouts=(),               # tuple of attenuation factors of whole-frame dropouts
    shadow=0.0,                # 0 = none, else residual transmission in shadow
    clutter=0.12,              # stationary near-field clutter amplitude
    reverb=0.0,                # horizontal reverberation band amplitude
    gain_db=0.6,               # amplitude of slow gain variation (dB)
    bright=0.0,                # myocardial brightness change at end systole
    dr=(48.0, 52.0),           # displayed dynamic range (dB)
    psf_lat=(1.35, 1.6),       # lateral PSF sigma (px)
    psf_ax=(0.65, 0.8),        # axial PSF sigma (px)
    edge=False,                # anatomy pushed toward the lateral image border
    lateral=(0.5, 1.5),        # whole-heart lateral sway at end systole (px)
)

REGIMES = [
    ("R01_reference", dict()),
    ("R02_low_snr", dict(noise=(0.22, 0.28), dr=(40.0, 44.0))),
    ("R03_speckle_turnover", dict(gamma=(0.88, 0.91))),
    ("R04_probe_drift", dict(drift_px=(6.0, 9.0), drift_deg=(4.0, 6.5), wobble_px=0.6)),
    ("R05_signal_dropout", dict(dropouts=(0.04, 0.06, 0.3))),
    ("R06_rib_shadow", dict(shadow=0.22, noise=(0.08, 0.11))),
    ("R07_apical_clutter", dict(clutter=1.1, reverb=0.5)),
    ("R08_regional_dysfunction", dict(hypo=1, hyper=1, delay=(0.05, 0.09), eps_var=0.05)),
    ("R09_hyperdynamic", dict(eps_mean=(0.21, 0.24), tes=(0.29, 0.33), lateral=(1.5, 2.5))),
    ("R10_gain_contrast", dict(gain_db=4.5, bright=0.35, dr=(42.0, 56.0))),
    ("R11_anatomy_extremes", dict(edge=True, wall=(5.5, 11.0), a=(18.0, 30.0), b=(52.0, 74.0))),
    ("R12_combined", dict(noise=(0.12, 0.16), gamma=(0.93, 0.95), drift_px=(3.0, 5.0),
                          drift_deg=(2.0, 4.0), dropouts=(0.08,), clutter=0.5, shadow=0.45,
                          hypo=1, delay=(0.03, 0.06), gain_db=2.0)),
]
CLIPS_PER_REGIME = 4


def _u(rng, v):
    if isinstance(v, tuple):
        return float(rng.uniform(v[0], v[1]))
    return float(v)


def systole(tau, tes):
    """Contraction fraction: 0 at end diastole (tau=0,1), 1 at end systole."""
    tau = np.asarray(tau, float)
    f = np.zeros_like(tau)
    te = min(tes + 0.24, 0.82)
    plateau = 0.16
    ta = 0.84
    a = (tau > 0) & (tau <= tes)
    f[a] = np.sin(0.5 * np.pi * tau[a] / tes) ** 2
    b = (tau > tes) & (tau <= te)
    f[b] = plateau + (1 - plateau) * np.cos(0.5 * np.pi * (tau[b] - tes) / (te - tes)) ** 2
    c = (tau > te) & (tau <= ta)
    f[c] = plateau
    d = (tau > ta) & (tau < 1)
    f[d] = plateau * np.cos(0.5 * np.pi * (tau[d] - ta) / (1 - ta)) ** 2
    return f


class Heart:
    """Kinematic wall model in the heart frame (before probe pose)."""

    def __init__(self, rng, p, T):
        self.T = T
        self.a0 = _u(rng, p["a"])
        self.b0 = _u(rng, p["b"])
        self.w0 = _u(rng, p["wall"])
        self.tes = _u(rng, p["tes"])
        self.ka = rng.uniform(0.08, 0.14)      # radial shortening of half-width
        self.kb = rng.uniform(0.03, 0.07)      # long-axis shortening of curve
        self.kth = rng.uniform(1.4, 2.2)       # thickening per unit shortening
        self.alpha_m = rng.uniform(0.44, 0.49) * np.pi
        self.lat = _u(rng, p["lateral"]) * rng.choice([-1.0, 1.0])
        self.psi = np.deg2rad(rng.uniform(-2.0, 2.0))
        # regional shortening on s in [-0.3, 1.3]
        self.sg = np.linspace(-0.3, 1.3, 1601)
        sg = self.sg
        eps = np.full_like(sg, _u(rng, p["eps_mean"]))
        for k in range(1, 4):
            eps += p["eps_var"] / k * np.sin(np.pi * k * sg + rng.uniform(0, 2 * np.pi)) * rng.uniform(0.5, 1.0)
        for _ in range(int(p["hypo"])):
            c0, wd = rng.uniform(0.15, 0.85), rng.uniform(0.09, 0.13)
            depth = rng.uniform(0.75, 0.95)
            eps -= depth * (eps - 0.01) * np.exp(-0.5 * ((sg - c0) / wd) ** 2)
        for _ in range(int(p["hyper"])):
            c0, wd = rng.uniform(0.1, 0.9), rng.uniform(0.07, 0.1)
            eps += rng.uniform(0.06, 0.09) * np.exp(-0.5 * ((sg - c0) / wd) ** 2)
        self.eps = np.clip(eps, -0.02, 0.30)
        dsp = _u(rng, p["delay"])
        ph = rng.uniform(0, 2 * np.pi)
        self.delay = dsp * 0.5 * (1 + np.sin(np.pi * sg * rng.uniform(0.6, 1.4) + ph))
        self.bright_phase = rng.uniform(0, 2 * np.pi)
        # dense curve parameter
        self.al = np.linspace(-0.62 * np.pi, 0.62 * np.pi, 2481)
        self._ed = self._curve(self.a0, self.b0)
        A0 = self._arc(self._ed)
        # material arc coordinate at end diastole
        s_al = (self.al / self.alpha_m + 1) / 2
        self.sig0 = np.interp(sg, s_al, A0)

    def _curve(self, a, b):
        return np.stack([a * np.sin(self.al), b * (1 - np.cos(self.al))], -1)

    def _arc(self, c):
        d = np.r_[0, np.cumsum(np.linalg.norm(np.diff(c, axis=0), axis=1))]
        return d - np.interp(0.0, self.al, d)

    def contraction(self, t):
        tau = t / (self.T - 1)
        return systole(tau - self.delay, self.tes)       # on sg grid

    def global_c(self, t):
        return float(systole(np.array([t / (self.T - 1)]), self.tes)[0])

    def frame(self, t):
        """Return functions describing the wall at time t on the dense s grid."""
        c = self.contraction(t)
        cg = self.global_c(t)
        a = self.a0 * (1 - self.ka * cg)
        b = self.b0 * (1 - self.kb * cg)
        cur = self._curve(a, b)
        A = self._arc(cur)
        stretch = 1 - self.eps * c
        ds0 = np.gradient(self.sig0)
        sig = np.cumsum(stretch * ds0)
        sig -= np.interp(0.5, self.sg, sig)
        x = np.interp(sig, A, cur[:, 0])
        y = np.interp(sig, A, cur[:, 1])
        tx = np.gradient(x)
        ty = np.gradient(y)
        nn = np.hypot(tx, ty)
        # outward normal: for apex at top and s increasing left->right, outward is (ty,-tx)/|t|
        nx, ny = ty / nn, -tx / nn
        w = self.w0 * (1 + self.kth * self.eps * c)
        # heart sway: rotation about apex and lateral translation
        ang = self.psi * cg
        ca, sa = np.cos(ang), np.sin(ang)
        xr = ca * x - sa * y + self.lat * cg
        yr = sa * x + ca * y
        nxr = ca * nx - sa * ny
        nyr = sa * nx + ca * ny
        return dict(x=xr, y=yr, nx=nxr, ny=nyr, w=w, c=c, cg=cg)

    def place(self, fr, s, h, couple=None):
        """Positions of material points (s, ED normal offset h px) in frame fr."""
        sg = self.sg
        x = np.interp(s, sg, fr["x"])
        y = np.interp(s, sg, fr["y"])
        nx = np.interp(s, sg, fr["nx"])
        ny = np.interp(s, sg, fr["ny"])
        w = np.interp(s, sg, fr["w"])
        half0 = self.w0 / 2
        inside = np.abs(h) <= half0
        off = np.where(inside, h * w / self.w0, np.sign(h) * (w / 2 + np.abs(h) - half0))
        return np.stack([x + off * nx, y + off * ny], -1)


def _probe_pose(rng, p, T, heart, edge):
    """Rigid pose per frame mapping heart-frame to image coordinates."""
    ed = heart.frame(0)
    xs, ys = ed["x"], ed["y"]
    for _ in range(200):
        th0 = np.deg2rad(rng.uniform(-12, 12))
        if edge:
            cx = rng.choice([-1, 1]) * rng.uniform(22, 30) + 64
        else:
            cx = rng.uniform(56, 72)
        top = rng.uniform(16, 26)
        dpx = _u(rng, p["drift_px"])
        ddir = rng.uniform(0, 2 * np.pi)
        ddeg = np.deg2rad(_u(rng, p["drift_deg"])) * rng.choice([-1, 1])
        wob = p["wobble_px"]
        wph = rng.uniform(0, 2 * np.pi, 2)
        wfr = rng.uniform(1.5, 2.5)
        poses = []
        ok = True
        for t in range(T):
            tau = t / (T - 1)
            th = th0 + ddeg * tau
            tr = np.array([cx, top]) + dpx * tau * np.array([np.cos(ddir), np.sin(ddir)])
            tr = tr + wob * np.array([np.sin(2 * np.pi * wfr * tau + wph[0]), np.sin(2 * np.pi * wfr * tau + wph[1])])
            poses.append((th, tr))
        # validity of the tracked midwall incl. margin
        for (th, tr) in poses[:: max(1, T // 6)] + [poses[-1]]:
            c, s = np.cos(th), np.sin(th)
            sel = (heart.sg >= -0.02) & (heart.sg <= 1.02)
            X = c * xs[sel] - s * ys[sel] + tr[0]
            Y = s * xs[sel] + c * ys[sel] + tr[1]
            if X.min() < 6 or X.max() > W - 7 or Y.min() < 6 or Y.max() > H - 7:
                ok = False
                break
        if ok:
            return poses
    raise RuntimeError("no valid pose")


def _apply(pose, pts):
    th, tr = pose
    c, s = np.cos(th), np.sin(th)
    return np.stack([c * pts[..., 0] - s * pts[..., 1] + tr[0], s * pts[..., 0] + c * pts[..., 1] + tr[1]], -1)


def _inverse(pose, pts):
    th, tr = pose
    c, s = np.cos(th), np.sin(th)
    q = pts - tr
    return np.stack([c * q[..., 0] + s * q[..., 1], -s * q[..., 0] + c * q[..., 1]], -1)


_OX, _OY = np.meshgrid(np.arange(-5, 6), np.arange(-4, 5), indexing="xy")
_OX = _OX.ravel()
_OY = _OY.ravel()


def render(pts, amp, sx, sy, kc):
    """Coherent sum of analytic PSFs centred at sub-pixel scatterer positions."""
    xi = np.rint(pts[:, 0]).astype(np.int64)
    yi = np.rint(pts[:, 1]).astype(np.int64)
    px = xi[:, None] + _OX[None]
    py = yi[:, None] + _OY[None]
    dx = px - pts[:, 0:1]
    dy = py - pts[:, 1:2]
    env = np.exp(-0.5 * (dx / sx) ** 2 - 0.5 * (dy / sy) ** 2)
    val = amp[:, None] * env * np.exp(1j * kc * dy)
    m = (px >= 0) & (px < W) & (py >= 0) & (py < H)
    idx = (py * W + px)[m]
    v = val[m]
    re = np.bincount(idx, weights=v.real, minlength=H * W)
    im = np.bincount(idx, weights=v.imag, minlength=H * W)
    return (re + 1j * im).reshape(H, W)


def _cgauss(rng, n):
    return (rng.standard_normal(n) + 1j * rng.standard_normal(n)) / np.sqrt(2)


def make_clip(regime_index, clip_index):
    name, over = REGIMES[regime_index]
    p = dict(BASE)
    p.update(over)
    rng = np.random.default_rng(np.random.SeedSequence([SEED, regime_index, clip_index]))
    T = int(rng.integers(24, 29))
    heart = Heart(rng, p, T)
    poses = _probe_pose(rng, p, T, heart, p["edge"])
    frames = [heart.frame(t) for t in range(T)]

    # --- ground truth material midwall points
    s_track = np.linspace(0.0, 1.0, N)
    Y = np.stack([_apply(poses[t], heart.place(frames[t], s_track, np.zeros(N))) for t in range(T)])

    # --- query frame placement (cycles through ED, systole, ES, diastole, end)
    tes_f = heart.tes * (T - 1)
    opts = [0, int(rng.integers(2, max(3, int(tes_f) - 1))), int(round(tes_f)),
            int(rng.integers(int(tes_f) + 2, T - 2)), T - 1]
    q = int(opts[(clip_index + regime_index) % len(opts)])

    # --- scatterers
    sx = _u(rng, p["psf_lat"])
    sy = _u(rng, p["psf_ax"])
    kc = 2 * np.pi / rng.uniform(2.4, 3.0)
    L = heart.sig0[np.searchsorted(heart.sg, 1.12)] - heart.sig0[np.searchsorted(heart.sg, -0.12)]
    half = heart.w0 / 2
    # myocardium
    n_m = int(1.6 * L * heart.w0)
    sig_m = rng.uniform(heart.sig0[np.searchsorted(heart.sg, -0.12)], heart.sig0[np.searchsorted(heart.sg, 1.12)], n_m)
    s_m = np.interp(sig_m, heart.sig0, heart.sg)
    h_m = rng.uniform(-half, half, n_m)
    a_m = (1.0 + 0.35 * np.sin(2 * np.pi * s_m * 1.7 + rng.uniform(0, 6.3))) * np.where(rng.random(n_m) < 0.04, 3.0, 1.0)
    # pericardium (bright) and endocardial rim
    n_p = int(1.6 * L * 2.4)
    sig_p = rng.uniform(sig_m.min(), sig_m.max(), n_p)
    s_p = np.interp(sig_p, heart.sig0, heart.sg)
    h_p = half + rng.uniform(0.2, 2.6, n_p)
    a_p = np.full(n_p, rng.uniform(1.6, 2.2))
    # background over the image: blood inside, coupled tissue outside
    n_b = 9000
    bx = rng.uniform(-4, W + 4, n_b)
    by = rng.uniform(-4, H + 4, n_b)
    hb = _inverse(poses[0], np.stack([bx, by], -1))
    ed = frames[0]
    sel = (heart.sg > -0.3) & (heart.sg < 1.3)
    cx, cy = ed["x"][sel], ed["y"][sel]
    # nearest dense curve sample (chunked)
    near = np.empty(n_b, np.int64)
    for i in range(0, n_b, 1500):
        d2 = (hb[i:i + 1500, 0:1] - cx[None]) ** 2 + (hb[i:i + 1500, 1:2] - cy[None]) ** 2
        near[i:i + 1500] = np.argmin(d2, 1)
    s_b = heart.sg[sel][near]
    vx = hb[:, 0] - cx[near]
    vy = hb[:, 1] - cy[near]
    h_b = vx * ed["nx"][sel][near] + vy * ed["ny"][sel][near]
    keep = np.abs(h_b) > half + (h_b > 0) * 2.8 + 0.6
    s_b, h_b, hb = s_b[keep], h_b[keep], hb[keep]
    blood = h_b < 0
    a_b = np.where(blood, 0.07, 0.55 * (1 + 0.3 * rng.standard_normal(h_b.size)).clip(0.3, 2))
    couple = np.exp(-np.maximum(np.abs(h_b) - half, 0) / 6.0)
    couple[blood] = 0.0
    hb_ed = heart.place(frames[0], s_b, h_b)
    # clutter (probe-fixed, image coordinates)
    apex_img = Y[0, N // 2]
    n_c = 700
    cxl = apex_img[0] + rng.normal(0, 14, n_c)
    cyl = rng.uniform(0, apex_img[1] + 10, n_c)
    a_c = p["clutter"] * (1.2 - cyl / (apex_img[1] + 12)).clip(0.1) * 1.5
    clutter_pts = np.stack([cxl, cyl], -1)
    clutter_amp = a_c * _cgauss(rng, n_c)

    gam = _u(rng, p["gamma"])
    z_m = _cgauss(rng, n_m)
    z_p = _cgauss(rng, n_p)
    z_b = _cgauss(rng, h_b.size)
    noise = _u(rng, p["noise"])
    dr = _u(rng, p["dr"])
    gph = rng.uniform(0, 2 * np.pi)
    # shadow map
    yy, xx = np.mgrid[0:H, 0:W].astype(float)
    shadow = np.ones((H, W))
    if p["shadow"] > 0:
        xs0 = apex_img[0] + rng.choice([-1, 1]) * rng.uniform(14, 22)
        hw = rng.uniform(5, 8)
        band = 1 / (1 + np.exp((np.abs(xx - xs0) - hw) / 1.5))
        shadow = 1 - (1 - p["shadow"]) * band * (1 / (1 + np.exp(-(yy - 12) / 3)))
    reverb = np.zeros((H, W))
    if p["reverb"] > 0:
        y0 = rng.uniform(8, 14)
        for k in range(1, 5):
            reverb += np.exp(-0.5 * ((yy - k * y0) / 1.2) ** 2) / k
        reverb *= p["reverb"]
    rev_z = reverb * _cgauss(rng, H * W).reshape(H, W)
    drop_frames = []
    if p["dropouts"]:
        cand = [t for t in range(2, T - 2) if t != q]
        pick = rng.choice(len(cand), len(p["dropouts"]), replace=False)
        drop_frames = {int(cand[i]): float(k) for i, k in zip(pick, p["dropouts"])}
    else:
        drop_frames = {}

    ref_level = None
    video = np.empty((T, H, W), np.uint8)
    for t in range(T):
        if t > 0:
            z_m = gam * z_m + np.sqrt(1 - gam ** 2) * _cgauss(rng, n_m)
            z_p = gam * z_p + np.sqrt(1 - gam ** 2) * _cgauss(rng, n_p)
            gb = np.where(blood, 0.3, 0.985)
            z_b = gb * z_b + np.sqrt(1 - gb ** 2) * _cgauss(rng, z_b.size)
        fr = frames[t]
        bm = 1 + p["bright"] * fr["cg"]
        pm = _apply(poses[t], heart.place(fr, s_m, h_m))
        pp = _apply(poses[t], heart.place(fr, s_p, h_p))
        hb_t = heart.place(fr, s_b, h_b)
        pb = _apply(poses[t], couple[:, None] * hb_t + (1 - couple[:, None]) * hb_ed)
        pts = np.concatenate([pm, pp, pb, clutter_pts])
        amp = np.concatenate([bm * a_m * z_m, a_p * z_p, a_b * z_b, clutter_amp])
        F = render(pts, amp, sx, sy, kc) * shadow + rev_z
        if ref_level is None:
            ref_level = np.percentile(np.abs(F), 99.0)
        if t in drop_frames:
            F = F * drop_frames[t]
        F = F + noise * _cgauss(rng, H * W).reshape(H, W) * (1 + 0.6 * yy / H)
        gdb = p["gain_db"] * np.sin(2 * np.pi * t / (T - 1) * 1.3 + gph)
        E = np.abs(F) * 10 ** (gdb / 20) / ref_level
        dB = 20 * np.log10(E + 1e-9)
        img = (dB + dr) / dr * 255.0
        video[t] = np.clip(np.rint(img), 0, 255).astype(np.uint8)
    query = Y[q].astype(np.float64).copy()
    meta = dict(regime=name, regime_index=regime_index, clip=clip_index, T=T, q=q,
                drop=sorted(drop_frames))
    return video, query, q, Y.astype(np.float64), meta


def all_specs():
    return [(r, c) for r in range(len(REGIMES)) for c in range(CLIPS_PER_REGIME)]
