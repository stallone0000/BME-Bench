"""Multi-physics 3D-elevation TRUS prostate phantom with non-rigid biomechanics."""
import cv2
import numpy as np
from scipy.ndimage import gaussian_filter, map_coordinates
from scipy.spatial import cKDTree
from scipy.special import expit

H, W = 80, 96
Y, X = np.indices((H, W), dtype=float)
X = X - (W - 1) / 2.0
Y = Y - (H - 1) / 2.0

REGIMES = {
    "indentation":       (0,  dict(dx=2.6, dy=1.8, roll=.045, press=.055, bend=1.8,
                                   ind=3.6, slide=1.4, taper=.10, notch=.10,
                                   estep=.42, ring=.04, shadow=.36, clutter=.12, echo=.35,
                                   abrupt=.00, gscale=1.15, ascale=.65, noise=.16, view=0)),
    "sliding_fascia":    (1,  dict(dx=2.8, dy=1.8, roll=.045, press=.050, bend=1.6,
                                   ind=1.5, slide=4.4, taper=.10, notch=.09,
                                   estep=.42, ring=.04, shadow=.36, clutter=.12, echo=.35,
                                   abrupt=.00, gscale=1.10, ascale=.65, noise=.16, view=0)),
    "elevation_sweep":   (2,  dict(dx=2.5, dy=1.7, roll=.045, press=.050, bend=1.5,
                                   ind=1.6, slide=1.5, taper=.21, notch=.13,
                                   estep=.62, ring=.04, shadow=.36, clutter=.12, echo=.35,
                                   abrupt=.00, gscale=1.15, ascale=.65, noise=.16, view=1)),
    "bilobar_notch":     (3,  dict(dx=2.5, dy=1.7, roll=.045, press=.050, bend=1.6,
                                   ind=1.7, slide=1.5, taper=.11, notch=.25,
                                   estep=.44, ring=.04, shadow=.36, clutter=.13, echo=.35,
                                   abrupt=.00, gscale=1.15, ascale=.65, noise=.16, view=0)),
    "ringdown_clutter":  (4,  dict(dx=3.0, dy=2.0, roll=.045, press=.050, bend=1.6,
                                   ind=1.6, slide=1.6, taper=.10, notch=.09,
                                   estep=.44, ring=.14, shadow=.40, clutter=.13, echo=.35,
                                   abrupt=.00, gscale=1.15, ascale=.65, noise=.17, view=1)),
    "deep_shadow":       (5,  dict(dx=2.6, dy=1.8, roll=.045, press=.050, bend=1.6,
                                   ind=1.6, slide=1.5, taper=.10, notch=.10,
                                   estep=.44, ring=.05, shadow=.86, clutter=.13, echo=.34,
                                   abrupt=.00, gscale=1.55, ascale=.70, noise=.17, view=0)),
    "double_echo":       (6,  dict(dx=2.6, dy=1.8, roll=.045, press=.050, bend=1.6,
                                   ind=1.6, slide=1.5, taper=.10, notch=.10,
                                   estep=.44, ring=.05, shadow=.42, clutter=.34, echo=.24,
                                   abrupt=.00, gscale=1.20, ascale=.65, noise=.17, view=1)),
    "abrupt_shift":      (7,  dict(dx=2.6, dy=1.8, roll=.045, press=.050, bend=1.6,
                                   ind=1.6, slide=1.5, taper=.11, notch=.10,
                                   estep=.44, ring=.05, shadow=.44, clutter=.13, echo=.34,
                                   abrupt=1.60, gscale=1.45, ascale=.75, noise=.17, view=0)),
    "flip_asymmetry":    (8,  dict(dx=2.6, dy=1.8, roll=.045, press=.050, bend=1.6,
                                   ind=1.6, slide=1.5, taper=.10, notch=.11,
                                   estep=.44, ring=.05, shadow=.44, clutter=.14, echo=.34,
                                   abrupt=.45, gscale=1.35, ascale=1.55, noise=.18, view=1)),
    "decorrelation":     (9,  dict(dx=2.3, dy=1.5, roll=.045, press=.050, bend=1.5,
                                   ind=1.5, slide=1.5, taper=.12, notch=.10,
                                   estep=.82, ring=.05, shadow=.40, clutter=.12, echo=.33,
                                   abrupt=.00, gscale=1.15, ascale=.65, noise=.18, view=0)),
    "compound_motion":   (10, dict(dx=3.3, dy=2.2, roll=.065, press=.075, bend=2.3,
                                   ind=3.1, slide=3.4, taper=.17, notch=.16,
                                   estep=.58, ring=.07, shadow=.46, clutter=.14, echo=.33,
                                   abrupt=.35, gscale=1.25, ascale=.75, noise=.18, view=1)),
    "compound_artifact": (11, dict(dx=2.8, dy=1.9, roll=.050, press=.060, bend=1.8,
                                   ind=2.0, slide=2.1, taper=.14, notch=.15,
                                   estep=.56, ring=.10, shadow=.76, clutter=.26, echo=.27,
                                   abrupt=1.25, gscale=1.55, ascale=1.15, noise=.18, view=0)),
}

names = tuple(REGIMES.keys())
CASES_PER_REGIME = 8
T_CAL = 12
T_DEP = 10
HIDDEN_SEED = 133522920


def _field(r, shape, sigma):
    raw = r.standard_normal(shape).astype(np.float32)
    if isinstance(sigma, (tuple, list)):
        sy, sx = float(sigma[0]), float(sigma[1])
    else:
        sy = sx = float(sigma)
    f = cv2.GaussianBlur(raw, (0, 0), sigmaX=sx, sigmaY=sy, borderType=cv2.BORDER_REFLECT).astype(np.float64)
    return (f - f.mean()) / max(float(f.std()), 1e-8)


def _acoustic_gate_np(img):
    pad = np.pad(img.astype(np.float32), 8, mode="edge")
    env = cv2.boxFilter(
        pad, ddepth=cv2.CV_32F, ksize=(17, 17), normalize=True, borderType=cv2.BORDER_CONSTANT
    )[8:-8, 8:-8]
    return np.tanh((env - 0.35) / 0.18).astype(np.float64)


def _forward_map(px, py, st):
    tx, ty, c, s, sx, sy, bend, a_ind, a_lat, xp, yp, slx, sly = st
    x1 = (c * (px - tx) + s * (py - ty)) / sx
    y1 = (-s * (px - tx) + c * (py - ty)) / sy - bend * (x1 / 40.0) ** 2

    sx_i, sy_i = 15.0, 12.5
    gx = np.exp(-0.5 * ((x1 - xp) / sx_i) ** 2)
    gy1 = np.exp(-0.5 * ((y1 - yp) / sy_i) ** 2)
    y2 = y1 - a_ind * gx * gy1

    dxp = (x1 - xp) / sx_i
    gy2 = np.exp(-0.5 * ((y2 - yp) / sy_i) ** 2)
    x2 = x1 + a_lat * dxp * np.exp(-0.5 * dxp * dxp) * gy2

    wy = expit((y2 - 17.5) / 3.2) - 0.55 * expit((-y2 - 19.5) / 3.4)
    u = x2 + slx * wy
    wx = expit((np.sqrt(u * u + 4.0) - 24.5) / 3.4)
    v = y2 + sly * wx
    return u, v


def _inverse_map(u, v, st):
    tx, ty, c, s, sx, sy, bend, a_ind, a_lat, xp, yp, slx, sly = st
    wx = expit((np.sqrt(u * u + 4.0) - 24.5) / 3.4)
    y2 = v - sly * wx
    wy = expit((y2 - 17.5) / 3.2) - 0.55 * expit((-y2 - 19.5) / 3.4)
    x2 = u - slx * wy

    sx_i, sy_i = 15.0, 12.5
    gy2 = np.exp(-0.5 * ((y2 - yp) / sy_i) ** 2)
    x1 = x2.copy()
    for _ in range(7):
        dxp = (x1 - xp) / sx_i
        ex = np.exp(-0.5 * dxp * dxp)
        f = x1 + a_lat * dxp * ex * gy2 - x2
        df = 1.0 + (a_lat / sx_i) * (1.0 - dxp * dxp) * ex * gy2
        x1 = x1 - f / df

    gx = np.exp(-0.5 * ((x1 - xp) / sx_i) ** 2)
    y1 = y2.copy()
    for _ in range(7):
        dyp = (y1 - yp) / sy_i
        ey = np.exp(-0.5 * dyp * dyp)
        f = y1 - a_ind * gx * ey - y2
        df = 1.0 + (a_ind / sy_i) * dyp * gx * ey
        y1 = y1 - f / df

    q = (y1 + bend * (x1 / 40.0) ** 2) * sy
    d = x1 * sx
    px = c * d - s * q + tx
    py = s * d + c * q + ty
    return px, py


_PHI_CONTOUR = np.linspace(0.0, 2.0 * np.pi, 480, endpoint=False)
_COS_PHI = np.cos(_PHI_CONTOUR)
_SIN_PHI = np.sin(_PHI_CONTOUR)


def _contour_sdf(u, v, cx, cy, a, b, lobe2, lobe3, lobe5, ph, notch_amp, notch_ang, crescent):
    d_ang = np.arctan2(np.sin(_PHI_CONTOUR - notch_ang), np.cos(_PHI_CONTOUR - notch_ang))
    rad = (
        1.0
        + lobe2 * np.cos(2.0 * _PHI_CONTOUR + ph[0])
        + lobe3 * np.cos(3.0 * _PHI_CONTOUR + ph[1])
        + lobe5 * np.cos(5.0 * _PHI_CONTOUR + ph[2])
        - notch_amp * np.exp(-0.5 * (d_ang / 0.42) ** 2)
    )
    cu = cx + a * rad * _COS_PHI
    cv = cy + b * rad * _SIN_PHI + crescent * (rad * _COS_PHI) ** 2

    v_unbent = v - crescent * ((u - cx) / max(a, 1.0)) ** 2
    U = (u - cx) / a
    V = (v_unbent - cy) / b
    ang = np.arctan2(V, U)
    d_grid = np.arctan2(np.sin(ang - notch_ang), np.cos(ang - notch_ang))
    rad_grid = (
        1.0
        + lobe2 * np.cos(2.0 * ang + ph[0])
        + lobe3 * np.cos(3.0 * ang + ph[1])
        + lobe5 * np.cos(5.0 * ang + ph[2])
        - notch_amp * np.exp(-0.5 * (d_grid / 0.42) ** 2)
    )
    inside = np.hypot(U, V) < rad_grid

    tree = cKDTree(np.column_stack([cu, cv]))
    dist, _ = tree.query(np.column_stack([u.ravel(), v.ravel()]))
    dist = dist.reshape(u.shape)
    return np.where(inside, dist, -dist), ang


def _build_3d_speckle(r, n_slices):
    m_slabs = n_slices + 7
    sh = (128, 144)
    real_slabs = np.stack([_field(r, sh, (0.68, 1.05)) for _ in range(m_slabs)])
    imag_slabs = np.stack([_field(r, sh, (0.68, 1.05)) for _ in range(m_slabs)])
    grain_slabs = np.stack([_field(r, sh, 4.8) for _ in range(m_slabs)])
    centers = np.arange(m_slabs, dtype=float) - 3.0
    return real_slabs, imag_slabs, grain_slabs, centers


def _slice_3d(slabs, centers, w_pos, sigma_w=1.0):
    wt = np.exp(-0.5 * ((w_pos - centers) / sigma_w) ** 2)
    wt = wt / np.sqrt(np.sum(wt * wt))
    return np.tensordot(wt, slabs, axes=(0, 0))


def sweep(r, p, beta_base, beta_gate, beta_asym, rotation, n):
    a0, b0 = (25.0, 17.5) if p["view"] == 0 else (20.5, 21.0)
    a0 *= r.uniform(0.92, 1.08)
    b0 *= r.uniform(0.92, 1.08)
    cx0, cy0 = r.uniform(-2.5, 2.5, 2)
    ph = r.uniform(0.0, 2.0 * np.pi, 14)
    speeds = r.uniform(0.50, 1.05, 7)
    lobe2 = r.uniform(0.02, 0.055)
    lobe3 = r.uniform(0.03, 0.065)
    lobe5 = r.uniform(0.015, 0.035)
    notch_ang = (
        np.pi / 2.0 + r.uniform(-0.35, 0.35)
        if r.random() < 0.7
        else -np.pi / 2.0 + r.uniform(-0.35, 0.35)
    )
    taper_dir = 1.0 if r.random() < 0.5 else -1.0
    crescent0 = r.uniform(-1.6, 1.6) * (1.4 if p["notch"] > 0.18 else 0.7)

    ring_waves = np.cos(0.42 * Y + ph[10]) * np.exp(-0.5 * ((Y - 24.0) / 14.0) ** 2)
    ring_tex = 0.55 * _field(r, (H, W), (1.3, 4.2)) + 0.45 * ring_waves
    ring_env = 0.35 + 0.65 * expit((Y - 6.0) / 9.0)
    ring_pat = p["ring"] * ring_env * np.clip(ring_tex, -0.5, 1.8)

    w_steps = p["estep"] * r.uniform(0.75, 1.25, n - 1)
    w_pos = np.concatenate([[0.0], np.cumsum(w_steps)])
    n_slabs = int(np.ceil(w_pos[-1])) + 2
    real_slabs, imag_slabs, grain_slabs, centers = _build_3d_speckle(r, n_slabs)

    t_shift = int(r.integers(max(3, n // 3), max(4, (2 * n) // 3 + 1)))
    shift_sign = 1.0 if r.random() < 0.5 else -1.0
    shift_spatial = _field(r, (H, W), 9.0)

    asym_spatial = [
        _field(r, (H, W), 8.0) * np.tanh(X / 20.0),
        _field(r, (H, W), 6.0) * np.sin(X / 16.0),
    ]

    data, truth, motion = [], [], []
    prev_st = None
    for t in range(n):
        tau = (t / max(n - 1, 1)) * 2.0 - 1.0
        h = np.sin(ph[:7] + speeds * t)
        tx = h[0] * p["dx"]
        ty = h[1] * p["dy"]
        th = h[2] * p["roll"]
        c, s = np.cos(th), np.sin(th)
        press = h[3] * p["press"]
        sx = 1.0 + 0.40 * press
        sy = 1.0 - press
        bend = h[4] * p["bend"]
        a_ind = p["ind"] * (0.45 + 0.55 * h[5])
        a_lat = 0.52 * a_ind
        xp = 8.0 * np.sin(ph[7] + 0.42 * t)
        yp = 15.0 + 2.5 * np.cos(ph[8] + 0.35 * t)
        slx = p["slide"] * np.sin(ph[9] + 0.62 * t)
        sly = 0.55 * p["slide"] * np.cos(ph[9] + 0.54 * t)

        st = (tx, ty, c, s, sx, sy, bend, a_ind, a_lat, xp, yp, slx, sly)
        u, v = _forward_map(X, Y, st)
        if prev_st is not None:
            px, py = _inverse_map(u, v, prev_st)
            motion.append([X - px, Y - py])
        prev_st = st

        a_t = a0 * (1.0 + taper_dir * p["taper"] * 0.5 * tau)
        b_t = b0 * (1.0 + taper_dir * p["taper"] * 0.45 * tau + 0.03 * np.sin(np.pi * tau))
        cx_t = cx0 + 1.2 * tau * np.cos(ph[11])
        cy_t = cy0 + 1.0 * tau * np.sin(ph[11])
        notch_t = p["notch"] * (0.68 + 0.32 * np.sin(0.9 * tau + ph[12]))
        cresc_t = crescent0 * (0.75 + 0.25 * tau)

        z, ang = _contour_sdf(
            u, v, cx_t, cy_t, a_t, b_t,
            lobe2, lobe3, lobe5, ph[3:6], notch_t, notch_ang, cresc_t,
        )
        truth.append(z)

        r_slice = _slice_3d(real_slabs, centers, w_pos[t], sigma_w=1.0)
        i_slice = _slice_3d(imag_slabs, centers, w_pos[t], sigma_w=1.0)
        g_slice = _slice_3d(grain_slabs, centers, w_pos[t], sigma_w=1.2)
        def sample(f):
            return map_coordinates(f, [v + 64.0, u + 72.0], order=1, mode="reflect")
        iq_r = sample(r_slice)
        iq_i = sample(i_slice)
        env = np.log1p(2.2 * np.hypot(iq_r, iq_i))

        amp = 0.31 - 0.045 * np.tanh(z / 1.6) + 0.024 * sample(g_slice)
        amp += p["echo"] * np.exp(-0.5 * (z / 0.85) ** 2) * (0.86 + 0.20 * np.cos(4.0 * ang + ph[6]))
        clutter_shift = 4.5 + 0.65 * np.sin(3.0 * ang + 0.35 * t)
        amp += p["clutter"] * np.exp(-0.5 * ((z + clutter_shift) / 1.05) ** 2) * expit((u + 4.0 * np.sin(ph[13])) / 6.0)

        step_on = 1.0 if t >= t_shift else 0.0
        gain = (1.0 + 0.11 * np.sin(0.85 * t + ph[8]) + 0.16 * p["abrupt"] * shift_sign * step_on) * np.exp(-0.0023 * Y)
        beam = X - 12.0 * np.sin(0.55 * t + ph[9]) - 0.18 * Y
        sh_strength = p["shadow"] * (0.55 if t == 0 else 1.0)
        shadow_cone = np.exp(-0.5 * (beam / 7.5) ** 2) / (1.0 + np.exp(-(Y + 12.0) / 4.0))
        gain *= 1.0 - sh_strength * shadow_cone

        img = np.clip(
            gain * amp * env + ring_pat * (0.85 + 0.20 * step_on) + r.normal(0.0, 0.012, X.shape),
            0.0, 1.0,
        )

        gate = _acoustic_gate_np(img)

        tr_fields = [cv2.resize(_field(r, (9, 11), 0.85), (W, H), interpolation=cv2.INTER_CUBIC) for _ in range(4)]
        abrupt_mode = (step_on - 0.35) * shift_sign * (0.70 + 0.50 * shift_spatial) + 0.35 * tr_fields[3]
        modes = [
            np.ones_like(X),
            v / 18.0,
            u / 21.0,
            (u * u - v * v) / 440.0,
            tr_fields[0],
            tr_fields[1],
            tr_fields[2],
            abrupt_mode,
            asym_spatial[0] * (0.8 + 0.3 * np.cos(0.7 * t + ph[1])),
            asym_spatial[1] * (0.8 + 0.3 * np.sin(0.6 * t + ph[2])),
            np.tanh(beam / 14.0) * (0.6 + 0.4 * step_on) - 1.35 * shadow_cone * p["shadow"],
            np.sin(X / 18.0 + 0.5 * t + ph[4]),
        ]
        f = np.stack(modes).reshape(12, -1)
        f_noisy = f + 0.018 * r.standard_normal(f.shape)
        feat = (rotation @ f_noisy).reshape(12, H, W)

        drift_base = (beta_base @ f).reshape(H, W)
        drift_gate = gate * (beta_gate @ f).reshape(H, W)
        asym_bias = (beta_asym @ f).reshape(H, W)

        res_t = p["noise"] * _field(r, (H, W), 2.1)
        res_r = 0.30 * res_t + (0.55 * p["noise"] + 0.18) * _field(r, (H, W), 3.5)

        teacher = z + drift_base + drift_gate + asym_bias + res_t
        restored = z + drift_base + drift_gate - 0.80 * asym_bias + res_r
        data.append((img, teacher, restored, feat))

    im, L, R, F_arr = [np.array(g, dtype=np.float32) for g in zip(*data)]
    return (im, L, R, F_arr), np.array(truth, dtype=np.float32), np.array(motion, dtype=np.float32)


def case(i, seed=HIDDEN_SEED):
    kind = names[i // CASES_PER_REGIME]
    idx, params = REGIMES[kind]
    j = i % CASES_PER_REGIME
    r = np.random.default_rng([seed, idx, j])
    rotation = np.linalg.qr(r.normal(size=(12, 12)))[0]

    beta_base = np.zeros(12)
    b_per = r.normal(size=4)
    beta_base[:4] = b_per * (1.85 / max(np.linalg.norm(b_per), 1e-6))
    b_tr = r.normal(size=4)
    beta_base[4:8] = b_tr * ((1.75 + 0.65 * params["abrupt"]) / max(np.linalg.norm(b_tr), 1e-6))

    beta_gate = np.zeros(12)
    g_raw = r.normal(size=8)
    beta_gate[:8] = g_raw * (params["gscale"] / max(np.linalg.norm(g_raw), 1e-6))

    beta_asym = np.zeros(12)
    a_raw = r.normal(size=4)
    beta_asym[8:12] = a_raw * (params["ascale"] / max(np.linalg.norm(a_raw), 1e-6))

    def generate(n):
        inputs, z, mot = sweep(r, params, beta_base, beta_gate, beta_asym, rotation, n)
        return (*inputs, z, mot)

    return generate(T_CAL), generate(T_DEP)
