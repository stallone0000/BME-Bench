"""Multichannel GRE with separate receiver pilot and bipolar navigator."""
import numpy as np
import torch
from scipy.ndimage import maximum_filter


N_SIDE = 32
N_SHOTS = 20
N_COILS = 8
N_TAPS = 5
N_ECHOES = 5


def make_grid(n=N_SIDE):
    y, x = np.mgrid[-n // 2:n // 2, -n // 2:n // 2] / float(n)
    return x.astype(np.float64), y.astype(np.float64)


def make_phantom(rng, n=N_SIDE, kind="brain"):
    """4x supersampled partial-volume complex anatomical phantom on [-0.5, 0.5)^2."""
    ss = 4
    m = n * ss
    coords_1d = (
        np.arange(n)[:, None] - n / 2.0 + (np.arange(ss)[None, :] + 0.5) / ss - 0.5
    ) / float(n)
    c = coords_1d.ravel()
    y, x = np.meshgrid(c, c, indexing="ij")

    ang = rng.uniform(-0.24, 0.24)
    cx = rng.uniform(-0.035, 0.035)
    cy = rng.uniform(-0.035, 0.035)
    xr = (x - cx) * np.cos(ang) + (y - cy) * np.sin(ang)
    yr = -(x - cx) * np.sin(ang) + (y - cy) * np.cos(ang)

    rx = rng.uniform(0.24, 0.28)
    ry = rng.uniform(0.27, 0.31)
    r2 = (xr / rx) ** 2 + (yr / ry) ** 2
    inside = r2 <= 1.0
    mag = np.zeros((m, m), dtype=np.float64)

    if kind == "ring":
        mag[inside] = 0.35
        mag[(r2 <= 0.96) & (r2 >= 0.72)] = 1.15
        mag[(r2 <= 0.48) & (r2 >= 0.24)] = 1.05
        mag[r2 < 0.24] = 0.15
        for _ in range(9):
            bx = rng.uniform(-0.20, 0.20)
            by = rng.uniform(-0.22, 0.22)
            if (bx / (0.85 * rx)) ** 2 + (by / (0.85 * ry)) ** 2 > 1.0:
                continue
            rad = rng.uniform(0.028, 0.058)
            amp = rng.choice([-0.45, 0.55])
            b = ((xr - bx) ** 2 + (yr - by) ** 2) <= rad ** 2
            mag[b & inside] += amp
    else:
        base_tex = 0.48 + 0.18 * np.cos(4.0 * np.pi * xr) * np.cos(4.0 * np.pi * yr)
        mag[inside] = base_tex[inside]
        mag[(r2 <= 1.0) & (r2 >= 0.78)] = 1.15
        for sx in (-1.0, 1.0):
            v = (
                ((xr - sx * 0.075) / 0.048) ** 2 + ((yr + 0.015) / 0.10) ** 2
            ) <= 1.0
            mag[v & inside] = 0.12
        n_blobs = 12 if kind == "fine" else 8
        for _ in range(n_blobs):
            bx = rng.uniform(-0.21, 0.21)
            by = rng.uniform(-0.23, 0.23)
            if (bx / (0.84 * rx)) ** 2 + (by / (0.84 * ry)) ** 2 > 1.0:
                continue
            rad = rng.uniform(0.028, 0.056) if kind == "fine" else rng.uniform(0.040, 0.072)
            amp = rng.choice([-0.42, 0.52])
            b = ((xr - bx) ** 2 + (yr - by) ** 2) <= rad ** 2
            mag[b & inside] += amp
        if kind == "fine":
            stripes = (
                0.24
                * np.sin(2.0 * np.pi * (4.5 * xr + 3.0 * yr))
                * np.exp(-2.5 * r2)
            )
            mag[inside] += stripes[inside]
            for _ in range(6):
                bx = rng.uniform(-0.19, 0.19)
                by = rng.uniform(-0.21, 0.21)
                if (bx / (0.80 * rx)) ** 2 + (by / (0.80 * ry)) ** 2 <= 1.0:
                    rad = rng.uniform(0.022, 0.036)
                    b = ((xr - bx) ** 2 + (yr - by) ** 2) <= rad ** 2
                    mag[b & inside] += rng.choice([-0.38, 0.48])

    mag = np.where(inside, np.clip(mag, 0.12, 1.50), 0.0)
    ph = (
        rng.uniform(-0.8, 0.8)
        + rng.uniform(-1.8, 1.8) * xr
        + rng.uniform(-1.8, 1.8) * yr
        + 0.55 * np.sin(3.0 * np.pi * xr) * np.cos(3.0 * np.pi * yr)
        + 0.40 * (mag - 0.5)
    )
    x_hi = mag * np.exp(1j * ph)
    x_img = x_hi.reshape(n, ss, n, ss).mean(axis=(1, 3))
    x_img[np.abs(x_img) < 0.01] = 0.0
    return x_img.astype(np.complex128)


def make_scout(rng, x_img, x, y, blur_k_range=(0.010, 0.022), sig_range=(0.012, 0.024)):
    n = x_img.shape[0]
    mag = np.abs(x_img)
    mag_s = np.where(mag > 0.0, 0.90 * (mag ** 0.88) + 0.05 * (mag > 0.08), 0.0)
    gain = 1.0 + rng.uniform(-0.16, 0.16) * x + rng.uniform(-0.16, 0.16) * y
    phi0 = rng.uniform(-np.pi, np.pi)
    ph_diff = phi0 + rng.uniform(-0.35, 0.35) * x + rng.uniform(-0.35, 0.35) * y
    s_raw = mag_s * gain * np.exp(1j * (np.angle(x_img) + ph_diff))
    ky, kx = np.mgrid[-n // 2:n // 2, -n // 2:n // 2]
    k2 = kx ** 2 + ky ** 2
    flt = np.exp(-rng.uniform(*blur_k_range) * k2)
    k_s = np.fft.fftshift(np.fft.fft2(np.fft.ifftshift(s_raw), norm="ortho"))
    s_blur = np.fft.fftshift(np.fft.ifft2(np.fft.ifftshift(k_s * flt), norm="ortho"))
    sig = rng.uniform(*sig_range)
    noise = (rng.standard_normal((n, n)) + 1j * rng.standard_normal((n, n))) * (
        sig / np.sqrt(2.0)
    )
    return (s_blur + noise).astype(np.complex128)


def eval_coils(x, y, centers, widths, phase_slopes):
    c_num = len(centers)
    maps = np.empty((c_num,) + x.shape, dtype=np.complex128)
    for c in range(c_num):
        dx = x - centers[c, 0]
        dy = y - centers[c, 1]
        amp = np.exp(-(dx ** 2 + dy ** 2) / (2.0 * widths[c] ** 2))
        ph = phase_slopes[c, 0] * dx + phase_slopes[c, 1] * dy + np.arctan2(dy, dx)
        maps[c] = amp * np.exp(1j * ph)
    norm = np.sqrt(np.sum(np.abs(maps) ** 2, axis=0, keepdims=True))
    return maps / np.maximum(norm, 1e-12)


def make_coils(rng, x, y, thetas, shifts, sharp=False):
    base_ang = rng.uniform(0.0, 2.0 * np.pi)
    angles = base_ang + np.linspace(0.0, 2.0 * np.pi, N_COILS, endpoint=False)
    if sharp:
        angles += rng.uniform(-0.16, 0.16, size=N_COILS)
        rad = rng.uniform(0.47, 0.56, size=N_COILS)
        widths = rng.uniform(0.24, 0.31, size=N_COILS)
    else:
        angles += rng.uniform(-0.07, 0.07, size=N_COILS)
        rad = rng.uniform(0.51, 0.60, size=N_COILS)
        widths = rng.uniform(0.28, 0.36, size=N_COILS)
    centers = np.stack([rad * np.cos(angles), rad * np.sin(angles)], axis=-1)
    phase_slopes = rng.uniform(-1.7, 1.7, size=(N_COILS, 2))
    ref = eval_coils(x, y, centers, widths, phase_slopes)
    moving = np.empty((len(thetas), N_COILS) + x.shape, dtype=np.complex128)
    for l_idx in range(len(thetas)):
        th = thetas[l_idx]
        tx, ty = shifts[l_idx]
        xs = np.cos(th) * x - np.sin(th) * y + tx
        ys = np.sin(th) * x + np.cos(th) * y + ty
        moving[l_idx] = eval_coils(xs, ys, centers, widths, phase_slopes)
    return ref, moving


def make_field(
    rng,
    x,
    y,
    n_shots,
    mean_hz=35.0,
    grad_hz=9.0,
    quad_hz=5.0,
    local_amp=7.0,
    local_w=0.145,
    abrupt=False,
):
    f_arr = np.empty((n_shots,) + x.shape, dtype=np.float64)
    n_loc = 2
    loc_xy = rng.uniform(-0.22, 0.22, size=(n_loc, 2))
    loc_ws = rng.uniform(local_w * 0.88, local_w * 1.12, size=n_loc)
    loc_a0 = rng.uniform(-local_amp, local_amp, size=n_loc)
    t_idx = np.linspace(0.0, 1.0, n_shots)
    c0_base = rng.uniform(-0.4, 0.4) * mean_hz
    gx_base = rng.uniform(-1.0, 1.0) * grad_hz
    gy_base = rng.uniform(-1.0, 1.0) * grad_hz
    qxx_base = rng.uniform(-1.0, 1.0) * quad_hz
    qyy_base = rng.uniform(-1.0, 1.0) * quad_hz
    qxy_base = rng.uniform(-1.0, 1.0) * quad_hz

    for l_idx in range(n_shots):
        if abrupt:
            s1 = rng.uniform(-1.0, 1.0)
            s2 = rng.uniform(-1.0, 1.0)
        else:
            s1 = np.sin(2.0 * np.pi * (1.25 * t_idx[l_idx] + 0.12))
            s2 = np.cos(2.0 * np.pi * (0.85 * t_idx[l_idx]))
        fl = (
            (c0_base + 0.72 * mean_hz * s1)
            + (gx_base + 0.35 * grad_hz * s2) * x
            + (gy_base + 0.35 * grad_hz * s1) * y
            + qxx_base * (x ** 2 - 1.0 / 12.0)
            + qyy_base * (y ** 2 - 1.0 / 12.0)
            + qxy_base * x * y
        )
        for k in range(n_loc):
            lx, ly = loc_xy[k]
            amp = loc_a0[k] * (1.0 + 0.25 * s1)
            fl += amp * np.exp(-((x - lx) ** 2 + (y - ly) ** 2) / (2.0 * loc_ws[k] ** 2))
        f_arr[l_idx] = 61.0 * np.tanh(fl / 61.0)
    return f_arr


def choose_phase_encodes(rng, traj_mode="vd"):
    """Select L=20 phase-encode ky lines covering full [-16..15] with max gap 2."""
    if traj_mode == "asym":
        variants = [
            np.array([-16, -14, -12, -10, -8, -6, -4, -3, -2, -1, 0, 1, 2, 3, 5, 7, 9, 11, 13, 15]),
            np.array([-15, -13, -11, -9, -7, -5, -4, -3, -2, -1, 0, 1, 2, 3, 4, 6, 8, 10, 12, 14]),
            np.array([-16, -14, -12, -10, -8, -6, -5, -3, -2, -1, 0, 1, 2, 3, 4, 6, 8, 10, 12, 14]),
        ]
    else:
        variants = [
            np.array([-16, -14, -12, -10, -8, -6, -4, -3, -2, -1, 0, 1, 2, 3, 5, 7, 9, 11, 13, 15]),
            np.array([-15, -13, -11, -9, -7, -5, -4, -3, -2, -1, 0, 1, 2, 3, 4, 6, 8, 10, 12, 14]),
            np.array([-16, -14, -12, -10, -8, -6, -4, -3, -2, -1, 0, 1, 2, 4, 6, 8, 10, 12, 14, 15]),
        ]
    kys = variants[int(rng.integers(0, len(variants)))].astype(np.float64).copy()
    rng.shuffle(kys)
    return kys


def simulate_scan(
    seed,
    engine_mod,
    rot_deg=5.0,
    trans=0.05,
    te=0.022,
    sigma=0.0040,
    mean_hz=32.0,
    grad_hz=8.5,
    quad_hz=4.5,
    local_amp=6.5,
    local_w=0.145,
    nav_sigma=0.022,
    outlier_rate=0.08,
    dropout_rate=0.04,
    abrupt=False,
    phantom_kind="brain",
    sharp_coils=False,
    traj_mode="vd",
    patch_dropout=False,
    burst=.04, pilot_noise=.027, gain_sd=.24, rho=.56, polarity=1.,
    stratum=0,
):
    rng = np.random.default_rng(seed)
    # Balanced sequence prescription within each acquisition family.
    rot_deg *= .90 + .20 * (stratum % 5)/4
    te *= .94 + .12 * ((stratum * 3) % 5)/4
    if stratum % 2:
        phantom_kind = "fine"
        traj_mode = "asym"
    x, y = make_grid(N_SIDE)
    xy = np.stack([x, y], axis=-1)
    x_img = make_phantom(rng, N_SIDE, kind=phantom_kind)
    scout = make_scout(rng, x_img, x, y)

    if abrupt:
        thetas = np.deg2rad(rng.uniform(-rot_deg, rot_deg, size=N_SHOTS))
        shifts = rng.uniform(-trans, trans, size=(N_SHOTS, 2))
    else:
        t = np.linspace(0.0, 1.0, N_SHOTS)
        thetas = np.deg2rad(rot_deg * np.sin(2.0 * np.pi * t + rng.uniform(0.0, 2.0 * np.pi)))
        shifts = np.stack(
            [
                trans * np.sin(2.0 * np.pi * t + rng.uniform(0.0, 2.0 * np.pi)),
                trans * np.cos(2.0 * np.pi * t + rng.uniform(0.0, 2.0 * np.pi)),
            ],
            axis=-1,
        )

    reference, moving = make_coils(rng, x, y, thetas, shifts, sharp=sharp_coils)
    f_true = make_field(
        rng,
        x,
        y,
        N_SHOTS,
        mean_hz=mean_hz,
        grad_hz=grad_hz,
        quad_hz=quad_hz,
        local_amp=local_amp,
        local_w=local_w,
        abrupt=abrupt,
    )

    kys = choose_phase_encodes(rng, traj_mode=traj_mode)
    kxs = np.arange(-N_SIDE // 2, N_SIDE // 2, dtype=np.float64)
    k_true = np.empty((N_SIDE, N_SHOTS, 2), dtype=np.float64)
    for l_idx in range(N_SHOTS):
        c_th, s_th = np.cos(thetas[l_idx]), np.sin(thetas[l_idx])
        k_true[:, l_idx, 0] = c_th * kxs + s_th * kys[l_idx]
        k_true[:, l_idx, 1] = -s_th * kxs + c_th * kys[l_idx]

    trj_f32 = torch.tensor(k_true, dtype=torch.float32)
    src_inds, offsets_t, targets_t = engine_mod.geometry(trj_f32)
    offsets = offsets_t.numpy().astype(np.float32)
    targets = targets_t.numpy().astype(np.float32)

    # Jittered bipolar echo schedule.
    base_times = np.array([0.0020, 0.0060, 0.0125, 0.0252, 0.0380], dtype=np.float64)
    times = np.sort(np.clip(base_times + rng.uniform(-0.00035, 0.00035, size=N_ECHOES), 0.001, 0.049))
    f_sub = f_true[:, ::2, ::2]
    x_sub = np.abs(x_img[::2, ::2])
    x_dil = maximum_filter(np.abs(x_img), size=3)[::2, ::2]

    # An eddy-current phase offset plus a ramp in object coordinates.
    def driver():
        level = rng.uniform(-1, 1)
        drift = np.sin(np.linspace(0, 7, N_SHOTS) + rng.uniform(0, 6))
        jumps = rng.uniform(-1, 1, N_SHOTS)
        return .25*level + .75*(jumps if abrupt else drift)
    ramp = polarity * (2.5*driver()[:,None,None] +
                       4*driver()[:,None,None]*x[::2,::2] +
                       4*driver()[:,None,None]*y[::2,::2])
    nav = np.empty((N_SHOTS, N_ECHOES, N_SIDE // 2, N_SIDE // 2), dtype=np.complex128)
    for l_idx in range(N_SHOTS):
        amp = np.where(x_dil > 0.04, 0.35 + 0.55 * x_sub, 0.0) * rng.uniform(
            0.75, 1.25, size=(N_SIDE // 2, N_SIDE // 2)
        )
        b_phase = rng.uniform(-np.pi, np.pi, size=(N_SIDE // 2, N_SIDE // 2))
        err = np.zeros((N_ECHOES, N_SIDE // 2, N_SIDE // 2), dtype=np.float64)
        if outlier_rate > 0.0:
            corrupt = rng.random((N_SIDE // 2, N_SIDE // 2)) < outlier_rate
            e_idx = rng.integers(0, N_ECHOES, size=(N_SIDE // 2, N_SIDE // 2))
            for p in range(N_SIDE // 2):
                for q in range(N_SIDE // 2):
                    if corrupt[p, q]:
                        err[e_idx[p, q], p, q] = rng.uniform(-np.pi, np.pi)
        phase = b_phase[None] + 2.0 * np.pi * times[:, None, None] * f_sub[l_idx][None] + err
        phase[1::2] += ramp[l_idx]
        decay = rng.uniform(4, 15, amp.shape)
        sig_n = amp[None] * np.exp(1j * phase - times[:,None,None]*decay)
        n_noise = (
            rng.standard_normal(sig_n.shape) + 1j * rng.standard_normal(sig_n.shape)
        ) * (nav_sigma / np.sqrt(2.0))
        nav_l = sig_n + n_noise
        if dropout_rate > 0.0:
            drop = rng.random((N_SIDE // 2, N_SIDE // 2)) < dropout_rate
            if patch_dropout:
                pr = int(rng.integers(4, N_SIDE // 2 - 5))
                pc = int(rng.integers(4, N_SIDE // 2 - 5))
                drop[pr:pr + 2, pc:pc + 2] = True
            nav_l[:, drop] = 0.0
        # Interleaved accelerated navigator. A subset of sites retains the
        # complete train, others contribute one opposite-polarity pair.
        sparse = rng.random(amp.shape) < rng.uniform(.64,.77)
        first = rng.random(amp.shape) < .5
        nav_l[[0,3]] *= (~sparse | first)
        nav_l[[1,4]] *= (~sparse | ~first)
        nav_l[2] *= ~sparse
        nav[l_idx] = nav_l

    # Receive chain drifts after sensitivity mapping. Common mode is tracked.
    def fluctuations(scale):
        slow = np.stack([driver() for _ in range(N_COILS)], axis=1)
        flicker = rng.normal(size=slow.shape)
        raw = scale*(1.6*slow + .45*flicker)
        raw -= raw.mean(axis=1, keepdims=True)
        return raw / np.maximum(1, abs(raw).max(axis=1,keepdims=True)/(2.7*scale))
    gain = np.exp(fluctuations(.46*gain_sd) + 1j*fluctuations(gain_sd))
    assert abs(np.log(gain).mean(1)).max() < 1e-12
    def circular(shape):
        return (rng.normal(size=shape)+1j*rng.normal(size=shape))/np.sqrt(2)
    # Independent rapid low-flip pilot with impulsive channel contamination.
    contrast = (.28*x_dil + .75*x_sub)[None]*rng.uniform(.8,1.25,(N_SHOTS,1,1))
    magnetization = contrast * np.exp(1j*rng.uniform(-np.pi,np.pi,contrast.shape))
    pilot = moving[:,:,::2,::2]*gain[:,:,None,None]*magnetization[:,None]
    pilot += pilot_noise*circular(pilot.shape)
    pilot += (rng.random(pilot.shape)<burst)*.32*circular(pilot.shape)
    missing = (rng.random(contrast.shape)<dropout_rate) | (np.max(abs(nav),axis=1)==0)
    pilot *= ~missing[:,None]
    # Two common receiver noise modes. Covariance is in digitizer units.
    modes = np.exp(2j*np.pi*rng.random((N_COILS,2)))
    cov = (1-rho)*np.eye(N_COILS) + rho*(modes @ modes.conj().T)/2
    # Exact forward simulation in float64
    r_flat = xy.reshape(-1, 2)
    x_flat = x_img.ravel()
    ref_flat = reference.reshape(N_COILS, -1)
    y_clean = np.empty((N_COILS, N_SIDE, N_SHOTS), dtype=np.complex128)
    t_clean = np.empty((N_COILS, N_SIDE, N_SHOTS), dtype=np.complex128)
    for l_idx in range(N_SHOTS):
        e_k = np.exp(-2j * np.pi * (k_true[:, l_idx, :] @ r_flat.T)) / float(N_SIDE)
        mov_l = moving[l_idx].reshape(N_COILS, -1)*gain[l_idx,:,None]
        ph_f = np.exp(2j * np.pi * te * f_true[l_idx].ravel())
        y_clean[:, :, l_idx] = (mov_l * (x_flat * ph_f)[None, :]) @ e_k.T

        e_g = (
            np.exp(-2j * np.pi * (targets[:, l_idx, :].astype(np.float64) @ r_flat.T))
            / float(N_SIDE)
        )
        t_clean[:, :, l_idx] = (ref_flat * x_flat[None, :]) @ e_g.T

    y_noise = (
        rng.standard_normal(y_clean.shape) + 1j * rng.standard_normal(y_clean.shape)
    ) * (sigma / np.sqrt(2.0))
    y_noisy = y_clean + np.einsum("ab,bil->ail",np.linalg.cholesky(cov),y_noise)

    # Contract precondition assertions
    assert np.all(np.isfinite(f_true)) and np.max(np.abs(f_true)) <= 65.0
    assert np.all(np.diff(times) > 0.0) and times[0] > 0.0 and times[-1] <= 0.05
    assert 0.0 < te <= 0.05 and sigma > 0.0
    assert np.max(np.abs(np.sum(np.abs(reference) ** 2, axis=0) - 1.0)) < 1e-12
    assert np.max(np.abs(np.sum(np.abs(moving) ** 2, axis=1) - 1.0)) < 1e-12
    assert int(np.sum(np.abs(x_img) > 0.08)) >= 100

    scan = {
        "xy": xy,
        "reference": reference,
        "moving": moving,
        "scout": scout,
        "times": times,
        "nav": nav,
        "pilot": pilot,
        "cov": cov,
        "te": np.array(te, dtype=np.float64),
        "targets": targets,
        "offsets": offsets,
        "sigma": np.array(sigma, dtype=np.float64),
    }
    truth = {
        "X": x_img,
        "F": f_true,
        "gain": gain,
        "Y": y_noisy,
        "T": t_clean,
        "src_inds": src_inds,
        "targets_t": targets_t,
    }
    return scan, truth


REGIME_SPECS = [
    ("Respiratory", 14, dict(mean_hz=44, rot_deg=3.7, trans=.043, te=.023,
        polarity=1.25, nav_sigma=.092, outlier_rate=.14, sigma=.0034)),
    ("Reposition", 14, dict(abrupt=True, rot_deg=5.2, trans=.058, gain_sd=.32,
        nav_sigma=.093, dropout_rate=.12, sigma=.0036, rho=.62)),
    ("Susceptibility", 14, dict(local_amp=9, local_w=.115, rot_deg=3.3, te=.021,
        patch_dropout=True, nav_sigma=.088, sigma=.0033, burst=.06)),
    ("LateEcho", 14, dict(te=.030, rot_deg=3.6, grad_hz=6, local_amp=5, mean_hz=48,
        nav_sigma=.082, polarity=1.35, outlier_rate=.19, sigma=.0032)),
    ("Coupling", 14, dict(sharp_coils=True, rot_deg=4, rho=.78, gain_sd=.3,
        sigma=.0047, nav_sigma=.092, burst=.07, pilot_noise=.032)),
    ("Intermittent", 14, dict(abrupt=True, rot_deg=5, te=.023, patch_dropout=True,
        dropout_rate=.18, outlier_rate=.21, nav_sigma=.09, sigma=.0037, burst=.065))
]


BASE = 765381


def iter_suite_specs():
    for i, (name, count, kwargs) in enumerate(REGIME_SPECS):
        for j in range(count):
            yield name, j, BASE + 100*i + j, dict(kwargs, stratum=j)
