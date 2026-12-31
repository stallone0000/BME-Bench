"""Independent hidden regimes, ray geometry, tissue spectra, and CONTRACT scoring."""
from __future__ import annotations

import numpy as np

# Pre-fitted isotropic 4-pole viscoelastic relaxation templates at c_ref = 1540 m/s, f_ref = 5 MHz.
# Format: (alpha_coeff [dB/cm/MHz^gamma], alpha_power, 18 relaxation params in _relaxation_param_keys(4) order)
TISSUE_TEMPLATES = {
    "bg_soft": (
        0.45,
        1.08,
        [
            0.9965264138, 0.9965264138,
            6185.4200957523, 3849098.432365811, 6185.4200957523, 3849098.432365811,
            16403.6732109904, 16227723.627847567, 16403.6732109904, 16227723.627847567,
            57577.4111934921, 51443291.71833066, 57577.4111934921, 51443291.71833066,
            562864.497669549, 228489936.34440717, 562864.497669549, 228489936.34440717,
        ],
    ),
    "bg_med": (
        0.55,
        1.15,
        [
            0.9945921341, 0.9945921341,
            7232.5228972904, 4015710.164127615, 7232.5228972904, 4015710.164127615,
            21401.3160837079, 16602221.26334991, 21401.3160837079, 16602221.26334991,
            82089.6733762631, 52654551.075424135, 82089.6733762631, 52654551.075424135,
            962764.9534004644, 240359280.01007727, 962764.9534004644, 240359280.01007727,
        ],
    ),
    "fatty": (
        0.85,
        1.38,
        [
            0.9809849703, 0.9809849703,
            9036.6803214644, 4563000.651153448, 9036.6803214644, 4563000.651153448,
            37537.9246386768, 17894520.706992224, 37537.9246386768, 17894520.706992224,
            193263.5749593307, 56944359.92796025, 193263.5749593307, 56944359.92796025,
            4658010.319884414, 292062252.11298776, 4658010.319884414, 292062252.11298776,
        ],
    ),
    "fibrous": (
        1.15,
        1.05,
        [
            0.99199378, 0.99199378,
            15815.0484511725, 3774493.0832922733, 15815.0484511725, 3774493.0832922733,
            40141.0411614151, 16054815.48014277, 40141.0411614151, 16054815.48014277,
            136221.2638773587, 50896163.47702587, 136221.2638773587, 50896163.47702587,
            1247499.6870663036, 223665969.11951807, 1247499.6870663036, 223665969.11951807,
        ],
    ),
    "lesion_hi": (
        1.35,
        1.28,
        [
            0.9790150073, 0.9790150073,
            15586.5799076236, 4323848.8042179365, 15586.5799076236, 4323848.8042179365,
            56224.0515957025, 17316721.784076907, 56224.0515957025, 17316721.784076907,
            255656.9874334836, 55009762.74109471, 255656.9874334836, 55009762.74109471,
            4467829.0631760275, 266611117.08973926, 4467829.0631760275, 266611117.08973926,
        ],
    ),
    "edema_lo": (
        0.30,
        1.22,
        [
            0.9962305928, 0.9962305928,
            3793.0423147638, 4186412.8399370303, 3793.0423147638, 4186412.8399370303,
            12461.5280650061, 17004591.395605963, 12461.5280650061, 17004591.395605963,
            52116.1322338617, 53958845.820547916, 52116.1322338617, 53958845.820547916,
            737740.1614846877, 253903040.15819782, 737740.1614846877, 253903040.15819782,
        ],
    ),
}

AXIS_NAMES = ("quiet", "inclusion", "crosstalk", "detail", "loss", "delay")
POOLED_LIMITS = np.array([0.0153, 0.059, 0.0159, 0.0368, 0.139, 3.44], dtype=np.float64)
REGIME_LIMITS = np.array([0.0172, 0.0793, 0.0181, 0.045, 0.175, 4.07], dtype=np.float64)
PROBE_HERTZ = np.linspace(1.5e6, 14.0e6, 11, dtype=np.float64)
PROBE_OFFSETS = np.linspace(-12.0, 12.0, 15, dtype=np.float64)

SCANS_PER_REGIME = 32

REGIMES = [
    (
        "regime_01_nominal_full_angle",
        dict(V=18, f_lo=2.0e6, f_hi=12.0e6, sig_l=0.115, sig_d=1.9, off_scale=1.0,
             echo_rate=0.04, slip_rate=0.02, miss_path=0.01, miss_samp=0.02),
    ),
    (
        "regime_02_limited_views_sparse",
        dict(V=12, f_lo=1.5e6, f_hi=11.5e6, sig_l=0.10, sig_d=1.7, off_scale=1.0,
             echo_rate=0.04, slip_rate=0.02, miss_path=0.01, miss_samp=0.02),
    ),
    (
        "regime_03_limited_angle_wedge",
        dict(V=14, f_lo=2.0e6, f_hi=13.0e6, sig_l=0.10, sig_d=1.7, angle_span=0.85 * np.pi,
             off_scale=1.0, echo_rate=0.04, slip_rate=0.02, miss_path=0.01, miss_samp=0.02),
    ),
    (
        "regime_04_heavy_instrument_drift",
        dict(V=16, f_lo=2.0e6, f_hi=14.0e6, sig_l=0.115, sig_d=1.9, off_scale=1.8,
             echo_rate=0.05, slip_rate=0.025, miss_path=0.02, miss_samp=0.02),
    ),
    (
        "regime_05_heavy_multipath_echoes",
        dict(V=16, f_lo=1.8e6, f_hi=12.2e6, sig_l=0.105, sig_d=1.8, off_scale=1.1,
             echo_rate=0.10, slip_rate=0.02, miss_path=0.01, miss_samp=0.02),
    ),
    (
        "regime_06_heavy_phase_slips",
        dict(V=16, f_lo=2.0e6, f_hi=14.0e6, sig_l=0.115, sig_d=1.9, off_scale=1.1,
             echo_rate=0.04, slip_rate=0.10, miss_path=0.01, miss_samp=0.02),
    ),
    (
        "regime_07_heavy_missing_paths",
        dict(V=15, f_lo=2.5e6, f_hi=13.5e6, sig_l=0.10, sig_d=1.7, off_scale=1.1,
             echo_rate=0.04, slip_rate=0.02, miss_path=0.08, miss_samp=0.07),
    ),
    (
        "regime_08_low_band_dispersion",
        dict(V=16, f_lo=1.2e6, f_hi=8.4e6, sig_l=0.09, sig_d=1.7, off_scale=1.1,
             echo_rate=0.05, slip_rate=0.03, miss_path=0.02, miss_samp=0.02),
    ),
    (
        "regime_09_high_band_attenuation",
        dict(V=16, f_lo=4.5e6, f_hi=14.5e6, sig_l=0.125, sig_d=1.9, off_scale=1.1,
             echo_rate=0.05, slip_rate=0.04, miss_path=0.02, miss_samp=0.02),
    ),
    (
        "regime_10_close_spectra_crosstalk",
        dict(V=17, f_lo=1.5e6, f_hi=13.5e6, sig_l=0.09, sig_d=1.55, close_spectra=True,
             overlap_prob=0.50, off_scale=1.1, echo_rate=0.05, slip_rate=0.025,
             miss_path=0.02, miss_samp=0.02),
    ),
    (
        "regime_11_heteroscedastic_noisy",
        dict(V=17, f_lo=2.0e6, f_hi=13.0e6, sig_l=0.105, sig_d=1.75, hetero=True,
             off_scale=1.1, echo_rate=0.05, slip_rate=0.03, miss_path=0.02, miss_samp=0.02),
    ),
    (
        "regime_12_compound_stress",
        dict(V=13, f_lo=1.8e6, f_hi=13.8e6, sig_l=0.095, sig_d=1.65, bg_strength=1.2,
             overlap_prob=0.45, off_scale=1.5, echo_rate=0.07, slip_rate=0.06,
             miss_path=0.05, miss_samp=0.04),
    ),
]


def build_chord_lengths(N: int, angles: np.ndarray, offsets: np.ndarray) -> np.ndarray:
    """Exact line-box intersection chord lengths [mm] for NxN grid of 2mm cells centered at 0."""
    V = len(angles)
    D = len(offsets)
    L = np.zeros((V, D, N * N), dtype=np.float64)
    x0 = np.arange(N, dtype=np.float64) * 2.0 - N
    x1 = x0 + 2.0
    y0 = np.arange(N, dtype=np.float64) * 2.0 - N
    y1 = y0 + 2.0
    X0, Y0 = np.meshgrid(x0, y0)
    X1, Y1 = np.meshgrid(x1, y1)
    X0, X1, Y0, Y1 = X0.ravel(), X1.ravel(), Y0.ravel(), Y1.ravel()

    for v, th in enumerate(angles):
        nx, ny = float(np.cos(th)), float(np.sin(th))
        dx, dy = -ny, nx
        for d, s in enumerate(offsets):
            px, py = float(s) * nx, float(s) * ny
            if abs(dx) > 1e-12:
                tx0 = (X0 - px) / dx
                tx1 = (X1 - px) / dx
                tmin_x = np.minimum(tx0, tx1)
                tmax_x = np.maximum(tx0, tx1)
            else:
                inside = (px >= X0) & (px < X1)
                tmin_x = np.where(inside, -1e9, 1e9)
                tmax_x = np.where(inside, 1e9, -1e9)
            if abs(dy) > 1e-12:
                ty0 = (Y0 - py) / dy
                ty1 = (Y1 - py) / dy
                tmin_y = np.minimum(ty0, ty1)
                tmax_y = np.maximum(ty0, ty1)
            else:
                inside = (py >= Y0) & (py < Y1)
                tmin_y = np.where(inside, -1e9, 1e9)
                tmax_y = np.where(inside, 1e9, -1e9)
            tmin = np.maximum(tmin_x, tmin_y)
            tmax = np.minimum(tmax_x, tmax_y)
            L[v, d] = np.maximum(0.0, tmax - tmin)
    return L


def make_tissue_rows(rng: np.random.Generator, close_spectra: bool = False) -> np.ndarray:
    """Sample 3 realistic viscoelastic tissue calibration rows for spectral_bank."""
    if close_spectra:
        c0 = float(rng.uniform(1534.0, 1546.0))
        c1 = float(rng.uniform(1502.0, 1516.0))
        c2 = float(rng.uniform(1564.0, 1578.0))
        t0 = TISSUE_TEMPLATES["bg_soft"]
        t1 = TISSUE_TEMPLATES["fatty"]
        t2 = TISSUE_TEMPLATES["fibrous"]
        g0 = float(rng.uniform(0.90, 1.12))
        g1 = float(rng.uniform(0.95, 1.20))
        g2 = float(rng.uniform(0.88, 1.12))
    else:
        c0 = float(rng.uniform(1532.0, 1548.0))
        c1 = float(rng.uniform(1490.0, 1512.0))
        c2 = float(rng.uniform(1570.0, 1595.0))
        t0 = TISSUE_TEMPLATES["bg_soft" if rng.random() < 0.5 else "bg_med"]
        t1 = TISSUE_TEMPLATES["fatty" if rng.random() < 0.6 else "edema_lo"]
        t2 = TISSUE_TEMPLATES["fibrous" if rng.random() < 0.6 else "lesion_hi"]
        g0 = float(rng.uniform(0.88, 1.12))
        g1 = float(rng.uniform(0.92, 1.25))
        g2 = float(rng.uniform(0.92, 1.25))

    rows = []
    for c, (ac, ap, vals), g in ((c0, t0, g0), (c1, t1, g1), (c2, t2, g2)):
        scale = float(rng.uniform(0.88, 1.15))
        rows.append([c, ac, ap, scale, g, *vals])
    return np.array(rows, dtype=np.float64)


def generate_phantom(
    rng: np.random.Generator,
    N: int = 12,
    overlap_prob: float = 0.35,
    bg_strength: float = 1.0,
) -> np.ndarray:
    """Generate an NxN 2-constituent phantom satisfying all CONTRACT.md mask nonemptiness rules."""
    coords = np.arange(N, dtype=np.float64) * 2.0 + 1.0 - N
    X, Y = np.meshgrid(coords, coords)
    sub = np.linspace(-0.75, 0.75, 4)
    SX, SY = np.meshgrid(sub, sub)
    Xs = X[:, :, None, None] + SX[None, None, :, :]
    Ys = Y[:, :, None, None] + SY[None, None, :, :]
    lim = float(N) - 3.0

    for _ in range(100):
        U = np.zeros((N, N, 2), dtype=np.float64)
        for m in range(2):
            base = rng.uniform(0.01, 0.045) * bg_strength
            gx = rng.uniform(-0.002, 0.002) * bg_strength
            gy = rng.uniform(-0.002, 0.002) * bg_strength
            cx = rng.uniform(-lim * 0.65, lim * 0.65)
            cy = rng.uniform(-lim * 0.65, lim * 0.65)
            rad = rng.uniform(5.0, 9.0)
            bump = (
                rng.uniform(0.008, 0.035)
                * bg_strength
                * np.exp(-((X - cx) ** 2 + (Y - cy) ** 2) / (2.0 * rad * rad))
            )
            U[:, :, m] = np.clip(base + gx * X + gy * Y + bump, 0.002, 0.13)

        centers: list[tuple[float, float]] = []
        for m in range(2):
            n_inc = 1 if rng.random() < 0.45 else 2
            for k in range(n_inc):
                if k == 0 and m == 1 and rng.random() < overlap_prob and centers:
                    cx0, cy0 = centers[0]
                    ang = rng.uniform(0.0, 2.0 * np.pi)
                    dist = rng.uniform(2.0, 4.8)
                    cx = float(np.clip(cx0 + dist * np.cos(ang), -lim, lim))
                    cy = float(np.clip(cy0 + dist * np.sin(ang), -lim, lim))
                else:
                    cx = float(rng.uniform(-lim, lim))
                    cy = float(rng.uniform(-lim, lim))
                centers.append((cx, cy))
                scale_r = float(N) / 12.0
                rx = float(rng.uniform(1.5, 3.4)) * scale_r
                ry = float(rng.uniform(1.4, 3.1)) * scale_r
                phi = float(rng.uniform(0.0, np.pi))
                cp, sp = np.cos(phi), np.sin(phi)
                dx = (Xs - cx) * cp + (Ys - cy) * sp
                dy = -(Xs - cx) * sp + (Ys - cy) * cp
                ang_s = np.arctan2(dy, dx)
                wobble = (
                    1.0
                    + rng.uniform(-0.20, 0.20) * np.cos(2.0 * ang_s + rng.uniform(0.0, 2.0 * np.pi))
                    + rng.uniform(-0.14, 0.14) * np.cos(3.0 * ang_s + rng.uniform(0.0, 2.0 * np.pi))
                )
                r_norm = np.sqrt((dx / (rx * wobble)) ** 2 + (dy / (ry * wobble)) ** 2)
                amp = float(rng.uniform(0.45, 0.82))
                fill = (r_norm <= 1.0).astype(np.float64)
                inc = amp * fill.mean(axis=(2, 3))
                U[:, :, m] = np.maximum(U[:, :, m], U[:, :, m] + inc * (1.0 - U[:, :, m]))

        s = U.sum(axis=-1, keepdims=True)
        U = np.where(s > 0.96, U * (0.96 / np.maximum(s, 1e-12)), U)
        U_flat = U.reshape(N * N, 2)

        quiet = np.max(U_flat, axis=1) < 0.20
        inc0 = U_flat[:, 0] > 0.32
        inc1 = U_flat[:, 1] > 0.32
        xt0 = (U_flat[:, 0] < 0.16) & (U_flat[:, 1] > 0.32)
        xt1 = (U_flat[:, 1] < 0.16) & (U_flat[:, 0] > 0.32)
        min_quiet = 35 if N >= 12 else max(4, (N * N) // 4)
        min_inc = 2 if N >= 12 else 1
        if quiet.sum() >= min_quiet and inc0.sum() >= min_inc and inc1.sum() >= min_inc and xt0.sum() >= min_inc and xt1.sum() >= min_inc:
            return U_flat
    raise RuntimeError("Failed to generate valid phantom")


def simulate_scan(
    rng: np.random.Generator,
    cfg: dict,
    spectral_bank_fn,
    N: int = 12,
    D: int = 18,
    F: int = 9,
):
    """Generate one synthetic scan + ground truth + independent probe geometry."""
    U = generate_phantom(
        rng,
        N=N,
        overlap_prob=cfg.get("overlap_prob", 0.35),
        bg_strength=cfg.get("bg_strength", 1.0),
    )
    rows = make_tissue_rows(rng, close_spectra=cfg.get("close_spectra", False))
    hertz = np.linspace(cfg["f_lo"], cfg["f_hi"], F, dtype=np.float64)
    spectra = spectral_bank_fn(rows, hertz)

    V = int(cfg["V"])
    th0 = float(rng.uniform(0.0, np.pi))
    span = float(cfg.get("angle_span", np.pi))
    angles = (th0 + np.linspace(0.0, span, V, endpoint=False) + rng.uniform(-0.015, 0.015, size=V)) % np.pi
    max_off = float(N) * 1.29
    offsets = np.linspace(-max_off, max_off, D, dtype=np.float64) + float(rng.uniform(-0.15, 0.15))
    lengths = build_chord_lengths(N, angles, offsets)

    dS = spectra[1:] - spectra[0:1]
    L_tot = lengths.sum(axis=-1)
    LU = np.tensordot(lengths, U, axes=([2], [0]))
    clean = L_tot[:, :, None, None] * spectra[0][None, None, :, :] + np.einsum("vdm,mfc->vdfc", LU, dS)

    base_sig_l = float(cfg["sig_l"])
    base_sig_d = float(cfg["sig_d"])
    xi = np.linspace(-1.0, 1.0, F, dtype=np.float64)
    sigma = np.empty_like(clean)
    if cfg.get("hetero", False):
        f_scale_l = 1.0 + 0.65 * (xi + 1.0) / 2.0
        f_scale_d = 1.0 + 0.55 * (1.0 - xi) / 2.0
        ray_scale = rng.uniform(0.65, 1.75, size=(V, D))
    else:
        f_scale_l = 1.0 + 0.25 * (xi + 1.0) / 2.0
        f_scale_d = 1.0 + 0.20 * (1.0 - xi) / 2.0
        ray_scale = rng.uniform(0.85, 1.18, size=(V, D))
    sigma[:, :, :, 0] = base_sig_l * ray_scale[:, :, None] * f_scale_l[None, None, :]
    sigma[:, :, :, 1] = base_sig_d * ray_scale[:, :, None] * f_scale_d[None, None, :]

    data = clean + rng.normal(0.0, sigma)

    # Superposed view and detector instrument offsets ("several times the read noise")
    off_scale = float(cfg.get("off_scale", 1.0))
    av = rng.normal(0.0, 0.35 * off_scale, size=(V, 1))
    ad = rng.normal(0.0, 0.35 * off_scale, size=(1, D))
    bv = rng.normal(0.0, 0.20 * off_scale, size=(V, 1))
    bd = rng.normal(0.0, 0.20 * off_scale, size=(1, D))
    tv = rng.normal(0.0, 6.5 * off_scale, size=(V, 1))
    td = rng.normal(0.0, 6.5 * off_scale, size=(1, D))
    data[:, :, :, 0] += (av + ad)[:, :, None] + (bv + bd)[:, :, None] * xi[None, None, :]
    data[:, :, :, 1] += (tv + td)[:, :, None]

    # Coherent delayed multipath echoes across bands
    echo_rate = float(cfg.get("echo_rate", 0.05))
    interior = L_tot > 4.0
    echo_mask = interior & (rng.random((V, D)) < echo_rate)
    for v, d in np.argwhere(echo_mask):
        r_amp = float(rng.uniform(0.22, 0.48))
        tau_ns = float(rng.uniform(35.0, 140.0))
        phase = -2.0 * np.pi * hertz * (tau_ns * 1e-9) + float(rng.uniform(0.0, 2.0 * np.pi))
        H = 1.0 + r_amp * np.exp(1j * phase)
        echo_loss = -20.0 * np.log10(np.abs(H)) + float(rng.normal(0.7, 0.35))
        echo_delay = (
            -np.angle(H) / (2.0 * np.pi * hertz) * 1e9
            + float(rng.normal(14.0, 6.0)) * float(rng.choice([-1.0, 1.0]))
        )
        data[v, d, :, 0] += echo_loss
        data[v, d, :, 1] += echo_delay

    # Signed whole-cycle phase unwrapping slips on individual delay samples
    slip_rate = float(cfg.get("slip_rate", 0.025))
    slip_mask = rng.random((V, D, F)) < slip_rate
    signs = rng.choice([-1.0, 1.0], size=(V, D, F))
    periods_ns = 1e9 / hertz
    data[:, :, :, 1] += np.where(slip_mask, signs * periods_ns[None, None, :], 0.0)

    # Unlabelled missingness mask (sigma == 0 -> data == 0 placeholder)
    miss_path = float(cfg.get("miss_path", 0.02))
    miss_samp = float(cfg.get("miss_samp", 0.02))
    mp = rng.random((V, D)) < miss_path
    ms = rng.random((V, D, F, 2)) < miss_samp
    missing = mp[:, :, None, None] | ms
    sigma = np.where(missing, 0.0, sigma)
    data = np.where(missing, 0.0, data)

    # Independent probe acquisition per CONTRACT.md
    probe_angles = rng.uniform(0.0, np.pi, size=16)
    probe_L = build_chord_lengths(N, probe_angles, PROBE_OFFSETS)
    probe_S = spectral_bank_fn(rows, PROBE_HERTZ)

    return U, rows, hertz, lengths, data, sigma, probe_L, probe_S


def validate_output(u: object, expected_k: int) -> tuple[bool, str]:
    """Validate hard physical and interface contract on candidate output."""
    if type(u) is not np.ndarray:
        return False, f"expected plain numpy.ndarray, got {type(u).__name__}"
    if u.dtype != np.float64:
        return False, f"expected float64 dtype, got {u.dtype}"
    if u.shape != (expected_k, 2):
        return False, f"expected shape ({expected_k}, 2), got {u.shape}"
    if not np.isfinite(u).all():
        return False, "output contains non-finite values"
    if float(np.min(u)) < 0.0:
        return False, f"output contains negative fraction ({float(np.min(u)):.6g})"
    max_sum = float(np.max(u[:, 0] + u[:, 1]))
    if max_sum > 1.0 + 1e-12:
        return False, f"row sum exceeds 1 + 1e-12 ({max_sum:.15g})"
    return True, "ok"


def score_scan(u_hat: np.ndarray, u_true: np.ndarray, probe_L: np.ndarray, probe_S: np.ndarray) -> np.ndarray:
    """Compute exact 6 mean-square scan scores per CONTRACT.md."""
    E = u_hat - u_true

    # 1. Quiet tissue: max(U0, U1) < 0.20, both columns
    quiet_mask = np.max(u_true, axis=1) < 0.20
    s_quiet = float(np.mean(E[quiet_mask] ** 2))

    # 2. Inclusion strength: entries where corresponding U > 0.32
    inc_mask = u_true > 0.32
    s_inc = float(np.mean(E[inc_mask] ** 2))

    # 3. Cross-talk: entries where U_m < 0.16 and U_{1-m} > 0.32
    xt0 = (u_true[:, 0] < 0.16) & (u_true[:, 1] > 0.32)
    xt1 = (u_true[:, 1] < 0.16) & (u_true[:, 0] > 0.32)
    xt_entries = np.concatenate([E[xt0, 0], E[xt1, 1]])
    s_xt = float(np.mean(xt_entries ** 2))

    # 4. Detail: horizontal and vertical adjacent differences in E, both columns
    N = int(round(np.sqrt(u_true.shape[0])))
    E3 = E.reshape(N, N, 2)
    dh = E3[:, 1:, :] - E3[:, :-1, :]
    dv = E3[1:, :, :] - E3[:-1, :, :]
    s_detail = float((np.sum(dh ** 2) + np.sum(dv ** 2)) / (dh.size + dv.size))

    # 5 & 6. Clean probe loss (dB) and phase delay (ns)
    dS = probe_S[1:] - probe_S[0:1]
    LE = np.tensordot(probe_L, E, axes=([2], [0]))  # (16, 15, 2)
    err_loss = np.einsum("vdm,mf->vdf", LE, dS[:, :, 0])
    err_delay = np.einsum("vdm,mf->vdf", LE, dS[:, :, 1])
    s_loss = float(np.mean(err_loss ** 2))
    s_delay = float(np.mean(err_delay ** 2))

    return np.array([s_quiet, s_inc, s_xt, s_detail, s_loss, s_delay], dtype=np.float64)
