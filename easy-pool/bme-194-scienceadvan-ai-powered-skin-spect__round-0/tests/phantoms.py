"""Independent hidden phantom generator for the 12 line-scan HSI evaluation regimes."""
from pathlib import Path
import numpy as np
from scipy.ndimage import gaussian_filter


LAM = np.linspace(500.0, 1000.0, 100, dtype=np.float64)
Z = (LAM - 500.0) / 500.0

REGIMES = [
    (
        "R01_nominal_coupled",
        dict(
            ref=0.0125, w_out=0.04, step_amp=0.14, jitter=0.012,
            psf="nominal", sd_scale=1.60, imp=0.006, blocks=2,
            vessels=6, patches=2,
        ),
    ),
    (
        "R02_abrupt_lamp_steps",
        dict(
            ref=0.0135, w_out=0.05, step_amp=0.45, jitter=0.024,
            psf="nominal", sd_scale=1.60, imp=0.006, blocks=2,
            vessels=6, patches=2,
        ),
    ),
    (
        "R03_heavy_witness_faults",
        dict(
            ref=0.0175, w_out=0.12, strip_fault=True, step_amp=0.18, jitter=0.015,
            psf="nominal", sd_scale=1.60, imp=0.006, blocks=2,
            vessels=6, patches=2,
        ),
    ),
    (
        "R04_strong_chromatic_psf",
        dict(
            ref=0.0125, w_out=0.04, step_amp=0.14, jitter=0.012,
            psf="strong_chromatic", sd_scale=1.50, imp=0.006, blocks=2,
            vessels=8, patches=2, steep=True,
        ),
    ),
    (
        "R05_asymmetric_field_psf",
        dict(
            ref=0.0125, w_out=0.04, step_amp=0.14, jitter=0.012,
            psf="asymmetric_field", sd_scale=1.50, imp=0.006, blocks=2,
            vessels=7, patches=3, steep=True,
        ),
    ),
    (
        "R06_dense_vessel_network",
        dict(
            ref=0.0125, w_out=0.04, step_amp=0.12, jitter=0.012,
            psf="nominal", sd_scale=1.55, imp=0.006, blocks=2,
            vessels=11, patches=1, steep=True,
        ),
    ),
    (
        "R07_hypoxic_edematous_patches",
        dict(
            ref=0.0125, w_out=0.04, step_amp=0.12, jitter=0.012,
            psf="nominal", sd_scale=1.60, imp=0.006, blocks=2,
            vessels=5, patches=7,
        ),
    ),
    (
        "R08_saturated_channel_blocks",
        dict(
            ref=0.0125, w_out=0.05, step_amp=0.14, jitter=0.012,
            psf="nominal", sd_scale=1.55, imp=0.006, blocks=7, big_blocks=True,
            target_bands=True, vessels=7, patches=3,
        ),
    ),
    (
        "R09_impulse_burst_noise",
        dict(
            ref=0.0135, w_out=0.06, step_amp=0.14, jitter=0.015,
            psf="nominal", sd_scale=1.85, hetero=True, imp=0.035, blocks=2,
            vessels=6, patches=2,
        ),
    ),
    (
        "R10_dark_low_snr_quantized",
        dict(
            ref=0.0125, w_out=0.04, step_amp=0.14, jitter=0.012,
            psf="nominal", sd_scale=1.40, imp=0.005, blocks=2,
            vessels=6, patches=2, dark_t=True,
        ),
    ),
    (
        "R11_bright_high_gain_clipping",
        dict(
            ref=0.0125, w_out=0.04, step_amp=0.18, jitter=0.012,
            psf="nominal", sd_scale=1.65, imp=0.006, blocks=2,
            vessels=6, patches=2, pale=True,
        ),
    ),
    (
        "R12_edge_mask_and_coupled_stress",
        dict(
            ref=0.0155, w_out=0.08, strip_fault=True, step_amp=0.28, jitter=0.020,
            psf="coupled", sd_scale=1.50, imp=0.015, blocks=4, big_blocks=True,
            target_bands=True, vessels=8, patches=3, steep=True, edge_mask=True,
        ),
    ),
]


def _make_basis(rng: np.random.Generator) -> np.ndarray:
    s_alpha = rng.uniform(1.20, 1.55)
    b0 = np.full(100, rng.uniform(0.65, 0.80))
    b1 = rng.uniform(0.95, 1.18) * (LAM / 500.0) ** (-s_alpha)

    p542 = 542.0 + rng.uniform(-2.5, 2.5)
    p576 = 576.0 + rng.uniform(-2.5, 2.5)
    b2 = (
        rng.uniform(1.40, 1.65) * np.exp(-0.5 * ((LAM - p542) / rng.uniform(13.5, 15.5)) ** 2)
        + rng.uniform(1.55, 1.80) * np.exp(-0.5 * ((LAM - p576) / rng.uniform(11.0, 13.0)) ** 2)
        + 0.32 * np.exp(-0.5 * ((LAM - 515.0) / 18.0) ** 2)
        + 0.14 * (Z ** 1.3)
    )

    p556 = 556.0 + rng.uniform(-2.5, 2.5)
    p758 = 758.0 + rng.uniform(-3.0, 3.0)
    b3 = (
        rng.uniform(1.65, 1.90) * np.exp(-0.5 * ((LAM - p556) / rng.uniform(17.0, 20.0)) ** 2)
        + 0.28 * np.exp(-0.5 * ((LAM - 518.0) / 20.0) ** 2)
        + rng.uniform(0.20, 0.28) * np.exp(-0.5 * ((LAM - p758) / rng.uniform(16.0, 21.0)) ** 2)
        + 0.08 * np.exp(-0.5 * ((LAM - 650.0) / 50.0) ** 2)
    )

    p972 = 972.0 + rng.uniform(-4.0, 4.0)
    b4 = (
        rng.uniform(0.95, 1.20) * np.exp(-0.5 * ((LAM - p972) / rng.uniform(21.0, 26.0)) ** 2)
        + 0.18 * np.exp(-0.5 * ((LAM - 840.0) / 25.0) ** 2)
        + 0.10 * np.exp(-0.5 * ((LAM - 745.0) / 18.0) ** 2)
    )
    return np.stack([b0, b1, b2, b3, b4], axis=1).astype(np.float64)


def _make_modes(rng: np.random.Generator) -> np.ndarray:
    c = Z - 0.5
    m0 = np.ones(100)
    m1 = 2.0 * c
    m2 = 4.0 * (c ** 2 - np.mean(c ** 2))
    p1 = rng.uniform(560.0, 660.0)
    p2 = rng.uniform(780.0, 880.0)
    m3 = np.exp(-0.5 * ((LAM - p1) / 55.0) ** 2) - 0.3
    m4 = np.exp(-0.5 * ((LAM - p2) / 65.0) ** 2) - 0.3
    M = np.stack([m0, m1, m2, m3, m4], axis=1)
    M = M / np.sqrt(np.mean(M ** 2, axis=0, keepdims=True))
    return M.astype(np.float64)


def _smooth_field(rng: np.random.Generator, H: int, W: int, sigma: float) -> np.ndarray:
    f = gaussian_filter(rng.standard_normal((H, W)), sigma=sigma, mode="reflect")
    return f / (np.std(f) + 1e-8)


def _add_vessels(
    rng: np.random.Generator, H: int, W: int, n_vessels: int, steep_bias: bool = False
) -> np.ndarray:
    yy, xx = np.mgrid[:H, :W]
    v_map = np.zeros((H, W), dtype=np.float64)
    for _ in range(n_vessels):
        cy = rng.uniform(0.14 * H, 0.86 * H)
        cx = rng.uniform(0.14 * W, 0.86 * W)
        if steep_bias:
            ang = rng.choice([-1.0, 1.0]) * rng.uniform(0.35 * np.pi, 0.65 * np.pi)
        else:
            ang = rng.uniform(0.0, np.pi)
        length = rng.uniform(0.40 * min(H, W), 0.92 * max(H, W))
        width = rng.uniform(0.65, 1.08)
        curv = rng.uniform(-0.025, 0.025)
        dy = yy - cy
        dx = xx - cx
        u = dx * np.cos(ang) + dy * np.sin(ang)
        v = -dx * np.sin(ang) + dy * np.cos(ang) - curv * (u ** 2)
        along = np.exp(-0.5 * (np.maximum(np.abs(u) - 0.45 * length, 0.0) / 2.0) ** 2)
        ridge = np.exp(-0.5 * (v / width) ** 2) * along
        amp = rng.uniform(0.22, 0.36)
        v_map = np.maximum(v_map, amp * ridge)
    return v_map


def _add_patches(rng: np.random.Generator, H: int, W: int, n_patches: int) -> np.ndarray:
    yy, xx = np.mgrid[:H, :W]
    p_map = np.zeros((H, W), dtype=np.float64)
    for _ in range(n_patches):
        cy = rng.uniform(0.18 * H, 0.82 * H)
        cx = rng.uniform(0.18 * W, 0.82 * W)
        ry = rng.uniform(2.0, 4.2)
        rx = rng.uniform(2.0, 4.2)
        ang = rng.uniform(0.0, np.pi)
        dy = yy - cy
        dx = xx - cx
        u = (dx * np.cos(ang) + dy * np.sin(ang)) / rx
        v = (-dx * np.sin(ang) + dy * np.cos(ang)) / ry
        r2 = u ** 2 + v ** 2
        blob = np.exp(-0.5 * (r2 ** 2.0))
        amp = rng.uniform(0.18, 0.30)
        p_map = np.maximum(p_map, amp * blob)
    return p_map


def _apply_psf_forward(psf: np.ndarray, R: np.ndarray) -> np.ndarray:
    W = R.shape[1]
    out = np.zeros_like(R)
    xs = np.arange(W)
    for j in range(5):
        src = np.clip(xs + j - 2, 0, W - 1)
        out += psf[None, :, j, :] * R[:, src, :]
    return out


def _make_psf(rng: np.random.Generator, W: int, kind: str) -> np.ndarray:
    offsets = np.arange(-2, 3, dtype=np.float64)[None, :, None]
    x_norm = np.linspace(-1.0, 1.0, W)[:, None, None]
    z_band = Z[None, None, :]

    if kind == "nominal":
        sig = 0.76 + 0.36 * z_band + 0.08 * (x_norm ** 2)
        mu = 0.24 * (z_band - 0.5) + 0.14 * x_norm
    elif kind == "strong_chromatic":
        if rng.random() < 0.5:
            sig = 0.56 + 0.82 * z_band + 0.09 * (x_norm ** 2)
        else:
            sig = 1.38 - 0.78 * z_band + 0.09 * (x_norm ** 2)
        mu = 0.42 * (z_band - 0.5)
    elif kind == "asymmetric_field":
        sig = 0.80 + 0.36 * z_band + 0.14 * np.abs(x_norm)
        mu = 0.42 * x_norm * (0.45 + 0.55 * z_band) + 0.36 * (z_band - 0.5)
    elif kind == "coupled":
        sig = 0.78 + 0.48 * z_band + 0.12 * (x_norm ** 2)
        mu = 0.36 * x_norm + 0.32 * (z_band - 0.5)
    else:
        sig = 0.76 + 0.32 * z_band
        mu = 0.20 * (z_band - 0.5)

    mu = np.clip(mu, -0.62, 0.62)
    w = np.exp(-0.5 * ((offsets - mu) / sig) ** 2) + 0.04 * np.exp(-0.5 * ((offsets - mu) / (1.8 * sig)) ** 2)
    w = w / np.sum(w, axis=1, keepdims=True)
    return w.astype(np.float64)


def generate_scan(seed: int, cfg: dict) -> dict:
    rng = np.random.default_rng(seed)
    H = int(rng.integers(44, 63))
    W = int(rng.integers(44, 63))
    basis = _make_basis(rng)
    modes = _make_modes(rng)

    # True lamp gain log_G in col(modes)
    t = np.linspace(0.0, 1.0, W)
    C = np.zeros((W, 5), dtype=np.float64)
    for m in range(5):
        scale = 0.16 if m == 0 else 0.08 / (1.0 + 0.3 * m)
        phase = rng.uniform(0.0, 2.0 * np.pi)
        freq = rng.uniform(0.7, 2.2)
        C[:, m] = scale * np.sin(2.0 * np.pi * freq * t + phase) + rng.normal(
            0.0, cfg["jitter"] * (1.0 if m == 0 else 0.5), W
        )
        n_steps = 3 if cfg["step_amp"] > 0.25 else 1
        for _ in range(n_steps):
            pos = int(rng.integers(W // 6, 5 * W // 6))
            jump = rng.uniform(-1.0, 1.0) * cfg["step_amp"] * (0.6 if m == 0 else 0.25)
            C[pos:, m] += jump
    if cfg.get("pale"):
        C[:, 0] += 0.30
    elif cfg.get("dark_t"):
        C[:, 0] -= 0.18

    log_G = C @ modes.T
    log_G = np.clip(log_G, np.log(0.46), np.log(2.25))
    coef_exact, *_ = np.linalg.lstsq(modes, log_G.T, rcond=None)
    log_G = (modes @ coef_exact).T
    if log_G.min() < np.log(0.43) or log_G.max() > np.log(2.35):
        scale = min(1.0, 0.7 / max(abs(float(log_G.min())), abs(float(log_G.max()))))
        log_G *= scale
    G_true = np.exp(log_G)

    # Witness readings (3, W, 100)
    ref = float(cfg["ref"])
    log_w = log_G[None, :, :] + rng.normal(0.0, ref, (3, W, 100))
    out_mask = rng.random((3, W, 100)) < cfg["w_out"]
    signs = rng.choice([-1.0, 1.0], size=(3, W, 100))
    mags = rng.uniform(0.18, 0.75, size=(3, W, 100))
    log_w = np.where(out_mask, log_w + signs * mags, log_w)
    if cfg.get("strip_fault"):
        # Non-overlapping single-strip transient glitches (each column keeps >=2 clean strips)
        used_cols = set()
        for s_idx in range(3):
            for _ in range(10):
                x0 = int(rng.integers(0, W - 6))
                w_len = int(rng.integers(4, 8))
                if not any(c in used_cols for c in range(x0, x0 + w_len)):
                    used_cols.update(range(x0, x0 + w_len))
                    k0 = int(rng.integers(0, 76))
                    k1 = min(100, k0 + int(rng.integers(12, 24)))
                    log_w[s_idx, x0 : x0 + w_len, k0:k1] += rng.choice([-1.0, 1.0]) * rng.uniform(0.22, 0.55)
                    break
    witness = np.exp(log_w).astype(np.float64)

    # Tissue fields P: (H, W, 5)
    base_p0 = 0.42 if cfg.get("dark_t") else (0.16 if cfg.get("pale") else 0.28)
    base_p1 = 0.40 if cfg.get("dark_t") else (0.26 if cfg.get("pale") else 0.34)
    base_ht = 0.42 if cfg.get("dark_t") else (0.22 if cfg.get("pale") else 0.35)
    base_s = 0.70
    base_p4 = 0.42

    p0 = base_p0 + 0.08 * _smooth_field(rng, H, W, 9.0) + 0.02 * _smooth_field(rng, H, W, 2.5)
    p1 = base_p1 + 0.08 * _smooth_field(rng, H, W, 8.0) + 0.02 * _smooth_field(rng, H, W, 2.5)
    ht = base_ht + 0.07 * _smooth_field(rng, H, W, 7.0) + 0.02 * _smooth_field(rng, H, W, 2.2)
    s_field = base_s + 0.08 * _smooth_field(rng, H, W, 7.0) + 0.02 * _smooth_field(rng, H, W, 2.2)
    p4 = base_p4 + 0.08 * _smooth_field(rng, H, W, 7.5) + 0.02 * _smooth_field(rng, H, W, 2.2)

    p2 = ht * s_field
    p3 = ht * (1.0 - s_field)

    v = _add_vessels(rng, H, W, cfg["vessels"], steep_bias=cfg.get("steep", False))
    p3 = p3 + 0.74 * v
    p2 = p2 + 0.26 * v
    p1 = p1 + 0.25 * v
    p4 = p4 + 0.02 * v

    pat = _add_patches(rng, H, W, cfg["patches"])
    p3 = p3 + 0.95 * pat
    p2 = p2 - 0.60 * pat
    p4 = p4 + 0.90 * pat

    P = np.stack([p0, p1, p2, p3, p4], axis=-1)
    lo_c = 0.015 if cfg.get("pale") else 0.03
    lo_ht = 0.115 if cfg.get("pale") else 0.13
    P = np.clip(P, lo_c, 0.95)
    ht_cur = P[..., 2] + P[..., 3]
    low = ht_cur < lo_ht
    if np.any(low):
        sc = lo_ht / np.maximum(ht_cur[low], 1e-6)
        P[low, 2] *= sc
        P[low, 3] *= sc
    high = (P[..., 2] + P[..., 3]) > 0.95
    if np.any(high):
        sc = 0.95 / (P[high, 2] + P[high, 3])
        P[high, 2] *= sc
        P[high, 3] *= sc
    P = np.clip(P, lo_c, 0.96).astype(np.float64)

    # Circular mask
    yy, xx = np.mgrid[:H, :W]
    rad = rng.uniform(0.31, 0.39) * min(H, W)
    if cfg.get("edge_mask"):
        cy = rng.uniform(rad + 1.0, H - rad - 1.0)
        cx = (rad + 0.5) if rng.random() < 0.5 else (W - 1.5 - rad)
    else:
        cy = H * 0.5 + rng.uniform(-3.0, 3.0)
        cx = W * 0.5 + rng.uniform(-3.0, 3.0)
    mask = ((yy - cy) ** 2 + (xx - cx) ** 2) <= (rad ** 2)

    psf = _make_psf(rng, W, cfg["psf"])
    R_true = np.exp(-(P @ basis.T))
    R_blur = _apply_psf_forward(psf, R_true)

    dark_2d = (
        14.0
        + 6.0 * (np.linspace(0.0, 1.0, H)[:, None])
        + 4.0 * Z[None, :]
        + rng.normal(0.0, 0.8, (H, 100))
    ).astype(np.float64)
    spec_env = 0.68 + 0.32 * np.exp(-0.5 * ((Z - 0.52) / 0.36) ** 2)
    vig = 1.0 - 0.12 * (((yy - H / 2.0) / (H / 2.0)) ** 2 + ((xx - W / 2.0) / (W / 2.0)) ** 2) / 2.0
    w_level = 680.0 if cfg.get("dark_t") else (860.0 if cfg.get("pale") else 780.0)
    white = (w_level * vig[:, :, None] * spec_env[None, None, :]).astype(np.float32)

    if cfg.get("hetero"):
        sd = cfg["sd_scale"] * (
            0.75
            + 1.35 * np.exp(-((Z / 0.18) ** 2))
            + 1.25 * np.exp(-(((1.0 - Z) / 0.16) ** 2))
        )
    else:
        sd = cfg["sd_scale"] * (0.88 + 0.40 * (2.0 * (Z - 0.5)) ** 2)
    sd = sd.astype(np.float64)

    ideal = dark_2d[:, None, :] + white.astype(np.float64) * G_true[None, :, :] * R_blur
    noisy = ideal + rng.normal(0.0, sd[None, None, :], ideal.shape)

    imp_mask = rng.random(noisy.shape) < cfg["imp"]
    imp_vals = rng.choice([-1.0, 1.0], size=noisy.shape) * rng.uniform(120.0, 650.0, size=noisy.shape)
    noisy = np.where(imp_mask, noisy + imp_vals, noisy)

    target_k_starts = [6, 12, 46, 82, 24, 62, 10]
    for b_i in range(cfg["blocks"]):
        if cfg.get("big_blocks"):
            bh = int(rng.integers(8, 15))
            bw = int(rng.integers(8, 15))
            bk = int(rng.integers(14, 24))
        else:
            bh = int(rng.integers(5, 11))
            bw = int(rng.integers(5, 11))
            bk = int(rng.integers(10, 18))
        y_lo = max(0, int(cy - rad))
        y_hi = max(y_lo + 1, min(H - bh + 1, int(cy + rad - bh + 1)))
        x_lo = max(0, int(cx - rad))
        x_hi = max(x_lo + 1, min(W - bw + 1, int(cx + rad - bw + 1)))
        y0 = int(rng.integers(y_lo, y_hi))
        x0 = int(rng.integers(x_lo, x_hi))
        if cfg.get("target_bands"):
            k0 = min(100 - bk, target_k_starts[b_i % len(target_k_starts)])
        else:
            k0 = int(rng.integers(0, 100 - bk + 1))
        noisy[y0 : y0 + bh, x0 : x0 + bw, k0 : k0 + bk] = 1023.0

    raw = np.clip(np.rint(noisy), 0.0, 1023.0).astype(np.float32)

    return dict(
        raw=raw,
        white=white,
        dark_2d=dark_2d,
        optics=dict(
            basis=basis,
            modes=modes,
            witness=witness,
            ref=np.array(ref, dtype=np.float64),
            psf=psf,
            sd=sd,
            mask=mask.astype(bool),
        ),
        G_true=G_true,
        P_true=P,
        R_true=R_true,
    )


def write_scan_dir(folder: Path, scan: dict) -> None:
    folder.mkdir(parents=True, exist_ok=True)
    for name, arr, fmt in (
        ("scan.dat", scan["raw"][::-1].swapaxes(0, 1), ">f4"),
        ("white.dat", scan["white"][::-1].swapaxes(0, 1), ">f4"),
        ("dark.dpic", scan["dark_2d"], ">f8"),
    ):
        enc = np.ascontiguousarray(arr, dtype=fmt)
        with (folder / name).open("wb") as f:
            np.array(enc.shape, dtype=">i4").tofile(f)
            enc.tofile(f)
    np.savez(folder / "optics.npz", **scan["optics"])
