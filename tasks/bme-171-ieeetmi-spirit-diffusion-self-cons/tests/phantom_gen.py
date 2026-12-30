"""Independent synthetic segmented vessel-wall MRI acquisition generator.

Strictly follows /workspace/CONTRACT.md across 12 distinct adversarial
physical and clinical regimes (8 independent planes per regime = 96 scans)
plus deterministic boundary/hard-check test cases.
"""
from dataclasses import dataclass
import numpy as np


@dataclass(frozen=True)
class RegimeSpec:
    name: str
    N: int
    C: int
    nacs: int
    J: int
    accel_range: tuple
    noise_range: tuple
    coil_amp_drift: float
    coil_phase_drift: float
    common_phase_amp: float
    shift_max: float
    phase_max: float
    mon_shift_err: float
    mon_phase_err: float
    seg_mode: str
    n_vessels: tuple
    wall_thick_range: tuple
    texture_amp: float
    coil_kappa: float
    scale_b: float
    description: str


REGIMES = (
    RegimeSpec(
        name="R01_baseline_carotid",
        N=72, C=6, nacs=18, J=6,
        accel_range=(5.2, 6.2), noise_range=(0.0055, 0.0075),
        coil_amp_drift=0.18, coil_phase_drift=0.26, common_phase_amp=0.45,
        shift_max=1.15, phase_max=0.95, mon_shift_err=0.68, mon_phase_err=0.55,
        seg_mode="interleaved_radial", n_vessels=(3, 4), wall_thick_range=(0.95, 1.45),
        texture_amp=0.062, coil_kappa=0.28, scale_b=0.92,
        description="Balanced carotid-like vessel wall anatomy with moderate coil drift and motion.",
    ),
    RegimeSpec(
        name="R02_high_acceleration",
        N=80, C=8, nacs=16, J=8,
        accel_range=(8.2, 9.5), noise_range=(0.0048, 0.0066),
        coil_amp_drift=0.18, coil_phase_drift=0.26, common_phase_amp=0.45,
        shift_max=1.25, phase_max=1.05, mon_shift_err=0.72, mon_phase_err=0.58,
        seg_mode="vd_scattered", n_vessels=(3, 4), wall_thick_range=(0.95, 1.45),
        texture_amp=0.058, coil_kappa=0.30, scale_b=0.94,
        description="High undersampling (R ~ 8.2-9.5) stressing missing spectrum and wall sharpness.",
    ),
    RegimeSpec(
        name="R03_severe_coil_drift",
        N=72, C=6, nacs=18, J=6,
        accel_range=(5.2, 6.2), noise_range=(0.0055, 0.0075),
        coil_amp_drift=0.30, coil_phase_drift=0.44, common_phase_amp=0.70,
        shift_max=1.15, phase_max=0.95, mon_shift_err=0.68, mon_phase_err=0.55,
        seg_mode="interleaved_bands", n_vessels=(3, 4), wall_thick_range=(0.95, 1.45),
        texture_amp=0.062, coil_kappa=0.28, scale_b=0.92,
        description="Severe smooth coil amplitude and relative phase drift from nominal prescan.",
    ),
    RegimeSpec(
        name="R04_large_motion_monitor_err",
        N=76, C=6, nacs=18, J=8,
        accel_range=(5.2, 6.4), noise_range=(0.0055, 0.0075),
        coil_amp_drift=0.20, coil_phase_drift=0.28, common_phase_amp=0.48,
        shift_max=1.95, phase_max=1.55, mon_shift_err=1.15, mon_phase_err=0.95,
        seg_mode="interleaved_radial", n_vessels=(3, 4), wall_thick_range=(0.95, 1.45),
        texture_amp=0.062, coil_kappa=0.28, scale_b=0.92,
        description="Large uncorrelated segment shifts/phases with monitor errors up to 1.15 px / 0.95 rad.",
    ),
    RegimeSpec(
        name="R05_low_coil_compact",
        N=64, C=4, nacs=16, J=5,
        accel_range=(4.8, 5.8), noise_range=(0.0050, 0.0070),
        coil_amp_drift=0.20, coil_phase_drift=0.28, common_phase_amp=0.48,
        shift_max=1.35, phase_max=1.15, mon_shift_err=0.78, mon_phase_err=0.62,
        seg_mode="interleaved_spiral", n_vessels=(2, 3), wall_thick_range=(0.95, 1.45),
        texture_amp=0.060, coil_kappa=0.26, scale_b=0.92,
        description="Compact 64x64 grid with minimal 4-coil array redundancy.",
    ),
    RegimeSpec(
        name="R06_large_fov_many_coils",
        N=96, C=10, nacs=22, J=10,
        accel_range=(6.2, 7.4), noise_range=(0.0050, 0.0070),
        coil_amp_drift=0.22, coil_phase_drift=0.30, common_phase_amp=0.52,
        shift_max=1.45, phase_max=1.20, mon_shift_err=0.82, mon_phase_err=0.68,
        seg_mode="interleaved_bands", n_vessels=(4, 5), wall_thick_range=(0.95, 1.50),
        texture_amp=0.064, coil_kappa=0.30, scale_b=0.92,
        description="Max grid 96x96 with 10 receive coils and 10 non-reference segments.",
    ),
    RegimeSpec(
        name="R07_narrow_acs_calibration",
        N=80, C=6, nacs=14, J=6,
        accel_range=(5.8, 7.0), noise_range=(0.0050, 0.0070),
        coil_amp_drift=0.24, coil_phase_drift=0.34, common_phase_amp=0.55,
        shift_max=1.25, phase_max=1.00, mon_shift_err=0.72, mon_phase_err=0.62,
        seg_mode="interleaved_radial", n_vessels=(3, 4), wall_thick_range=(0.95, 1.45),
        texture_amp=0.060, coil_kappa=0.28, scale_b=0.92,
        description="Minimal 14x14 ACS window stressing kernel and coil sensitivity calibration.",
    ),
    RegimeSpec(
        name="R08_high_noise_low_snr",
        N=72, C=6, nacs=20, J=6,
        accel_range=(5.0, 5.8), noise_range=(0.0102, 0.0126),
        coil_amp_drift=0.18, coil_phase_drift=0.26, common_phase_amp=0.45,
        shift_max=1.20, phase_max=1.00, mon_shift_err=0.70, mon_phase_err=0.55,
        seg_mode="interleaved_spiral", n_vessels=(3, 4), wall_thick_range=(1.00, 1.50),
        texture_amp=0.052, coil_kappa=0.28, scale_b=1.02,
        description="Elevated Gaussian measurement noise (0.0102-0.0126) testing SNR vs detail.",
    ),
    RegimeSpec(
        name="R09_thin_eccentric_vessels",
        N=84, C=8, nacs=18, J=8,
        accel_range=(5.8, 7.0), noise_range=(0.0050, 0.0070),
        coil_amp_drift=0.20, coil_phase_drift=0.28, common_phase_amp=0.48,
        shift_max=1.35, phase_max=1.10, mon_shift_err=0.78, mon_phase_err=0.62,
        seg_mode="vd_scattered", n_vessels=(4, 5), wall_thick_range=(0.82, 1.25),
        texture_amp=0.072, coil_kappa=0.30, scale_b=0.92,
        description="Thin-walled eccentric vessels with high wall-to-lumen contrast and tissue texture.",
    ),
    RegimeSpec(
        name="R10_many_segments_fragmented",
        N=80, C=8, nacs=18, J=12,
        accel_range=(5.5, 6.8), noise_range=(0.0052, 0.0072),
        coil_amp_drift=0.20, coil_phase_drift=0.28, common_phase_amp=0.48,
        shift_max=1.65, phase_max=1.38, mon_shift_err=0.98, mon_phase_err=0.82,
        seg_mode="vd_scattered", n_vessels=(3, 4), wall_thick_range=(0.95, 1.45),
        texture_amp=0.062, coil_kappa=0.30, scale_b=0.92,
        description="Maximum 12 fragmented segments with uncorrelated large shift and phase jumps.",
    ),
    RegimeSpec(
        name="R11_strong_phase_topology",
        N=76, C=7, nacs=18, J=7,
        accel_range=(5.5, 6.6), noise_range=(0.0052, 0.0072),
        coil_amp_drift=0.24, coil_phase_drift=0.42, common_phase_amp=0.82,
        shift_max=1.45, phase_max=1.28, mon_shift_err=0.88, mon_phase_err=0.76,
        seg_mode="interleaved_spiral", n_vessels=(3, 4), wall_thick_range=(0.95, 1.45),
        texture_amp=0.064, coil_kappa=0.28, scale_b=0.92,
        description="Steep smooth object phase and coil phase ramps stressing phase quadrature.",
    ),
    RegimeSpec(
        name="R12_compound_stress",
        N=88, C=8, nacs=16, J=10,
        accel_range=(7.0, 8.2), noise_range=(0.0075, 0.0098),
        coil_amp_drift=0.26, coil_phase_drift=0.38, common_phase_amp=0.62,
        shift_max=1.80, phase_max=1.45, mon_shift_err=1.05, mon_phase_err=0.88,
        seg_mode="vd_scattered", n_vessels=(4, 5), wall_thick_range=(0.88, 1.35),
        texture_amp=0.065, coil_kappa=0.30, scale_b=0.96,
        description="Compound stress combining high acceleration, noise, coil drift, large motion, thin walls.",
    ),
)

PLANES_PER_REGIME = 8
BASE_SEED = 202617100


def _fft2c_unitary(x: np.ndarray) -> np.ndarray:
    """Exact unitary centered 2D DFT matching CONTRACT.md and utils.fft."""
    _, nx, ny = x.shape
    y = np.fft.ifftshift(x, axes=1)
    y = np.fft.fft(y, axis=1)
    y = np.fft.fftshift(y, axes=1) / np.sqrt(nx)
    y = np.fft.ifftshift(y, axes=2)
    y = np.fft.fft(y, axis=2)
    y = np.fft.fftshift(y, axes=2) / np.sqrt(ny)
    return y


def _phase_field(labels: np.ndarray, poses: np.ndarray) -> np.ndarray:
    h, w = labels.shape
    y, x = np.ogrid[:h, :w]
    dy, dx, angle = poses[labels.clip(min=0)].transpose(2, 0, 1)
    return np.exp(1j * (angle - 2.0 * np.pi * ((y - h // 2) * dy / h + (x - w // 2) * dx / w)))


def _smooth_b0_field(N: int, rng: np.random.Generator, scale: float) -> np.ndarray:
    """Physically realistic smooth B0 / coil-loading drift field over a 4-6 cm FOV."""
    t = np.linspace(-1.0, 1.0, N, dtype=np.float64)
    Y, X = np.meshgrid(t, t, indexing="ij")
    f = (
        rng.normal(0.0, 0.70) * Y
        + rng.normal(0.0, 0.70) * X
        + rng.normal(0.0, 0.35) * (Y ** 2 - 1.0 / 3.0)
        + rng.normal(0.0, 0.35) * (X ** 2 - 1.0 / 3.0)
        + rng.normal(0.0, 0.35) * (X * Y)
        + rng.normal(0.0, 0.12) * (Y ** 3 - 0.6 * Y)
        + rng.normal(0.0, 0.12) * (X ** 3 - 0.6 * X)
    )
    mask = (Y ** 2 + X ** 2) <= 0.64
    f -= float(np.mean(f[mask]))
    std = float(np.std(f[mask]))
    if std > 1e-12:
        f = f * (scale / std)
    return f


def _generate_phantom_and_W(
    N: int,
    rng: np.random.Generator,
    n_vessels_range: tuple,
    wall_thick_range: tuple,
    texture_amp: float,
    scale_b: float,
):
    """Build piecewise-smooth tissue + bright thin vessel walls around dark lumens
    with 3x3 equal-area subpixel integration and exact W mask prior to smoothing."""
    sub = 3
    offs = np.array([-1.0 / 3.0, 0.0, 1.0 / 3.0], dtype=np.float64)
    coords = (np.arange(N, dtype=np.float64)[:, None] + offs[None, :]).reshape(-1)
    Y, X = np.meshgrid(coords, coords, indexing="ij")

    cy0 = N / 2.0 + rng.uniform(-0.045 * N, 0.045 * N)
    cx0 = N / 2.0 + rng.uniform(-0.045 * N, 0.045 * N)
    ang0 = rng.uniform(0.0, np.pi)
    ry0 = rng.uniform(0.36, 0.42) * N
    rx0 = rng.uniform(0.34, 0.41) * N
    ca, sa = np.cos(ang0), np.sin(ang0)
    u0 = (Y - cy0) * ca + (X - cx0) * sa
    v0 = -(Y - cy0) * sa + (X - cx0) * ca
    body = (u0 / ry0) ** 2 + (v0 / rx0) ** 2 <= 1.0

    yn = (Y - N / 2.0) / (N / 2.0)
    xn = (X - N / 2.0) / (N / 2.0)
    base_val = rng.uniform(0.48, 0.62)
    shading = 1.0 + rng.uniform(-0.10, 0.10) * yn + rng.uniform(-0.10, 0.10) * xn

    tex = np.zeros_like(Y)
    for _ in range(4):
        ky = rng.uniform(2.0, 5.2)
        kx = rng.uniform(2.0, 5.2)
        ph = rng.uniform(0.0, 2.0 * np.pi)
        tex += rng.normal(0.0, 0.5) * np.cos(np.pi * (ky * yn + kx * xn) + ph)
    tex = tex / (float(np.std(tex)) + 1e-8) * texture_amp

    img_sub = np.where(body, np.clip(base_val * shading + tex, 0.14, 1.25), 0.0)

    n_comp = int(rng.integers(3, 6))
    for k in range(n_comp):
        rr = rng.uniform(0.05, 0.22) * N
        th = rng.uniform(0.0, 2.0 * np.pi)
        ccy = cy0 + rr * np.sin(th)
        ccx = cx0 + rr * np.cos(th)
        ra = rng.uniform(0.09, 0.20) * N
        rb = rng.uniform(0.07, 0.17) * N
        ang = rng.uniform(0.0, np.pi)
        u = (Y - ccy) * np.cos(ang) + (X - ccx) * np.sin(ang)
        v = -(Y - ccy) * np.sin(ang) + (X - ccx) * np.cos(ang)
        m = body & (((u / ra) ** 2 + (v / rb) ** 2) <= 1.0)
        val = rng.uniform(0.18, 0.30) if k == 0 else rng.uniform(0.54, 0.84)
        grad_c = 1.0 + rng.uniform(-0.08, 0.08) * (u / ra) + rng.uniform(-0.08, 0.08) * (v / rb)
        img_sub = np.where(m, np.clip(val * grad_c + 0.55 * tex, 0.05, 1.25), img_sub)

    n_vessels = int(rng.integers(n_vessels_range[0], n_vessels_range[1] + 1))
    vessels = []
    W_sub = np.zeros_like(body, dtype=bool)

    for _ in range(n_vessels * 30):
        if len(vessels) >= n_vessels:
            break
        rr = rng.uniform(0.04, 0.24) * N
        th = rng.uniform(0.0, 2.0 * np.pi)
        vy = cy0 + rr * np.sin(th)
        vx = cx0 + rr * np.cos(th)
        ub = (vy - cy0) * ca + (vx - cx0) * sa
        vb = -(vy - cy0) * sa + (vx - cx0) * ca
        if (ub / (ry0 * 0.72)) ** 2 + (vb / (rx0 * 0.72)) ** 2 > 1.0:
            continue
        a_in = rng.uniform(1.8, 3.2) * (N / 72.0)
        b_in = a_in * rng.uniform(0.78, 1.0)
        wt = rng.uniform(wall_thick_range[0], wall_thick_range[1])
        a_out = a_in + wt
        b_out = b_in + wt * rng.uniform(0.85, 1.15)
        if any(np.hypot(vy - ov[0], vx - ov[1]) < (a_out + ov[2] + 3.0) for ov in vessels):
            continue

        vang = rng.uniform(0.0, np.pi)
        ecc_frac = rng.uniform(0.0, 0.35)
        ecc_ang = rng.uniform(0.0, 2.0 * np.pi)
        dy_l = ecc_frac * wt * np.sin(ecc_ang)
        dx_l = ecc_frac * wt * np.cos(ecc_ang)
        vessels.append((vy, vx, a_out, b_out))

        u = (Y - vy) * np.cos(vang) + (X - vx) * np.sin(vang)
        v = -(Y - vy) * np.sin(vang) + (X - vx) * np.cos(vang)
        r_out = np.sqrt((u / a_out) ** 2 + (v / b_out) ** 2)
        # Outer vessel contour expanded by 1.1 pixels in local elliptical radial coordinate
        r_exp = np.sqrt((u / (a_out + 1.1)) ** 2 + (v / (b_out + 1.1)) ** 2)
        W_sub |= (r_exp <= 1.0)

        ul = u - dy_l
        vl = v - dx_l
        r_in = np.sqrt((ul / a_in) ** 2 + (vl / b_in) ** 2)

        wall_mask = (r_out <= 1.0) & (r_in > 1.0)
        lumen_mask = r_in <= 1.0
        wall_base = rng.uniform(0.95, 1.16)
        theta_v = np.arctan2(v, u)
        plaque_ang = rng.uniform(0.0, 2.0 * np.pi)
        wall_val = wall_base * (1.0 + rng.uniform(0.04, 0.14) * np.cos(theta_v - plaque_ang))
        lumen_val = rng.uniform(0.02, 0.08)

        img_sub = np.where(wall_mask, wall_val, img_sub)
        img_sub = np.where(lumen_mask, lumen_val, img_sub)

    assert len(vessels) >= 1, "At least one vessel must be placed"
    b = (img_sub.reshape(N, sub, N, sub).mean(axis=(1, 3)) * scale_b).astype(np.float64)
    W = (W_sub.reshape(N, sub, N, sub).sum(axis=(1, 3)) >= 5)
    assert np.any(W) and np.all(b >= 0.0)
    return b, W


def _generate_coils(
    N: int,
    C: int,
    rng: np.random.Generator,
    amp_drift: float,
    phase_drift: float,
    common_phase_amp: float,
    coil_kappa: float,
):
    """Smooth phased-array loop nominal sensitivities and drifted effective receive field."""
    t = np.linspace(-1.0, 1.0, N, dtype=np.float64)
    Y, X = np.meshgrid(t, t, indexing="ij")
    base_ang = rng.uniform(0.0, 2.0 * np.pi)

    S_nom = np.zeros((C, N, N), dtype=np.complex128)
    for c in range(C):
        th = base_ang + 2.0 * np.pi * c / float(C) + rng.uniform(-0.08, 0.08)
        rad = rng.uniform(1.45, 1.75)
        cy = rad * np.sin(th)
        cx = rad * np.cos(th)
        d2 = (Y - cy) ** 2 + (X - cx) ** 2
        kappa = coil_kappa * rng.uniform(0.92, 1.08)
        mag = np.exp(-kappa * d2)
        ph = (
            0.38 * (np.sin(th) * Y + np.cos(th) * X)
            + 0.25 * (np.cos(th) * Y - np.sin(th) * X)
            + rng.uniform(-np.pi, np.pi)
        )
        S_nom[c] = mag * np.exp(1j * ph)
    S_nom /= np.sqrt(np.sum(np.abs(S_nom) ** 2, axis=0, keepdims=True))

    common_ph = _smooth_b0_field(N, rng, common_phase_amp)
    S_eff = np.zeros_like(S_nom)
    for c in range(C):
        da = _smooth_b0_field(N, rng, amp_drift)
        dp = _smooth_b0_field(N, rng, phase_drift) + rng.uniform(-0.40, 0.40)
        S_eff[c] = S_nom[c] * np.exp(da + 1j * (dp + common_ph))
    S_eff /= np.sqrt(np.sum(np.abs(S_eff) ** 2, axis=0, keepdims=True))
    return S_nom, S_eff


def _generate_sampling_and_segments(
    N: int,
    nacs: int,
    J: int,
    accel_range: tuple,
    seg_mode: str,
    rng: np.random.Generator,
) -> np.ndarray:
    labels = np.full((N, N), -1, dtype=np.int64)
    a0 = (N - nacs) // 2
    a1 = a0 + nacs
    acs_mask = np.zeros((N, N), dtype=bool)
    acs_mask[a0:a1, a0:a1] = True
    labels[acs_mask] = 0

    target_R = rng.uniform(accel_range[0], accel_range[1])
    total_target = int(round((N * N) / target_R))
    n_acs_pts = nacs * nacs
    max_total = int(np.floor((N * N) / 4.05))
    min_total = int(np.ceil((N * N) / 9.95))
    total_pts = int(np.clip(max(total_target, n_acs_pts + J * 18), min_total, max_total))
    n_extra = total_pts - n_acs_pts

    y = np.arange(N, dtype=np.float64) - N // 2
    x = np.arange(N, dtype=np.float64) - N // 2
    Y, X = np.meshgrid(y, x, indexing="ij")
    R_norm = np.hypot(Y, X) / (N / 2.0)

    out_coords = np.argwhere(~acs_mask)
    r_out = R_norm[~acs_mask]
    power = rng.uniform(1.5, 2.2)
    weights = 1.0 / (0.18 + r_out ** 2) ** (power / 2.0)
    weights /= weights.sum()

    chosen_idx = rng.choice(len(out_coords), size=n_extra, replace=False, p=weights)
    pts = out_coords[chosen_idx]

    py = pts[:, 0] - N // 2
    px = pts[:, 1] - N // 2
    ang = np.arctan2(py, px)
    rad = np.hypot(py, px)

    if seg_mode == "interleaved_radial":
        rot = rng.uniform(0.0, 2.0 * np.pi)
        n_spokes = J * 3
        spoke = np.floor(((ang + rot) % (2.0 * np.pi)) / (2.0 * np.pi) * n_spokes).astype(np.int64)
        seg_ids = (spoke % J) + 1
    elif seg_mode == "interleaved_spiral":
        rot = rng.uniform(0.0, 2.0 * np.pi)
        twist = rng.uniform(0.12, 0.24)
        phase_s = (ang + rot + twist * rad) % (2.0 * np.pi)
        seg_ids = np.floor(phase_s / (2.0 * np.pi) * J).astype(np.int64) + 1
    elif seg_mode == "interleaved_bands":
        coord = pts[:, 0] if rng.random() < 0.5 else pts[:, 1]
        seg_ids = (coord % J) + 1
    else:
        seg_ids = rng.integers(1, J + 1, size=n_extra, dtype=np.int64)

    # Permute segment IDs to guarantee zero temporal smoothness across indices
    perm = rng.permutation(J) + 1
    seg_ids = perm[seg_ids - 1]

    for j in range(1, J + 1):
        cnt = int(np.sum(seg_ids == j))
        if cnt < 12:
            counts = np.array([int(np.sum(seg_ids == k)) for k in range(1, J + 1)])
            big = int(np.argmax(counts)) + 1
            big_idx = np.where(seg_ids == big)[0]
            seg_ids[big_idx[: (12 - cnt)]] = j

    labels[pts[:, 0], pts[:, 1]] = seg_ids
    ratio = (N * N) / float(np.sum(labels >= 0))
    assert 4.0 <= ratio <= 10.0, f"Sampling ratio out of contract bounds: {ratio}"
    for j in range(J + 1):
        assert np.any(labels == j), f"Segment {j} has no samples"
    return labels


def _generate_poses_and_monitor(
    J: int,
    shift_max: float,
    phase_max: float,
    mon_shift_err: float,
    mon_phase_err: float,
    rng: np.random.Generator,
):
    true_pose = np.zeros((J + 1, 3), dtype=np.float64)
    monitor = np.zeros((J + 1, 3), dtype=np.float64)
    for j in range(1, J + 1):
        true_pose[j, 0] = rng.uniform(-shift_max, shift_max)
        true_pose[j, 1] = rng.uniform(-shift_max, shift_max)
        true_pose[j, 2] = rng.uniform(-phase_max, phase_max)
        for k, (emax, mlim) in enumerate([(mon_shift_err, 2.95), (mon_shift_err, 2.95), (mon_phase_err, 3.00)]):
            lo = max(-emax, -mlim - true_pose[j, k])
            hi = min(emax, mlim - true_pose[j, k])
            monitor[j, k] = true_pose[j, k] + rng.uniform(lo, hi)
    return true_pose, monitor


def generate_scan(spec: RegimeSpec, plane_idx: int, seed_offset: int = 0) -> dict:
    """Generate one independent scan + hidden ground truth strictly obeying CONTRACT.md."""
    reg_idx = REGIMES.index(spec)
    seed = BASE_SEED + seed_offset + reg_idx * 1000 + plane_idx
    rng = np.random.default_rng(seed)

    assert 64 <= spec.N <= 96 and spec.N % 2 == 0
    assert 4 <= spec.C <= 10
    assert 14 <= spec.nacs <= 22 and spec.nacs % 2 == 0
    assert 4 <= spec.J <= 12

    b, W = _generate_phantom_and_W(
        spec.N, rng, spec.n_vessels, spec.wall_thick_range, spec.texture_amp, spec.scale_b
    )
    S_nom, S_eff = _generate_coils(
        spec.N, spec.C, rng,
        spec.coil_amp_drift, spec.coil_phase_drift, spec.common_phase_amp, spec.coil_kappa,
    )
    T = (S_eff * b[None, :, :]).astype(np.complex128)
    labels = _generate_sampling_and_segments(
        spec.N, spec.nacs, spec.J, spec.accel_range, spec.seg_mode, rng
    )
    true_pose, monitor = _generate_poses_and_monitor(
        spec.J, spec.shift_max, spec.phase_max, spec.mon_shift_err, spec.mon_phase_err, rng
    )
    noise_std = float(rng.uniform(spec.noise_range[0], spec.noise_range[1]))
    assert 0.003 <= noise_std <= 0.015

    M = labels >= 0
    H_true = _fft2c_unitary(T) * _phase_field(labels, true_pose)[None, :, :]
    eps = rng.normal(0.0, noise_std, size=T.shape) + 1j * rng.normal(0.0, noise_std, size=T.shape)
    data = np.where(M[None, :, :], H_true + eps, 0.0 + 0.0j).astype(np.complex128)

    # Contract sanity assertions
    assert data.dtype == np.complex128 and data.shape == (spec.C, spec.N, spec.N)
    assert labels.dtype == np.int64 and labels.shape == (spec.N, spec.N)
    assert S_nom.dtype == np.complex128 and S_nom.shape == (spec.C, spec.N, spec.N)
    assert monitor.dtype == np.float64 and monitor.shape == (spec.J + 1, 3)
    assert np.all(monitor[0] == 0.0)
    assert np.all(data[:, ~M] == 0.0)
    assert np.max(np.abs(np.sum(np.abs(S_nom) ** 2, axis=0) - 1.0)) < 1e-12

    return {
        "scan": {
            "data": data,
            "labels": labels,
            "nacs": int(spec.nacs),
            "nominal": S_nom,
            "monitor": monitor,
            "noise": float(noise_std),
        },
        "truth": {
            "T": T,
            "W": W,
            "true_pose": true_pose,
        },
        "meta": {
            "regime": spec.name,
            "plane": plane_idx,
            "seed": seed,
            "N": spec.N,
            "C": spec.C,
            "nacs": spec.nacs,
            "J": spec.J,
            "accel": float((spec.N * spec.N) / np.sum(M)),
            "noise": float(noise_std),
        },
    }


def generate_zero_site_edge_scan() -> dict:
    """Edge-case scan where several sampled sites (labels >= 0) have exact 0+0j value."""
    case = generate_scan(REGIMES[0], plane_idx=0, seed_offset=900000)
    data = case["scan"]["data"].copy()
    labels = case["scan"]["labels"]
    non_acs = np.argwhere(labels > 0)
    # Force 6 sampled sites to exact 0+0j across all coils
    for idx in non_acs[:6]:
        data[:, idx[0], idx[1]] = 0.0 + 0.0j
    case["scan"]["data"] = data
    return case
