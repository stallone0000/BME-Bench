"""Independent synthetic postoperative multi-modal brain MRI crop generator.

Designed strictly from CONTRACT.md specifications:
- Shape: (28, 28, 28) isotropic 1 mm voxels, (z, y, x) order, origin at voxel (0,0,0) center.
- Channels: 0=T1ce, 1=T1, 2=FLAIR, 3=T2.
- Labels: 0=parenchyma, 1=necrotic/nonenhancing core, 2=edema, 3=enhancing (ET), 4=cavity.
- WT={1,2,3}, TC={1,3}, ET={3}. Cavity belongs to none.
- Single dominant lesion, center offset <= 3 mm per axis, WT diameter 14-22 mm, TC diameter 9-14 mm.
- Irregular non-concentric/possibly disconnected patchy ET rim, fluid cavity interrupting rim.
- Clean target: atlas + PSF * (signature[label] + local biological variability).
- PSF: isotropic Gaussian, integer support [-floor(4*psf+0.5), +floor(4*psf+0.5)],
  normalized per axis, half-sample symmetric reflection (mode='reflect').
- Corruptions on observed scan only:
  1. Sequence-dependent smooth multiplicative receive fields B_m(z,y,x).
  2. Phase-encode ghosts wrapping along y (axis 1).
  3. Spatially varying Rician magnitude noise with nominal per-quadrature std noise[m].
"""
import math
import numpy as np
from scipy.ndimage import convolve1d, gaussian_filter

# All 15 nonempty subsets of {0, 1, 2, 3} with exact CONTRACT.md exam counts (total = 262)
REGIMES = [
    # Single-sequence regimes (80 + 24 + 24 + 24 = 152)
    ("R01_T1ce_only",           (True,  False, False, False), 80, "F02_t1ce_only_adversarial"),
    ("R02_T1_only",             (False, True,  False, False), 24, "F03_t1_only_hard_et"),
    ("R03_FLAIR_only",          (False, False, True,  False), 24, "F04_flair_only_pv_trap"),
    ("R04_T2_only",             (False, False, False, True ), 24, "F05_t2_only_cavity_pv_trap"),
    # Dual-sequence regimes (6 * 10 = 60)
    ("R05_T1ce_T1",             (True,  True,  False, False), 10, "F06_dual_contrast_cross_modal"),
    ("R06_T1ce_FLAIR",          (True,  False, True,  False), 10, "F06_dual_contrast_cross_modal"),
    ("R07_T1ce_T2",             (True,  False, False, True ), 10, "F06_dual_contrast_cross_modal"),
    ("R08_T1_FLAIR",            (False, True,  True,  False), 10, "F06_dual_contrast_cross_modal"),
    ("R09_T1_T2",               (False, True,  False, True ), 10, "F06_dual_contrast_cross_modal"),
    ("R10_FLAIR_T2",            (False, False, True,  True ), 10, "F06_dual_contrast_cross_modal"),
    # Triple- and quad-sequence regimes (5 * 10 = 50)
    ("R11_T1ce_T1_FLAIR",       (True,  True,  True,  False), 10, "F07_triple_and_full_recovery"),
    ("R12_T1ce_T1_T2",          (True,  True,  False, True ), 10, "F07_triple_and_full_recovery"),
    ("R13_T1ce_FLAIR_T2",       (True,  False, True,  True ), 10, "F07_triple_and_full_recovery"),
    ("R14_T1_FLAIR_T2",         (False, True,  True,  True ), 10, "F07_triple_and_full_recovery"),
    ("R15_ALL4",                (True,  True,  True,  True ), 10, "F07_triple_and_full_recovery"),
]

# Base clinical contrast signature (5 labels x 4 sequences: T1ce, T1, FLAIR, T2)
BASE_SIGNATURE = np.array([
    [ 0.00,  0.00,  0.00,  0.00],  # 0: unaffected parenchyma
    [-0.15, -0.20,  0.10,  0.29],  # 1: necrotic / nonenhancing core
    [-0.09, -0.09,  0.32,  0.24],  # 2: surrounding edema
    [ 0.39, -0.04,  0.20,  0.10],  # 3: enhancing tumor (ET)
    [-0.31, -0.32, -0.24,  0.42],  # 4: resection cavity
], dtype=np.float64)

# Per-sequence gray/white matter baseline intensities for normal parenchyma
WM_BASE = np.array([0.62, 0.60, 0.48, 0.45], dtype=np.float64)
GM_BASE = np.array([0.50, 0.48, 0.56, 0.58], dtype=np.float64)


def psf_kernel_1d(sigma: float) -> np.ndarray:
    r = int(math.floor(4.0 * sigma + 0.5))
    if r <= 0 or sigma <= 0.0:
        return np.array([1.0], dtype=np.float64)
    k = np.arange(-r, r + 1, dtype=np.float64)
    w = np.exp(-0.5 * (k / sigma) ** 2)
    w /= w.sum()
    return w


def blur_psf_3d(vol: np.ndarray, sigma: float) -> np.ndarray:
    """Apply exact separable isotropic Gaussian PSF with half-sample symmetric reflection."""
    w = psf_kernel_1d(sigma)
    if w.size == 1:
        return vol.copy()
    out = convolve1d(vol, w, axis=-3, mode="reflect")
    out = convolve1d(out, w, axis=-2, mode="reflect")
    out = convolve1d(out, w, axis=-1, mode="reflect")
    return out


def _random_rotation(rng: np.random.Generator) -> np.ndarray:
    M = rng.normal(size=(3, 3))
    Q, R = np.linalg.qr(M)
    Q = Q * np.sign(np.diag(R))
    if np.linalg.det(Q) < 0:
        Q[:, 0] = -Q[:, 0]
    return Q


def _smooth_field(rng: np.random.Generator, shape, sigma: float) -> np.ndarray:
    raw = rng.normal(size=shape)
    fld = gaussian_filter(raw, sigma=sigma, mode="reflect")
    std = fld.std()
    if std > 1e-12:
        fld = (fld - fld.mean()) / std
    return fld


def _generate_atlas(rng: np.random.Generator, shape=(28, 28, 28)) -> np.ndarray:
    """Generate clean normal-tissue atlas with GM/WM interfaces and correlated texture."""
    D, H, W = shape
    zz, yy, xx = np.meshgrid(
        np.linspace(-1.0, 1.0, D),
        np.linspace(-1.0, 1.0, H),
        np.linspace(-1.0, 1.0, W),
        indexing="ij",
    )
    # Cortical/subcortical GM/WM interface via low-freq harmonics + smooth random deformation
    dir1 = rng.normal(size=3)
    dir1 /= np.linalg.norm(dir1) + 1e-9
    dir2 = rng.normal(size=3)
    dir2 /= np.linalg.norm(dir2) + 1e-9
    freq1 = rng.uniform(1.6, 2.8)
    freq2 = rng.uniform(1.2, 2.2)
    ph1 = rng.uniform(0.0, 2.0 * math.pi)
    ph2 = rng.uniform(0.0, 2.0 * math.pi)
    ribbon = (
        0.55 * np.sin(freq1 * (dir1[0] * zz + dir1[1] * yy + dir1[2] * xx) + ph1)
        + 0.35 * np.cos(freq2 * (dir2[0] * zz + dir2[1] * yy + dir2[2] * xx) + ph2)
        + 0.55 * _smooth_field(rng, shape, sigma=3.5)
    )
    wm_frac = 0.5 * (1.0 + np.tanh(2.4 * ribbon))  # smooth GM/WM interfaces

    shared_tex = _smooth_field(rng, shape, sigma=2.2)
    atlas = np.empty((4, D, H, W), dtype=np.float64)
    for m in range(4):
        seq_shift = rng.uniform(-0.035, 0.035)
        wm_val = WM_BASE[m] + seq_shift + rng.uniform(-0.02, 0.02)
        gm_val = GM_BASE[m] + seq_shift + rng.uniform(-0.02, 0.02)
        seq_tex = _smooth_field(rng, shape, sigma=2.8)
        vol = gm_val + (wm_val - gm_val) * wm_frac + 0.022 * shared_tex + 0.015 * seq_tex
        atlas[m] = np.clip(vol, 0.36, 0.84)
    return atlas


def _generate_lesion_labels(rng: np.random.Generator, shape=(28, 28, 28)) -> np.ndarray:
    """Generate irregular, non-concentric postoperative brain tumor labels in {0..4}."""
    D, H, W = shape
    cz0, cy0, cx0 = (D - 1) / 2.0, (H - 1) / 2.0, (W - 1) / 2.0
    zz, yy, xx = np.meshgrid(
        np.arange(D, dtype=np.float64),
        np.arange(H, dtype=np.float64),
        np.arange(W, dtype=np.float64),
        indexing="ij",
    )

    for _attempt in range(32):
        # Single dominant lesion center displacement <= 3 mm per axis
        offset = rng.uniform(-2.8, 2.8, size=3)
        center = np.array([cz0, cy0, cx0]) + offset

        # WT diameter 14-22 mm -> radii 7.0-11.0 mm; TC diameter 9-14 mm -> radii 4.5-7.0 mm
        wt_diam = rng.uniform(15.0, 21.2)
        tc_diam = rng.uniform(max(9.2, 0.52 * wt_diam), min(13.8, 0.72 * wt_diam))
        r_wt = 0.5 * wt_diam
        r_tc = 0.5 * tc_diam

        # Anisotropic semi-axes with random 3D orientation
        R_wt = _random_rotation(rng)
        ax_wt = rng.uniform(0.84, 1.18, size=3)
        ax_wt = ax_wt / np.cbrt(ax_wt.prod()) * r_wt

        R_tc = _random_rotation(rng)
        ax_tc = rng.uniform(0.84, 1.18, size=3)
        ax_tc = ax_tc / np.cbrt(ax_tc.prod()) * r_tc

        # Non-concentric core center shifted inside WT
        tc_shift = rng.uniform(-1.5, 1.5, size=3)
        tc_center = center + tc_shift

        # Irregular smooth boundary deformations
        def_wt = _smooth_field(rng, shape, sigma=3.6) * rng.uniform(0.10, 0.17)
        def_tc = _smooth_field(rng, shape, sigma=3.2) * rng.uniform(0.08, 0.15)
        def_nec = _smooth_field(rng, shape, sigma=2.8) * rng.uniform(0.08, 0.15)

        coords_wt = np.stack([zz - center[0], yy - center[1], xx - center[2]], axis=-1) @ R_wt
        dist_wt = np.sqrt(
            (coords_wt[..., 0] / ax_wt[0]) ** 2
            + (coords_wt[..., 1] / ax_wt[1]) ** 2
            + (coords_wt[..., 2] / ax_wt[2]) ** 2
        ) + def_wt

        coords_tc = np.stack([zz - tc_center[0], yy - tc_center[1], xx - tc_center[2]], axis=-1) @ R_tc
        dist_tc = np.sqrt(
            (coords_tc[..., 0] / ax_tc[0]) ** 2
            + (coords_tc[..., 1] / ax_tc[1]) ** 2
            + (coords_tc[..., 2] / ax_tc[2]) ** 2
        ) + def_tc

        # Necrotic core occupies inner part of TC, slightly eccentric
        nec_shift = rng.uniform(-0.8, 0.8, size=3)
        nec_scale = rng.uniform(0.56, 0.70)
        coords_nec = np.stack([
            zz - (tc_center[0] + nec_shift[0]),
            yy - (tc_center[1] + nec_shift[1]),
            xx - (tc_center[2] + nec_shift[2]),
        ], axis=-1) @ R_tc
        dist_nec = np.sqrt(
            (coords_nec[..., 0] / (ax_tc[0] * nec_scale)) ** 2
            + (coords_nec[..., 1] / (ax_tc[1] * nec_scale)) ** 2
            + (coords_nec[..., 2] / (ax_tc[2] * nec_scale)) ** 2
        ) + def_nec

        # Patchy enhancement modulation around the rim (can create disconnected arcs/nodules)
        patch_field = _smooth_field(rng, shape, sigma=3.0)
        patch_thresh = rng.uniform(-0.95, -0.25)  # ~60-83% of rim enhances

        wt_mask = (dist_wt <= 1.0) | (dist_tc <= 1.0)
        tc_mask = dist_tc <= 1.0
        nec_mask = tc_mask & ((dist_nec <= 1.0) | (patch_field < patch_thresh))
        et_mask = tc_mask & (~nec_mask)
        ed_mask = wt_mask & (~tc_mask)

        # Postoperative fluid resection cavity interrupting the rim on one side
        cav_dir = rng.normal(size=3)
        cav_dir /= np.linalg.norm(cav_dir) + 1e-9
        cav_dist_from_tc = rng.uniform(0.60, 0.98) * r_tc
        cav_center = tc_center + cav_dir * cav_dist_from_tc
        R_cav = _random_rotation(rng)
        r_cav = rng.uniform(2.8, 4.4)
        ax_cav = rng.uniform(0.82, 1.20, size=3)
        ax_cav = ax_cav / np.cbrt(ax_cav.prod()) * r_cav
        def_cav = _smooth_field(rng, shape, sigma=2.8) * rng.uniform(0.08, 0.14)
        coords_cav = np.stack([
            zz - cav_center[0], yy - cav_center[1], xx - cav_center[2]
        ], axis=-1) @ R_cav
        dist_cav = np.sqrt(
            (coords_cav[..., 0] / ax_cav[0]) ** 2
            + (coords_cav[..., 1] / ax_cav[1]) ** 2
            + (coords_cav[..., 2] / ax_cav[2]) ** 2
        ) + def_cav
        cav_mask = dist_cav <= 1.0

        labels = np.zeros(shape, dtype=np.int64)
        labels[ed_mask] = 2
        labels[nec_mask] = 1
        labels[et_mask] = 3
        labels[cav_mask] = 4  # cavity overrides tumor and interrupts rim

        n_et = int((labels == 3).sum())
        n_nec = int((labels == 1).sum())
        n_ed = int((labels == 2).sum())
        n_cav = int((labels == 4).sum())
        n_bg = int((labels == 0).sum())
        # Ensure well-posed exam with all 3 tumor regions + cavity + adequate background
        if n_et >= 110 and n_nec >= 90 and n_ed >= 300 and n_cav >= 70 and n_bg >= 12000:
            return labels

    raise RuntimeError("Failed to sample valid lesion geometry")


def _generate_signature(rng: np.random.Generator) -> np.ndarray:
    """Generate site-calibrated signature panel around clinical brain MRI contrasts."""
    sig = BASE_SIGNATURE.copy()
    jitter = rng.uniform(-0.020, 0.020, size=(5, 4))
    jitter[0, :] = 0.0
    sig = sig + jitter
    # Preserve clinical tissue separation constraints
    sig[0, :] = 0.0
    # T1ce: cavity < core < edema < 0 < ET
    sig[4, 0] = min(sig[4, 0], sig[1, 0] - 0.11)
    sig[1, 0] = min(sig[1, 0], sig[2, 0] - 0.05)
    sig[2, 0] = min(sig[2, 0], -0.075)
    sig[3, 0] = max(sig[3, 0], 0.34)
    # T1: cavity < core < edema < ET < 0
    sig[4, 1] = min(sig[4, 1], sig[1, 1] - 0.09)
    sig[1, 1] = min(sig[1, 1], sig[2, 1] - 0.09)
    sig[2, 1] = min(sig[2, 1], sig[3, 1] - 0.045)
    sig[3, 1] = np.clip(sig[3, 1], -0.06, -0.025)
    # FLAIR: cavity < 0 < core < ET < edema
    sig[4, 2] = min(sig[4, 2], -0.20)
    sig[1, 2] = np.clip(sig[1, 2], 0.08, 0.13)
    sig[3, 2] = max(sig[3, 2], sig[1, 2] + 0.08)
    sig[2, 2] = max(sig[2, 2], sig[3, 2] + 0.09)
    # T2: 0 < ET < edema < core < cavity
    sig[3, 3] = np.clip(sig[3, 3], 0.08, 0.13)
    sig[2, 3] = max(sig[2, 3], sig[3, 3] + 0.11)
    sig[1, 3] = max(sig[1, 3], sig[2, 3] + 0.045)
    sig[4, 3] = max(sig[4, 3], sig[1, 3] + 0.10)
    return sig


def _generate_bias_field(rng: np.random.Generator, shape=(28, 28, 28), strength: float = 1.0) -> np.ndarray:
    """Smooth sequence-dependent multiplicative receive field B_m(z,y,x)."""
    D, H, W = shape
    zz, yy, xx = np.meshgrid(
        np.linspace(-1.0, 1.0, D),
        np.linspace(-1.0, 1.0, H),
        np.linspace(-1.0, 1.0, W),
        indexing="ij",
    )
    fields = np.empty((4, D, H, W), dtype=np.float64)
    for m in range(4):
        c0 = rng.uniform(-0.08, 0.08) * strength
        c1 = rng.uniform(-0.18, 0.18, size=3) * strength
        c2 = rng.uniform(-0.11, 0.11, size=6) * strength
        log_b = (
            c0
            + c1[0] * zz + c1[1] * yy + c1[2] * xx
            + c2[0] * (zz * zz - 1.0 / 3.0)
            + c2[1] * (yy * yy - 1.0 / 3.0)
            + c2[2] * (xx * xx - 1.0 / 3.0)
            + c2[3] * zz * yy + c2[4] * zz * xx + c2[5] * yy * xx
        )
        fields[m] = np.exp(np.clip(log_b, -0.45, 0.45))
    return fields


def _generate_noise_modulation(rng: np.random.Generator, shape=(28, 28, 28)) -> np.ndarray:
    """Smooth spatially varying noise g-factor map per sequence (RMS ~ 1)."""
    D, H, W = shape
    zz, yy, xx = np.meshgrid(
        np.linspace(-1.0, 1.0, D),
        np.linspace(-1.0, 1.0, H),
        np.linspace(-1.0, 1.0, W),
        indexing="ij",
    )
    r2 = zz * zz + yy * yy + xx * xx
    gmaps = np.empty((4, D, H, W), dtype=np.float64)
    for m in range(4):
        # Typical parallel-imaging elevated central g-factor + linear coil gradient
        g_lin = rng.uniform(-0.22, 0.22, size=3)
        g_cen = rng.uniform(0.05, 0.35)
        log_g = g_cen * np.exp(-1.1 * r2) + g_lin[0] * zz + g_lin[1] * yy + g_lin[2] * xx
        g = np.exp(log_g)
        g = g / math.sqrt(float(np.mean(g * g)))
        gmaps[m] = np.clip(g, 0.55, 1.75)
    return gmaps


def generate_exam(seed: int, present_tuple, shape=(28, 28, 28), difficulty_scale: float = 1.0):
    """Generate one deterministic synthetic postoperative MRI exam.

    Returns dict with:
      scan: float32 (4, D, H, W), nonnegative magnitude, zero on absent channels
      atlas: float32 (4, D, H, W)
      present: bool (4,)
      signature: float32 (5, 4)
      noise: float32 (4,) nominal per-quadrature std in scan units
      psf: float (mm)
      labels: int64 (D, H, W) ground truth pre-blur labels in 0..4
      clean: float64 (4, D, H, W) ground truth clean target intensities
      meta: dict of diagnostic regime properties
    """
    rng = np.random.default_rng(seed)
    present = np.array(present_tuple, dtype=bool)
    atlas = _generate_atlas(rng, shape=shape)
    labels = _generate_lesion_labels(rng, shape=shape)
    signature = _generate_signature(rng)

    # PSF standard deviation (mm)
    psf = float(rng.uniform(0.55, 0.88))

    # Local biological variability around panel values on pathological voxels (smoothly correlated)
    bio_std = float(rng.uniform(0.008, 0.015))
    raw_delta = np.empty((4, *shape), dtype=np.float64)
    path_mask = (labels != 0)
    for m in range(4):
        base_d = signature[labels, m]
        bio = _smooth_field(rng, shape, sigma=rng.uniform(3.5, 5.5)) * bio_std
        bio = np.clip(bio, -0.032, 0.032)
        raw_delta[m] = np.where(path_mask, base_d + bio, 0.0)

    # Apply exact isotropic Gaussian PSF blur to pathological change
    clean_delta = np.stack([blur_psf_3d(raw_delta[m], psf) for m in range(4)], axis=0)
    clean = atlas + clean_delta
    # Guarantee clean intensities stay strictly in (0.02, 1.45)
    if clean.min() < 0.02 or clean.max() > 1.45:
        clean = np.clip(clean, 0.02, 1.45)

    # Corruptions on observed scan only
    bias = _generate_bias_field(rng, shape=shape, strength=difficulty_scale)
    gmaps = _generate_noise_modulation(rng, shape=shape)
    noise_nom = rng.uniform(0.016, 0.036, size=4) * difficulty_scale

    scan = np.zeros((4, *shape), dtype=np.float64)
    ghost_info = []
    H = shape[1]
    for m in range(4):
        if not present[m]:
            ghost_info.append((0, 0.0))
            continue
        sig_coil = bias[m] * clean[m]

        # Phase-encode ghost wrapping along y (axis 1 of (z, y, x))
        # Mix of N/2 Nyquist ghosts (shift = H//2) and periodic motion ghosts
        mode = int(rng.integers(0, 3))
        if mode == 0:
            # Classic N/2 Nyquist ghost
            dy = H // 2
            amp = float(rng.choice([-1.0, 1.0]) * rng.uniform(0.05, 0.14) * difficulty_scale)
            sig_ghost = sig_coil + amp * np.roll(sig_coil, shift=dy, axis=1)
        elif mode == 1:
            # Asymmetric wrapped motion ghost at arbitrary shift
            dy = int(rng.integers(5, H - 4))
            amp = float(rng.choice([-1.0, 1.0]) * rng.uniform(0.04, 0.12) * difficulty_scale)
            sig_ghost = sig_coil + amp * np.roll(sig_coil, shift=dy, axis=1)
        else:
            # Symmetric pair of periodic phase-encode ghosts (+dy, -dy)
            dy = int(rng.integers(5, H // 2))
            amp = float(rng.choice([-1.0, 1.0]) * rng.uniform(0.035, 0.09) * difficulty_scale)
            sig_ghost = (
                sig_coil
                + amp * np.roll(sig_coil, shift=dy, axis=1)
                + amp * np.roll(sig_coil, shift=-dy, axis=1)
            )
        ghost_info.append((dy, amp))

        # Spatially varying Rician magnitude noise (nominal per-quadrature std = noise_nom[m])
        sig_eff = noise_nom[m] * gmaps[m]
        n_re = rng.normal(0.0, sig_eff)
        n_im = rng.normal(0.0, sig_eff)
        mag = np.sqrt((sig_ghost + n_re) ** 2 + n_im ** 2)
        scan[m] = np.maximum(mag, 0.0)

    return {
        "scan": scan.astype(np.float32),
        "atlas": atlas.astype(np.float32),
        "present": present,
        "signature": signature.astype(np.float32),
        "noise": noise_nom.astype(np.float32),
        "psf": psf,
        "labels": labels,
        "clean": clean,
        "meta": {
            "psf": psf,
            "bio_std": bio_std,
            "ghost": ghost_info,
            "counts": [int((labels == k).sum()) for k in range(5)],
        },
    }


def generate_smoke_exam(seed: int = 999001):
    """Generate a valid 12x12x12 smoke-size exam (like smoke.py)."""
    rng = np.random.default_rng(seed)
    shape = (12, 12, 12)
    present = np.array([True, False, True, False], dtype=bool)
    atlas = _generate_atlas(rng, shape=shape)
    signature = BASE_SIGNATURE.copy()
    noise_nom = np.array([0.025, 0.025, 0.025, 0.025], dtype=np.float64)
    psf = 0.7
    labels = np.zeros(shape, dtype=np.int64)
    zz, yy, xx = np.meshgrid(np.arange(12), np.arange(12), np.arange(12), indexing="ij")
    r = np.sqrt((zz - 5.5) ** 2 + (yy - 5.5) ** 2 + (xx - 5.5) ** 2)
    labels[r <= 3.5] = 2
    labels[r <= 2.3] = 3
    labels[r <= 1.3] = 1
    raw_delta = np.stack([signature[labels, m] for m in range(4)], axis=0)
    clean_delta = np.stack([blur_psf_3d(raw_delta[m], psf) for m in range(4)], axis=0)
    clean = np.clip(atlas + clean_delta, 0.05, 1.40)
    scan = np.zeros((4, *shape), dtype=np.float64)
    for m in range(4):
        if present[m]:
            n1 = rng.normal(0.0, noise_nom[m], size=shape)
            n2 = rng.normal(0.0, noise_nom[m], size=shape)
            scan[m] = np.sqrt((clean[m] + n1) ** 2 + n2 ** 2)
    return {
        "scan": scan.astype(np.float32),
        "atlas": atlas.astype(np.float32),
        "present": present,
        "signature": signature.astype(np.float32),
        "noise": noise_nom.astype(np.float32),
        "psf": psf,
        "labels": labels,
        "clean": clean,
    }


def generate_suite(master_seed: int = 20260300, indices=None):
    """Generate the full 262-exam, 15-regime hidden evaluation suite."""
    suite = []
    exam_idx = 0
    for reg_idx, (reg_name, present_tuple, count, family_name) in enumerate(REGIMES):
        for local_idx in range(count):
            if indices is not None and exam_idx not in indices:
                exam_idx += 1
                continue
            seed = master_seed + reg_idx * 10000 + local_idx * 97 + 13
            # Vary stress slightly across exams in each regime
            diff = 0.90 + 0.25 * ((local_idx % 5) / 4.0)
            exam = generate_exam(seed, present_tuple, shape=(28, 28, 28), difficulty_scale=diff)
            exam["regime"] = reg_name
            exam["family"] = family_name
            exam["exam_id"] = f"{reg_name}_{local_idx:03d}"
            exam["index"] = exam_idx
            suite.append(exam)
            exam_idx += 1
    return suite
