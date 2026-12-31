"""Independent synthetic postoperative brain MRI exam generator.

Strictly implements the physical forward model, acquisition regimes, and
coordinate/PSF/corruption conventions specified in CONTRACT.md.
"""
from __future__ import annotations

import hashlib
import math
from typing import Dict, List, Tuple

import numpy as np
from scipy.ndimage import convolve1d, gaussian_filter

# Canonical 15 nonempty subsets of (T1c, T1, FLAIR, T2) with exact exam counts
# required by CONTRACT.md (192 + 160 + 32 + 80 + 11 * 12 = 596).
REGIMES: List[Tuple[str, Tuple[bool, bool, bool, bool], int]] = [
    ("t1c", (True, False, False, False), 192),
    ("t1", (False, True, False, False), 160),
    ("flair", (False, False, True, False), 32),
    ("t2", (False, False, False, True), 80),
    ("t1c_t1", (True, True, False, False), 12),
    ("t1c_flair", (True, False, True, False), 12),
    ("t1c_t2", (True, False, False, True), 12),
    ("t1_flair", (False, True, True, False), 12),
    ("t1_t2", (False, True, False, True), 12),
    ("flair_t2", (False, False, True, True), 12),
    ("t1c_t1_flair", (True, True, True, False), 12),
    ("t1c_t1_t2", (True, True, False, True), 12),
    ("t1c_flair_t2", (True, False, True, True), 12),
    ("t1_flair_t2", (False, True, True, True), 12),
    ("all4", (True, True, True, True), 12),
]

assert sum(n for _, _, n in REGIMES) == 596
assert len(REGIMES) == 15

# Independent master salt for Role B blind hidden suite
MASTER_SALT = "bme300-roleB-independent-hidden-v1"


def make_rng(tag: str, index: int, attempt: int = 0) -> np.random.Generator:
    payload = f"{MASTER_SALT}:{tag}:{index}:{attempt}".encode("utf-8")
    digest = hashlib.sha256(payload).digest()
    seed = int.from_bytes(digest[:8], "little")
    return np.random.default_rng(seed)


def discrete_psf_kernel(psf: float) -> np.ndarray:
    radius = int(math.floor(4.0 * psf + 0.5))
    offsets = np.arange(-radius, radius + 1, dtype=np.float64)
    k = np.exp(-0.5 * (offsets / psf) ** 2)
    k /= k.sum()
    return k


def blur_isotropic_half_sample(vol: np.ndarray, psf: float) -> np.ndarray:
    """Apply isotropic Gaussian PSF with half-sample symmetric reflection."""
    k = discrete_psf_kernel(psf)
    out = convolve1d(vol, k, axis=0, mode="reflect")
    out = convolve1d(out, k, axis=1, mode="reflect")
    out = convolve1d(out, k, axis=2, mode="reflect")
    return out


def _random_rotation(rng: np.random.Generator) -> np.ndarray:
    a = rng.normal(size=(3, 3))
    q, r = np.linalg.qr(a)
    d = np.sign(np.diag(r))
    d[d == 0] = 1.0
    q = q * d[None, :]
    if np.linalg.det(q) < 0:
        q[:, 0] *= -1.0
    return q


def _smooth_unit_field(
    rng: np.random.Generator, shape: Tuple[int, int, int], sigma: float
) -> np.ndarray:
    raw = rng.normal(size=shape)
    sm = gaussian_filter(raw, sigma=sigma, mode="reflect")
    std = float(sm.std())
    if std < 1e-12:
        return np.zeros(shape, dtype=np.float64)
    return (sm - sm.mean()) / std


def _sample_atlas(
    rng: np.random.Generator, shape: Tuple[int, int, int]
) -> np.ndarray:
    """Generate 4-channel intracranial normal tissue estimate with GM/WM interfaces."""
    # Shared anatomical white/gray tissue structure across all 4 sequences
    s_macro = _smooth_unit_field(rng, shape, sigma=rng.uniform(3.2, 5.2))
    s_gyri = _smooth_unit_field(rng, shape, sigma=rng.uniform(1.8, 2.8))
    anatomical_logit = 1.35 * s_macro + 0.65 * s_gyri + rng.uniform(-0.35, 0.35)
    sharpness = rng.uniform(1.8, 3.2)
    wm_frac = 1.0 / (1.0 + np.exp(-sharpness * anatomical_logit))

    # Shared fine correlated parenchymal texture
    tex_shared = _smooth_unit_field(rng, shape, sigma=rng.uniform(1.3, 2.1))

    # Clinical GM/WM contrast baselines: (T1c, T1, FLAIR, T2)
    gm_base = np.array([0.52, 0.50, 0.57, 0.64], dtype=np.float64)
    wm_base = np.array([0.66, 0.65, 0.50, 0.52], dtype=np.float64)
    gm = gm_base + rng.uniform(-0.045, 0.045, size=4)
    wm = wm_base + rng.uniform(-0.045, 0.045, size=4)

    atlas = np.empty((4, *shape), dtype=np.float64)
    for c in range(4):
        tex_c = _smooth_unit_field(rng, shape, sigma=rng.uniform(1.6, 2.6))
        val = (
            gm[c] * (1.0 - wm_frac)
            + wm[c] * wm_frac
            + rng.uniform(0.014, 0.026) * tex_shared
            + rng.uniform(0.008, 0.018) * tex_c
        )
        atlas[c] = np.clip(val, 0.36, 0.86)
    return atlas


def _sample_signature(rng: np.random.Generator) -> np.ndarray:
    """Sample site-specific calibration panel (5, 4) preserving brain MRI physics."""
    # Canonical panel anchored to clinical postoperative glioma MRI contrast
    base = np.array(
        [
            [0.00, 0.00, 0.00, 0.00],      # 0: unaffected
            [-0.15, -0.20, 0.10, 0.29],    # 1: necrotic/nonenhancing core
            [-0.09, -0.09, 0.32, 0.24],    # 2: surrounding edema
            [0.39, -0.04, 0.20, 0.10],     # 3: enhancing tumor
            [-0.31, -0.32, -0.24, 0.42],   # 4: resection cavity
        ],
        dtype=np.float64,
    )
    for _ in range(32):
        scale = rng.uniform(0.90, 1.10, size=(5, 4))
        jitter = rng.uniform(-0.012, 0.012, size=(5, 4))
        sig = base * scale + jitter
        sig[0, :] = 0.0
        # Enforce physical ordering and non-degeneracy per contrast
        ok = (
            sig[4, 0] < sig[1, 0] - 0.10
            and sig[1, 0] < sig[2, 0] - 0.048
            and sig[2, 0] < -0.075
            and sig[3, 0] > 0.33
            and sig[4, 1] < sig[1, 1] - 0.085
            and sig[1, 1] < sig[2, 1] - 0.085
            and sig[2, 1] < sig[3, 1] - 0.042
            and sig[3, 1] < -0.025
            and sig[4, 2] < -0.19
            and sig[1, 2] > 0.075
            and sig[3, 2] > sig[1, 2] + 0.075
            and sig[2, 2] > sig[3, 2] + 0.09
            and sig[3, 3] > 0.075
            and sig[2, 3] > sig[3, 3] + 0.10
            and sig[1, 3] > sig[2, 3] + 0.040
            and sig[4, 3] > sig[1, 3] + 0.09
        )
        if ok:
            return sig
    return base


def _sample_labels(
    rng: np.random.Generator, shape: Tuple[int, int, int], stress_mode: int
) -> np.ndarray:
    """Sample irregular postoperative lesion compartments with priority resolution.

    Strictly respects CONTRACT.md geometry:
    - Single dominant lesion, center displacement <= 3 mm per axis.
    - Whole-lesion (WT = {1,2,3}) diameter 14-22 mm (radius 7-11 mm).
    - Tumor core (TC = {1,3}) diameter 9-14 mm (radius 4.5-7.0 mm), non-concentric.
    - Patchy/irregular enhancing tumor (label 3) around necrotic core (label 1) inside TC.
    - Fluid resection cavity (label 4) interrupting the rim.
    - Priority: cavity (4) > enhancing (3) > core (1) > edema (2) > unaffected (0).
    """
    D, H, W = shape
    small = D < 20
    scale = D / 28.0

    zz, yy, xx = np.meshgrid(
        np.arange(D, dtype=np.float64),
        np.arange(H, dtype=np.float64),
        np.arange(W, dtype=np.float64),
        indexing="ij",
    )
    crop_center = np.array([(D - 1) / 2.0, (H - 1) / 2.0, (W - 1) / 2.0])

    # Displacement up to 3 mm per axis (scaled for 12^3 interface crop)
    max_disp = 2.9 * scale
    if stress_mode % 5 == 0 and not small:
        offset = rng.uniform(-max_disp, max_disp, size=3)
    else:
        offset = rng.uniform(-0.8 * max_disp, 0.8 * max_disp, size=3)
    center = crop_center + offset

    coords = np.stack([zz - center[0], yy - center[1], xx - center[2]], axis=-1)

    # Whole-lesion (WT envelope): diameter 14-22 mm -> radius 7-11 mm
    rot_wt = _random_rotation(rng)
    c_wt = coords @ rot_wt
    r_wt_mean = rng.uniform(7.4, 10.6) * scale
    aniso_wt = np.exp(rng.uniform(-0.16, 0.16, size=3))
    aniso_wt /= np.prod(aniso_wt) ** (1.0 / 3.0)
    axes_wt = r_wt_mean * aniso_wt
    u_wt = np.sqrt(
        (c_wt[..., 0] / axes_wt[0]) ** 2
        + (c_wt[..., 1] / axes_wt[1]) ** 2
        + (c_wt[..., 2] / axes_wt[2]) ** 2
    )
    deform_wt = _smooth_unit_field(rng, shape, sigma=max(1.5, 3.8 * scale))
    edema_mask = (u_wt + rng.uniform(0.08, 0.16) * deform_wt) <= 1.0

    # Tumor core (TC = {1,3}): diameter 9-14 mm -> radius 4.5-7.0 mm, non-concentric
    core_dir = rng.normal(size=3)
    core_dir /= np.linalg.norm(core_dir) + 1e-12
    core_shift = core_dir * rng.uniform(0.3, 1.7) * scale
    core_center = center + core_shift
    coords_core = np.stack(
        [zz - core_center[0], yy - core_center[1], xx - core_center[2]], axis=-1
    )
    rot_core = _random_rotation(rng)
    c_core = coords_core @ rot_core
    r_tc_mean = min(rng.uniform(4.6, 6.8) * scale, 0.70 * r_wt_mean)
    aniso_core = np.exp(rng.uniform(-0.16, 0.16, size=3))
    aniso_core /= np.prod(aniso_core) ** (1.0 / 3.0)
    axes_tc = r_tc_mean * aniso_core
    u_tc = np.sqrt(
        (c_core[..., 0] / axes_tc[0]) ** 2
        + (c_core[..., 1] / axes_tc[1]) ** 2
        + (c_core[..., 2] / axes_tc[2]) ** 2
    )
    deform_tc = _smooth_unit_field(rng, shape, sigma=max(1.3, 3.2 * scale))
    u_tc_def = u_tc + rng.uniform(0.06, 0.14) * deform_tc
    tc_mask = u_tc_def <= 1.0

    # Inner necrotic/nonenhancing core (label 1) + patchy enhancing rim (label 3) inside TC
    nec_shift = rng.uniform(-0.7, 0.7, size=3) * scale
    coords_nec = np.stack(
        [
            zz - (core_center[0] + nec_shift[0]),
            yy - (core_center[1] + nec_shift[1]),
            xx - (core_center[2] + nec_shift[2]),
        ],
        axis=-1,
    ) @ rot_core
    nec_frac = rng.uniform(0.56, 0.72)
    u_nec = np.sqrt(
        (coords_nec[..., 0] / (axes_tc[0] * nec_frac)) ** 2
        + (coords_nec[..., 1] / (axes_tc[1] * nec_frac)) ** 2
        + (coords_nec[..., 2] / (axes_tc[2] * nec_frac)) ** 2
    )
    deform_nec = _smooth_unit_field(rng, shape, sigma=max(1.2, 2.8 * scale))
    inner_nec = (u_nec + rng.uniform(0.06, 0.14) * deform_nec) <= 1.0

    patch_field = _smooth_unit_field(rng, shape, sigma=max(1.5, 3.4 * scale))
    # Vary patchiness so enhancement can be discontinuous arcs/nodules around necrotic core
    patch_thresh = rng.uniform(-0.95, -0.15) if not small else -1.1
    core_mask = tc_mask
    et_mask = tc_mask & (~inner_nec) & (patch_field > patch_thresh)

    # Postoperative resection cavity (label 4) interrupting the rim/core
    cavity_mask = np.zeros(shape, dtype=bool)
    has_cavity = (rng.random() < 0.92) or small
    if has_cavity:
        cav_dir = rng.normal(size=3)
        cav_dir /= np.linalg.norm(cav_dir) + 1e-12
        cav_dist = r_tc_mean * rng.uniform(0.62, 1.02)
        cav_center = core_center + cav_dir * cav_dist
        coords_cav = np.stack(
            [zz - cav_center[0], yy - cav_center[1], xx - cav_center[2]], axis=-1
        )
        rot_cav = _random_rotation(rng)
        c_cav = coords_cav @ rot_cav
        r_cav = rng.uniform(2.7, 4.4) * scale
        aniso_cav = np.exp(rng.uniform(-0.18, 0.18, size=3))
        aniso_cav /= np.prod(aniso_cav) ** (1.0 / 3.0)
        axes_cav = r_cav * aniso_cav
        u_cav = np.sqrt(
            (c_cav[..., 0] / axes_cav[0]) ** 2
            + (c_cav[..., 1] / axes_cav[1]) ** 2
            + (c_cav[..., 2] / axes_cav[2]) ** 2
        )
        deform_cav = _smooth_unit_field(rng, shape, sigma=max(1.2, 2.8 * scale))
        cavity_mask = (u_cav + rng.uniform(0.05, 0.14) * deform_cav) <= 1.0

    # Priority resolution: cavity (4) > enhancing (3) > core (1) > edema (2) > unaffected (0)
    labels = np.zeros(shape, dtype=np.int64)
    labels[edema_mask] = 2
    labels[core_mask] = 1
    labels[et_mask] = 3
    labels[cavity_mask] = 4
    return labels


def _valid_labels(labels: np.ndarray, small: bool) -> bool:
    c0 = int((labels == 0).sum())
    c1 = int((labels == 1).sum())
    c2 = int((labels == 2).sum())
    c3 = int((labels == 3).sum())
    wt = c1 + c2 + c3
    if small:
        return c0 >= 500 and c1 >= 10 and c2 >= 20 and c3 >= 10
    return (
        c0 >= 12000
        and c1 >= 110
        and c2 >= 400
        and c3 >= 130
        and wt >= 1200
        and wt <= 6500
    )


def _sample_quadratic_log_gain(
    rng: np.random.Generator, shape: Tuple[int, int, int], high_stress: bool
) -> np.ndarray:
    """Smooth quadratic log receive gain over [-1, 1]^3 with mixed terms, saturating at +-0.45."""
    D, H, W = shape
    z = np.linspace(-1.0, 1.0, D, dtype=np.float64)[:, None, None]
    y = np.linspace(-1.0, 1.0, H, dtype=np.float64)[None, :, None]
    x = np.linspace(-1.0, 1.0, W, dtype=np.float64)[None, None, :]

    amp = 1.15 if high_stress else 0.85
    c0 = rng.uniform(-0.09, 0.09) * amp
    lin = rng.uniform(-0.17, 0.17, size=3) * amp
    quad = rng.uniform(-0.11, 0.11, size=3) * amp
    mixed = rng.uniform(-0.11, 0.11, size=3) * amp

    log_g = (
        c0
        + lin[0] * z
        + lin[1] * y
        + lin[2] * x
        + quad[0] * (z * z - 1.0 / 3.0)
        + quad[1] * (y * y - 1.0 / 3.0)
        + quad[2] * (x * x - 1.0 / 3.0)
        + mixed[0] * (z * y)
        + mixed[1] * (z * x)
        + mixed[2] * (y * x)
    )
    return np.clip(log_g, -0.45, 0.45)


def _apply_y_ghost(
    rng: np.random.Generator, mag: np.ndarray, mode_selector: int
) -> Tuple[np.ndarray, Dict[str, float]]:
    """Apply phase-encoding ghosting along y (axis=1) with total |weight| < 0.22."""
    Y = mag.shape[1]
    half = Y // 2
    kind = mode_selector % 10
    if kind == 0:
        # Zero ghost control case
        return mag.copy(), {"d": 0, "two_sided": 0, "alpha": 0.0}
    sign = 1.0 if rng.random() < 0.5 else -1.0
    if kind == 1:
        # Exact half-period shift (counts once)
        d = half
        alpha = sign * rng.uniform(0.05, 0.205)
        out = mag + alpha * np.roll(mag, shift=d, axis=1)
        return out, {"d": d, "two_sided": 0, "alpha": float(alpha)}
    if kind in (2, 3, 4, 5):
        # Symmetric two-sided copies at +d and -d (total abs weight 2*|alpha| < 0.22)
        d = int(rng.integers(2, half))
        alpha = sign * rng.uniform(0.025, 0.102)
        out = (
            mag
            + alpha * np.roll(mag, shift=d, axis=1)
            + alpha * np.roll(mag, shift=-d, axis=1)
        )
        return out, {"d": d, "two_sided": 1, "alpha": float(alpha)}
    # Single-sided copy at arbitrary nonzero integer shift in 2..Y-2
    d = int(rng.integers(2, Y - 1))
    alpha = sign * rng.uniform(0.04, 0.195)
    out = mag + alpha * np.roll(mag, shift=d, axis=1)
    return out, {"d": d, "two_sided": 0, "alpha": float(alpha)}


def _sample_noise_modulation(
    rng: np.random.Generator, shape: Tuple[int, int, int], high_stress: bool
) -> np.ndarray:
    """Smooth spatial noise std multiplier in [0.55, 1.75]."""
    D, H, W = shape
    z = np.linspace(-1.0, 1.0, D, dtype=np.float64)[:, None, None]
    y = np.linspace(-1.0, 1.0, H, dtype=np.float64)[None, :, None]
    x = np.linspace(-1.0, 1.0, W, dtype=np.float64)[None, None, :]

    f = _smooth_unit_field(rng, shape, sigma=max(2.0, D * 0.22))
    grad = (
        rng.uniform(-0.25, 0.25) * z
        + rng.uniform(-0.25, 0.25) * y
        + rng.uniform(-0.25, 0.25) * x
    )
    spread = rng.uniform(0.24, 0.38) if high_stress else rng.uniform(0.12, 0.26)
    mod = 1.0 + spread * f + grad
    return np.clip(mod, 0.55, 1.75)


def generate_exam(
    regime_name: str,
    present_tuple: Tuple[bool, bool, bool, bool],
    exam_idx: int,
    shape: Tuple[int, int, int] = (28, 28, 28),
) -> Dict[str, object]:
    """Deterministically generate one synthetic follow-up brain MRI exam."""
    small = shape[0] < 20
    labels = None
    for attempt in range(32):
        rng_geom = make_rng(f"geom:{regime_name}:{shape[0]}", exam_idx, attempt)
        cand = _sample_labels(rng_geom, shape, stress_mode=exam_idx + attempt)
        if _valid_labels(cand, small=small):
            labels = cand
            break
    if labels is None:
        raise RuntimeError(f"Failed to sample valid lesion for {regime_name}:{exam_idx}")

    rng = make_rng(f"phys:{regime_name}:{shape[0]}", exam_idx, 0)
    atlas_f64 = _sample_atlas(rng, shape)
    signature_f64 = _sample_signature(rng)
    psf = float(rng.uniform(0.55, 0.88))

    # Unblurred biological change: signature[label] + smooth deviation (<= 0.032) on nonzero labels
    nonzero = labels != 0
    raw_change = np.zeros((4, *shape), dtype=np.float64)
    bio_std = float(rng.uniform(0.008, 0.015))
    for c in range(4):
        dev_raw = _smooth_unit_field(rng, shape, sigma=max(2.0, shape[0] * 0.16))
        dev = np.clip(dev_raw * bio_std, -0.032, 0.032)
        base_map = signature_f64[labels, c]
        raw_change[c] = np.where(nonzero, base_map + dev, 0.0)

    # Isotropic Gaussian partial volume with half-sample symmetric reflection
    blurred = np.empty_like(raw_change)
    for c in range(4):
        blurred[c] = blur_isotropic_half_sample(raw_change[c], psf)

    clean_f64 = np.clip(atlas_f64 + blurred, 0.02, 1.45)

    # Acquisition corruptions independently per channel
    present_arr = np.array(present_tuple, dtype=bool)
    if exam_idx % 5 == 0:
        noise_nom = rng.uniform(0.014, 0.042, size=4)
    else:
        noise_nom = rng.uniform(0.016, 0.037, size=4)
    scan_f64 = np.zeros((4, *shape), dtype=np.float64)

    high_bias_stress = (exam_idx % 4 == 0)
    high_noise_stress = (exam_idx % 4 == 2)

    for c in range(4):
        log_g = _sample_quadratic_log_gain(rng, shape, high_stress=high_bias_stress)
        gain_sig = np.exp(log_g) * clean_f64[c]
        ghost_sig, _ = _apply_y_ghost(rng, gain_sig, mode_selector=exam_idx * 7 + c * 3)
        mod = _sample_noise_modulation(rng, shape, high_stress=high_noise_stress)
        sigma_local = noise_nom[c] * mod
        n_re = rng.normal(0.0, sigma_local)
        n_im = rng.normal(0.0, sigma_local)
        mag = np.sqrt((ghost_sig + n_re) ** 2 + n_im ** 2)
        if present_arr[c]:
            scan_f64[c] = mag
        else:
            scan_f64[c] = 0.0

    return {
        "regime": regime_name,
        "exam_idx": exam_idx,
        "scan": scan_f64.astype(np.float32),
        "atlas": atlas_f64.astype(np.float32),
        "present": present_arr,
        "signature": signature_f64.astype(np.float32),
        "noise": noise_nom.astype(np.float32),
        "psf": psf,
        "labels_true": labels.astype(np.int64),
        "clean_f64": clean_f64,
    }


def evaluate_prediction(
    labels_pred: np.ndarray,
    image_pred_f32: np.ndarray,
    labels_true: np.ndarray,
    clean_f64: np.ndarray,
    present: np.ndarray,
) -> Dict[str, object]:
    """Compute exact per-exam invariants and five float64 CONTRACT.md losses."""
    shape = labels_true.shape
    if labels_pred.shape != shape:
        return {"ok": False, "error": f"label shape {labels_pred.shape} != {shape}"}
    if not np.issubdtype(labels_pred.dtype, np.integer):
        return {"ok": False, "error": f"label dtype {labels_pred.dtype} not integer"}
    if image_pred_f32.shape != (4, *shape):
        return {"ok": False, "error": f"image shape {image_pred_f32.shape} != {(4, *shape)}"}
    if image_pred_f32.dtype != np.float32:
        return {"ok": False, "error": f"image dtype {image_pred_f32.dtype} != float32"}
    if not np.isfinite(image_pred_f32).all():
        return {"ok": False, "error": "non-finite image output"}
    imin = float(image_pred_f32.min())
    imax = float(image_pred_f32.max())
    if imin < 0.0 or imax > 1.5:
        return {"ok": False, "error": f"image range [{imin:.6g}, {imax:.6g}] outside [0, 1.5]"}
    lmin = int(labels_pred.min())
    lmax = int(labels_pred.max())
    if lmin < 0 or lmax > 4:
        return {"ok": False, "error": f"labels range [{lmin}, {lmax}] outside [0, 4]"}

    wt_p = (labels_pred == 1) | (labels_pred == 2) | (labels_pred == 3)
    tc_p = (labels_pred == 1) | (labels_pred == 3)
    et_p = labels_pred == 3

    # Explicit nested hierarchy invariant: ET <= TC <= WT
    if bool((et_p & ~tc_p).any()) or bool((tc_p & ~wt_p).any()):
        return {"ok": False, "error": "nested ET <= TC <= WT violated"}

    wt_t = (labels_true == 1) | (labels_true == 2) | (labels_true == 3)
    tc_t = (labels_true == 1) | (labels_true == 3)
    et_t = labels_true == 3

    wt_inter = int((wt_p & wt_t).sum())
    tc_inter = int((tc_p & tc_t).sum())
    et_inter = int((et_p & et_t).sum())

    bg_true = labels_true == 0
    bg_fp_wt = float((wt_p & bg_true).sum()) / float(max(1, int(bg_true.sum())))

    wt_loss = float((wt_p ^ wt_t).sum()) / float(max(1, int(wt_p.sum()) + int(wt_t.sum())))
    tc_loss = float((tc_p ^ tc_t).sum()) / float(max(1, int(tc_p.sum()) + int(tc_t.sum())))
    et_loss = float((et_p ^ et_t).sum()) / float(max(1, int(et_p.sum()) + int(et_t.sum())))

    # Float64 arithmetic from float32 predictions against float64 clean target
    img_f64 = image_pred_f32.astype(np.float64)
    region_r = labels_true != 0

    absent = ~present
    sel = absent if bool(absent.any()) else np.ones(4, dtype=bool)
    diff_comp = img_f64[sel][:, region_r] - clean_f64[sel][:, region_r]
    comp_rmse = float(math.sqrt(float(np.mean(diff_comp * diff_comp))))

    # Directed positive-unit edges from v in R to in-bounds neighbor w along z, y, x
    e = img_f64 - clean_f64
    mz = region_r[:-1, :, :]
    my = region_r[:, :-1, :]
    mx = region_r[:, :, :-1]
    dz = e[:, 1:, :, :] - e[:, :-1, :, :]
    dy = e[:, :, 1:, :] - e[:, :, :-1, :]
    dx = e[:, :, :, 1:] - e[:, :, :, :-1]
    sq_sum = (
        float(np.sum(dz[:, mz] ** 2))
        + float(np.sum(dy[:, my] ** 2))
        + float(np.sum(dx[:, mx] ** 2))
    )
    edge_count = 4 * (int(mz.sum()) + int(my.sum()) + int(mx.sum()))
    grad_rmse = float(math.sqrt(sq_sum / float(max(1, edge_count))))

    hard_errors: List[str] = []
    if wt_inter == 0:
        hard_errors.append("WT_disjoint")
    if tc_inter == 0:
        hard_errors.append("TC_disjoint")
    if et_inter == 0:
        hard_errors.append("ET_disjoint")
    if bg_fp_wt > 0.02:
        hard_errors.append(f"bg_fp_wt={bg_fp_wt:.5f}>0.02")

    return {
        "ok": len(hard_errors) == 0,
        "error": "; ".join(hard_errors) if hard_errors else "",
        "wt_loss": wt_loss,
        "tc_loss": tc_loss,
        "et_loss": et_loss,
        "comp_rmse": comp_rmse,
        "grad_rmse": grad_rmse,
        "bg_fp_wt": bg_fp_wt,
        "wt_inter": wt_inter,
        "tc_inter": tc_inter,
        "et_inter": et_inter,
    }
