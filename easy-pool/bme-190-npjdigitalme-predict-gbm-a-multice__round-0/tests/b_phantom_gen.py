"""Independent 3D longitudinal brain MRI phantom generator across 12 hidden regimes."""
from __future__ import annotations

from dataclasses import dataclass
import numpy as np
from scipy.ndimage import binary_dilation, binary_erosion, distance_transform_edt, gaussian_filter, map_coordinates

from b_metrics import jacobian_det, reference_plans, round_trip_rms, trilinear_sample_vector


@dataclass(frozen=True)
class RegimeSpec:
    name: str
    high_noise: bool
    noise_sigma: float
    bias_amp: float
    drift_amp: float
    slice_atten: float
    ghost_amp: float
    affine_err_deg: float
    affine_err_mm: float
    affine_err_scale: float
    smooth_rms_mm: float
    cavity_alpha: float
    cavity_radius_mm: float
    extensive_pathology: bool
    extreme_geom: bool
    fallback_mode: str  # "none", "all", "half"
    ties_mode: bool


REGIMES: tuple[RegimeSpec, ...] = (
    # 7 Low-noise regimes (nominal additive Gaussian sigma <= 0.008)
    RegimeSpec("R01_baseline_clean_aniso", False, 0.0040, 0.042, 0.00, 0.00, 0.00, 2.3, 2.3, 0.012, 1.85, 0.16, 18.0, False, False, "none", False),
    RegimeSpec("R02_strong_cavity_collapse", False, 0.0050, 0.042, 0.00, 0.00, 0.00, 2.4, 2.4, 0.013, 1.85, 0.24, 19.0, False, False, "none", False),
    RegimeSpec("R03_affine_misalignment", False, 0.0050, 0.042, 0.00, 0.00, 0.00, 3.1, 3.1, 0.016, 1.85, 0.17, 18.0, False, False, "none", False),
    RegimeSpec("R04_slice_attenuation", False, 0.0050, 0.042, 0.00, 0.30, 0.00, 2.4, 2.4, 0.013, 1.85, 0.16, 18.0, False, False, "none", False),
    RegimeSpec("R05_displaced_ghosting", False, 0.0050, 0.042, 0.00, 0.00, 0.085, 2.4, 2.4, 0.013, 1.85, 0.16, 18.0, False, False, "none", False),
    RegimeSpec("R06_multifocal_pathology", False, 0.0055, 0.045, 0.00, 0.00, 0.00, 2.4, 2.4, 0.013, 1.85, 0.20, 18.5, True, False, "none", False),
    RegimeSpec("R07_fallback_ties_extreme_geom", False, 0.0050, 0.042, 0.00, 0.00, 0.00, 2.4, 2.4, 0.013, 1.85, 0.17, 18.0, False, True, "all", True),
    # 5 Higher-noise regimes (nominal additive Gaussian sigma > 0.008)
    RegimeSpec("R08_high_noise_standard", True, 0.0155, 0.055, 0.00, 0.00, 0.00, 2.6, 2.6, 0.014, 1.85, 0.18, 18.0, False, False, "none", False),
    RegimeSpec("R09_strong_coil_bias", True, 0.0100, 0.088, 0.00, 0.00, 0.00, 2.6, 2.6, 0.014, 1.85, 0.18, 18.0, False, False, "none", False),
    RegimeSpec("R10_intensity_drift", True, 0.0105, 0.060, 0.058, 0.00, 0.00, 2.6, 2.6, 0.014, 1.85, 0.18, 18.0, False, False, "none", False),
    RegimeSpec("R11_high_noise_cavity_path", True, 0.0135, 0.058, 0.00, 0.00, 0.00, 2.9, 2.9, 0.016, 1.85, 0.22, 18.5, True, False, "none", False),
    RegimeSpec("R12_high_noise_compound_stress", True, 0.0115, 0.068, 0.038, 0.24, 0.070, 2.7, 2.7, 0.015, 1.85, 0.18, 18.0, False, True, "half", True),
)


def _rot_matrix(angles_rad: np.ndarray) -> np.ndarray:
    rx, ry, rz = angles_rad
    cx, sx = np.cos(rx), np.sin(rx)
    cy, sy = np.cos(ry), np.sin(ry)
    cz, sz = np.cos(rz), np.sin(rz)
    Rx = np.array([[1.0, 0.0, 0.0], [0.0, cx, -sx], [0.0, sx, cx]])
    Ry = np.array([[cy, 0.0, sy], [0.0, 1.0, 0.0], [-sy, 0.0, cy]])
    Rz = np.array([[cz, -sz, 0.0], [sz, cz, 0.0], [0.0, 0.0, 1.0]])
    return Rz @ Ry @ Rx


def _smooth_field(rng: np.random.Generator, shape: tuple[int, int, int], spacing: np.ndarray, sigma_mm: float) -> np.ndarray:
    sig_vox = np.maximum(sigma_mm / spacing, 0.8)
    raw = rng.standard_normal(shape)
    sm = gaussian_filter(raw, sigma=sig_vox, mode="nearest")
    std = float(np.std(sm))
    return sm / max(std, 1e-8)


def invert_reverse_field(g_star: np.ndarray, spacing: np.ndarray, max_iter: int = 45) -> np.ndarray:
    """Compute exact numerical inverse f* of g* under trilinear + edge-replication interpolation."""
    g64 = np.asarray(g_star, dtype=np.float64)
    sp = np.asarray(spacing, dtype=np.float64)
    shape = g64.shape[:3]
    grid_mm = np.indices(shape, dtype=np.float64).transpose(1, 2, 3, 0) * sp

    # Fast damped fixed-point with Aitken/Anderson-1 acceleration (only 3 map_coordinates per iter)
    f = -g64.copy()
    prev_f = None
    prev_r = None
    for it in range(max_iter):
        r = f + trilinear_sample_vector(g64, grid_mm + f, sp)
        if float(np.max(np.abs(r))) < 1e-8:
            break
        if prev_r is not None and (it % 2 == 1):
            dr = r - prev_r
            df = f - prev_f
            denom = float(np.sum(dr * dr))
            if denom > 1e-24:
                beta = float(np.clip(np.sum(r * dr) / denom, -0.5, 1.2))
                f_acc = f - beta * df
                r_acc = r - beta * dr
                prev_f, prev_r = f, r
                f = f_acc - 0.80 * r_acc
                continue
        prev_f, prev_r = f.copy(), r.copy()
        f = f - 0.78 * r

    return f


def _make_shape_and_spacing(rng: np.random.Generator, spec: RegimeSpec, case_idx: int) -> tuple[tuple[int, int, int], np.ndarray]:
    if spec.extreme_geom:
        # Exercise exact contract boundaries [28, 48] and [3.0, 6.0] mm with strong anisotropy
        presets = [
            ((28, 44, 34), np.array([5.8, 3.0, 4.2])),
            ((48, 32, 30), np.array([3.0, 5.5, 6.0])),
            ((36, 48, 28), np.array([4.0, 3.0, 6.0])),
            ((30, 38, 44), np.array([6.0, 4.2, 3.0])),
            ((42, 28, 38), np.array([3.2, 5.9, 3.6])),
            ((34, 42, 46), np.array([5.2, 3.4, 3.1])),
        ]
        sh, sp = presets[case_idx % len(presets)]
        return sh, sp.astype(np.float64)

    # Normal realistic range across [30, 44] and [3.1, 5.6] mm
    sh = tuple(int(rng.integers(32, 43)) for _ in range(3))
    sp = rng.uniform(3.2, 5.4, size=3).astype(np.float64)
    # Ensure meaningful anisotropy across axes
    if np.max(sp) - np.min(sp) < 0.8:
        sp[case_idx % 3] = float(rng.uniform(3.1, 3.6))
        sp[(case_idx + 1) % 3] = float(rng.uniform(4.7, 5.5))
    return sh, np.round(sp, 3)


def generate_phantom_case(spec: RegimeSpec, case_idx: int, seed: int) -> dict:
    """Generate one fully self-consistent longitudinal 3D MRI pair & hidden ground truth."""
    rng = np.random.default_rng(seed)
    shape, spacing = _make_shape_and_spacing(rng, spec, case_idx)
    idx = np.indices(shape, dtype=np.float64)
    pos = idx.transpose(1, 2, 3, 0) * spacing  # (*S, 3) in mm
    span_mm = (np.array(shape, dtype=np.float64) - 1.0) * spacing
    centre = (0.5 * span_mm + rng.uniform(-3.0, 3.0, size=3)).astype(np.float64)

    # 1. Digital brain anatomy (lobulated cortex, WM/GM folds, deep gray nuclei, ventricles)
    bc = 0.5 * span_mm + rng.uniform(-2.0, 2.0, size=3)
    semi = np.array([0.36, 0.39, 0.36]) * span_mm
    rel = (pos - bc) / semi
    r_ell = np.sqrt(np.sum(rel ** 2, axis=-1))

    lobe = 0.06 * _smooth_field(rng, shape, spacing, 26.0)
    # Subtle interhemispheric indentation near axis 0 = 0
    falx = 0.05 * np.exp(-((rel[..., 0] / 0.14) ** 2)) * np.clip(rel[..., 2] + 0.3, 0.0, 1.0)
    r_brain = r_ell + lobe + falx
    brain = r_brain <= 1.0

    # Ensure clean margin of at least 2 voxels from grid boundary
    brain[:2, :, :] = False
    brain[-2:, :, :] = False
    brain[:, :2, :] = False
    brain[:, -2:, :] = False
    brain[:, :, :2] = False
    brain[:, :, -2:] = False

    # Paired bilateral ventricles (CSF fluid spaces inside brain)
    v_sep = 0.18 * semi[0]
    v_left = (
        ((pos[..., 0] - (bc[0] - v_sep)) / (0.13 * semi[0])) ** 2
        + ((pos[..., 1] - (bc[1] - 0.05 * semi[1])) / (0.34 * semi[1])) ** 2
        + ((pos[..., 2] - (bc[2] + 0.06 * semi[2])) / (0.16 * semi[2])) ** 2
    )
    v_right = (
        ((pos[..., 0] - (bc[0] + v_sep)) / (0.13 * semi[0])) ** 2
        + ((pos[..., 1] - (bc[1] - 0.05 * semi[1])) / (0.34 * semi[1])) ** 2
        + ((pos[..., 2] - (bc[2] + 0.06 * semi[2])) / (0.16 * semi[2])) ** 2
    )
    v_dist = np.minimum(v_left, v_right)
    csf_prob = 1.0 / (1.0 + np.exp(np.clip((v_dist - 1.0) / 0.22, -50.0, 50.0)))

    # Folded WM / GM cortical ribbon + deep gray structures + rich sulcal/gyral anatomy
    gyri = _smooth_field(rng, shape, spacing, 11.0)
    sulci_fine = _smooth_field(rng, shape, spacing, 6.5)
    # Deeply folded 3D cortical sulci/gyri interfaces across the brain volume
    phase_x = pos[..., 0] / 5.4 + 1.45 * _smooth_field(rng, shape, spacing, 15.0)
    phase_y = pos[..., 1] / 5.8 + 1.45 * _smooth_field(rng, shape, spacing, 15.0)
    phase_z = pos[..., 2] / 5.2 + 1.45 * _smooth_field(rng, shape, spacing, 15.0)
    fold_a = np.sin(phase_x) * np.cos(phase_y)
    fold_b = np.cos(phase_z) * np.sin(0.75 * phase_x - 0.65 * phase_y)
    fold_c = np.sin(0.70 * phase_y + 0.70 * phase_z) * np.cos(0.60 * phase_x)

    wm_score = 0.76 - r_brain + 0.14 * gyri + 0.08 * sulci_fine + 0.14 * fold_a
    wm_prob = (1.0 / (1.0 + np.exp(np.clip(-wm_score / 0.055, -50.0, 50.0)))) * (1.0 - csf_prob)

    # Deep gray nuclei (thalamus-like lateral to ventricles)
    th_l = (
        ((pos[..., 0] - (bc[0] - 0.30 * semi[0])) / (0.16 * semi[0])) ** 2
        + ((pos[..., 1] - (bc[1] + 0.02 * semi[1])) / (0.20 * semi[1])) ** 2
        + ((pos[..., 2] - (bc[2] - 0.04 * semi[2])) / (0.16 * semi[2])) ** 2
    )
    th_r = (
        ((pos[..., 0] - (bc[0] + 0.30 * semi[0])) / (0.16 * semi[0])) ** 2
        + ((pos[..., 1] - (bc[1] + 0.02 * semi[1])) / (0.20 * semi[1])) ** 2
        + ((pos[..., 2] - (bc[2] - 0.04 * semi[2])) / (0.16 * semi[2])) ** 2
    )
    deep_gm = (1.0 / (1.0 + np.exp(np.clip((np.minimum(th_l, th_r) - 1.0) / 0.20, -50.0, 50.0)))) * (1.0 - csf_prob)
    wm_prob = wm_prob * (1.0 - 0.85 * deep_gm)
    gm_prob = np.clip(1.0 - wm_prob - csf_prob, 0.0, 1.0)

    # Rich complementary multi-scale parenchymal/cortical anatomical landmarks in T1c and T2
    tex1 = 0.20 * fold_a + 0.15 * fold_b + 0.10 * fold_c
    tex2 = -0.17 * fold_a + 0.19 * fold_b - 0.13 * fold_c

    # Realistic high-contrast T1c (ch 0) and T2 (ch 1) across [0.06, 0.96]
    t1 = 0.74 * wm_prob + 0.42 * gm_prob + 0.10 * csf_prob + tex1
    t2 = 0.28 * wm_prob + 0.64 * gm_prob + 0.90 * csf_prob + tex2

    # 2. Baseline tumor bed (necrosis=1, edema=2, enhancing=3) in one hemisphere
    hemi = -1.0 if (case_idx % 2 == 0) else 1.0
    tc = bc + np.array([
        hemi * rng.uniform(0.28, 0.44) * semi[0],
        rng.uniform(-0.26, 0.26) * semi[1],
        rng.uniform(-0.20, 0.22) * semi[2],
    ])
    t_shape_warp = 1.0 + 0.18 * _smooth_field(rng, shape, spacing, 14.0)
    d_tumor = np.sqrt(np.sum((pos - tc) ** 2, axis=-1)) * t_shape_warp
    r_nec = float(rng.uniform(6.5, 9.0))
    r_enh = r_nec + float(rng.uniform(4.0, 6.0))
    r_ed = r_enh + float(rng.uniform(6.5, 10.5))

    baseline = np.zeros(shape, dtype=np.uint8)
    baseline[(d_tumor <= r_ed) & brain] = 2
    baseline[(d_tumor <= r_enh) & brain] = 3
    baseline[(d_tumor <= r_nec) & brain] = 1

    # Guarantee nonempty core (both necrosis & enhancing present inside brain)
    core_b = np.isin(baseline, [1, 3])
    if int(core_b.sum()) < 8:
        nearest = tuple(int(np.clip(round(tc[d] / spacing[d]), 3, shape[d] - 4)) for d in range(3))
        baseline[nearest[0]-1:nearest[0]+2, nearest[1]-1:nearest[1]+2, nearest[2]-1:nearest[2]+2] = 3
        baseline[nearest] = 1
        baseline[~brain] = 0
        core_b = np.isin(baseline, [1, 3])

    # Blend baseline pathology intensities smoothly onto pre T1c & T2
    w_ed = gaussian_filter((baseline == 2).astype(np.float64), sigma=0.65, mode="nearest")
    w_enh = gaussian_filter((baseline == 3).astype(np.float64), sigma=0.65, mode="nearest")
    w_nec = gaussian_filter((baseline == 1).astype(np.float64), sigma=0.65, mode="nearest")
    w_tot = np.clip(w_ed + w_enh + w_nec, 0.0, 1.0)
    w_sum = np.maximum(w_ed + w_enh + w_nec, 1e-8)

    t1_path = (w_ed * 0.34 + w_enh * 0.85 + w_nec * 0.19) / w_sum
    t2_path = (w_ed * 0.78 + w_enh * 0.63 + w_nec * 0.76) / w_sum
    t1 = (1.0 - w_tot) * t1 + w_tot * t1_path
    t2 = (1.0 - w_tot) * t2 + w_tot * t2_path

    # Keep crisp bandlimited tissue contrast and clean skull stripping
    t1 = gaussian_filter(t1, sigma=0.25, mode="nearest")
    t2 = gaussian_filter(t2, sigma=0.25, mode="nearest")
    pre = np.stack([np.clip(t1, 0.05, 0.96), np.clip(t2, 0.05, 0.96)], axis=0)
    pre[:, ~brain] = 0.0
    pre = pre.astype(np.float32)

    # 3. True forward/reverse affine & perturbed preliminary affine
    true_ang = np.deg2rad(rng.uniform(-4.5, 4.5, size=3))
    true_R = _rot_matrix(true_ang)
    true_scale = np.diag(1.0 + rng.uniform(-0.02, 0.02, size=3))
    true_shear = np.eye(3)
    true_shear[0, 1] = float(rng.uniform(-0.015, 0.015))
    true_shear[1, 2] = float(rng.uniform(-0.015, 0.015))
    A_fwd_true = true_R @ true_shear @ true_scale
    b_fwd_true = rng.uniform(-4.0, 4.0, size=3)

    # Approximate preliminary affine parameters (perturbed from true forward affine)
    err_ang = np.deg2rad(rng.uniform(-spec.affine_err_deg, spec.affine_err_deg, size=3))
    # Ensure nontrivial perturbation magnitude
    if np.linalg.norm(err_ang) < np.deg2rad(0.45 * spec.affine_err_deg):
        err_ang[case_idx % 3] = np.deg2rad(0.7 * spec.affine_err_deg) * (1 if case_idx % 2 == 0 else -1)
    err_R = _rot_matrix(err_ang)
    err_S = np.diag(1.0 + rng.uniform(-spec.affine_err_scale, spec.affine_err_scale, size=3))
    A_approx = err_R @ err_S @ A_fwd_true
    b_err = rng.uniform(-spec.affine_err_mm, spec.affine_err_mm, size=3)
    if np.linalg.norm(b_err) < 0.45 * spec.affine_err_mm:
        b_err[(case_idx + 1) % 3] = 0.7 * spec.affine_err_mm
    b_approx = b_fwd_true + b_err
    parameters = np.concatenate([A_approx.ravel(), b_approx]).astype(np.float64)

    # True reverse affine maps follow-up y -> baseline x = A_rev(y - c) + c + b_rev
    A_rev_true = np.linalg.inv(A_fwd_true)
    b_rev_true = -A_rev_true @ b_fwd_true

    # 4. True reverse displacement g* = affine_rev + smooth_residual + local reverse cavity expansion
    g_aff = (pos - centre) @ (A_rev_true - np.eye(3)).T + b_rev_true

    u_smooth = np.empty_like(pos)
    for a in range(3):
        u_smooth[..., a] = _smooth_field(rng, shape, spacing, 25.0)
    cur_rms = float(np.sqrt(np.mean(np.sum(u_smooth[brain] ** 2, axis=-1))))
    u_smooth *= spec.smooth_rms_mm / max(cur_rms, 1e-8)

    # Surgical cavity center in follow-up space
    y_cav = A_fwd_true @ (tc - centre) + centre + b_fwd_true + rng.uniform(-2.0, 2.0, size=3)
    r_vec = pos - y_cav
    r2 = np.sum(r_vec ** 2, axis=-1, keepdims=True)
    u_cav = spec.cavity_alpha * r_vec * np.exp(-r2 / (2.0 * (spec.cavity_radius_mm ** 2)))

    g_star = g_aff + u_smooth + u_cav

    # Enforce comfortable Jacobian and displacement safety margins inside [0.30, 2.85] and 25 mm
    for _ in range(25):
        jg = jacobian_det(g_star, spacing)
        max_d = float(np.max(np.abs(g_star)))
        if jg.min() >= 0.46 and jg.max() <= 2.15 and max_d <= 18.0:
            break
        u_smooth *= 0.88
        u_cav *= 0.90
        g_star = g_aff + u_smooth + u_cav

    f_star = invert_reverse_field(g_star, spacing)

    # Verify truth invariants
    jf_s = jacobian_det(f_star, spacing)
    jg_s = jacobian_det(g_star, spacing)
    assert jf_s.min() >= 0.35 and jf_s.max() <= 2.65, f"f* Jacobian out of range: {jf_s.min()}..{jf_s.max()}"
    assert jg_s.min() >= 0.35 and jg_s.max() <= 2.65, f"g* Jacobian out of range: {jg_s.min()}..{jg_s.max()}"
    assert np.max(np.abs(f_star)) < 22.0 and np.max(np.abs(g_star)) < 22.0

    # 5. Clean follow-up signal via exact order-3 spline interpolation (SciPy prefilter + nearest)
    q_rev = idx + np.moveaxis(g_star / spacing, -1, 0)
    post_t1 = map_coordinates(pre[0].astype(np.float64), q_rev, order=3, mode="nearest", prefilter=True)
    post_t2 = map_coordinates(pre[1].astype(np.float64), q_rev, order=3, mode="nearest", prefilter=True)

    # Independent follow-up skull support (slightly perturbed vs warped baseline brain,
    # keeping interior valid so unchanged voxels never pull zero exterior background)
    warped_brain = map_coordinates(brain.astype(np.float64), q_rev, order=1, mode="nearest") > 0.5
    skull_pert = _smooth_field(rng, shape, spacing, 22.0)
    post_mask = warped_brain.copy()
    eroded = binary_erosion(warped_brain, iterations=1)
    # Erode localized boundary patches so masks are not exact correspondences
    post_mask = np.where((warped_brain & ~eroded) & (skull_pert < -0.45), False, post_mask)
    post_mask[:1, :, :] = False
    post_mask[-1:, :, :] = False
    post_mask[:, :1, :] = False
    post_mask[:, -1:, :] = False
    post_mask[:, :, :1] = False
    post_mask[:, :, -1:] = False

    # 6. Follow-up surgical cavity (4), recurrent enhancing tumor (3), necrosis (1), edema (2)
    cav_warp = 1.0 + 0.16 * _smooth_field(rng, shape, spacing, 13.0)
    d_cav = np.sqrt(np.sum((pos - y_cav) ** 2, axis=-1)) * cav_warp
    r_cav = float(rng.uniform(7.5, 10.5)) if not spec.extensive_pathology else float(rng.uniform(9.5, 12.5))

    # Place recurrence along a wall/margin of the resection cavity so it straddles 15 mm margin
    rec_dir = rng.standard_normal(3)
    rec_dir /= max(float(np.linalg.norm(rec_dir)), 1e-8)
    y_rec = y_cav + rec_dir * (r_cav + float(rng.uniform(3.0, 6.0)))
    d_rec = np.sqrt(np.sum((pos - y_rec) ** 2, axis=-1)) * (1.0 + 0.15 * _smooth_field(rng, shape, spacing, 12.0))
    r_rec_enh = float(rng.uniform(8.5, 11.2)) if not spec.extensive_pathology else float(rng.uniform(10.0, 12.8))
    r_rec_nec = float(rng.uniform(4.5, 6.2))

    # Optional satellite recurrence in extensive pathology regimes
    if spec.extensive_pathology:
        sat_dir = rng.standard_normal(3)
        sat_dir -= np.dot(sat_dir, rec_dir) * rec_dir
        sat_dir /= max(float(np.linalg.norm(sat_dir)), 1e-8)
        y_sat = y_cav + sat_dir * (r_cav + float(rng.uniform(5.0, 8.5)))
        d_sat = np.sqrt(np.sum((pos - y_sat) ** 2, axis=-1))
        sat_enh = (d_sat <= float(rng.uniform(5.0, 6.8))) & post_mask
    else:
        sat_enh = np.zeros(shape, dtype=bool)

    r_f_ed = r_cav + (float(rng.uniform(9.5, 13.5)) if spec.extensive_pathology else float(rng.uniform(6.0, 9.0)))

    follow = np.zeros(shape, dtype=np.uint8)
    follow[((d_cav <= r_f_ed) | (d_rec <= r_rec_enh + 5.5)) & post_mask] = 2
    follow[(d_cav <= r_cav) & post_mask] = 4
    follow[((d_rec <= r_rec_enh) | sat_enh) & post_mask & (follow != 4)] = 3
    follow[(d_rec <= r_rec_nec) & post_mask & (follow != 4)] = 1

    # Guarantee nonempty label 3 and label 1 inside post_mask
    if int(np.sum(follow == 3)) < 6:
        idx_rec = tuple(int(np.clip(round(y_rec[d] / spacing[d]), 2, shape[d] - 3)) for d in range(3))
        sl = tuple(slice(max(1, i - 1), min(shape[d] - 1, i + 2)) for d, i in enumerate(idx_rec))
        patch_m = post_mask[sl]
        if not np.any(patch_m):
            idx_rec = tuple(int(np.clip(round(y_cav[d] / spacing[d]), 2, shape[d] - 3)) for d in range(3))
            sl = tuple(slice(max(1, i - 1), min(shape[d] - 1, i + 2)) for d, i in enumerate(idx_rec))
            patch_m = post_mask[sl]
        f_sub = follow[sl]
        f_sub[patch_m] = 3
        follow[sl] = f_sub
    if int(np.sum(follow == 1)) < 2:
        pts3 = np.argwhere(follow == 3)
        if len(pts3) > 2:
            p0 = tuple(pts3[0])
            follow[p0] = 1

    # Replace signal ONLY strictly inside changed follow-up pathology / resection cavity (follow > 0).
    # Outside follow > 0, clean post signal remains the exact order-3 spline warped pre per CONTRACT.md!
    f_lesion = follow > 0
    p_cav = gaussian_filter((follow == 4).astype(np.float64), sigma=0.55, mode="nearest")
    p_enh = gaussian_filter((follow == 3).astype(np.float64), sigma=0.55, mode="nearest")
    p_nec = gaussian_filter((follow == 1).astype(np.float64), sigma=0.55, mode="nearest")
    p_ed = gaussian_filter((follow == 2).astype(np.float64), sigma=0.55, mode="nearest")

    # Apply subtle edema change and strong cavity/recurrence replacement ONLY inside follow > 0
    ed_blend = np.where(f_lesion, np.clip(0.55 * p_ed, 0.0, 0.55), 0.0)
    post_t1 = (1.0 - ed_blend) * post_t1 + ed_blend * 0.33
    post_t2 = (1.0 - ed_blend) * post_t2 + ed_blend * 0.78

    lesion_w = np.where(f_lesion, np.clip(p_cav + p_enh + p_nec, 0.0, 1.0), 0.0)
    lesion_s = np.maximum(p_cav + p_enh + p_nec, 1e-8)
    lt1 = (p_cav * 0.11 + p_enh * 0.86 + p_nec * 0.18) / lesion_s
    lt2 = (p_cav * 0.79 + p_enh * 0.62 + p_nec * 0.75) / lesion_s
    post_t1 = (1.0 - lesion_w) * post_t1 + lesion_w * lt1
    post_t2 = (1.0 - lesion_w) * post_t2 + lesion_w * lt2

    # 7. Acquisition artifacts: multiplicative receive bias, intensity drift, slice attenuation, ghosting, noise
    b0_raw = _smooth_field(rng, shape, spacing, 58.0)
    b1_raw = _smooth_field(rng, shape, spacing, 58.0)
    b0_in = b0_raw[post_mask]
    b1_in = b1_raw[post_mask]
    # Normalize receive field to zero-mean & controlled amplitude inside post_mask
    b0 = 1.0 + spec.bias_amp * np.clip((b0_raw - b0_in.mean()) / max(float(b0_in.std()) * 2.0, 1e-6), -1.0, 1.0)
    b1 = 1.0 + spec.bias_amp * np.clip((b1_raw - b1_in.mean()) / max(float(b1_in.std()) * 2.0, 1e-6), -1.0, 1.0)
    post_t1 = post_t1 * b0
    post_t2 = post_t2 * b1

    if spec.drift_amp > 0.0:
        # Global / smooth multiplicative intensity drift between baseline and follow-up
        s0 = 1.0 + float(rng.choice([-1.0, 1.0])) * float(rng.uniform(0.65 * spec.drift_amp, spec.drift_amp))
        s1 = 1.0 + float(rng.choice([-1.0, 1.0])) * float(rng.uniform(0.65 * spec.drift_amp, spec.drift_amp))
        d0 = float(rng.uniform(-0.12 * spec.drift_amp, 0.12 * spec.drift_amp))
        d1 = float(rng.uniform(-0.12 * spec.drift_amp, 0.12 * spec.drift_amp))
        post_t1 = post_t1 * s0 + d0
        post_t2 = post_t2 * s1 + d1

    if spec.slice_atten > 0.0:
        # Realistic partial slice dropout / attenuation on 1-2 interior slices along superior axis
        z_valid = np.flatnonzero(post_mask.any(axis=(0, 1)))
        if z_valid.size >= 8:
            mid_lo = z_valid[len(z_valid) // 4]
            mid_hi = z_valid[3 * len(z_valid) // 4]
            z_hit = int(rng.integers(mid_lo, max(mid_lo + 1, mid_hi)))
            fac = 1.0 - float(rng.uniform(0.75 * spec.slice_atten, spec.slice_atten))
            post_t1[:, :, z_hit] *= fac
            post_t2[:, :, z_hit] *= fac
            if case_idx % 2 == 1 and (z_hit + 5) < z_valid[-2]:
                fac2 = 1.0 - float(rng.uniform(0.55 * spec.slice_atten, 0.80 * spec.slice_atten))
                post_t1[:, :, z_hit + 5] *= fac2
                post_t2[:, :, z_hit + 5] *= fac2

    if spec.ghost_amp > 0.0:
        # Realistic localized displaced phase-encoding ghost on 2 slices along axis 1 (no wraparound)
        shift = int(rng.integers(6, 10)) * (1 if case_idx % 2 == 0 else -1)
        z_valid = np.flatnonzero(post_mask.any(axis=(0, 1)))
        if z_valid.size >= 8:
            z0 = int(rng.integers(z_valid[len(z_valid) // 4], max(z_valid[len(z_valid) // 4] + 1, z_valid[3 * len(z_valid) // 4] - 1)))
            z_slices = slice(z0, min(shape[2], z0 + 2))
            g_t1 = np.zeros_like(post_t1[:, :, z_slices])
            g_t2 = np.zeros_like(post_t2[:, :, z_slices])
            if shift > 0:
                g_t1[:, shift:, :] = post_t1[:, :-shift, z_slices]
                g_t2[:, shift:, :] = post_t2[:, :-shift, z_slices]
            else:
                s_abs = -shift
                g_t1[:, :-s_abs, :] = post_t1[:, s_abs:, z_slices]
                g_t2[:, :-s_abs, :] = post_t2[:, s_abs:, z_slices]
            post_t1[:, :, z_slices] += spec.ghost_amp * g_t1
            post_t2[:, :, z_slices] += spec.ghost_amp * g_t2

    # Independent additive Gaussian noise before clipping to [0, 1]
    post_t1 = post_t1 + rng.normal(0.0, spec.noise_sigma, size=shape)
    post_t2 = post_t2 + rng.normal(0.0, spec.noise_sigma, size=shape)

    post_t1 = np.clip(post_t1, 0.0, 1.0)
    post_t2 = np.clip(post_t2, 0.0, 1.0)
    post_t1[~post_mask] = 0.0
    post_t2[~post_mask] = 0.0
    # Ensure post[0] > 0 strictly matches post_mask
    post_t1[post_mask] = np.maximum(post_t1[post_mask], 1e-3)
    post = np.stack([post_t1, post_t2], axis=0).astype(np.float32)

    # 8. Baseline infiltration risk scores (float32, 1 on core, < 1 elsewhere, 0 off brain)
    # Biased direction so Plan 1 differs meaningfully from isotropic Plan 0
    pref_dir = rng.standard_normal(3)
    pref_dir /= max(float(np.linalg.norm(pref_dir)), 1e-8)
    dist_core = distance_transform_edt(~core_b, sampling=spacing)
    proj = np.sum((pos - tc) * pref_dir, axis=-1)
    eff_dist = np.maximum(dist_core - 0.30 * np.clip(proj, -12.0, 15.0), 0.0)
    raw_score = np.exp(-eff_dist / 14.0) * (0.94 + 0.04 * np.tanh(_smooth_field(rng, shape, spacing, 18.0)))
    scores = np.clip(raw_score, 0.0, 0.995).astype(np.float32)
    scores[core_b] = np.float32(1.0)
    scores[~brain] = np.float32(0.0)

    # Trigger fallback (< K positive in-brain scores) where configured
    do_fallback = (spec.fallback_mode == "all") or (spec.fallback_mode == "half" and case_idx % 2 == 0)
    if do_fallback:
        K_std = int(((dist_core <= 15.0) & brain).sum())
        # Keep core plus a sparse subset strictly smaller than K_std
        target_pos = max(int(core_b.sum()), int(0.55 * K_std))
        brain_noncore = np.flatnonzero(brain & ~core_b)
        if target_pos < K_std and brain_noncore.size > 0:
            n_keep = max(0, target_pos - int(core_b.sum()))
            # Keep highest scores among noncore, zero out the rest
            sc_nc = scores.flat[brain_noncore]
            ord_nc = np.argsort(sc_nc)
            zero_idx = brain_noncore[ord_nc[: max(0, brain_noncore.size - n_keep)]]
            scores.flat[zero_idx] = np.float32(0.0)
    elif spec.ties_mode:
        # Quantize non-core positive scores to force genuine exact ties at the K-th boundary
        noncore = brain & ~core_b & (scores > 0)
        scores[noncore] = np.round(scores[noncore] * 20.0) / np.float32(20.0)
        scores[noncore] = np.clip(scores[noncore], np.float32(0.05), np.float32(0.95))

    # Also enforce exact ties on fallback-off cases in R08/R12
    if spec.ties_mode and not do_fallback:
        scores[core_b] = np.float32(1.0)
        scores[~brain] = np.float32(0.0)

    plan0_true, plan1_true = reference_plans(core_b, brain, scores, spacing)

    # Sanity check truth inverse residual (fwd exact + trilinear round-trip well below 0.085 mm)
    fwd_res = f_star + trilinear_sample_vector(g_star, pos + f_star, spacing)
    fwd_rms = float(np.sqrt(np.mean(np.sum(fwd_res[brain] ** 2, axis=-1))))
    assert fwd_rms < 1e-5, f"Truth forward inverse residual too large: {fwd_rms}"
    rt_truth = round_trip_rms(f_star, g_star, spacing, brain, post[0] > 0)
    assert rt_truth < 0.030, f"Truth round-trip too large: {rt_truth}"

    return {
        "regime": spec.name,
        "high_noise": spec.high_noise,
        "case_id": f"{spec.name}_c{case_idx}",
        "pre": pre,
        "post": post,
        "spacing": spacing,
        "parameters": parameters,
        "centre": centre,
        "baseline": baseline,
        "follow": follow,
        "brain": brain,
        "scores": scores,
        "f_star": f_star,
        "g_star": g_star,
        "plan0_true": plan0_true,
        "plan1_true": plan1_true,
    }


def generate_planning_unit_cases() -> list[dict]:
    """Deterministic unit edge cases probing exact physical margin, ties, and full-grid D fade."""
    cases = []

    # Case U1: Anisotropic 15 mm physical margin + exact score ties at K-th cutoff
    shape = (28, 30, 28)
    spacing = np.array([3.0, 5.0, 6.0], dtype=np.float64)
    idx = np.indices(shape, dtype=np.float64)
    brain = np.zeros(shape, dtype=bool)
    brain[4:24, 4:26, 4:24] = True
    baseline = np.zeros(shape, dtype=np.uint8)
    baseline[13:15, 14:16, 13:15] = 3
    baseline[14, 15, 14] = 1
    core = np.isin(baseline, [1, 3])
    # Deliberately create large plateau of tied score=0.5 around core
    scores = np.zeros(shape, dtype=np.float32)
    scores[brain] = np.float32(0.5)
    scores[core] = np.float32(1.0)
    plan0, plan1 = reference_plans(core, brain, scores, spacing)
    cases.append({
        "name": "U1_aniso_margin_and_score_ties",
        "core": core,
        "brain": brain,
        "scores": scores,
        "spacing": spacing,
        "plan0_true": plan0,
        "plan1_true": plan1,
        "zero_rec": False,
    })

    # Case U2: Distance-fade fallback with asymmetric exterior padding so full-grid D != brain D,
    # plus anisotropic spacing and exact distance ties in C-order flat index!
    shape2 = (30, 32, 28)
    spacing2 = np.array([3.0, 4.0, 5.0], dtype=np.float64)
    brain2 = np.zeros(shape2, dtype=bool)
    # Place brain offset toward one corner so max grid distance D occurs far outside brain!
    brain2[2:18, 2:20, 2:18] = True
    baseline2 = np.zeros(shape2, dtype=np.uint8)
    baseline2[9:11, 10:12, 9:11] = 3
    baseline2[9, 10, 9] = 1
    core2 = np.isin(baseline2, [1, 3])
    # Only core voxels have positive score (< K), triggering distance-fade fallback
    scores2 = np.zeros(shape2, dtype=np.float32)
    scores2[core2] = np.float32(1.0)
    plan0_2, plan1_2 = reference_plans(core2, brain2, scores2, spacing2)
    cases.append({
        "name": "U2_fade_fallback_fullgrid_D_and_ties",
        "core": core2,
        "brain": brain2,
        "scores": scores2,
        "spacing": spacing2,
        "plan0_true": plan0_2,
        "plan1_true": plan1_2,
        "zero_rec": False,
    })

    # Case U3: Zero-recurrence denominator edge case -> coverage must be 1.0
    cases.append({
        "name": "U3_zero_recurrence_denominator",
        "core": core,
        "brain": brain,
        "scores": scores,
        "spacing": spacing,
        "plan0_true": plan0,
        "plan1_true": plan1,
        "zero_rec": True,
    })

    return cases
