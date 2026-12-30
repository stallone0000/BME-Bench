"""Longitudinal phantom with two oblique, sequentially filtered acquisitions."""
import numpy as np
from scipy.spatial.transform import Rotation
from scipy.ndimage import gaussian_filter, map_coordinates

from b_metrics import (
    compute_jacobian_det,
    compute_round_trip_rms,
    min_kuhn_tetrahedra_ratio,
    reference_plans,
    sample_vector_field_trilinear,
)

REGIME_NAMES = ("Motion", "Distortion", "Resection", "Compound")

REGIME_CFG = {
    "Motion": {
        "pkt_rms_range": (1.84, 2.09),
        "pkt_gain_max": 0.135,
        "b_rms_range": (0.60, 0.96),
        "b_sigma_range": (25.0, 35.0),
        "cav_radius_range": (7.2, 9.6),
        "cav_expand_range": (0.12, 0.165),
        "n_satellites": (0, 1),
        "aff_rot_err_deg": (0.70, 1.30),
        "aff_scale_err": (0.004, 0.010),
        "aff_trans_err_mm": (0.85, 1.60),
        "smooth_rms_range": (0.78, 1.15),
        "noise_range": (0.0090, 0.0096),
        "attenuation_prob": 0.20,
        "ghost_prob": 0.15,
    },
    "Distortion": {
        "pkt_rms_range": (1.42, 1.74),
        "pkt_gain_max": 0.092,
        "b_rms_range": (2.25, 2.95),
        "b_sigma_range": (18.0, 26.0),
        "cav_radius_range": (7.8, 10.5),
        "cav_expand_range": (0.125, 0.175),
        "n_satellites": (0, 1),
        "aff_rot_err_deg": (0.9, 1.65),
        "aff_scale_err": (0.007, 0.014),
        "aff_trans_err_mm": (1.1, 2.1),
        "smooth_rms_range": (1.35, 1.95),
        "noise_range": (0.0108, 0.0130),
        "attenuation_prob": 0.30,
        "ghost_prob": 0.25,
    },
    "Resection": {
        "pkt_rms_range": (1.42, 1.74),
        "pkt_gain_max": 0.090,
        "b_rms_range": (0.72, 1.12),
        "b_sigma_range": (25.0, 35.0),
        "cav_radius_range": (11.5, 14.5),
        "cav_expand_range": (0.155, 0.195),
        "n_satellites": (1, 3),
        "aff_rot_err_deg": (0.75, 1.40),
        "aff_scale_err": (0.005, 0.011),
        "aff_trans_err_mm": (0.90, 1.75),
        "smooth_rms_range": (0.80, 1.18),
        "noise_range": (0.0090, 0.0098),
        "attenuation_prob": 0.20,
        "ghost_prob": 0.16,
    },
    "Compound": {
        "pkt_rms_range": (1.84, 2.09),
        "pkt_gain_max": 0.138,
        "b_rms_range": (2.25, 2.95),
        "b_sigma_range": (18.0, 26.0),
        "cav_radius_range": (11.8, 15.0),
        "cav_expand_range": (0.155, 0.205),
        "n_satellites": (1, 3),
        "aff_rot_err_deg": (1.05, 1.85),
        "aff_scale_err": (0.008, 0.016),
        "aff_trans_err_mm": (1.25, 2.30),
        "smooth_rms_range": (1.35, 1.95),
        "noise_range": (0.0116, 0.0138),
        "attenuation_prob": 0.72,
        "ghost_prob": 0.72,
    },
}


def _rotation_matrix(angles_rad: np.ndarray) -> np.ndarray:
    rx, ry, rz = angles_rad
    cx, sx = np.cos(rx), np.sin(rx)
    cy, sy = np.cos(ry), np.sin(ry)
    cz, sz = np.cos(rz), np.sin(rz)
    Rx = np.array([[1.0, 0.0, 0.0], [0.0, cx, -sx], [0.0, sx, cx]])
    Ry = np.array([[cy, 0.0, sy], [0.0, 1.0, 0.0], [-sy, 0.0, cy]])
    Rz = np.array([[cz, -sz, 0.0], [sz, cz, 0.0], [0.0, 0.0, 1.0]])
    return Rz @ Ry @ Rx


def _smooth_field(rng: np.random.Generator, shape, spacing, sigma_mm: float) -> np.ndarray:
    raw = rng.standard_normal(shape)
    sigma_vox = np.maximum(sigma_mm / spacing, 0.8)
    sm = gaussian_filter(raw, sigma=tuple(sigma_vox), mode="nearest")
    std = float(np.std(sm))
    if std > 1e-12:
        sm = (sm - float(np.mean(sm))) / std
    return sm


def _invert_reverse_field(g_true: np.ndarray, spacing: np.ndarray, n_iter: int = 24) -> np.ndarray:
    """Compute sampled forward truth f* as exact numerical inverse of g* under trilinear + edge replication."""
    shape = g_true.shape[:3]
    sp = np.asarray(spacing, dtype=np.float64)
    idx = np.indices(shape, dtype=np.float64).transpose(1, 2, 3, 0)
    x = idx * sp

    # Initial guess via linear approximation y0 = x - g*(x)
    y = x - g_true

    # Precompute Jacobian of g* on grid for fast Newton step
    Dg = np.empty(shape + (3, 3), dtype=np.float64)
    for a in range(3):
        for b in range(3):
            Dg[..., a, b] = np.gradient(g_true[..., a], sp[b], axis=b, edge_order=1)
        Dg[..., a, a] += 1.0
    Jinv_grid = np.linalg.inv(Dg)

    for it in range(n_iter):
        q = np.moveaxis(y / sp, -1, 0)
        g_y = sample_vector_field_trilinear(g_true, q)
        res = (y + g_y) - x
        max_res = float(np.max(np.abs(res)))
        if max_res < 1e-8:
            break
        # Use local Jacobian evaluated at current y (nearest grid approximation -> superlinear convergence)
        iy = np.clip(np.rint(y / sp).astype(np.int64), 0, np.array(shape) - 1)
        Jinv = Jinv_grid[iy[..., 0], iy[..., 1], iy[..., 2]]
        step = np.einsum("...ij,...j->...i", Jinv, res)
        damp = 0.85 if it < 6 else 1.0
        y = y - damp * step

    # Polish with exact fixed-point steps if any corner had slight oscillation
    for _ in range(6):
        q = np.moveaxis(y / sp, -1, 0)
        g_y = sample_vector_field_trilinear(g_true, q)
        res = (y + g_y) - x
        if float(np.max(np.abs(res))) < 1e-8:
            break
        y = y - 0.65 * res

    # The finite difference Jacobian is inappropriate outside the box.
    # Refine the few remaining edge samples using the clamped map directly.
    active = np.flatnonzero(np.max(np.abs(res),axis=-1)>1.e-8)
    points = y.reshape(-1,3)
    for _ in range(100):
        if not active.size:
            return y - x
        pos = points[active]
        q = (pos / sp).T
        residual = pos + np.column_stack([
            map_coordinates(g_true[...,d],q,order=1,mode="nearest")
            for d in range(3)]) - x.reshape(-1,3)[active]
        points[active] -= .75*residual
        active = active[np.max(np.abs(residual),axis=1)>1.e-9]
    raise ArithmeticError("reference inverse did not converge")


def _sample_packet_params(rng: np.random.Generator, rms_range, gain_max):
    """Sample zero-sum 4-packet 3D translations (RMS in rms_range) and zero-sum gains (|a| <= gain_max)."""
    t = rng.standard_normal((4, 3))
    t -= np.mean(t, axis=0, keepdims=True)
    cur_rms = float(np.sqrt(np.mean(np.sum(t ** 2, axis=1))))
    target_rms = float(rng.uniform(*rms_range))
    t *= target_rms / max(cur_rms, 1e-9)

    a = rng.uniform(-1.0, 1.0, size=4)
    a -= np.mean(a)
    max_a = float(np.max(np.abs(a)))
    target_gain = float(rng.uniform(0.45 * gain_max, gain_max))
    if max_a > 1e-9:
        a *= target_gain / max_a
    # Enforce exact float64 zero sum by adjusting last element slightly if needed
    t[3] = -np.sum(t[:3], axis=0)
    a[3] = -float(np.sum(a[:3]))
    # Re-verify bounds
    if float(np.max(np.abs(a))) > 0.139:
        a *= 0.138 / float(np.max(np.abs(a)))
    return t, a


def generate_case(regime: str, case_index: int, seed_offset: int = 0) -> dict:
    """Generate one deterministic independent subject pair strictly conforming to CONTRACT.md."""
    cfg = REGIME_CFG[regime]
    reg_id = REGIME_NAMES.index(regime)
    base_seed = 190_000_000 + reg_id * 100_000 + case_index * 97 + seed_offset * 1_000_003

    for attempt in range(30):
        rng = np.random.default_rng(base_seed + attempt * 7919)

        # 1. Grid shape in [28, 32]^3 and spacing in [3.4, 5.4]^3 mm
        shape = tuple(int(x) for x in rng.integers(28, 33, size=3))
        # Balance resolution and thick-slice direction across protocol strata.
        sp0 = 3.4 + 0.25 * (case_index % 4)
        spacing = rng.permutation(sp0 + np.array([0., .55, 1.1])) + rng.uniform(0., .15, 3)
        idx = np.indices(shape, dtype=np.float64).transpose(1, 2, 3, 0)
        phys = idx * spacing
        fov = (np.array(shape, dtype=np.float64) - 1.0) * spacing
        c_fov = 0.5 * fov

        # 2. Baseline brain support (smooth organic ellipsoid with >= 3-voxel margin)
        semi = np.array([
            rng.uniform(0.35, 0.40) * fov[0],
            rng.uniform(0.37, 0.42) * fov[1],
            rng.uniform(0.34, 0.39) * fov[2],
        ])
        b_center = c_fov + rng.uniform(-0.03, 0.03, size=3) * fov
        rel = (phys - b_center) / semi
        r_ell = np.sqrt(np.sum(rel ** 2, axis=-1))
        shell_warp = 0.065 * _smooth_field(rng, shape, spacing, sigma_mm=24.0)
        brain = (r_ell + shell_warp) <= 1.0
        # Guarantee zero border layer of at least 2 voxels on all faces
        brain[:2, :, :] = False
        brain[-2:, :, :] = False
        brain[:, :2, :] = False
        brain[:, -2:, :] = False
        brain[:, :, :2] = False
        brain[:, :, -2:] = False

        # 3. Rich multi-scale anatomical contrast inside brain (WM, GM, CSF ventricles, sulci, deep nuclei)
        # Keep smoothness >= 1.1 voxels for accurate cubic spline resampling while giving crisp realistic MRI gradients.
        s_coarse = _smooth_field(rng, shape, spacing, sigma_mm=max(16.0, 2.0 * float(np.mean(spacing))))
        s_mid = _smooth_field(rng, shape, spacing, sigma_mm=max(8.5, 1.3 * float(np.mean(spacing))))
        s_fine = _smooth_field(rng, shape, spacing, sigma_mm=max(5.5, 1.05 * float(np.mean(spacing))))

        # Cortical ribbon near outer brain shell (0.76 <= r_ell <= 1.0) + gyral folds
        cortex_band = np.exp(-0.5 * ((r_ell - 0.87 + 0.06 * s_mid) / 0.09) ** 2)
        # Bilateral ventricles near center
        v_left = np.sum(((phys - (b_center + np.array([-0.14 * semi[0], 0.02 * semi[1], 0.06 * semi[2]])))
                         / np.array([0.11 * semi[0], 0.25 * semi[1], 0.14 * semi[2]])) ** 2, axis=-1)
        v_right = np.sum(((phys - (b_center + np.array([0.14 * semi[0], 0.02 * semi[1], 0.06 * semi[2]])))
                          / np.array([0.11 * semi[0], 0.25 * semi[1], 0.14 * semi[2]])) ** 2, axis=-1)
        vent = np.maximum(np.exp(-2.0 * v_left), np.exp(-2.0 * v_right))
        # Deep gray nuclei (thalamus/putamen-like)
        n_left = np.sum(((phys - (b_center + np.array([-0.22 * semi[0], -0.05 * semi[1], -0.06 * semi[2]])))
                         / np.array([0.13 * semi[0], 0.16 * semi[1], 0.14 * semi[2]])) ** 2, axis=-1)
        n_right = np.sum(((phys - (b_center + np.array([0.22 * semi[0], -0.05 * semi[1], -0.06 * semi[2]])))
                          / np.array([0.13 * semi[0], 0.16 * semi[1], 0.14 * semi[2]])) ** 2, axis=-1)
        nuclei = np.maximum(np.exp(-1.8 * n_left), np.exp(-1.8 * n_right))

        # Structured 3D gyral/sulcal anatomical folds for crisp non-degenerate gradients in all 3 axes
        k_freq = 2.0 * np.pi / np.maximum(rng.uniform(18.0, 26.0, size=3), 3.1 * spacing)
        ph0 = rng.uniform(0, 2 * np.pi, size=3)
        wave1 = np.sin(phys[..., 0] * k_freq[0] + ph0[0] + 0.7 * s_coarse) * np.cos(phys[..., 1] * k_freq[1] + ph0[1])
        wave2 = np.cos(phys[..., 2] * k_freq[2] + ph0[2] + 0.6 * s_mid) * np.sin(phys[..., 0] * 0.9 * k_freq[0] + ph0[2])
        wave3 = np.sin(phys[..., 1] * 0.85 * k_freq[1] + ph0[0]) * np.sin(phys[..., 2] * 0.85 * k_freq[2] + ph0[1])
        # Crisp nonlinear tissue-interface transitions (WM/GM/CSF)
        sulci = np.tanh(1.4 * s_mid)

        # T1c (channel 0): bright WM, darker GM, dark CSF ventricles
        t1 = (
            0.55
            - 0.20 * cortex_band
            - 0.13 * nuclei
            - 0.40 * vent
            + 0.095 * sulci
            + 0.075 * s_coarse
            + 0.065 * s_fine
            + 0.088 * wave1
            + 0.070 * wave2
            + 0.055 * wave3
        )
        # T2 (channel 1): darker WM, brighter GM, bright CSF ventricles, complementary texture
        t2 = (
            0.42
            + 0.20 * cortex_band
            + 0.11 * nuclei
            + 0.44 * vent
            - 0.090 * sulci
            - 0.065 * s_coarse
            - 0.070 * s_fine
            - 0.075 * wave1
            + 0.088 * wave2
            - 0.065 * wave3
        )

        # 4. Baseline tumor placement inside brain (well inside interior)
        # Pick tumor center in one hemisphere away from ventricles
        hemi = 1.0 if rng.random() < 0.5 else -1.0
        tum_off = np.array([
            hemi * rng.uniform(0.28, 0.46) * semi[0],
            rng.uniform(-0.32, 0.32) * semi[1],
            rng.uniform(-0.22, 0.26) * semi[2],
        ])
        tum_center = b_center + tum_off
        d_tum = np.sqrt(np.sum((phys - tum_center) ** 2, axis=-1))
        tum_irreg = 2.4 * _smooth_field(rng, shape, spacing, sigma_mm=14.0)
        d_tum_eff = d_tum + tum_irreg

        r_nec = float(rng.uniform(5.5, 8.5))
        r_enh = r_nec + float(rng.uniform(3.5, 5.5))
        r_ede = r_enh + float(rng.uniform(7.5, 13.0))

        baseline = np.zeros(shape, dtype=np.uint8)
        baseline[(d_tum_eff <= r_ede) & brain] = 2
        baseline[(d_tum_eff <= r_enh) & brain] = 3
        baseline[(d_tum_eff <= r_nec) & brain] = 1
        core = np.isin(baseline, [1, 3])
        if int(core.sum()) < 8 or int((baseline == 3).sum()) < 4:
            continue

        # Modulate baseline T1c and T2 on baseline tumor labels
        ede_m = baseline == 2
        enh_m = baseline == 3
        nec_m = baseline == 1
        t1[ede_m] = 0.33 + 0.04 * s_mid[ede_m]
        t2[ede_m] = 0.74 + 0.05 * s_mid[ede_m]
        t1[enh_m] = 0.84 + 0.05 * s_fine[enh_m]
        t2[enh_m] = 0.56 + 0.04 * s_fine[enh_m]
        t1[nec_m] = 0.19 + 0.03 * s_fine[nec_m]
        t2[nec_m] = 0.78 + 0.04 * s_fine[nec_m]

        t1 = np.where(brain, np.clip(t1, 0.06, 0.96), 0.0)
        t2 = np.where(brain, np.clip(t2, 0.06, 0.96), 0.0)
        pre = np.stack([t1, t2], axis=0).astype(np.float32)

        # 5. Baseline risk scores: 1.0 on core, strictly < 1.0 elsewhere in brain, 0.0 off brain
        # Add an anisotropic infiltration lobe so topk_plan differs meaningfully from isotropic 15mm plan
        lobe_dir = rng.standard_normal(3)
        lobe_dir /= max(float(np.linalg.norm(lobe_dir)), 1e-9)
        lobe_center = tum_center + rng.uniform(10.0, 18.0) * lobe_dir
        d_lobe = np.sqrt(np.sum((phys - lobe_center) ** 2, axis=-1))
        raw_score = np.exp(-0.5 * (d_tum / 15.0) ** 2) * 0.55 + np.exp(-0.5 * (d_lobe / 16.0) ** 2) * 0.42
        raw_score += 0.03 * (s_mid - float(np.min(s_mid))) / max(float(np.ptp(s_mid)), 1e-6)
        raw_score = np.clip(raw_score, 1e-4, 0.97)
        # Occasionally test sparse scores (< K positive in-brain voxels) inside full pipeline
        if case_index % 17 == 13:
            raw_score = np.where(d_tum <= r_enh + 2.0, raw_score, 0.0)
        scores = np.where(brain, raw_score, 0.0).astype(np.float32)
        scores[core] = np.float32(1.0)

        # 6. Hidden true global affine + preliminary affine
        centre = (b_center + rng.uniform(-4.0, 4.0, size=3)).astype(np.float64)
        rot_true = np.deg2rad(rng.uniform(-2.6, 2.6, size=3))
        scale_true = np.diag(rng.uniform(0.986, 1.014, size=3))
        shear_true = np.eye(3)
        shear_true[0, 1] = rng.uniform(-0.010, 0.010)
        shear_true[1, 2] = rng.uniform(-0.010, 0.010)
        A_true = _rotation_matrix(rot_true) @ shear_true @ scale_true
        b_true = rng.uniform(-3.0, 3.0, size=3)

        T_fwd = np.eye(4)
        T_fwd[:3, :3] = A_true
        T_fwd[:3, 3] = b_true + centre - A_true @ centre
        T_inv = np.linalg.inv(T_fwd)

        # Preliminary affine with error
        d_rot = np.deg2rad(rng.uniform(*cfg["aff_rot_err_deg"], size=3) * rng.choice([-1.0, 1.0], size=3))
        d_sc = rng.uniform(*cfg["aff_scale_err"], size=3) * rng.choice([-1.0, 1.0], size=3)
        A_prelim = _rotation_matrix(d_rot) @ np.diag(1.0 + d_sc) @ A_true
        b_prelim = b_true + rng.uniform(*cfg["aff_trans_err_mm"], size=3) * rng.choice([-1.0, 1.0], size=3)
        parameters = np.concatenate([A_prelim.ravel(), b_prelim]).astype(np.float64)

        # 7. Hidden reverse displacement g*(y): affine + smooth residual + local surgical-bed reverse expansion
        g_aff = np.einsum("ij,...j->...i", T_inv[:3, :3] - np.eye(3), phys) + T_inv[:3, 3]

        smooth_sigma = float(rng.uniform(28.0, 37.0))
        g_sm = np.stack([_smooth_field(rng, shape, spacing, smooth_sigma) for _ in range(3)], axis=-1)
        cur_sm_rms = float(np.sqrt(np.mean(np.sum(g_sm ** 2, axis=-1))))
        g_sm *= float(rng.uniform(*cfg["smooth_rms_range"])) / max(cur_sm_rms, 1e-9)

        # Cavity center in follow-up physical coords (mapped from baseline tumor center via true forward affine)
        y_cav = A_true @ (tum_center - centre) + centre + b_true + rng.uniform(-2.0, 2.0, size=3)
        R_cav_def = float(rng.uniform(17.0, 19.8))  # characteristic radius around 18 mm
        alpha_cav = float(rng.uniform(*cfg["cav_expand_range"]))
        r_vec = phys - y_cav
        r2 = np.sum(r_vec ** 2, axis=-1, keepdims=True)
        g_cav = alpha_cav * r_vec * np.exp(-0.5 * r2 / (R_cav_def ** 2))

        g_true = (g_aff + g_sm + g_cav).astype(np.float64)

        # Validate g_true diffeomorphism before inverting
        if float(np.max(np.abs(g_true))) > 19.2:
            continue
        Jg_true = compute_jacobian_det(g_true, spacing)
        if float(np.min(Jg_true)) < 0.52 or float(np.max(Jg_true)) > 2.08:
            continue
        if min_kuhn_tetrahedra_ratio(g_true, spacing) <= 0.12:
            continue

        # 8. Exact numerical inverse f* via trilinear interpolation with edge replication
        f_true = _invert_reverse_field(g_true, spacing)
        if float(np.max(np.abs(f_true))) > 19.2:
            continue
        Jf_true = compute_jacobian_det(f_true, spacing)
        if float(np.min(Jf_true)) < 0.52 or float(np.max(Jf_true)) > 2.08:
            continue
        if min_kuhn_tetrahedra_ratio(f_true, spacing) <= 0.12:
            continue

        # 9. Independently perturbed follow-up skull support (asymmetric inward skull-strip perturbation
        # so binary skull masks cannot supply point correspondences while staying on genuine brain tissue)
        q_g_base = np.moveaxis((phys + g_true) / spacing, -1, 0)
        warped_brain_dist = map_coordinates(
            (1.0 - r_ell - shell_warp), q_g_base, order=1, mode="nearest"
        )
        skull_trim = 0.018 + 0.028 * np.abs(_smooth_field(rng, shape, spacing, sigma_mm=24.0))
        follow_skull = (warped_brain_dist - skull_trim) > 0.0
        follow_skull[:2, :, :] = False
        follow_skull[-2:, :, :] = False
        follow_skull[:, :2, :] = False
        follow_skull[:, -2:, :] = False
        follow_skull[:, :, :2] = False
        follow_skull[:, :, -2:] = False
        if int(follow_skull.sum()) < 500:
            continue

        # Check truth round-trip residual is well below the 0.038 mm safeguard
        rt_true = compute_round_trip_rms(f_true, g_true, brain, follow_skull, spacing)
        if rt_true > 0.028:
            continue

        # 10. Follow-up labels (cavity 4, recurrent enhancing 3, necrosis 1, edema 2)
        follow = np.zeros(shape, dtype=np.uint8)
        cav_rad = float(rng.uniform(*cfg["cav_radius_range"]))
        cav_irreg = 2.0 * _smooth_field(rng, shape, spacing, sigma_mm=14.0)
        d_cav = np.sqrt(np.sum((phys - y_cav) ** 2, axis=-1)) + cav_irreg

        # Edema halo around cavity
        follow[(d_cav <= cav_rad + float(rng.uniform(5.2, 8.8))) & follow_skull] = 2
        # Cavity itself
        follow[(d_cav <= cav_rad) & follow_skull] = 4

        # Primary recurrence along cavity margin (enhancing rim + necrotic focus)
        rec_dir = rng.standard_normal(3)
        rec_dir /= max(float(np.linalg.norm(rec_dir)), 1e-9)
        rec_center = y_cav + (cav_rad + rng.uniform(1.0, 4.5)) * rec_dir
        d_rec = np.sqrt(np.sum((phys - rec_center) ** 2, axis=-1))
        r_rec_enh = float(rng.uniform(6.8, 9.8))
        r_rec_nec = float(rng.uniform(3.0, 4.8))
        follow[(d_rec <= r_rec_enh + 5.5) & follow_skull & (follow == 0)] = 2
        follow[(d_rec <= r_rec_enh) & follow_skull] = 3
        follow[(d_rec <= r_rec_nec) & follow_skull] = 1

        # Satellite recurrent nodules (especially in Resection & Compound)
        n_sat = int(rng.integers(cfg["n_satellites"][0], cfg["n_satellites"][1] + 1))
        for _ in range(n_sat):
            sat_dir = rng.standard_normal(3)
            sat_dir /= max(float(np.linalg.norm(sat_dir)), 1e-9)
            sat_center = y_cav + (cav_rad + rng.uniform(10.0, 22.0)) * sat_dir
            d_sat = np.sqrt(np.sum((phys - sat_center) ** 2, axis=-1))
            r_sat = float(rng.uniform(4.8, 7.2))
            follow[(d_sat <= r_sat + 4.5) & follow_skull & (follow == 0)] = 2
            follow[(d_sat <= r_sat) & follow_skull] = 3
            if rng.random() < 0.5:
                follow[(d_sat <= 0.48 * r_sat) & follow_skull] = 1

        # Ensure both truth recurrence columns have positive mass
        if int((follow == 3).sum()) < 4 or int(np.isin(follow, [1, 3]).sum()) < 6:
            continue

        # 11. Follow-up acquisition: interleaved 4-packet motion & gain + opposite phase distortion B(y) e
        t_pkt = np.zeros((2, 4, 3), dtype=np.float64)
        a_pkt = np.zeros((2, 4), dtype=np.float64)
        for m in range(2):
            t_pkt[m], a_pkt[m] = _sample_packet_params(rng, cfg["pkt_rms_range"], cfg["pkt_gain_max"])

        b_sigma = float(rng.uniform(*cfg["b_sigma_range"]))
        B_raw = _smooth_field(rng, shape, spacing, b_sigma)
        b_in_rms = float(np.sqrt(np.mean(B_raw[follow_skull] ** 2)))
        b_target_rms = float(rng.uniform(*cfg["b_rms_range"]))
        B = 4*np.tanh(B_raw * (b_target_rms / max(b_in_rms, 0.2)) / 4)
        dB = np.gradient(B, spacing[0], axis=0)
        if np.max(np.abs(dB[follow_skull])) > .56:
            continue

        # Packet poses are centred in the Lie algebra of rotations.
        omega = rng.normal(size=(2,4,3))
        omega -= omega.mean(axis=1, keepdims=True)
        rms = np.sqrt(np.sum(omega**2, axis=2).mean(axis=1))
        bounds = (3.4, 4.5) if regime in ('Motion','Compound') else (2.6, 3.6)
        omega *= (np.deg2rad(rng.uniform(*bounds, size=2))/rms)[:,None,None]
        poses = Rotation.from_rotvec(omega.reshape(-1,3)).as_matrix().reshape(2,4,3,3)

        k_idx = [
            np.broadcast_to((np.arange(shape[2]) % 4)[None, None, :], shape),  # ch0 axial: i[2] % 4
            np.broadcast_to((np.arange(shape[1]) % 4)[None, :, None], shape),  # ch1 coronal: i[1] % 4
        ]

        post = np.zeros((2,) + shape, dtype=np.float64)
        f_tex = _smooth_field(rng, shape, spacing, sigma_mm=10.0)

        # Shared localized axial-plane attenuation OR displaced ghost along axis 1 on 2 axial planes
        z_valid = np.where(np.any(follow_skull, axis=(0, 1)))[0]
        att_planes = []
        att_factors = []
        if rng.random() < cfg["attenuation_prob"] and z_valid.size >= 5:
            n_pl = int(rng.integers(1, 3))
            att_planes = list(rng.choice(z_valid[1:-1], size=min(n_pl, z_valid.size - 2), replace=False))
            att_factors = [float(rng.uniform(0.68, 0.84)) for _ in att_planes]

        ghost_planes = []
        ghost_shift = 0
        ghost_w = 0.0
        if rng.random() < cfg["ghost_prob"] and z_valid.size >= 5:
            avail = [z for z in z_valid[1:-1] if z not in att_planes]
            if len(avail) >= 2:
                ghost_planes = list(rng.choice(avail, size=2, replace=False))
                ghost_shift = int(rng.choice([-4, -3, 3, 4]))
                ghost_w = float(rng.uniform(0.11, 0.17))

        for m in range(2):
            km = k_idx[m]
            t_map = t_pkt[m][km]  # (*S, 3)
            a_map = a_pkt[m][km]  # (*S,)
            pol = 1.0 - 2.0 * m  # +1 for ch0, -1 for ch1
            # Warps do not commute. The scanner first moves the sampling
            # location, then nominal anatomy is evaluated at that position.
            offset = phys - centre
            offset[...,0] += pol * B
            q = centre + t_map + np.einsum('...ij,...j->...i', poses[m][km], offset)
            p_phys = q + sample_vector_field_trilinear(g_true, np.moveaxis(q / spacing, -1, 0))
            q_m = np.moveaxis(p_phys / spacing, -1, 0)
            clean = map_coordinates(
                pre[m].astype(np.float64), q_m, order=3, mode="nearest", prefilter=True
            )
            sig = clean * (1.0 + a_map) * (1.0 + pol * dB)

            # Replace signals at nonzero follow labels
            nz_cav = follow == 4
            nz_enh = follow == 3
            nz_nec = follow == 1
            nz_ede = follow == 2
            if m == 0:
                sig[nz_cav] = 0.11 + 0.025 * f_tex[nz_cav]
                sig[nz_enh] = 0.85 + 0.045 * f_tex[nz_enh]
                sig[nz_nec] = 0.17 + 0.030 * f_tex[nz_nec]
                sig[nz_ede] = 0.31 + 0.040 * f_tex[nz_ede]
            else:
                sig[nz_cav] = 0.84 + 0.040 * f_tex[nz_cav]
                sig[nz_enh] = 0.54 + 0.040 * f_tex[nz_enh]
                sig[nz_nec] = 0.77 + 0.040 * f_tex[nz_nec]
                sig[nz_ede] = 0.75 + 0.045 * f_tex[nz_ede]

            # Smooth multiplicative receive bias + global intensity scale + small offset
            bias = 1.0 + float(rng.uniform(0.05, 0.10)) * _smooth_field(rng, shape, spacing, sigma_mm=45.0)
            bias = np.clip(bias, 0.78, 1.22)
            scale_m = float(rng.uniform(0.94, 1.06))
            offset_m = float(rng.uniform(-0.008, 0.008))
            sig = scale_m * bias * sig + offset_m

            # Localized attenuation on 1 or 2 axial planes
            for zp, att in zip(att_planes, att_factors):
                sig[:, :, zp] *= att

            # Small displaced ghost along axis 1 on 2 axial planes (zero-padded, no wraparound)
            for zp in ghost_planes:
                sl = sig[:, :, zp].copy()
                shifted = np.zeros_like(sl)
                if ghost_shift > 0:
                    shifted[:, ghost_shift:] = sl[:, :-ghost_shift]
                else:
                    shifted[:, :ghost_shift] = sl[:, -ghost_shift:]
                sig[:, :, zp] = sl + ghost_w * shifted

            # Causal through-plane response in acquisition order.
            axis = 2-m
            rho = (.28,.34)[m]
            views = np.moveaxis(sig,axis,0)[::int(pol)]
            inside = np.moveaxis(follow_skull,axis,0)[::int(pol)]
            carry = np.zeros(views.shape[1:])
            for plane, support in zip(views,inside):
                carry = np.where(support, (1-rho)*plane + rho*carry, 0.)
                plane[:] = carry

            # Additive Gaussian noise in [0.009, 0.014] before clipping to [0, 1]
            noise_std = float(rng.uniform(*cfg["noise_range"]))
            sig = sig + rng.normal(0.0, noise_std, size=shape)
            sig = np.clip(sig, 0.0, 1.0)

            # Apply follow-up skull support; post[0] strictly positive inside support
            if m == 0:
                sig = np.where(follow_skull, np.maximum(sig, 1e-3), 0.0)
            else:
                sig = np.where(follow_skull, sig, 0.0)
            post[m] = sig

        post_f32 = post.astype(np.float32)
        post0_pos = post_f32[0] > 0.0
        if not np.array_equal(post0_pos, follow_skull):
            continue

        plans_true = reference_plans(core, brain, scores, spacing)

        return {
            "regime": regime,
            "case_id": f"{regime.lower()}_{case_index:03d}",
            "inputs": {
                "pre": pre,
                "post": post_f32,
                "spacing": spacing,
                "parameters": parameters,
                "centre": centre,
                "baseline": baseline,
                "follow": follow,
                "brain": brain,
                "scores": scores,
            },
            "truth": {
                "f_true": f_true,
                "g_true": g_true,
                "plans_true": plans_true,
                "post0_pos": post0_pos,
                "t_pkt": t_pkt,
                "a_pkt": a_pkt,
                "B": B,
                "omega": omega,
                "rt_true_mm": rt_true,
            },
        }

    raise RuntimeError(f"Failed to generate valid case for {regime} #{case_index}")


def perturb_followup_case(case: dict, seed: int) -> dict:
    """Create a follow-up-perturbed copy to verify baseline plans never depend on post-treatment data."""
    rng = np.random.default_rng(seed)
    inp = case["inputs"]
    post_p = inp["post"].copy()
    mask = post_p[0] > 0
    post_p[0, mask] = np.clip(post_p[0, mask] * 0.85 + 0.08 + rng.normal(0, 0.02, int(mask.sum())), 1e-3, 1.0)
    post_p[1, mask] = np.clip(post_p[1, mask] * 1.12 - 0.04 + rng.normal(0, 0.02, int(mask.sum())), 0.0, 1.0)
    follow_p = inp["follow"].copy()
    # Shift follow-up labels around inside mask
    follow_p = np.where(mask & (follow_p == 3), 2, follow_p).astype(np.uint8)
    # Re-seed a small enhancing patch elsewhere inside follow-up skull
    nz = np.argwhere(mask)
    if nz.shape[0] > 20:
        pick = nz[len(nz) // 3 : len(nz) // 3 + 12]
        follow_p[pick[:, 0], pick[:, 1], pick[:, 2]] = 3
    params_p = inp["parameters"].copy()
    params_p[9:] += np.array([1.7, -1.3, 0.9], dtype=np.float64)
    return {
        "pre": inp["pre"].copy(),
        "post": post_p,
        "spacing": inp["spacing"].copy(),
        "parameters": params_p,
        "centre": inp["centre"].copy(),
        "baseline": inp["baseline"].copy(),
        "follow": follow_p,
        "brain": inp["brain"].copy(),
        "scores": inp["scores"].copy(),
    }


def make_evaluator_unit_cases() -> list:
    """Independent direct unit tests for evaluation.evaluate.evaluate_tumor_model."""
    cases = []

    # 1. Anisotropic physical margin (15 mm in mm, not voxels!)
    s = (18, 16, 14)
    sp = np.array([3.0, 5.0, 6.0], dtype=np.float64)
    brain = np.ones(s, dtype=bool)
    brain[0, :, :] = False
    brain[-1, :, :] = False
    core = np.zeros(s, dtype=bool)
    core[9, 8, 7] = True
    rng = np.random.default_rng(1901)
    scores = np.where(brain, rng.uniform(0.05, 0.95, size=s), 0.0).astype(np.float32)
    scores[core] = np.float32(1.0)
    w0 = np.zeros(s, dtype=np.float64)
    w0[8:11, 7:10, 6:8] = 0.65
    w1 = np.zeros(s, dtype=np.float64)
    w1[8:11, 7:10, 6:8] = 1.85  # > 1.0 collided mass deposit!
    cases.append({
        "name": "eval_anisotropic_margin_and_mass_gt1",
        "core": core,
        "brain": brain,
        "scores": scores,
        "spacing": sp,
        "transported": [w0, w1],
    })

    # 2. Exact score ties -> larger C-order flat index wins
    s = (12, 12, 12)
    sp = np.array([4.0, 4.0, 4.0], dtype=np.float64)
    brain = np.ones(s, dtype=bool)
    core = np.zeros(s, dtype=bool)
    core[6, 6, 6] = True
    scores = np.full(s, np.float32(0.5), dtype=np.float32)
    scores[core] = np.float32(1.0)
    w0 = np.zeros(s, dtype=np.float64)
    w0[9:, 9:, 9:] = 1.0
    w1 = np.zeros(s, dtype=np.float64)
    w1[:3, :3, :3] = 1.0
    cases.append({
        "name": "eval_exact_score_ties_c_order",
        "core": core,
        "brain": brain,
        "scores": scores,
        "spacing": sp,
        "transported": [w0, w1],
    })

    # 3. Sparse scores (< K positive in-brain voxels) -> float32(1 - d/D) physical fallback + anisotropic ties
    s = (14, 15, 13)
    sp = np.array([3.2, 5.4, 4.1], dtype=np.float64)
    brain = np.ones(s, dtype=bool)
    brain[:, 0, :] = False
    core = np.zeros(s, dtype=bool)
    core[7, 7, 6] = True
    scores = np.zeros(s, dtype=np.float32)
    scores[core] = np.float32(1.0)
    scores[7, 8, 6] = np.float32(0.7)  # only 2 positive voxels, K will be much larger
    w0 = np.zeros(s, dtype=np.float64)
    w0[6:9, 6:10, 5:8] = 0.5
    w1 = np.zeros(s, dtype=np.float64)
    w1[5:10, 5:10, 4:9] = 2.3
    cases.append({
        "name": "eval_sparse_scores_physical_fade_fallback",
        "core": core,
        "brain": brain,
        "scores": scores,
        "spacing": sp,
        "transported": [w0, w1],
    })

    # 4. Sparse scores with symmetric tie in fade distances -> larger C-order flat index wins
    s = (13, 13, 13)
    sp = np.array([4.0, 4.0, 4.0], dtype=np.float64)
    brain = np.ones(s, dtype=bool)
    core = np.zeros(s, dtype=bool)
    core[6, 6, 6] = True
    scores = np.zeros(s, dtype=np.float32)
    scores[core] = np.float32(1.0)
    w0 = np.zeros(s, dtype=np.float64)
    w0[6, 6, 10] = 1.0
    w1 = np.zeros(s, dtype=np.float64)
    w1[6, 6, 2] = 1.0
    cases.append({
        "name": "eval_sparse_fade_symmetric_ties",
        "core": core,
        "brain": brain,
        "scores": scores,
        "spacing": sp,
        "transported": [w0, w1],
    })

    # 5. Fully positive grid with tiny positive values -> NO fallback triggered!
    s = (12, 12, 12)
    sp = np.array([5.0, 5.0, 5.0], dtype=np.float64)
    brain = np.ones(s, dtype=bool)
    core = np.zeros(s, dtype=bool)
    core[2, 2, 2] = True
    # Put tiny positive scores far from core higher than near core, so fallback would pick wrong voxels
    scores = np.full(s, np.float32(1e-6), dtype=np.float32)
    scores[core] = np.float32(1.0)
    scores[9:11, 9:11, 9:11] = np.float32(5e-5)
    w0 = np.zeros(s, dtype=np.float64)
    w0[9:11, 9:11, 9:11] = 1.0
    w1 = np.zeros(s, dtype=np.float64)
    w1[2:4, 2:4, 2:4] = 1.0
    cases.append({
        "name": "eval_fully_positive_no_fallback",
        "core": core,
        "brain": brain,
        "scores": scores,
        "spacing": sp,
        "transported": [w0, w1],
    })

    # 6. Empty recurrence (all zeros) -> coverage must be all ones
    s = (11, 13, 12)
    sp = np.array([3.5, 4.5, 5.5], dtype=np.float64)
    brain = np.ones(s, dtype=bool)
    core = np.zeros(s, dtype=bool)
    core[5, 6, 6] = True
    scores = np.where(brain, np.float32(0.25), np.float32(0.0)).astype(np.float32)
    scores[core] = np.float32(1.0)
    cases.append({
        "name": "eval_empty_recurrence_ones",
        "core": core,
        "brain": brain,
        "scores": scores,
        "spacing": sp,
        "transported": [np.zeros(s, dtype=np.float64), np.zeros(s, dtype=np.float64)],
    })

    return cases
