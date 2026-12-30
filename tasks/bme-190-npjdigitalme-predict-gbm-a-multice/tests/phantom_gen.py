"""Deterministic synthetic longitudinal brain MRI and multi-artifact acquisition generator.

Implements the exact physical geometry, anatomical deformation, postoperative
pathology, packet rigid motion, opposing phase distortion, receive bias,
axial slice attenuation/ghosts, and slice-history readout equations defined
in CONTRACT.md.
"""
from __future__ import annotations

import numpy as np
from scipy.ndimage import (
    binary_dilation,
    binary_erosion,
    gaussian_filter,
    map_coordinates,
)

REGIMES = ("Motion", "Distortion", "Resection", "Compound")


def rodrigues(omega: np.ndarray) -> np.ndarray:
    """Right-handed active rotation R = exp([omega]_x) on column vectors."""
    w = np.asarray(omega, dtype=np.float64)
    theta = float(np.linalg.norm(w))
    K = np.array(
        [
            [0.0, -w[2], w[1]],
            [w[2], 0.0, -w[0]],
            [-w[1], w[0], 0.0],
        ],
        dtype=np.float64,
    )
    if theta < 1e-12:
        return np.eye(3, dtype=np.float64) + K
    K_unit = K / theta
    return (
        np.eye(3, dtype=np.float64)
        + np.sin(theta) * K_unit
        + (1.0 - np.cos(theta)) * (K_unit @ K_unit)
    )


def trilinear_sample_vec(field: np.ndarray, coords_phys: np.ndarray, spacing: np.ndarray) -> np.ndarray:
    """Sample a 3D vector field (*S, 3) at physical coordinates (3, *S) via trilinear edge-clamped interp."""
    idx = coords_phys / spacing[:, None, None, None]
    out = np.empty(coords_phys.shape[1:] + (3,), dtype=np.float64)
    for d in range(3):
        out[..., d] = map_coordinates(field[..., d], idx, order=1, mode="nearest")
    return out


def invert_trilinear_field(g: np.ndarray, spacing: np.ndarray, max_iter: int = 18) -> np.ndarray:
    """Compute exact numerical inverse f of reverse field g under trilinear edge-clamped interp.

    At baseline physical point x, solves y + g_trilin(y) = x, returning f(x) = y - x.
    """
    S = g.shape[:3]
    grid = np.indices(S, dtype=np.float64)
    x_phys = grid * spacing[:, None, None, None]  # (3, *S)

    # Initial guess: y = x - g(x)
    y = x_phys - np.moveaxis(g, -1, 0)
    for it in range(max_iter):
        idx = y / spacing[:, None, None, None]
        g_y = np.stack(
            [map_coordinates(g[..., d], idx, order=1, mode="nearest") for d in range(3)],
            axis=0,
        )
        res = y + g_y - x_phys
        max_res = float(np.max(np.abs(res)))
        if max_res < 1e-9:
            break
        step = 0.90 if it < 5 else 0.78
        y = y - step * res
    return np.moveaxis(y - x_phys, 0, -1)


def _jacobian_min_max(u: np.ndarray, spacing: np.ndarray) -> tuple[float, float]:
    Du = np.empty(u.shape[:3] + (3, 3), dtype=np.float64)
    for a in range(3):
        for b in range(3):
            Du[..., a, b] = np.gradient(u[..., a], spacing[b], axis=b, edge_order=1)
    F = np.eye(3, dtype=np.float64) + Du
    J = np.linalg.det(F)
    return float(J.min()), float(J.max())


def _tetrahedra_min_ratio(u: np.ndarray, spacing: np.ndarray) -> float:
    S = u.shape[:3]
    grid = np.indices(S, dtype=np.float64)
    X = np.moveaxis(grid * spacing[:, None, None, None], 0, -1) + u
    vol_e = float(spacing[0] * spacing[1] * spacing[2])
    perms = (
        ((0, 1, 2), 1.0),
        ((0, 2, 1), -1.0),
        ((1, 0, 2), -1.0),
        ((1, 2, 0), 1.0),
        ((2, 0, 1), 1.0),
        ((2, 1, 0), -1.0),
    )
    min_ratio = np.inf

    def sl(off):
        return (
            slice(off[0], S[0] - 1 + off[0]),
            slice(off[1], S[1] - 1 + off[1]),
            slice(off[2], S[2] - 1 + off[2]),
        )

    v0 = X[sl((0, 0, 0))]
    for (a, b, c), sgn in perms:
        o1 = [0, 0, 0]
        o1[a] = 1
        o2 = o1.copy()
        o2[b] = 1
        o3 = o2.copy()
        o3[c] = 1
        v1 = X[sl(tuple(o1))]
        v2 = X[sl(tuple(o2))]
        v3 = X[sl(tuple(o3))]
        m0 = v1 - v0
        m1 = v2 - v1
        m2 = v3 - v2
        det_m = np.sum(m0 * np.cross(m1, m2), axis=-1)
        ratio = det_m / (sgn * vol_e)
        rmin = float(ratio.min())
        if rmin < min_ratio:
            min_ratio = rmin
    return float(min_ratio)


def _round_trip_two_way(
    f: np.ndarray, g: np.ndarray, spacing: np.ndarray, brain: np.ndarray, support: np.ndarray
) -> float:
    S = f.shape[:3]
    x_phys = np.indices(S, dtype=np.float64) * spacing[:, None, None, None]
    q_f = x_phys + np.moveaxis(f, -1, 0)
    g_at_f = trilinear_sample_vec(g, q_f, spacing)
    rb = f + g_at_f
    mse_b = float(np.mean(np.sum(rb[brain] ** 2, axis=-1)))

    q_g = x_phys + np.moveaxis(g, -1, 0)
    f_at_g = trilinear_sample_vec(f, q_g, spacing)
    rf = g + f_at_g
    mse_f = float(np.mean(np.sum(rf[support] ** 2, axis=-1)))
    return float(np.sqrt(0.5 * (mse_b + mse_f)))


def _smooth_random_field(rng: np.random.Generator, shape: tuple[int, int, int], sigma_vox: np.ndarray) -> np.ndarray:
    raw = rng.normal(0.0, 1.0, size=shape)
    sm = gaussian_filter(raw, sigma=tuple(float(s) for s in sigma_vox), mode="reflect")
    sm -= float(sm.mean())
    std = float(sm.std())
    if std > 1e-12:
        sm /= std
    return sm


def _sample_packet_params(
    rng: np.random.Generator,
    t_rms_range: tuple[float, float],
    rot_deg_rms_range: tuple[float, float],
    a_max_range: tuple[float, float],
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Sample zero-sum per-packet (t, omega, a) for 2 stacks x 4 packets."""
    t = np.zeros((2, 4, 3), dtype=np.float64)
    omega = np.zeros((2, 4, 3), dtype=np.float64)
    a = np.zeros((2, 4), dtype=np.float64)
    for m in range(2):
        # Translations: zero-sum, exact target RMS of 4 norms
        tm = rng.normal(0.0, 1.0, size=(4, 3))
        tm -= tm.mean(axis=0, keepdims=True)
        cur_rms = float(np.sqrt(np.mean(np.sum(tm ** 2, axis=1))))
        target_t = float(rng.uniform(*t_rms_range))
        t[m] = tm * (target_t / (cur_rms + 1e-12))

        # Rotations: zero-sum, exact target RMS angle in radians
        wm = rng.normal(0.0, 1.0, size=(4, 3))
        wm -= wm.mean(axis=0, keepdims=True)
        cur_w = float(np.sqrt(np.mean(np.sum(wm ** 2, axis=1))))
        target_w = np.deg2rad(float(rng.uniform(*rot_deg_rms_range)))
        omega[m] = wm * (target_w / (cur_w + 1e-12))

        # Gains: zero-sum, |a| <= 0.14
        am = rng.normal(0.0, 1.0, size=4)
        am -= am.mean()
        max_abs = float(np.max(np.abs(am)))
        target_a = float(rng.uniform(*a_max_range))
        a[m] = am * (target_a / (max_abs + 1e-12))
    return t, omega, a


def generate_case(regime: str, case_idx: int, seed_salt: int = 20260419) -> dict:
    """Generate one deterministic graded pair strictly adhering to CONTRACT.md."""
    if regime not in REGIMES:
        raise ValueError(f"Unknown regime {regime}")
    regime_id = REGIMES.index(regime)

    for attempt in range(16):
        ss = np.random.SeedSequence([seed_salt, regime_id, case_idx, attempt])
        rng = np.random.default_rng(ss)

        # 1. Grid geometry: S in [28, 32]^3, spacing in [3.4, 5.4]^3 mm
        S = tuple(int(x) for x in rng.integers(28, 33, size=3))
        spacing = rng.uniform(3.4, 5.4, size=3).astype(np.float64)
        extent = (np.array(S, dtype=np.float64) - 1.0) * spacing
        mid = 0.5 * extent
        centre = (mid + rng.uniform(-3.0, 3.0, size=3)).astype(np.float64)

        grid = np.indices(S, dtype=np.float64)
        X = np.moveaxis(grid * spacing[:, None, None, None], 0, -1)  # (*S, 3)

        # 2. Brain mask (smooth deformed ellipsoid with >= 3 voxels margin from faces)
        safe_half = np.minimum(mid - 3.2 * spacing, extent - mid - 3.2 * spacing)
        semi = np.array(
            [
                safe_half[0] * rng.uniform(0.82, 0.93),
                safe_half[1] * rng.uniform(0.85, 0.95),
                safe_half[2] * rng.uniform(0.80, 0.91),
            ],
            dtype=np.float64,
        )
        brain_center = mid + rng.uniform(-2.0, 2.0, size=3)
        rel = (X - brain_center) / semi
        r_ell = np.sqrt(np.sum(rel ** 2, axis=-1))
        # Subtle smooth shape modulation + interhemispheric fissure indentation
        shape_mod = 0.06 * _smooth_random_field(rng, S, 24.0 / spacing)
        fissure = 0.045 * np.exp(-((rel[..., 0]) / 0.14) ** 2) * np.clip(rel[..., 2] + 0.3, 0.0, 1.0)
        brain_sdf = r_ell + shape_mod + fissure - 1.0
        brain = brain_sdf <= 0.0
        # Ensure strict >= 3 voxel boundary clearance on all faces
        brain[:3, :, :] = False
        brain[-3:, :, :] = False
        brain[:, :3, :] = False
        brain[:, -3:, :] = False
        brain[:, :, :3] = False
        brain[:, :, -3:] = False
        if int(brain.sum()) < 1800:
            continue

        # 3. Digital anatomy: WM, cortical GM, ventricles (CSF), deep nuclei, multi-scale gyral structure
        # Internal lateral ventricles (two symmetric-ish fluid horns inside brain)
        vent_l = np.sqrt(
            ((rel[..., 0] + 0.22) / 0.16) ** 2
            + ((rel[..., 1] - 0.02) / 0.36) ** 2
            + ((rel[..., 2] - 0.06) / 0.18) ** 2
        )
        vent_r = np.sqrt(
            ((rel[..., 0] - 0.22) / 0.16) ** 2
            + ((rel[..., 1] - 0.02) / 0.36) ** 2
            + ((rel[..., 2] - 0.06) / 0.18) ** 2
        )
        vent_d = np.minimum(vent_l, vent_r)
        csf_w = 1.0 / (1.0 + np.exp((vent_d - 1.0) * 6.0))

        # Cortical ribbon near outer brain boundary
        cort_w = 1.0 / (1.0 + np.exp(-(brain_sdf + 0.20) * 14.0)) * (1.0 - csf_w)

        # Deep subcortical gray nuclei (thalamus / basal ganglia)
        nuc_l = np.sqrt(
            ((rel[..., 0] + 0.26) / 0.18) ** 2
            + ((rel[..., 1] + 0.04) / 0.22) ** 2
            + ((rel[..., 2] + 0.12) / 0.16) ** 2
        )
        nuc_r = np.sqrt(
            ((rel[..., 0] - 0.26) / 0.18) ** 2
            + ((rel[..., 1] + 0.04) / 0.22) ** 2
            + ((rel[..., 2] + 0.12) / 0.16) ** 2
        )
        nuc_w = 1.0 / (1.0 + np.exp((np.minimum(nuc_l, nuc_r) - 1.0) * 5.0)) * (1.0 - csf_w)

        # Multi-scale smooth gyral/anatomical texture (realistic brain MRI contrast gradients ~0.08/mm)
        tex_coarse_0 = _smooth_random_field(rng, S, 13.0 / spacing)
        tex_mid_0 = _smooth_random_field(rng, S, 6.2 / spacing)
        tex_fine_0 = _smooth_random_field(rng, S, 3.8 / spacing)
        tex_coarse_1 = _smooth_random_field(rng, S, 13.0 / spacing)
        tex_mid_1 = _smooth_random_field(rng, S, 6.2 / spacing)
        tex_fine_1 = _smooth_random_field(rng, S, 3.8 / spacing)
        # Shared cortical folds / gyri-sulci anatomy with distinct T1c & T2 contrast
        folds = _smooth_random_field(rng, S, 5.8 / spacing)
        gyri = np.sin(2.0 * np.pi * (rel[..., 0] * 3.1 + 0.55 * folds)) * np.cos(
            2.0 * np.pi * (rel[..., 1] * 2.9 - 0.50 * folds)
        ) * np.cos(2.0 * np.pi * (rel[..., 2] * 2.2 + 0.40 * folds))
        sulci = np.sin(2.0 * np.pi * (rel[..., 1] * 3.2 + 0.45 * tex_coarse_0)) * np.sin(
            2.0 * np.pi * (rel[..., 2] * 2.8 - 0.45 * tex_coarse_1)
        )
        # Smooth pial taper near outer brain surface so spline boundary is smooth
        pial_taper = np.clip((-brain_sdf) / 0.14, 0.35, 1.0)

        # T1c (m=0): bright WM, darker GM, dark CSF, crisp gyral/sulcal interfaces
        t1 = (
            0.56
            - 0.18 * cort_w
            - 0.14 * nuc_w
            - 0.44 * csf_w
            + 0.22 * gyri
            + 0.15 * sulci
            + 0.13 * folds
            + 0.11 * tex_mid_0
            + 0.10 * tex_fine_0
        ) * pial_taper
        # T2 (m=1): bright CSF, mid-bright GM, darker WM, complementary contrast
        t2 = (
            0.48
            + 0.20 * cort_w
            + 0.14 * nuc_w
            + 0.42 * csf_w
            - 0.20 * gyri
            + 0.15 * sulci
            - 0.12 * folds
            + 0.12 * tex_mid_1
            + 0.10 * tex_fine_1
        ) * pial_taper

        # 4. Baseline tumor (core = 1|3, edema = 2) inside one hemisphere
        hemi = -1.0 if rng.random() < 0.5 else 1.0
        tumor_rel = np.array(
            [
                hemi * rng.uniform(0.24, 0.46),
                rng.uniform(-0.34, 0.34),
                rng.uniform(-0.26, 0.30),
            ],
            dtype=np.float64,
        )
        tumor_center = brain_center + tumor_rel * semi
        d_tum = np.linalg.norm(X - tumor_center, axis=-1)
        r_nec = float(rng.uniform(4.5, 7.2))
        r_enh = float(r_nec + rng.uniform(3.2, 5.2))
        r_ede = float(r_enh + rng.uniform(5.5, 9.5))
        tum_jagged = 2.0 * _smooth_random_field(rng, S, 11.0 / spacing)
        d_eff = d_tum + tum_jagged

        baseline = np.zeros(S, dtype=np.uint8)
        baseline[(d_eff <= r_ede) & brain] = 2
        baseline[(d_eff <= r_enh) & brain] = 3
        baseline[(d_eff <= r_nec) & brain] = 1
        # Guarantee nonempty enhancing and core inside brain
        core = np.isin(baseline, [1, 3])
        if int(core.sum()) < 8 or int((baseline == 3).sum()) < 4:
            continue

        # Inject baseline tumor contrast smoothly into pre[0], pre[1]
        enh_w = np.exp(-0.5 * ((d_eff - 0.5 * (r_nec + r_enh)) / 2.6) ** 2) * (d_eff <= r_enh + 2.5)
        nec_w = 1.0 / (1.0 + np.exp((d_eff - r_nec) / 1.5))
        ede_w = (1.0 / (1.0 + np.exp((d_eff - r_ede) / 2.2))) * (1.0 - np.clip(enh_w + nec_w, 0.0, 1.0))
        t1 = t1 * (1.0 - 0.5 * nec_w - 0.25 * ede_w) + 0.30 * enh_w + 0.09 * nec_w
        t2 = t2 * (1.0 - 0.35 * enh_w) + 0.28 * ede_w + 0.24 * nec_w + 0.16 * enh_w

        # Normalize to [0, 1], zero outside brain, float32
        t1 = np.where(brain, np.clip(t1, 0.05, 0.98), 0.0)
        t2 = np.where(brain, np.clip(t2, 0.05, 0.98), 0.0)
        pre = np.stack([t1, t2], axis=0).astype(np.float32)

        # Baseline model risk scores: 1.0 on core, strictly < 1.0 elsewhere in brain, 0 off brain
        aniso_dir = rng.normal(0.0, 1.0, size=3)
        aniso_dir /= float(np.linalg.norm(aniso_dir)) + 1e-12
        delta_t = X - tumor_center
        proj = np.sum(delta_t * aniso_dir, axis=-1)
        d_aniso = np.sqrt(np.maximum(0.0, np.sum(delta_t ** 2, axis=-1) - 0.45 * proj ** 2))
        risk_noise = 0.08 * _smooth_random_field(rng, S, 14.0 / spacing)
        raw_score = np.exp(-d_aniso / rng.uniform(14.0, 22.0)) + risk_noise
        raw_score = np.clip(raw_score, 0.0, 0.96)
        # On ~12% of cases make scores sparse (< K positive voxels) to exercise fallback in-pipeline too
        if (case_idx % 8) == 7:
            raw_score = np.where(d_tum <= r_enh + 2.0, raw_score, 0.0)
        scores = np.where(brain, raw_score, 0.0).astype(np.float32)
        scores[core] = np.float32(1.0)
        scores[(~core) & (scores >= np.float32(1.0))] = np.float32(0.999)

        # 5. Hidden reverse displacement g* = affine + smooth residual + cavity expansion (~18 mm)
        rot_true_axis = rng.normal(0.0, 1.0, size=3)
        rot_true_axis /= float(np.linalg.norm(rot_true_axis)) + 1e-12
        rot_true_ang = np.deg2rad(float(rng.uniform(1.2, 3.8)))
        R_true = rodrigues(rot_true_axis * rot_true_ang)
        scale_true = np.diag(rng.uniform(0.978, 1.022, size=3))
        shear_true = np.eye(3)
        shear_true[0, 1] = rng.uniform(-0.012, 0.012)
        shear_true[1, 2] = rng.uniform(-0.012, 0.012)
        A_true = R_true @ shear_true @ scale_true
        b_true = rng.uniform(-4.0, 4.0, size=3)

        # Preliminary affine parameters (approximate!)
        pert_axis = rng.normal(0.0, 1.0, size=3)
        pert_axis /= float(np.linalg.norm(pert_axis)) + 1e-12
        pert_ang = np.deg2rad(float(rng.uniform(1.0, 2.3)))
        R_pert = rodrigues(pert_axis * pert_ang)
        scale_pert = np.diag(rng.uniform(0.985, 1.015, size=3))
        A_init = R_pert @ A_true @ scale_pert
        b_init = b_true + rng.uniform(-2.6, 2.6, size=3)
        parameters = np.concatenate([A_init.ravel(), b_init]).astype(np.float64)

        # Reverse affine displacement: y -> A_true^{-1}(y - c - b_true) + c
        A_inv = np.linalg.inv(A_true)
        g_aff = np.einsum("ij,...j->...i", A_inv - np.eye(3), X - centre) - (A_inv @ b_true)

        # Smooth spatially correlated residual motion (varying over centimetres)
        sig_smooth_mm = float(rng.uniform(35.0, 45.0))
        u_sm = np.stack(
            [_smooth_random_field(rng, S, sig_smooth_mm / spacing) for _ in range(3)],
            axis=-1,
        )
        cur_sm_rms = float(np.sqrt(np.mean(np.sum(u_sm[brain] ** 2, axis=-1))))
        target_sm_rms = float(rng.uniform(1.5, 2.3))
        u_sm *= target_sm_rms / (cur_sm_rms + 1e-12)

        # Local tissue expansion in reverse direction near surgical bed (radius ~18 mm)
        y_cav = A_true @ (tumor_center - centre) + centre + b_true + rng.uniform(-1.5, 1.5, size=3)
        sigma_cav = float(rng.uniform(17.0, 19.5))
        if regime == "Resection":
            alpha_cav = float(rng.uniform(0.145, 0.185))
        elif regime == "Compound":
            alpha_cav = float(rng.uniform(0.135, 0.175))
        else:
            alpha_cav = float(rng.uniform(0.125, 0.165))
        r_cav = X - y_cav
        r_cav2 = np.sum(r_cav ** 2, axis=-1, keepdims=True)
        u_cav = alpha_cav * r_cav * np.exp(-r_cav2 / (2.0 * sigma_cav ** 2))

        g_star = g_aff + u_sm + u_cav

        # Check g* bounds and diffeomorphic validity before inverting
        if float(np.max(np.abs(g_star))) > 15.0:
            continue
        jg_min, jg_max = _jacobian_min_max(g_star, spacing)
        if jg_min < 0.56 or jg_max > 1.85:
            continue
        if _tetrahedra_min_ratio(g_star, spacing) <= 0.20:
            continue

        # Numerical inverse f* of g* under trilinear interpolation with edge replication
        f_star = invert_trilinear_field(g_star, spacing)
        if float(np.max(np.abs(f_star))) > 15.0:
            continue
        jf_min, jf_max = _jacobian_min_max(f_star, spacing)
        if jf_min < 0.56 or jf_max > 1.85:
            continue
        if _tetrahedra_min_ratio(f_star, spacing) <= 0.20:
            continue

        # 6. Independently perturbed follow-up skull support (subtle boundary perturbation)
        y_phys = np.moveaxis(X, -1, 0)  # (3, *S)
        p_nom_idx = (y_phys + np.moveaxis(g_star, -1, 0)) / spacing[:, None, None, None]
        brain_warped = map_coordinates(brain.astype(np.float64), p_nom_idx, order=1, mode="nearest")
        sup_pert = 0.14 * _smooth_random_field(rng, S, 20.0 / spacing) + rng.uniform(-0.04, 0.04)
        support = (brain_warped + sup_pert) > 0.56
        support[:2, :, :] = False
        support[-2:, :, :] = False
        support[:, :2, :] = False
        support[:, -2:, :] = False
        support[:, :, :2] = False
        support[:, :, -2:] = False
        if int(support.sum()) < 1500:
            continue

        # Verify truth round-trip RMS has ample headroom below 0.038 mm
        rt_truth = _round_trip_two_way(f_star, g_star, spacing, brain, support)
        if rt_truth > 0.026:
            continue

        # 7. Follow-up labels (resection cavity=4, recurrence enhancing=3, necrosis=1, edema=2)
        d_cav = np.linalg.norm(X - y_cav, axis=-1)
        cav_mod = 1.4 * _smooth_random_field(rng, S, 11.0 / spacing)
        d_cav_eff = d_cav + cav_mod

        if regime == "Resection":
            r_cav_rad = float(rng.uniform(10.5, 13.5))
        elif regime == "Compound":
            r_cav_rad = float(rng.uniform(9.0, 12.0))
        else:
            r_cav_rad = float(rng.uniform(7.5, 10.0))

        follow = np.zeros(S, dtype=np.uint8)
        # Surrounding edema (realistic perilesional rim)
        follow[(d_cav_eff <= r_cav_rad + rng.uniform(3.5, 5.5)) & support] = 2
        # Cavity core
        follow[(d_cav_eff <= r_cav_rad) & support] = 4

        # Recurrent enhancing tumor along cavity margin (offset nodule) + necrosis
        rec_dir = rng.normal(0.0, 1.0, size=3)
        rec_dir /= float(np.linalg.norm(rec_dir)) + 1e-12
        rec_center = y_cav + rec_dir * (r_cav_rad + rng.uniform(1.0, 3.0))
        d_rec = np.linalg.norm(X - rec_center, axis=-1)
        r_rec = float(rng.uniform(5.2, 7.6))
        follow[(d_rec <= r_rec) & support & (follow != 4)] = 3
        follow[(d_rec <= 0.45 * r_rec) & support & (follow != 4)] = 1

        # Satellite disease in Resection (and occasionally Compound)
        if regime == "Resection" or (regime == "Compound" and rng.random() < 0.5):
            sat_dir = rng.normal(0.0, 1.0, size=3)
            sat_dir -= float(np.dot(sat_dir, rec_dir)) * rec_dir
            sat_dir /= float(np.linalg.norm(sat_dir)) + 1e-12
            sat_center = y_cav + sat_dir * (r_cav_rad + rng.uniform(6.0, 11.5))
            d_sat = np.linalg.norm(X - sat_center, axis=-1)
            r_sat = float(rng.uniform(4.6, 6.8))
            follow[(d_sat <= r_sat + 2.5) & support & (follow == 0)] = 2
            follow[(d_sat <= r_sat) & support & (follow != 4)] = 3
            follow[(d_sat <= 0.42 * r_sat) & support & (follow != 4)] = 1

        # Ensure nonempty enhancing recurrence (3), necrosis+enhancing (1|3), and cavity (4)
        n_enh = int((follow == 3).sum())
        n_core_f = int(np.isin(follow, [1, 3]).sum())
        n_cav = int((follow == 4).sum())
        if n_enh < 4 or n_core_f < 6 or n_cav < 6:
            continue

        # 8. Follow-up acquisition physics (EXACT CONTRACT.md equations)
        if regime == "Motion":
            t_rms_rng = (1.78, 2.10)
            rot_rms_rng = (3.65, 4.50)
            a_max_rng = (0.095, 0.138)
            b_max_rng = (0.95, 1.55)
            d0b_cap = 0.19
            sig_b_rng = (20.0, 27.0)
            noise_rng = (0.009, 0.0110)
        elif regime == "Distortion":
            t_rms_rng = (1.45, 1.80)
            rot_rms_rng = (2.70, 3.60)
            a_max_rng = (0.060, 0.105)
            b_max_rng = (3.05, 3.72)
            d0b_cap = 0.49
            sig_b_rng = (14.5, 19.5)
            noise_rng = (0.0095, 0.0120)
        elif regime == "Resection":
            t_rms_rng = (1.40, 1.75)
            rot_rms_rng = (2.60, 3.45)
            a_max_rng = (0.055, 0.100)
            b_max_rng = (0.95, 1.55)
            d0b_cap = 0.19
            sig_b_rng = (20.0, 27.0)
            noise_rng = (0.009, 0.0110)
        else:  # Compound
            t_rms_rng = (1.75, 2.10)
            rot_rms_rng = (3.55, 4.50)
            a_max_rng = (0.090, 0.138)
            b_max_rng = (2.75, 3.60)
            d0b_cap = 0.48
            sig_b_rng = (17.5, 23.0)
            noise_rng = (0.0092, 0.0118)

        t_pkt, omega_pkt, a_pkt = _sample_packet_params(rng, t_rms_rng, rot_rms_rng, a_max_rng)

        # Shared smooth scalar phase distortion B on nominal follow-up grid
        # Combine smooth random field + coherent susceptibility gradient (sinus/air-tissue)
        sig_b_mm = float(rng.uniform(*sig_b_rng))
        B_rand = _smooth_random_field(rng, S, sig_b_mm / spacing)
        if regime in ("Distortion", "Compound"):
            x0_norm = (X[..., 0] - brain_center[0]) / (semi[0] + 1e-6)
            x1_norm = (X[..., 1] - brain_center[1]) / (semi[1] + 1e-6)
            x2_norm = (X[..., 2] - brain_center[2]) / (semi[2] + 1e-6)
            freq0 = float(rng.uniform(1.15, 1.68))
            phase0 = float(rng.uniform(0.0, 2.0 * np.pi))
            B_wave = np.sin(np.pi * freq0 * x0_norm + phase0 + 0.45 * x1_norm) * np.cos(0.65 * np.pi * x2_norm + rng.uniform(-0.5, 0.5))
            B = 0.62 * B_wave + 0.38 * B_rand
        else:
            B = B_rand
        max_b = float(np.max(np.abs(B)))
        target_b = float(rng.uniform(*b_max_rng))
        B *= target_b / (max_b + 1e-12)
        D0B = np.gradient(B, spacing[0], axis=0, edge_order=1)
        max_d0b = float(np.max(np.abs(D0B[support])))
        if max_d0b > d0b_cap:
            scale_b = d0b_cap / max_d0b
            B *= scale_b
            D0B *= scale_b
        # Double-check contract hard limits
        if float(np.max(np.abs(B))) > 4.0 or float(np.max(np.abs(D0B[support]))) > 0.56:
            continue

        # Ideal signal I[m, i]
        I_sig = np.zeros((2,) + S, dtype=np.float64)
        pre_f64 = pre.astype(np.float64)
        idx_z = np.arange(S[2])
        idx_y = np.arange(S[1])

        for m in range(2):
            s_sign = 1.0 - 2.0 * m  # +1 for m=0, -1 for m=1
            # Build q(i) = c + t[m, k] + R[m, k] @ (y - c + s * B[i] * e)
            shifted = X - centre
            shifted[..., 0] += s_sign * B
            q = np.empty_like(X)
            a_grid = np.empty(S, dtype=np.float64)
            for k in range(4):
                R_mk = rodrigues(omega_pkt[m, k])
                if m == 0:
                    sl_k = (slice(None), slice(None), idx_z % 4 == k)
                else:
                    sl_k = (slice(None), idx_y % 4 == k, slice(None))
                q[sl_k] = centre + t_pkt[m, k] + np.einsum("ij,...j->...i", R_mk, shifted[sl_k])
                a_grid[sl_k] = a_pkt[m, k]

            q_ch = np.moveaxis(q, -1, 0)  # (3, *S)
            g_at_q = trilinear_sample_vec(g_star, q_ch, spacing)
            p_ch = q_ch + np.moveaxis(g_at_q, -1, 0)
            p_idx = p_ch / spacing[:, None, None, None]
            pre_sampled = map_coordinates(pre_f64[m], p_idx, order=3, mode="nearest", prefilter=True)
            I_sig[m] = (1.0 + a_grid) * (1.0 + s_sign * D0B) * pre_sampled

        # Replace signal on nonzero follow labels (cavity/necrosis/edema/enhancing recurrence)
        lesion_tex0 = 0.03 * _smooth_random_field(rng, S, 8.0 / spacing)
        lesion_tex1 = 0.03 * _smooth_random_field(rng, S, 8.0 / spacing)
        repl_t1 = {1: 0.17, 2: 0.38, 3: 0.85, 4: 0.13}
        repl_t2 = {1: 0.72, 2: 0.78, 3: 0.58, 4: 0.86}
        for lbl in (1, 2, 3, 4):
            ml = follow == lbl
            if np.any(ml):
                I_sig[0, ml] = np.clip(repl_t1[lbl] + lesion_tex0[ml], 0.05, 0.96)
                I_sig[1, ml] = np.clip(repl_t2[lbl] + lesion_tex1[ml], 0.05, 0.96)

        # Smooth receive bias in [0.78, 1.22], scale in [0.94, 1.06], offset in [-0.008, 0.008]
        V = np.empty_like(I_sig)
        bias_amp = (0.14, 0.21) if regime == "Compound" else (0.08, 0.17)
        for m in range(2):
            bf = _smooth_random_field(rng, S, rng.uniform(38.0, 54.0) / spacing)
            bf /= float(np.max(np.abs(bf))) + 1e-12
            bias = 1.0 + rng.uniform(*bias_amp) * bf
            bias = np.clip(bias, 0.78, 1.22)
            sc = float(rng.uniform(0.94, 1.06))
            off = float(rng.uniform(-0.008, 0.008))
            V[m] = I_sig[m] * bias * sc + off

        # Axial attenuation (1-2 planes, [0.68, 0.84]) and axial ghosts (2 other planes, [0.11, 0.17], shift +-3/+-4 along axis 1)
        z_support_counts = support.sum(axis=(0, 1))
        valid_z = np.flatnonzero(z_support_counts >= 55)
        if regime == "Compound":
            n_att = 1 if rng.random() < 0.75 else 2
            n_ghost = 2 if rng.random() < 0.55 else 0
        elif (case_idx % 4) == 0:
            n_att = 1
            n_ghost = 0
        else:
            n_att = 0
            n_ghost = 0

        n_need = n_att + n_ghost
        chosen_list = []
        if n_need > 0:
            if valid_z.size < n_need:
                continue
            pool = list(valid_z)
            rng.shuffle(pool)
            for z_cand in pool:
                if all(abs(int(z_cand) - z_prev) >= 2 for z_prev in chosen_list):
                    chosen_list.append(int(z_cand))
                    if len(chosen_list) == n_need:
                        break
            if len(chosen_list) < n_need:
                chosen_list = [int(z) for z in rng.choice(valid_z, size=n_need, replace=False)]
        att_planes = chosen_list[:n_att]
        ghost_planes = chosen_list[n_att:]

        for z in att_planes:
            att_fac = float(rng.uniform(0.71, 0.84))
            for m in range(2):
                V[m, :, :, z] *= att_fac

        for z in ghost_planes:
            w_g = float(rng.uniform(0.11, 0.155))
            sh = int(rng.choice([-4, -3, 3, 4]))
            for m in range(2):
                slc = V[m, :, :, z]
                ghost = np.zeros_like(slc)
                if sh > 0:
                    ghost[:, sh:] = slc[:, :-sh]
                else:
                    ghost[:, :sh] = slc[:, -sh:]
                V[m, :, :, z] = slc + w_g * ghost

        # Slice-history readout recurrence
        H = np.zeros((2,) + S, dtype=np.float64)
        # m=0: increasing axis 2, rho=0.28
        prev0 = np.zeros((S[0], S[1]), dtype=np.float64)
        for z in range(S[2]):
            sup = support[:, :, z]
            cur = np.where(sup, (1.0 - 0.28) * V[0, :, :, z] + 0.28 * prev0, 0.0)
            H[0, :, :, z] = cur
            prev0 = cur

        # m=1: decreasing axis 1, rho=0.34
        prev1 = np.zeros((S[0], S[2]), dtype=np.float64)
        for y_i in range(S[1] - 1, -1, -1):
            sup = support[:, y_i, :]
            cur = np.where(sup, (1.0 - 0.34) * V[1, :, y_i, :] + 0.34 * prev1, 0.0)
            H[1, :, y_i, :] = cur
            prev1 = cur

        # Independent Gaussian noise, clip to [0, 1], min 0.001 on channel 0 in support, 0 outside
        sigma_noise = float(rng.uniform(*noise_rng))
        noisy = H + rng.normal(0.0, sigma_noise, size=H.shape)
        noisy = np.clip(noisy, 0.0, 1.0)
        noisy[0] = np.where(support, np.maximum(noisy[0], 0.001), 0.0)
        noisy[1] = np.where(support, noisy[1], 0.0)
        post = noisy.astype(np.float32)

        assert np.array_equal(post[0] > 0, support)

        return {
            "regime": regime,
            "case_idx": case_idx,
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
            "rt_truth": rt_truth,
        }

    raise RuntimeError(f"Failed to generate valid case for {regime}#{case_idx}")
