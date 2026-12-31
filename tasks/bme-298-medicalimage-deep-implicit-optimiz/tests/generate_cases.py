"""Independent hidden acquisition generator for paired short-axis tagged MR registration.

Strictly follows CONTRACT.md:
- 12 hidden acquisition regimes x 6 pairs each = 72 pairs
- 96x96 FOV, 1.4 mm square pixels, (x, y) coords, [y, x] array indexing
- Continuous noise-free phase fields theta_j(z) = 2*pi*z_j/pitch_j + b_j(z), ||grad b_j|| < 0.05
- Fixed ES scan with spatially varying amplitude <= 1.2, dropout sector W, optional superposed tissue tag,
  background outside M, additive complex noise sigma <= 0.30
- Moving ED reference scan with unit amplitude + additive complex noise sigma <= 0.30
- Sparse tracks K in [12, 32], integer fixed coords in M, up to floor(K/3) gross outliers
"""

import math
import numpy as np


REGIME_SPECS = [
    dict(
        name="R01_baseline_systolic_contraction",
        desc="Physiological systolic contraction with moderate wrapping, focal motion and mild dropout",
        pitch_x=(5.4, 7.4), pitch_y=(5.4, 7.4),
        tx=(-4.5, 4.5), ty=(-4.5, 4.5),
        rot=(-0.18, 0.18), twist=(-0.12, 0.12),
        dA=(85.0, 165.0), area_scale=(0.94, 1.07),
        reg_amp=2.1, reg_sigma=(11.5, 16.0), n_bumps=3,
        grad_b=(0.010, 0.020),
        noise_fix=(0.14, 0.19), noise_mov=(0.12, 0.17),
        amp_range=(0.72, 1.12), amp_grad=0.22, amp_aniso=0.10,
        w_half_deg=(14.0, 20.0), w_atten=(0.00, 0.04),
        contam_wall=0.0, contam_w=0.0,
        bg_amp=(0.25, 0.55),
        k_range=(18, 26), outlier_frac=(0.14, 0.22), mark_sigma=(0.15, 0.25),
        outlier_mode="mixed",
        min_disp=4.5, max_disp=12.0,
    ),
    dict(
        name="R02_large_displacement_multiwrap",
        desc="Large multi-period bulk + contractile displacement (2 to 3.5 tag cycles)",
        pitch_x=(4.2, 5.6), pitch_y=(4.2, 5.6),
        tx=(-9.5, 9.5), ty=(-9.5, 9.5),
        rot=(-0.22, 0.22), twist=(-0.13, 0.13),
        dA=(85.0, 170.0), area_scale=(0.93, 1.08),
        reg_amp=2.2, reg_sigma=(11.5, 16.0), n_bumps=3,
        grad_b=(0.014, 0.028),
        noise_fix=(0.15, 0.21), noise_mov=(0.13, 0.19),
        amp_range=(0.70, 1.12), amp_grad=0.25, amp_aniso=0.12,
        w_half_deg=(15.0, 22.0), w_atten=(0.00, 0.04),
        contam_wall=0.0, contam_w=0.0,
        bg_amp=(0.30, 0.65),
        k_range=(16, 24), outlier_frac=(0.18, 0.28), mark_sigma=(0.15, 0.26),
        outlier_mode="period_slip",
        min_disp=11.0, max_disp=15.6,
    ),
    dict(
        name="R03_short_anisotropic_pitch",
        desc="Short high-frequency and strongly anisotropic horizontal/vertical tag spacing",
        pitch_x=(4.0, 4.6), pitch_y=(7.4, 9.0),
        tx=(-6.5, 6.5), ty=(-6.5, 6.5),
        rot=(-0.22, 0.22), twist=(-0.13, 0.13),
        dA=(85.0, 165.0), area_scale=(0.93, 1.08),
        reg_amp=2.2, reg_sigma=(11.5, 16.0), n_bumps=3,
        grad_b=(0.014, 0.028),
        noise_fix=(0.14, 0.20), noise_mov=(0.13, 0.18),
        amp_range=(0.70, 1.12), amp_grad=0.24, amp_aniso=0.14,
        w_half_deg=(15.0, 21.0), w_atten=(0.00, 0.04),
        contam_wall=0.0, contam_w=0.0,
        bg_amp=(0.30, 0.65),
        k_range=(16, 24), outlier_frac=(0.18, 0.26), mark_sigma=(0.15, 0.25),
        outlier_mode="mixed",
        swap_pitch_alt=True,
        min_disp=6.5, max_disp=14.2,
    ),
    dict(
        name="R04_strong_phase_inhomogeneity",
        desc="Strong smooth B0/gradient spatial phase offset fields near 0.05 rad/px limit",
        pitch_x=(4.8, 7.6), pitch_y=(4.8, 7.6),
        tx=(-7.0, 7.0), ty=(-7.0, 7.0),
        rot=(-0.20, 0.20), twist=(-0.13, 0.13),
        dA=(80.0, 165.0), area_scale=(0.93, 1.08),
        reg_amp=2.1, reg_sigma=(11.5, 16.0), n_bumps=3,
        grad_b=(0.036, 0.046),
        noise_fix=(0.14, 0.20), noise_mov=(0.13, 0.18),
        amp_range=(0.72, 1.12), amp_grad=0.22, amp_aniso=0.12,
        w_half_deg=(15.0, 21.0), w_atten=(0.00, 0.04),
        contam_wall=0.0, contam_w=0.0,
        bg_amp=(0.25, 0.60),
        k_range=(16, 24), outlier_frac=(0.18, 0.26), mark_sigma=(0.15, 0.25),
        outlier_mode="mixed",
        min_disp=7.5, max_disp=14.5,
    ),
    dict(
        name="R05_high_noise_low_snr",
        desc="Severe additive complex thermal noise near 0.30 std contract ceiling",
        pitch_x=(5.0, 7.6), pitch_y=(5.0, 7.6),
        tx=(-5.5, 5.5), ty=(-5.5, 5.5),
        rot=(-0.19, 0.19), twist=(-0.11, 0.11),
        dA=(75.0, 155.0), area_scale=(0.94, 1.07),
        reg_amp=1.9, reg_sigma=(12.0, 16.5), n_bumps=3,
        grad_b=(0.012, 0.025),
        noise_fix=(0.24, 0.295), noise_mov=(0.22, 0.285),
        amp_range=(0.68, 1.08), amp_grad=0.22, amp_aniso=0.10,
        w_half_deg=(14.0, 20.0), w_atten=(0.00, 0.04),
        contam_wall=0.0, contam_w=0.0,
        bg_amp=(0.25, 0.55),
        k_range=(18, 26), outlier_frac=(0.16, 0.25), mark_sigma=(0.15, 0.26),
        outlier_mode="mixed",
        min_disp=5.5, max_disp=13.5,
    ),
    dict(
        name="R06_wide_dropout_sector",
        desc="Wide transmural signal dropout sector W (46-64 deg) with interfering ghost inside W",
        pitch_x=(4.8, 7.4), pitch_y=(4.8, 7.4),
        tx=(-6.0, 6.0), ty=(-6.0, 6.0),
        rot=(-0.20, 0.20), twist=(-0.12, 0.12),
        dA=(80.0, 160.0), area_scale=(0.94, 1.07),
        reg_amp=2.0, reg_sigma=(12.0, 16.5), n_bumps=3,
        grad_b=(0.014, 0.026),
        noise_fix=(0.15, 0.21), noise_mov=(0.13, 0.19),
        amp_range=(0.72, 1.12), amp_grad=0.22, amp_aniso=0.10,
        w_half_deg=(23.0, 32.0), w_atten=(0.00, 0.03),
        contam_wall=0.0, contam_w=0.30,
        bg_amp=(0.30, 0.65),
        k_range=(16, 24), outlier_frac=(0.18, 0.26), mark_sigma=(0.15, 0.25),
        outlier_mode="mixed",
        min_disp=6.0, max_disp=13.5,
    ),
    dict(
        name="R07_superposed_tissue_interference",
        desc="Superposed interfering tag signal from differently moving tissue on wall and dropout",
        pitch_x=(4.8, 7.4), pitch_y=(4.8, 7.4),
        tx=(-6.0, 6.0), ty=(-6.0, 6.0),
        rot=(-0.20, 0.20), twist=(-0.12, 0.12),
        dA=(80.0, 160.0), area_scale=(0.94, 1.08),
        reg_amp=2.0, reg_sigma=(12.0, 16.5), n_bumps=3,
        grad_b=(0.014, 0.026),
        noise_fix=(0.13, 0.19), noise_mov=(0.12, 0.17),
        amp_range=(0.78, 1.15), amp_grad=0.20, amp_aniso=0.10,
        w_half_deg=(16.0, 23.0), w_atten=(0.00, 0.03),
        contam_wall=0.24, contam_w=0.45,
        bg_amp=(0.35, 0.75),
        k_range=(16, 24), outlier_frac=(0.18, 0.26), mark_sigma=(0.15, 0.25),
        outlier_mode="mixed",
        min_disp=6.0, max_disp=13.5,
    ),
    dict(
        name="R08_adversarial_track_outliers",
        desc="Sparse tracks (K=12-18) with maximum 1/3 gross outliers including biased & period-slip errors",
        pitch_x=(4.5, 7.2), pitch_y=(4.5, 7.2),
        tx=(-6.5, 6.5), ty=(-6.5, 6.5),
        rot=(-0.21, 0.21), twist=(-0.12, 0.12),
        dA=(80.0, 160.0), area_scale=(0.93, 1.08),
        reg_amp=2.1, reg_sigma=(11.5, 16.0), n_bumps=3,
        grad_b=(0.015, 0.030),
        noise_fix=(0.15, 0.21), noise_mov=(0.14, 0.19),
        amp_range=(0.72, 1.12), amp_grad=0.24, amp_aniso=0.12,
        w_half_deg=(15.0, 21.0), w_atten=(0.00, 0.04),
        contam_wall=0.0, contam_w=0.0,
        bg_amp=(0.30, 0.65),
        k_range=(12, 18), outlier_frac=(0.33, 0.334), mark_sigma=(0.16, 0.28),
        outlier_mode="biased_and_slip",
        min_disp=6.5, max_disp=14.2,
    ),
    dict(
        name="R09_strong_torsion_and_thickening",
        desc="Hyperdynamic myocardial torsion, strong differential radial thickening and area change",
        pitch_x=(4.8, 7.4), pitch_y=(4.8, 7.4),
        tx=(-5.0, 5.0), ty=(-5.0, 5.0),
        rot=(-0.34, 0.34), twist=(-0.24, 0.24),
        dA=(145.0, 240.0), area_scale=(0.82, 1.18),
        reg_amp=2.3, reg_sigma=(11.5, 16.0), n_bumps=3,
        grad_b=(0.014, 0.026),
        noise_fix=(0.14, 0.20), noise_mov=(0.12, 0.18),
        amp_range=(0.72, 1.12), amp_grad=0.22, amp_aniso=0.10,
        w_half_deg=(14.0, 20.0), w_atten=(0.00, 0.04),
        contam_wall=0.0, contam_w=0.0,
        bg_amp=(0.30, 0.65),
        k_range=(18, 26), outlier_frac=(0.16, 0.25), mark_sigma=(0.14, 0.24),
        outlier_mode="mixed",
        min_disp=7.0, max_disp=15.4,
    ),
    dict(
        name="R10_regional_dysfunction_asymmetric",
        desc="Asymmetric eccentric LV wall with focal regional hypokinesis/hypercontractility",
        pitch_x=(4.8, 7.4), pitch_y=(4.8, 7.4),
        tx=(-5.5, 5.5), ty=(-5.5, 5.5),
        rot=(-0.20, 0.20), twist=(-0.13, 0.13),
        dA=(80.0, 170.0), area_scale=(0.89, 1.12),
        reg_amp=3.0, reg_sigma=(10.5, 14.5), n_bumps=4,
        grad_b=(0.014, 0.028),
        noise_fix=(0.14, 0.20), noise_mov=(0.13, 0.18),
        amp_range=(0.72, 1.12), amp_grad=0.24, amp_aniso=0.12,
        w_half_deg=(14.0, 20.0), w_atten=(0.00, 0.04),
        contam_wall=0.0, contam_w=0.0,
        bg_amp=(0.30, 0.65),
        k_range=(18, 26), outlier_frac=(0.16, 0.26), mark_sigma=(0.15, 0.25),
        outlier_mode="mixed",
        eccentric_wall=True,
        min_disp=6.5, max_disp=14.8,
    ),
    dict(
        name="R11_amplitude_fading_and_background_bleed",
        desc="Severe spatial/anisotropic amplitude fading across wall with strong conflicting background tags",
        pitch_x=(4.6, 7.4), pitch_y=(4.6, 7.4),
        tx=(-6.0, 6.0), ty=(-6.0, 6.0),
        rot=(-0.21, 0.21), twist=(-0.13, 0.13),
        dA=(80.0, 165.0), area_scale=(0.93, 1.08),
        reg_amp=2.1, reg_sigma=(11.5, 16.0), n_bumps=3,
        grad_b=(0.016, 0.030),
        noise_fix=(0.14, 0.19), noise_mov=(0.13, 0.18),
        amp_range=(0.32, 1.18), amp_grad=0.68, amp_aniso=0.35,
        w_half_deg=(15.0, 21.0), w_atten=(0.00, 0.04),
        contam_wall=0.0, contam_w=0.0,
        bg_amp=(0.85, 1.18),
        k_range=(16, 24), outlier_frac=(0.18, 0.26), mark_sigma=(0.15, 0.25),
        outlier_mode="mixed",
        min_disp=6.0, max_disp=14.2,
    ),
    dict(
        name="R12_combined_compound_stress",
        desc="Compound worst-case stress: multi-wrap, anisotropic pitch, B0 drift, noise, dropout, ghosting, outliers",
        pitch_x=(4.3, 6.5), pitch_y=(4.6, 7.8),
        tx=(-8.0, 8.0), ty=(-8.0, 8.0),
        rot=(-0.24, 0.24), twist=(-0.15, 0.15),
        dA=(90.0, 175.0), area_scale=(0.90, 1.10),
        reg_amp=2.3, reg_sigma=(11.5, 16.0), n_bumps=3,
        grad_b=(0.026, 0.042),
        noise_fix=(0.18, 0.24), noise_mov=(0.16, 0.22),
        amp_range=(0.62, 1.12), amp_grad=0.35, amp_aniso=0.20,
        w_half_deg=(17.0, 23.0), w_atten=(0.00, 0.03),
        contam_wall=0.18, contam_w=0.38,
        bg_amp=(0.60, 1.08),
        k_range=(14, 22), outlier_frac=(0.25, 0.334), mark_sigma=(0.15, 0.26),
        outlier_mode="biased_and_slip",
        min_disp=9.5, max_disp=15.5,
    ),
]


def eval_phase(coords_x, coords_y, pitch_j, b_params, axis):
    z = coords_x if axis == 0 else coords_y
    b = (
        b_params["phi0"]
        + b_params["gx"] * (coords_x - 47.5)
        + b_params["gy"] * (coords_y - 47.5)
    )
    for amp, wx, wy, psi in b_params["waves"]:
        b = b + amp * np.sin(wx * coords_x + wy * coords_y + psi)
    return (2.0 * np.pi / float(pitch_j)) * z + b


def _make_b_params(rng, target_grad):
    phi0 = float(rng.uniform(-np.pi, np.pi))
    ang = float(rng.uniform(0.0, 2.0 * np.pi))
    g_frac = float(rng.uniform(0.25, 0.55))
    gx = target_grad * g_frac * math.cos(ang)
    gy = target_grad * g_frac * math.sin(ang)
    rem = target_grad * (1.0 - g_frac)
    weights = rng.dirichlet([1.0, 1.0, 1.0])
    waves = []
    for w in weights:
        wl = float(rng.uniform(44.0, 115.0))
        k_mag = 2.0 * np.pi / wl
        ka = float(rng.uniform(0.0, 2.0 * np.pi))
        wx, wy = k_mag * math.cos(ka), k_mag * math.sin(ka)
        amp = (rem * float(w)) / k_mag
        psi = float(rng.uniform(0.0, 2.0 * np.pi))
        waves.append((amp, wx, wy, psi))
    bound = math.hypot(gx, gy) + sum(abs(a) * math.hypot(wx, wy) for a, wx, wy, _ in waves)
    assert bound < 0.049, f"grad b bound violation: {bound}"
    return dict(phi0=phi0, gx=gx, gy=gy, waves=waves, bound=bound)


def _compute_jacobian_and_roughness(u, mask):
    M = mask.astype(bool)
    I = np.zeros_like(M)
    I[1:-1, 1:-1] = (
        M[1:-1, 1:-1] & M[:-2, 1:-1] & M[2:, 1:-1] & M[1:-1, :-2] & M[1:-1, 2:]
    )
    dVx = np.zeros_like(u)
    dVy = np.zeros_like(u)
    dVx[:, 1:-1, :] = 0.5 * (u[:, 2:, :] - u[:, :-2, :])
    dVy[1:-1, :, :] = 0.5 * (u[2:, :, :] - u[:-2, :, :])
    j00 = 1.0 + dVx[..., 0]
    j01 = dVy[..., 0]
    j10 = dVx[..., 1]
    j11 = 1.0 + dVy[..., 1]
    detJ = j00 * j11 - j01 * j10
    lap = np.zeros_like(u)
    lap[1:-1, 1:-1] = (
        u[1:-1, 2:] + u[1:-1, :-2] + u[2:, 1:-1] + u[:-2, 1:-1] - 4.0 * u[1:-1, 1:-1]
    )
    rough = float(np.mean(np.linalg.norm(lap[I], axis=-1)))
    return float(np.min(detJ[M])), float(np.max(detJ[M])), rough, int(I.sum())


def _build_single_pair(rng, spec, pair_idx):
    yy, xx = np.mgrid[:96, :96].astype(np.float64)
    eccentric = spec.get("eccentric_wall", False)

    for _attempt in range(300):
        cx = float(rng.uniform(43.0, 53.0))
        cy = float(rng.uniform(43.0, 53.0))
        dx = xx - cx
        dy = yy - cy
        ell = float(rng.uniform(0.86, 1.16) if eccentric else rng.uniform(0.93, 1.07))
        ell_ang = float(rng.uniform(0.0, np.pi))
        ce, se = math.cos(ell_ang), math.sin(ell_ang)
        dx_e = (ce * dx + se * dy) * ell
        dy_e = (-se * dx + ce * dy) / ell
        r_ell = np.hypot(dx_e, dy_e)
        ang = np.arctan2(dy, dx)

        rin = float(rng.uniform(11.5, 15.0))
        thick = float(rng.uniform(9.5, 12.2))
        e1 = float(rng.uniform(-0.11, 0.11) if eccentric else rng.uniform(-0.05, 0.05))
        e2 = float(rng.uniform(-0.08, 0.08) if eccentric else rng.uniform(-0.03, 0.03))
        p1 = float(rng.uniform(0.0, 2.0 * np.pi))
        p2 = float(rng.uniform(0.0, 2.0 * np.pi))
        r_in_ang = rin * (1.0 + e1 * np.cos(ang - p1) + 0.5 * e2 * np.cos(2.0 * (ang - p2)))
        r_out_ang = (rin + thick) * (1.0 - 0.5 * e1 * np.cos(ang - p1 + 0.4) + e2 * np.cos(2.0 * (ang - p2 + 0.5)))
        mask = (r_ell >= r_in_ang) & (r_ell <= r_out_ang)
        if (
            mask[:5, :].any()
            or mask[-5:, :].any()
            or mask[:, :5].any()
            or mask[:, -5:].any()
            or int(mask.sum()) < 750
        ):
            continue

        r = np.hypot(dx, dy)
        dA = float(rng.uniform(*spec["dA"]))
        area_scale = float(rng.uniform(*spec["area_scale"]))
        r_new = np.sqrt(np.maximum(r * r * area_scale + dA, 4.0))
        rot = float(rng.uniform(*spec["rot"]))
        twist = float(rng.uniform(*spec["twist"]))
        twist_sig = float(rng.uniform(17.0, 24.0))
        ang_new = ang + rot + twist * np.exp(-(r * r) / (2.0 * twist_sig * twist_sig))

        qx = cx + r_new * np.cos(ang_new)
        qy = cy + r_new * np.sin(ang_new)

        sh = float(rng.uniform(-0.05, 0.05))
        qx = qx + sh * dy
        qy = qy + sh * dx

        tx = float(rng.uniform(*spec["tx"]))
        ty = float(rng.uniform(*spec["ty"]))
        ux = (qx - xx) + tx
        uy = (qy - yy) + ty

        for _ in range(spec["n_bumps"]):
            ba = float(rng.uniform(0.0, 2.0 * np.pi))
            br = float(rng.uniform(12.5, 26.5))
            bx_c = cx + br * math.cos(ba)
            by_c = cy + br * math.sin(ba)
            sig = float(rng.uniform(*spec["reg_sigma"]))
            ax = float(rng.uniform(-spec["reg_amp"], spec["reg_amp"]))
            ay = float(rng.uniform(-spec["reg_amp"], spec["reg_amp"]))
            g = np.exp(-((xx - bx_c) ** 2 + (yy - by_c) ** 2) / (2.0 * sig * sig))
            ux = ux + ax * g
            uy = uy + ay * g

        u = np.stack([ux, uy], axis=-1)
        norm_M = np.linalg.norm(u[mask], axis=-1)
        max_n = float(np.max(norm_M))
        if not (spec["min_disp"] <= max_n <= spec["max_disp"]):
            continue
        if max_n >= 16.0:
            continue

        qx_M = xx[mask] + u[mask, 0]
        qy_M = yy[mask] + u[mask, 1]
        if (
            qx_M.min() < 2.5
            or qx_M.max() > 93.5
            or qy_M.min() < 2.5
            or qy_M.max() > 93.5
        ):
            continue

        min_detJ, max_detJ, true_rough, n_int = _compute_jacobian_and_roughness(u, mask)
        if min_detJ < 0.52 or max_detJ > 1.90 or true_rough > 0.031 or true_rough < 0.011 or n_int < 500:
            continue
        break
    else:
        raise RuntimeError(f"Failed to sample valid geometry/motion for {spec['name']} pair {pair_idx}")

    w_center = float(rng.uniform(-np.pi, np.pi))
    w_half = math.radians(float(rng.uniform(*spec["w_half_deg"])))
    d_ang = np.abs((ang - w_center + np.pi) % (2.0 * np.pi) - np.pi)
    W_mask = mask & (d_ang <= w_half)
    assert W_mask.any() and (mask & (~W_mask)).any()

    px_val = float(rng.uniform(*spec["pitch_x"]))
    py_val = float(rng.uniform(*spec["pitch_y"]))
    if spec.get("swap_pitch_alt", False) and (pair_idx % 2 == 1):
        px_val, py_val = py_val, px_val
    pitch = np.array([px_val, py_val], dtype=np.float32)

    gb_x = float(rng.uniform(*spec["grad_b"]))
    gb_y = float(rng.uniform(*spec["grad_b"]))
    b_x = _make_b_params(rng, gb_x)
    b_y = _make_b_params(rng, gb_y)

    th_mov_x = eval_phase(xx, yy, pitch[0], b_x, 0)
    th_mov_y = eval_phase(xx, yy, pitch[1], b_y, 1)
    sig_mov = float(rng.uniform(*spec["noise_mov"]))
    assert sig_mov <= 0.30
    mov_tags = np.stack(
        [
            np.cos(th_mov_x),
            np.sin(th_mov_x),
            np.cos(th_mov_y),
            np.sin(th_mov_y),
        ],
        axis=-1,
    ) + rng.normal(0.0, sig_mov, size=(96, 96, 4))

    qx_all = xx + u[..., 0]
    qy_all = yy + u[..., 1]
    th_fix_x = eval_phase(qx_all, qy_all, pitch[0], b_x, 0)
    th_fix_y = eval_phase(qx_all, qy_all, pitch[1], b_y, 1)

    a_lo, a_hi = spec["amp_range"]
    a_base = float(rng.uniform(0.5 * (a_lo + a_hi), a_hi))
    grad_ang = float(rng.uniform(0.0, 2.0 * np.pi))
    proj = ((xx - cx) * math.cos(grad_ang) + (yy - cy) * math.sin(grad_ang)) / 26.0
    amp_spatial = a_base * (1.0 - spec["amp_grad"] * 0.5 * (1.0 + np.tanh(1.1 * proj)))
    r_ang = float(rng.uniform(0.0, 2.0 * np.pi))
    amp_spatial = amp_spatial * (1.0 + 0.08 * np.sin((xx - cx) / 14.0 * math.cos(r_ang) + (yy - cy) / 14.0 * math.sin(r_ang)))
    amp_spatial = np.clip(amp_spatial, a_lo, 1.2)

    aniso_x = float(rng.uniform(1.0 - spec["amp_aniso"], 1.0))
    aniso_y = float(rng.uniform(1.0 - spec["amp_aniso"], 1.0))
    if rng.random() < 0.5:
        aniso_x = 1.0
    else:
        aniso_y = 1.0
    A_x = np.clip(amp_spatial * aniso_x, 0.0, 1.2)
    A_y = np.clip(amp_spatial * aniso_y, 0.0, 1.2)

    w_att_x = float(rng.uniform(*spec["w_atten"]))
    w_att_y = float(rng.uniform(*spec["w_atten"]))
    A_x = np.where(W_mask, w_att_x, A_x)
    A_y = np.where(W_mask, w_att_y, A_y)

    fix_tags = np.zeros((96, 96, 4), dtype=np.float64)
    fix_tags[..., 0] = A_x * np.cos(th_fix_x)
    fix_tags[..., 1] = A_x * np.sin(th_fix_x)
    fix_tags[..., 2] = A_y * np.cos(th_fix_y)
    fix_tags[..., 3] = A_y * np.sin(th_fix_y)

    c_wall = float(spec["contam_wall"])
    c_w = float(spec["contam_w"])
    if c_wall > 0.0 or c_w > 0.0:
        ot_tx = float(rng.uniform(-2.0, 2.0))
        ot_ty = float(rng.uniform(-2.0, 2.0))
        ot_s = float(rng.uniform(-0.04, 0.04))
        q_oth_x = xx + ot_tx + ot_s * (yy - 47.5)
        q_oth_y = yy + ot_ty - ot_s * (xx - 47.5)
        th_oth_x = eval_phase(q_oth_x, q_oth_y, pitch[0], b_x, 0)
        th_oth_y = eval_phase(q_oth_x, q_oth_y, pitch[1], b_y, 1)

        patch_ang = float(rng.uniform(-np.pi, np.pi))
        patch_d = np.abs((ang - patch_ang + np.pi) % (2.0 * np.pi) - np.pi)
        patch_env = np.exp(-0.5 * (patch_d / 0.55) ** 2)
        C_map = np.zeros((96, 96), dtype=np.float64)
        if c_wall > 0.0:
            C_map = c_wall * (0.20 + 0.80 * patch_env)
        if c_w > 0.0:
            C_map = np.where(W_mask, float(rng.uniform(0.65 * c_w, 1.15 * c_w)), C_map)

        C_map = np.where(mask, C_map, 0.0)
        fix_tags[..., 0] += C_map * np.cos(th_oth_x)
        fix_tags[..., 1] += C_map * np.sin(th_oth_x)
        fix_tags[..., 2] += C_map * np.cos(th_oth_y)
        fix_tags[..., 3] += C_map * np.sin(th_oth_y)

    bg_lo, bg_hi = spec["bg_amp"]
    bg_outer_amp = float(rng.uniform(bg_lo, bg_hi))
    bg_inner_amp = float(rng.uniform(0.05 * bg_lo, 0.45 * bg_hi))
    bg_tx = float(rng.uniform(-1.5, 1.5))
    bg_ty = float(rng.uniform(-1.5, 1.5))
    th_bg_x = eval_phase(xx + bg_tx, yy + bg_ty, pitch[0], b_x, 0)
    th_bg_y = eval_phase(xx + bg_tx, yy + bg_ty, pitch[1], b_y, 1)
    inner_cavity = r_ell < r_in_ang
    outer_region = (~mask) & (~inner_cavity)
    blood_ph_x = rng.uniform(-np.pi, np.pi, size=(96, 96))
    blood_ph_y = rng.uniform(-np.pi, np.pi, size=(96, 96))

    bg_tags = np.zeros((96, 96, 4), dtype=np.float64)
    bg_mod = bg_outer_amp * (0.65 + 0.35 * np.cos((xx - 48.0) / 18.0 + (yy - 48.0) / 22.0))
    bg_tags[..., 0] = np.where(outer_region, bg_mod * np.cos(th_bg_x), 0.0)
    bg_tags[..., 1] = np.where(outer_region, bg_mod * np.sin(th_bg_x), 0.0)
    bg_tags[..., 2] = np.where(outer_region, bg_mod * np.cos(th_bg_y), 0.0)
    bg_tags[..., 3] = np.where(outer_region, bg_mod * np.sin(th_bg_y), 0.0)
    bg_tags[..., 0] += np.where(inner_cavity, bg_inner_amp * np.cos(blood_ph_x), 0.0)
    bg_tags[..., 1] += np.where(inner_cavity, bg_inner_amp * np.sin(blood_ph_x), 0.0)
    bg_tags[..., 2] += np.where(inner_cavity, bg_inner_amp * np.cos(blood_ph_y), 0.0)
    bg_tags[..., 3] += np.where(inner_cavity, bg_inner_amp * np.sin(blood_ph_y), 0.0)

    fix_tags = np.where(mask[..., None], fix_tags, bg_tags)

    sig_fix = float(rng.uniform(*spec["noise_fix"]))
    assert sig_fix <= 0.30
    fix_tags = fix_tags + rng.normal(0.0, sig_fix, size=(96, 96, 4))

    tags = np.stack([fix_tags, mov_tags], axis=0).astype(np.float32)

    K = int(rng.integers(spec["k_range"][0], spec["k_range"][1] + 1))
    assert 12 <= K <= 32
    wall_yx = np.argwhere(mask)
    wall_ang = np.arctan2(wall_yx[:, 0] - cy, wall_yx[:, 1] - cx)
    order = np.argsort(wall_ang)
    bins = np.array_split(order, K)
    chosen = []
    for b in bins:
        idx = int(rng.choice(b))
        chosen.append(wall_yx[idx])
    chosen = np.array(chosen, dtype=np.int64)

    marks = np.zeros((K, 4), dtype=np.float64)
    m_sig = float(rng.uniform(*spec["mark_sigma"]))
    for k in range(K):
        py_i, px_i = int(chosen[k, 0]), int(chosen[k, 1])
        assert mask[py_i, px_i]
        marks[k, 0] = float(px_i)
        marks[k, 1] = float(py_i)
        marks[k, 2] = float(px_i) + u[py_i, px_i, 0] + rng.normal(0.0, m_sig)
        marks[k, 3] = float(py_i) + u[py_i, px_i, 1] + rng.normal(0.0, m_sig)

    n_out = min(K // 3, int(round(K * float(rng.uniform(*spec["outlier_frac"])))))
    assert n_out <= K // 3
    out_indices = rng.choice(K, size=n_out, replace=False) if n_out > 0 else []
    mode = spec["outlier_mode"]
    bias_ang = float(rng.uniform(0.0, 2.0 * np.pi))
    for idx_i, k in enumerate(out_indices):
        if mode == "period_slip" or (mode == "mixed" and idx_i % 2 == 0):
            sx = int(rng.choice([-2, -1, 0, 1, 2]))
            sy = int(rng.choice([-2, -1, 0, 1, 2]))
            if sx == 0 and sy == 0:
                sx = int(rng.choice([-1, 1]))
            marks[k, 2] += sx * float(pitch[0]) + rng.normal(0.0, 0.35)
            marks[k, 3] += sy * float(pitch[1]) + rng.normal(0.0, 0.35)
        elif mode == "biased_and_slip":
            if idx_i % 2 == 0:
                mag = float(rng.uniform(4.0, 8.5))
                marks[k, 2] += mag * math.cos(bias_ang) + rng.normal(0.0, 0.5)
                marks[k, 3] += mag * math.sin(bias_ang) + rng.normal(0.0, 0.5)
            else:
                sx = int(rng.choice([-1, 1]))
                sy = int(rng.choice([-1, 0, 1]))
                marks[k, 2] += sx * float(pitch[0])
                marks[k, 3] += sy * float(pitch[1])
        else:
            ang_o = float(rng.uniform(0.0, 2.0 * np.pi))
            mag = float(rng.uniform(3.5, 9.0))
            marks[k, 2] += mag * math.cos(ang_o)
            marks[k, 3] += mag * math.sin(ang_o)

    perm = rng.permutation(K)
    marks = marks[perm].astype(np.float32)

    scan = dict(
        mask=mask.astype(bool),
        tags=tags,
        pitch=pitch,
        marks=marks,
    )
    gt = dict(
        regime=spec["name"],
        pair_idx=pair_idx,
        u_true=u,
        W_mask=W_mask.astype(bool),
        b_x=b_x,
        b_y=b_y,
        true_rough=true_rough,
        true_min_detJ=min_detJ,
        true_max_norm=max_n,
        n_marks=K,
        n_outliers=n_out,
    )
    return scan, gt


def generate_all_cases(master_seed=20261231):
    """Return list of 72 (scan, gt) tuples: 12 regimes x 6 pairs each."""
    assert len(REGIME_SPECS) == 12
    cases = []
    for r_idx, spec in enumerate(REGIME_SPECS):
        for p_idx in range(6):
            pair_seed = master_seed + r_idx * 1009 + p_idx * 37
            rng = np.random.default_rng(pair_seed)
            scan, gt = _build_single_pair(rng, spec, p_idx)
            gt["global_idx"] = len(cases)
            gt["regime_idx"] = r_idx
            cases.append((scan, gt))
    assert len(cases) == 72
    return cases
