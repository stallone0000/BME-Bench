"""Independent deterministic hidden benchmark generator strictly from CONTRACT.md."""

from __future__ import annotations

import math
from typing import Any

import numpy as np

import modules


REGIME_SPECS: list[tuple[str, int]] = [
    ("nominal_paired", 60),
    ("low_sampling_hr_extremes", 60),
    ("heavy_view_sharing", 60),
    ("large_clock_desync", 60),
    ("strong_breath_hold_pose", 60),
    ("contour_tracking_outliers", 60),
    ("contour_shadow_dropout", 60),
    ("tight_wrap_sign_flip", 60),
    ("phase_gradient_frame_shifts", 60),
    ("phase_fades_asymmetric", 60),
    ("pathological_motion_shift", 60),
    ("combined_stress", 300),
]

BOUNDARY_NAMES: list[str] = [
    "cal_clean_no_phase",
    "cal_hr_low_sparse_noise_only",
    "cal_hr_high_dense_clean_phase",
    "cal_heavy_slice_loss",
    "cal_changed_nominal_mean",
]

# Fixed repeat indices spanning distinct regimes, replayed out of order on same instance
REPEAT_INDICES: list[int] = [725, 130, 440, 20, 615, 310]


def _compute_volumes(cine: np.ndarray, faces: np.ndarray) -> np.ndarray:
    v0 = cine[:, :, faces[:, 0], :]
    v1 = cine[:, :, faces[:, 1], :]
    v2 = cine[:, :, faces[:, 2], :]
    return np.einsum("tbic,tbic->tbi", v0, np.cross(v1, v2)).sum(axis=-1) / 6000.0


def _min_continuous_face_dot_ratio(
    ed: np.ndarray,
    fields: np.ndarray,
    bank: np.ndarray,
    code: np.ndarray,
    faces: np.ndarray,
) -> float:
    # Exact analytic minimum over all 128 linear bank intervals + wrap
    # Decode at all 128 knots: disp[k] = einsum('vck,bkp,kp->kbvc', fields, code, bank)
    cine = ed[None] + np.einsum("vck,bkp,tp->tbvc", fields, code, bank, optimize=True)
    u = cine[:, :, faces[:, 1], :] - cine[:, :, faces[:, 0], :]  # (128, 2, F, 3)
    v = cine[:, :, faces[:, 2], :] - cine[:, :, faces[:, 0], :]
    u_next = np.roll(u, -1, axis=0)
    v_next = np.roll(v, -1, axis=0)
    du = u_next - u
    dv = v_next - v

    n = np.cross(u[0], v[0])  # (2, F, 3)
    denom = np.einsum("bfc,bfc->bf", n, n)
    if np.any(denom <= 0.0):
        return -np.inf

    c0 = np.einsum("tbfc,bfc->tbf", np.cross(u, v), n) / denom[None]
    c1 = np.einsum("tbfc,bfc->tbf", np.cross(u, dv) + np.cross(du, v), n) / denom[None]
    c2 = np.einsum("tbfc,bfc->tbf", np.cross(du, dv), n) / denom[None]

    q0 = c0
    q1 = c0 + c1 + c2
    min_q = np.minimum(q0, q1)

    # Interior minimum for strictly convex quadratic (c2 > 0)
    pos = c2 > 1e-18
    r_star = np.zeros_like(c1)
    r_star[pos] = -c1[pos] / (2.0 * c2[pos])
    interior = pos & (r_star > 0.0) & (r_star < 1.0)
    if np.any(interior):
        q_star = c0[interior] + r_star[interior] * (c1[interior] + c2[interior] * r_star[interior])
        min_q[interior] = np.minimum(min_q[interior], q_star)

    return float(min_q.min())


def _is_valid_ground_truth(
    ed: np.ndarray,
    fields: np.ndarray,
    bank: np.ndarray,
    code: np.ndarray,
    faces: np.ndarray,
) -> bool:
    grid32 = np.arange(32, dtype=np.float64) / 32.0
    cine32 = modules.decode(ed, fields, bank, code, grid32)
    vols = _compute_volumes(cine32, faces)
    if float(vols.min()) < 22.0:
        return False
    ef = 1.0 - vols.min(axis=0) / vols[0]
    if float(ef.min()) < 0.18 or float(ef.max()) > 0.78:
        return False
    min_dot = _min_continuous_face_dot_ratio(ed, fields, bank, code, faces)
    if min_dot < 0.15:
        return False
    return True


def _random_orthonormal_axes(rng: np.random.Generator) -> np.ndarray:
    axes = np.empty((6, 3, 3), dtype=np.float64)
    for s in range(6):
        mat = rng.normal(size=(3, 3))
        q, r = np.linalg.qr(mat)
        signs = np.sign(np.diag(r))
        signs[signs == 0] = 1.0
        q = q * signs[None, :]
        axes[s] = q
    return axes


def _sample_clocks(
    rng: np.random.Generator,
    d_scale: float,
    e_scale: float,
    d_cap: float = 0.077,
    e_cap: float = 0.057,
) -> np.ndarray:
    for _ in range(200):
        d = rng.uniform(-d_scale, d_scale, size=6)
        d -= d.mean()
        e = rng.uniform(-e_scale, e_scale, size=6)
        e -= e.mean()
        if np.abs(d).max() < d_cap and np.abs(e).max() < e_cap:
            return np.stack([d, e], axis=1).astype(np.float64)
    d = np.clip(rng.uniform(-d_scale, d_scale, size=6), -0.05, 0.05)
    d -= d.mean()
    e = np.clip(rng.uniform(-e_scale, e_scale, size=6), -0.035, 0.035)
    e -= e.mean()
    return np.stack([d, e], axis=1).astype(np.float64)


def _sample_subject_geometry_and_code(
    rng: np.random.Generator,
    bank: np.ndarray,
    faces: np.ndarray,
    pathological: bool = False,
    combined: bool = False,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    for _ in range(200):
        if pathological:
            size = rng.uniform(0.84, 1.16, size=2)
        elif combined:
            size = rng.uniform(0.86, 1.14, size=2)
        else:
            size = rng.uniform(0.88, 1.12, size=2)
        ed, fields = modules.anatomy(size)

        if pathological:
            # Systematic chamber deficits + delayed recovery + larger scatter
            code = modules.MEAN.copy()
            # Randomize chamber systolic scaling (impairment or hyperdynamic)
            deficit = rng.uniform(0.55, 1.25, size=(2, 1))
            code[:, :3, 0] *= deficit
            # Add substantial timing/filling shifts + full scatter
            code += rng.normal(0.0, 1.05 * modules.SCALE, size=(2, 8, 3))
            code[:, :3, 1] += rng.normal(0.0, 0.9 * modules.SCALE[:3, 1], size=(2, 3))
            code[:, :3, 2] += rng.normal(0.0, 0.9 * modules.SCALE[:3, 2], size=(2, 3))
        elif combined:
            code = modules.MEAN.copy()
            if rng.random() < 0.5:
                code[:, :3, 0] *= rng.uniform(0.68, 1.18, size=(2, 1))
            code += rng.normal(0.0, 0.95 * modules.SCALE, size=(2, 8, 3))
        else:
            code = modules.MEAN.copy()
            if rng.random() < 0.3:
                code[:, :3, 0] *= rng.uniform(0.75, 1.15, size=(2, 1))
            code += rng.normal(0.0, 0.85 * modules.SCALE, size=(2, 8, 3))

        if _is_valid_ground_truth(ed, fields, bank, code, faces):
            return ed.astype(np.float64), fields.astype(np.float64), code.astype(np.float64)
    raise RuntimeError("Failed to sample valid ground truth subject within 200 attempts")


def _regime_config(regime: str, rng: np.random.Generator) -> dict[str, Any]:
    # Defaults strictly inside CONTRACT.md specifications
    cfg: dict[str, Any] = dict(
        bpm=float(rng.uniform(55.0, 95.0)),
        T=int(rng.integers(12, 16)),  # 12..15
        d_scale=0.055,
        e_scale=0.040,
        w_range=(0.18, 0.38),
        delta_range=(0.048, 0.075),
        force_opposite_delta=False,
        pose_trans_range=(0.6, 1.6),
        pose_rot_range=(0.012, 0.028),
        p_slice_jump=0.03,
        p_arc_jump=0.03,
        rad_bias_frame_std=0.22,
        rad_bias_ring_std=0.18,
        sigma_xyz=float(rng.uniform(0.42, 0.56)),
        t_df=4.0,
        n_shadow_rings=3,
        shadow_width_range=(2, 3),
        p_contour_drop=0.06,
        period_range=(3.8, 4.9),
        p_sign_flip=0.5,
        sigma_gh=float(rng.uniform(0.35, 0.42)),
        sigma_ph=float(rng.uniform(0.145, 0.175)),
        p_ph_shift=0.025,
        p_ph_gross=0.01,
        p_ph_comp_fade=0.06,
        p_ph_contour_fade=0.04,
        pathological=False,
        combined=False,
    )

    if regime == "nominal_paired":
        pass
    elif regime == "low_sampling_hr_extremes":
        cfg["bpm"] = float(rng.uniform(45.0, 56.0) if rng.random() < 0.5 else rng.uniform(104.0, 120.0))
        cfg["T"] = int(rng.integers(10, 12))  # 10..11
        cfg["sigma_ph"] = float(rng.uniform(0.145, 0.175))
        cfg["p_ph_comp_fade"] = 0.05
        cfg["p_ph_contour_fade"] = 0.03
    elif regime == "heavy_view_sharing":
        cfg["w_range"] = (0.32, 0.46)
        cfg["delta_range"] = (0.065, 0.085)
        cfg["force_opposite_delta"] = True
        cfg["sigma_ph"] = float(rng.uniform(0.15, 0.185))
    elif regime == "large_clock_desync":
        cfg["d_scale"] = 0.076
        cfg["e_scale"] = 0.056
        cfg["sigma_ph"] = float(rng.uniform(0.15, 0.185))
    elif regime == "strong_breath_hold_pose":
        cfg["pose_trans_range"] = (1.5, 2.5)
        cfg["pose_rot_range"] = (0.025, 0.040)
        cfg["sigma_ph"] = float(rng.uniform(0.15, 0.185))
    elif regime == "contour_tracking_outliers":
        cfg["p_slice_jump"] = 0.09
        cfg["p_arc_jump"] = 0.10
        cfg["rad_bias_frame_std"] = 0.40
        cfg["rad_bias_ring_std"] = 0.30
        cfg["sigma_xyz"] = float(rng.uniform(0.58, 0.70))
        cfg["t_df"] = 3.0
        cfg["sigma_ph"] = float(rng.uniform(0.15, 0.185))
    elif regime == "contour_shadow_dropout":
        cfg["n_shadow_rings"] = 8
        cfg["shadow_width_range"] = (3, 5)
        cfg["p_contour_drop"] = 0.18
        cfg["sigma_ph"] = float(rng.uniform(0.15, 0.185))
    elif regime == "tight_wrap_sign_flip":
        cfg["period_range"] = (3.4, 3.85)
        cfg["p_sign_flip"] = 0.85
        cfg["sigma_ph"] = float(rng.uniform(0.15, 0.185))
    elif regime == "phase_gradient_frame_shifts":
        cfg["sigma_gh"] = float(rng.uniform(0.43, 0.48))
        cfg["p_ph_shift"] = 0.08
        cfg["p_ph_gross"] = 0.03
        cfg["sigma_ph"] = float(rng.uniform(0.155, 0.19))
    elif regime == "phase_fades_asymmetric":
        cfg["p_ph_comp_fade"] = 0.14
        cfg["p_ph_contour_fade"] = 0.12
        cfg["sigma_ph"] = float(rng.uniform(0.155, 0.195))
        # Contour stream cleaner to test true bidirectional fusion
        cfg["p_contour_drop"] = 0.03
        cfg["n_shadow_rings"] = 2
        cfg["sigma_xyz"] = float(rng.uniform(0.40, 0.50))
    elif regime == "pathological_motion_shift":
        cfg["pathological"] = True
        cfg["bpm"] = float(rng.uniform(48.0, 115.0))
        cfg["T"] = int(rng.integers(11, 16))
        cfg["sigma_ph"] = float(rng.uniform(0.15, 0.19))
    elif regime == "combined_stress":
        cfg["combined"] = True
        cfg["bpm"] = float(rng.uniform(45.0, 120.0))
        cfg["T"] = int(rng.integers(10, 17))  # 10..16
        cfg["d_scale"] = 0.072
        cfg["e_scale"] = 0.052
        cfg["w_range"] = (0.16, 0.46)
        cfg["delta_range"] = (0.045, 0.085)
        cfg["pose_trans_range"] = (0.8, 2.3)
        cfg["pose_rot_range"] = (0.015, 0.038)
        cfg["p_slice_jump"] = 0.06
        cfg["p_arc_jump"] = 0.06
        cfg["rad_bias_frame_std"] = 0.30
        cfg["rad_bias_ring_std"] = 0.24
        cfg["sigma_xyz"] = float(rng.uniform(0.45, 0.68))
        cfg["t_df"] = 3.5
        cfg["n_shadow_rings"] = 5
        cfg["shadow_width_range"] = (2, 4)
        cfg["p_contour_drop"] = 0.10
        cfg["period_range"] = (3.4, 5.0)
        cfg["p_sign_flip"] = 0.65
        cfg["sigma_gh"] = float(rng.uniform(0.36, 0.48))
        cfg["sigma_ph"] = float(rng.uniform(0.155, 0.215))
        cfg["p_ph_shift"] = 0.055
        cfg["p_ph_gross"] = 0.02
        cfg["p_ph_comp_fade"] = 0.09
        cfg["p_ph_contour_fade"] = 0.06
    else:
        raise ValueError(f"Unknown regime: {regime}")
    return cfg


def _synthesize_observations(
    rng: np.random.Generator,
    ed: np.ndarray,
    fields: np.ndarray,
    bank: np.ndarray,
    code: np.ndarray,
    clocks: np.ndarray,
    times: np.ndarray,
    cfg: dict[str, Any],
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    T = len(times)
    xyz = np.empty((T, 2, modules.N, 3), dtype=np.float64)
    phase = np.empty((T, 2, modules.N, 3), dtype=np.float64)
    axes = _random_orthonormal_axes(rng)
    period = rng.uniform(cfg["period_range"][0], cfg["period_range"][1], size=(6, 3)).astype(np.float64)

    sin_t = np.sin(2.0 * math.pi * times)
    cos_t = np.cos(2.0 * math.pi * times)

    ed_rings = ed[:, :modules.N, :]  # (2, 72, 3)
    fields_rings = fields[:modules.N, :, :]  # (72, 3, 8)

    for s in range(6):
        sl = slice(12 * s, 12 * (s + 1))
        ed_s = ed_rings[:, sl, :]  # (2, 12, 3)
        F_s = fields_rings[sl, :, :]  # (12, 3, 8)

        tau = (times + clocks[s, 0] + clocks[s, 1] * sin_t) % 1.0
        drives = modules.sample(bank, tau)  # (T, 3)
        D_clean = np.einsum("vck,bkp,tp->tbvc", F_s, code, drives, optimize=True)  # (T, 2, 12, 3)

        # ---- Stream 1: Contour ----
        split_c = int(rng.integers(3, T - 2))  # both runs >= 3 frames
        w0 = float(rng.uniform(*cfg["w_range"]))
        w1 = float(rng.uniform(*cfg["w_range"]))
        sgn0 = -1.0 if rng.random() < 0.5 else 1.0
        sgn1 = -sgn0 if cfg["force_opposite_delta"] else (-1.0 if rng.random() < 0.5 else 1.0)
        delta0 = sgn0 * float(rng.uniform(*cfg["delta_range"]))
        delta1 = sgn1 * float(rng.uniform(*cfg["delta_range"]))

        D_blend = np.empty_like(D_clean)
        for run_idx, (sl_t, w_r, d_r) in enumerate(
            [(slice(0, split_c), w0, delta0), (slice(split_c, T), w1, delta1)]
        ):
            drives_shift = modules.sample(bank, (tau[sl_t] + d_r) % 1.0)
            D_shift = np.einsum("vck,bkp,tp->tbvc", F_s, code, drives_shift, optimize=True)
            D_blend[sl_t] = (1.0 - w_r) * D_clean[sl_t] + w_r * D_shift

        pos = ed_s[None] + D_blend

        # Breath-hold slice pose: constant + fundamental sinusoid
        t_lo, t_hi = cfg["pose_trans_range"]
        tr_c0 = rng.uniform(-t_hi, t_hi, size=3)
        tr_amp = rng.uniform(t_lo, t_hi, size=3)
        tr_phi = rng.uniform(0.0, 2.0 * math.pi, size=3)
        trans = tr_c0[None, :] + tr_amp[None, :] * np.cos(
            2.0 * math.pi * times[:, None] - tr_phi[None, :]
        )  # (T, 3)

        r_lo, r_hi = cfg["pose_rot_range"]
        rot_c0 = rng.uniform(-r_hi, r_hi)
        rot_amp = rng.uniform(r_lo, r_hi)
        rot_phi = rng.uniform(0.0, 2.0 * math.pi)
        theta = rot_c0 + rot_amp * np.cos(2.0 * math.pi * times - rot_phi)  # (T,)
        rot_vec = np.stack([-ed_s[:, :, 1], ed_s[:, :, 0], np.zeros_like(ed_s[:, :, 0])], axis=-1)  # (2, 12, 3)

        pos = pos + trans[:, None, None, :] + theta[:, None, None, None] * rot_vec[None, :, :, :]

        # Individual contour radial bias along first field
        rad_field = F_s[:, :, 0]  # (12, 3)
        ring_bias = rng.normal(0.0, cfg["rad_bias_ring_std"], size=(1, 2, 1, 1))
        frame_bias = rng.normal(0.0, cfg["rad_bias_frame_std"], size=(T, 2, 1, 1))
        pos = pos + (ring_bias + frame_bias) * rad_field[None, None, :, :]

        # Abrupt slice tracking errors (whole slice frame jump)
        for t in range(T):
            if rng.random() < cfg["p_slice_jump"]:
                direction = rng.normal(size=3)
                direction /= max(np.linalg.norm(direction), 1e-8)
                mag = float(rng.uniform(3.0, 7.5))
                pos[t] += mag * direction[None, None, :]

        # Short arcs of individual contour moving together
        for t in range(T):
            for c in range(2):
                if rng.random() < cfg["p_arc_jump"]:
                    start_a = int(rng.integers(0, 12))
                    arc_len = int(rng.integers(2, 5))
                    arc_idx = [(start_a + k) % 12 for k in range(arc_len)]
                    direction = rng.normal(size=3)
                    direction /= max(np.linalg.norm(direction), 1e-8)
                    mag = float(rng.uniform(2.5, 6.0))
                    pos[t, c, arc_idx, :] += mag * direction[None, :]

        # Heavy-tailed isotropic point noise (Student-t scaled to sigma_xyz)
        df = cfg["t_df"]
        t_scale = cfg["sigma_xyz"] * math.sqrt((df - 2.0) / df)
        pos += rng.standard_t(df, size=pos.shape) * t_scale

        xyz[:, :, sl, :] = pos

        # ---- Stream 2: Displacement Phase ----
        split_p = int(rng.integers(3, T - 2))  # independent packet split, both >= 3 frames
        p0 = -1.0 if rng.random() < 0.5 else 1.0
        p1 = -p0 if rng.random() < cfg["p_sign_flip"] else p0
        p_arr = np.empty(T, dtype=np.float64)
        p_arr[:split_p] = p0
        p_arr[split_p:] = p1

        b0 = rng.uniform(-0.5 * period[s], 0.5 * period[s])
        b1 = rng.uniform(-0.5 * period[s], 0.5 * period[s])
        b_arr = np.empty((T, 3), dtype=np.float64)
        b_arr[:split_p] = b0
        b_arr[split_p:] = b1

        g_s = rng.normal(0.0, cfg["sigma_gh"], size=3)
        h_s = rng.normal(0.0, cfg["sigma_gh"], size=3)

        # Projection onto orthonormal axes rows: dot(a_m, D_clean) -> (T, 2, 12, 3)
        proj = np.einsum("mc,tbvc->tbvm", axes[s], D_clean)
        x_norm = ed_s[:, :, 0] / 50.0  # (2, 12)
        y_norm = ed_s[:, :, 1] / 28.0  # (2, 12)
        grad_term = (
            x_norm[None, :, :, None] * g_s[None, None, None, :]
            + y_norm[None, :, :, None] * h_s[None, None, None, :]
        )
        raw = (
            p_arr[:, None, None, None] * proj
            + b_arr[:, None, None, :]
            + grad_term
            + rng.normal(0.0, cfg["sigma_ph"], size=proj.shape)
        )

        # Occasional common slice-frame shifts per channel (up to P/2)
        # Ensure we don't corrupt all frames of a packet on a channel
        for pkt_sl in (slice(0, split_p), slice(split_p, T)):
            pkt_len = pkt_sl.stop - pkt_sl.start
            for m in range(3):
                shift_mask = rng.random(pkt_len) < cfg["p_ph_shift"]
                # Keep at least 2 unshifted frames per packet
                if shift_mask.sum() > pkt_len - 2:
                    idx_true = np.flatnonzero(shift_mask)
                    rng.shuffle(idx_true)
                    shift_mask[idx_true[: shift_mask.sum() - (pkt_len - 2)]] = False
                for rel_t in np.flatnonzero(shift_mask):
                    t = pkt_sl.start + int(rel_t)
                    sgn = -1.0 if rng.random() < 0.5 else 1.0
                    raw[t, :, :, m] += sgn * float(rng.uniform(0.15, 0.5) * period[s, m])

        # Gross individual additive sample errors (up to 2.5 mm)
        gross_mask = rng.random(raw.shape) < cfg["p_ph_gross"]
        if np.any(gross_mask):
            n_g = int(gross_mask.sum())
            g_signs = np.where(rng.random(n_g) < 0.5, -1.0, 1.0)
            raw[gross_mask] += g_signs * rng.uniform(0.8, 2.5, size=n_g)

        u = raw / period[s][None, None, None, :]
        ph_s = (2.0 * math.pi) * (u - np.floor(u + 0.5))

        # Phase fades (whole contour + individual component), keeping >=2 frames per packet identifiable
        for t in range(T):
            for c in range(2):
                if rng.random() < cfg["p_ph_contour_fade"]:
                    ph_s[t, c, :, :] = np.nan
        comp_fade = rng.random(ph_s.shape) < cfg["p_ph_comp_fade"]
        ph_s[comp_fade] = np.nan

        # Safeguard: ensure each packet on this slice retains at least 2 frames with >=8 valid samples per channel
        for pkt_sl in (slice(0, split_p), slice(split_p, T)):
            for m in range(3):
                counts = np.isfinite(ph_s[pkt_sl, :, :, m]).sum(axis=(1, 2))
                if int((counts >= 8).sum()) < 2:
                    # Restore 2 frames cleanly from wrapped raw
                    best = np.argsort(-counts)[:2]
                    for rel_t in best:
                        t = pkt_sl.start + int(rel_t)
                        u_t = raw[t, :, :, m] / period[s, m]
                        ph_s[t, :, :, m] = (2.0 * math.pi) * (u_t - np.floor(u_t + 0.5))

        phase[:, :, sl, :] = ph_s

    # ---- Contour missingness: persistent drifting angular shadows + intermittent whole-contour loss ----
    all_rings = [(c, s) for c in range(2) for s in range(6)]
    n_sh = min(cfg["n_shadow_rings"], len(all_rings))
    if n_sh > 0:
        chosen = rng.choice(len(all_rings), size=n_sh, replace=False)
        for idx in chosen:
            c, s = all_rings[int(idx)]
            width = int(rng.integers(cfg["shadow_width_range"][0], cfg["shadow_width_range"][1] + 1))
            margin = int(rng.integers(0, 12))
            for t in range(T):
                for k in range(width):
                    v = 12 * s + (margin + k) % 12
                    xyz[t, c, v, :] = np.nan
                margin = (margin + int(rng.integers(-1, 2))) % 12

    for s in range(6):
        sl = slice(12 * s, 12 * (s + 1))
        for c in range(2):
            drop_frames = rng.random(T) < cfg["p_contour_drop"]
            # Ensure at least 4 frames remain for each (c, s) ring
            if drop_frames.sum() > T - 4:
                idx_true = np.flatnonzero(drop_frames)
                rng.shuffle(idx_true)
                drop_frames[idx_true[: drop_frames.sum() - (T - 4)]] = False
            xyz[drop_frames, c, sl, :] = np.nan

    return xyz, phase, axes, period


def _build_boundary_cases(rng: np.random.Generator, faces: np.ndarray) -> list[dict[str, Any]]:
    boundary: list[dict[str, Any]] = []

    # 1. Clean calibration, no phase stream (all NaN), no artefacts
    bpm1 = 70.0
    bank1 = modules.dynamics([bpm1])[0].astype(np.float64)
    ed1, fields1 = modules.anatomy(np.ones(2))
    ed1, fields1 = ed1.astype(np.float64), fields1.astype(np.float64)
    code1 = modules.MEAN.copy().astype(np.float64)
    times1 = (np.arange(12, dtype=np.float64) + 0.25) / 12.0
    xyz1 = modules.decode(ed1, fields1, bank1, code1, times1)[:, :, :modules.N, :].astype(np.float64)
    boundary.append(dict(
        name=BOUNDARY_NAMES[0],
        case=dict(
            ed=ed1, fields=fields1, bank=bank1, mean=modules.MEAN.copy(), scale=modules.SCALE.copy(),
            bpm=np.array(bpm1, dtype=np.float64), times=times1, xyz=xyz1,
            phase=np.full_like(xyz1, np.nan), axes=np.tile(np.eye(3, dtype=np.float64), (6, 1, 1)),
            period=np.full((6, 3), 4.0, dtype=np.float64),
        ),
    ))

    # 2. Extreme low HR (45 bpm) & sparse T=10, point noise only, no phase stream
    bpm2 = 45.0
    bank2 = modules.dynamics([bpm2])[0].astype(np.float64)
    ed2, fields2, code2 = _sample_subject_geometry_and_code(rng, bank2, faces, pathological=False)
    times2 = (np.arange(10, dtype=np.float64) + rng.uniform(0.1, 0.9, size=10)) / 10.0
    xyz2 = modules.decode(ed2, fields2, bank2, code2, times2)[:, :, :modules.N, :].astype(np.float64)
    xyz2 += rng.normal(0.0, 0.45, size=xyz2.shape)
    boundary.append(dict(
        name=BOUNDARY_NAMES[1],
        case=dict(
            ed=ed2, fields=fields2, bank=bank2, mean=modules.MEAN.copy(), scale=modules.SCALE.copy(),
            bpm=np.array(bpm2, dtype=np.float64), times=times2, xyz=xyz2,
            phase=np.full_like(xyz2, np.nan), axes=_random_orthonormal_axes(rng),
            period=np.full((6, 3), 4.2, dtype=np.float64),
        ),
    ))

    # 3. Extreme high HR (120 bpm) & dense T=16, mild noise + clean phase
    bpm3 = 120.0
    bank3 = modules.dynamics([bpm3])[0].astype(np.float64)
    ed3, fields3, code3 = _sample_subject_geometry_and_code(rng, bank3, faces, pathological=False)
    clocks3 = _sample_clocks(rng, 0.05, 0.035)
    times3 = (np.arange(16, dtype=np.float64) + rng.uniform(0.1, 0.9, size=16)) / 16.0
    cfg3 = _regime_config("nominal_paired", rng)
    cfg3["sigma_ph"] = 0.14
    cfg3["p_ph_shift"] = 0.0
    cfg3["p_ph_gross"] = 0.0
    cfg3["p_ph_comp_fade"] = 0.0
    cfg3["p_ph_contour_fade"] = 0.0
    cfg3["p_slice_jump"] = 0.0
    cfg3["p_arc_jump"] = 0.0
    cfg3["p_contour_drop"] = 0.0
    cfg3["n_shadow_rings"] = 0
    xyz3, ph3, ax3, per3 = _synthesize_observations(rng, ed3, fields3, bank3, code3, clocks3, times3, cfg3)
    boundary.append(dict(
        name=BOUNDARY_NAMES[2],
        case=dict(
            ed=ed3, fields=fields3, bank=bank3, mean=modules.MEAN.copy(), scale=modules.SCALE.copy(),
            bpm=np.array(bpm3, dtype=np.float64), times=times3, xyz=xyz3,
            phase=ph3, axes=ax3, period=per3,
        ),
    ))

    # 4. Heavy loss of a slice's frames (slice 2 loses 85% of frames in both streams)
    bpm4 = 78.0
    bank4 = modules.dynamics([bpm4])[0].astype(np.float64)
    ed4, fields4, code4 = _sample_subject_geometry_and_code(rng, bank4, faces, pathological=False)
    clocks4 = _sample_clocks(rng, 0.05, 0.035)
    times4 = (np.arange(13, dtype=np.float64) + rng.uniform(0.1, 0.9, size=13)) / 13.0
    cfg4 = _regime_config("nominal_paired", rng)
    xyz4, ph4, ax4, per4 = _synthesize_observations(rng, ed4, fields4, bank4, code4, clocks4, times4, cfg4)
    drop_t = np.arange(2, 13)  # keep only 2 frames on slice 2
    xyz4[drop_t, :, 24:36, :] = np.nan
    ph4[drop_t, :, 24:36, :] = np.nan
    boundary.append(dict(
        name=BOUNDARY_NAMES[3],
        case=dict(
            ed=ed4, fields=fields4, bank=bank4, mean=modules.MEAN.copy(), scale=modules.SCALE.copy(),
            bpm=np.array(bpm4, dtype=np.float64), times=times4, xyz=xyz4,
            phase=ph4, axes=ax4, period=per4,
        ),
    ))

    # 5. Changed nominal mean (shifted significantly from modules.MEAN)
    bpm5 = 64.0
    bank5 = modules.dynamics([bpm5])[0].astype(np.float64)
    ed5, fields5, code5 = _sample_subject_geometry_and_code(rng, bank5, faces, pathological=True)
    clocks5 = _sample_clocks(rng, 0.05, 0.035)
    times5 = (np.arange(12, dtype=np.float64) + rng.uniform(0.1, 0.9, size=12)) / 12.0
    cfg5 = _regime_config("nominal_paired", rng)
    xyz5, ph5, ax5, per5 = _synthesize_observations(rng, ed5, fields5, bank5, code5, clocks5, times5, cfg5)
    altered_mean = modules.MEAN.copy() * 0.45
    altered_mean[:, 0, 1] = 2.0
    altered_mean[:, 1, 2] = -2.5
    boundary.append(dict(
        name=BOUNDARY_NAMES[4],
        case=dict(
            ed=ed5, fields=fields5, bank=bank5, mean=altered_mean.astype(np.float64), scale=modules.SCALE.copy(),
            bpm=np.array(bpm5, dtype=np.float64), times=times5, xyz=xyz5,
            phase=ph5, axes=ax5, period=per5,
        ),
    ))

    return boundary


def generate_benchmark(seed: int = 20260318) -> dict[str, Any]:
    """Generate 960 scored subjects + 5 boundary cases + 6 repeat indices deterministically."""
    rng = np.random.default_rng(seed)
    faces = modules.topology()

    # Stage 1: sample per-subject configs so we can batch modules.dynamics() once!
    entries: list[tuple[str, dict[str, Any]]] = []
    bpms: list[float] = []
    for regime_name, count in REGIME_SPECS:
        for _ in range(count):
            cfg = _regime_config(regime_name, rng)
            entries.append((regime_name, cfg))
            bpms.append(cfg["bpm"])

    banks = modules.dynamics(bpms).astype(np.float64)  # (960, 128, 3)

    scored: list[dict[str, Any]] = []
    for idx, ((regime_name, cfg), bank) in enumerate(zip(entries, banks)):
        ed, fields, code = _sample_subject_geometry_and_code(
            rng, bank, faces, pathological=cfg["pathological"], combined=cfg["combined"]
        )
        T = cfg["T"]
        times = ((np.arange(T, dtype=np.float64) + rng.uniform(0.05, 0.95, size=T)) / T).astype(np.float64)
        clocks = _sample_clocks(rng, cfg["d_scale"], cfg["e_scale"])
        xyz, phase, axes, period = _synthesize_observations(
            rng, ed, fields, bank, code, clocks, times, cfg
        )
        case = dict(
            ed=ed,
            fields=fields,
            bank=bank,
            mean=modules.MEAN.copy().astype(np.float64),
            scale=modules.SCALE.copy().astype(np.float64),
            bpm=np.array(cfg["bpm"], dtype=np.float64),
            times=times,
            xyz=xyz,
            phase=phase,
            axes=axes,
            period=period,
        )
        scored.append(dict(
            index=idx,
            regime=regime_name,
            case=case,
            z_true=code,
            clocks_true=clocks,
        ))

    boundary = _build_boundary_cases(rng, faces)
    return dict(
        scored=scored,
        boundary=boundary,
        repeat_indices=list(REPEAT_INDICES),
    )
