"""Independent 24-site, 6-regime chest subtraction phantom generator per CONTRACT.md."""

import math
import numpy as np
from scipy.ndimage import gaussian_filter

REGIME_SPECS = [
    ("strong_oblique_distortion", 3),
    ("cancellation", 3),
    ("additive_persistence", 3),
    ("peripheral_clipping", 3),
    ("anatomical_and_device_clutter", 6),
    ("compound_crowding", 6),
]

MASTER_SEED = 2026123107

_Y64, _X64 = np.mgrid[:64, :64].astype(np.float64)
_FLAT_X = _X64.reshape(1, 1, 4096)
_FLAT_Y = _Y64.reshape(1, 1, 4096)


def build_site_schedule():
    """Return deterministic shuffled execution order of the 24 sites."""
    sites = []
    idx = 0
    for regime, count in REGIME_SPECS:
        for r_idx in range(count):
            sites.append(
                {
                    "site_id": idx,
                    "regime": regime,
                    "regime_site_index": r_idx,
                    "seed": MASTER_SEED + 1009 * (idx + 1) + 37 * r_idx,
                }
            )
            idx += 1
    rng = np.random.default_rng(MASTER_SEED ^ 0x5A3C19)
    order = rng.permutation(len(sites)).tolist()
    return [sites[i] for i in order]


def _saturate_coord(z):
    out = np.array(z, dtype=np.float64, copy=True)
    lo_mask = out < 5.5
    hi_mask = out > 57.5
    out[lo_mask] = 5.5 + 2.0 * np.tanh((out[lo_mask] - 5.5) / 2.0)
    out[hi_mask] = 57.5 + 2.0 * np.tanh((out[hi_mask] - 57.5) / 2.0)
    return out


def _render_gaussians(cx, cy, s1, s2, th, amp):
    """Vectorized elliptical Gaussian evaluation on 64x64 grid.

    Inputs have shape (N, K); output has shape (N, K, 4096) float64.
    """
    cx_ = cx[:, :, None]
    cy_ = cy[:, :, None]
    s1_ = np.maximum(s1[:, :, None], 0.35)
    s2_ = np.maximum(s2[:, :, None], 0.35)
    c = np.cos(th)[:, :, None]
    s = np.sin(th)[:, :, None]
    amp_ = amp[:, :, None]

    dx = _FLAT_X - cx_
    dy = _FLAT_Y - cy_
    r = dx * c + dy * s
    t = -dx * s + dy * c
    q = (r / s1_) ** 2 + (t / s2_) ** 2
    return amp_ * np.exp(-0.5 * q)


def _sample_site_params(rng, regime):
    """Sample smooth global optical/parallax + per-lung registration and mount bias parameters."""
    oblique = 1.45 if regime == "strong_oblique_distortion" else (1.12 if regime == "compound_crowding" else 1.0)
    p = {}
    # Per-lung base spatial misregistration (displacement of several pixels, distinct per lung)
    base = np.zeros((2, 2), dtype=np.float64)
    for lung in (0, 1):
        ang = rng.uniform(0.0, 2.0 * math.pi)
        mag = rng.uniform(1.6, 3.0) * (1.20 if regime == "strong_oblique_distortion" else 1.0)
        base[lung, 0] = mag * math.cos(ang)
        base[lung, 1] = mag * math.sin(ang)
    if np.linalg.norm(base[0] - base[1]) < 1.8:
        base[1] = -base[1]
    p["base"] = base
    # Global smooth linear + quadratic optical distortion + mild per-lung y-tilt / x^2 skew
    p["g_lin"] = rng.uniform(-1.1, 1.1, (2, 2)) * oblique
    p["g_quad"] = rng.uniform(-0.55, 0.55, (2, 3)) * oblique
    p["l_skew"] = rng.uniform(-0.45, 0.45, (2, 2, 2)) * oblique  # (lung, axis, [y, x^2])
    # Oblique stage parallax: depends on nominal peak (depth) and global position, plus lung depth offset
    p["par0"] = rng.uniform(-1.35, 1.35, (2, 2)) * oblique  # per-lung depth shift
    p["par_xy"] = rng.uniform(-0.75, 0.75, (2, 2)) * oblique  # global (x*dp, y*dp)
    # Mount centroid offset: directional in orientation (pi-periodic), proportional to elongation, per lung
    # Up to ~2.5-3.0 px for strongly elongated inserts, 0 for circular inserts
    mount_scale = 2.4 * (1.30 if regime == "strong_oblique_distortion" else 1.0)
    p["mount"] = rng.uniform(-mount_scale, mount_scale, (2, 2, 2))  # (lung, axis, [cos2th, sin2th])
    # Magnification (smooth global + lung offset + depth + orientation)
    mag_sc = 0.08 * oblique
    p["mag1"] = rng.uniform(-mag_sc, mag_sc, (6,))
    p["mag2"] = rng.uniform(-mag_sc, mag_sc, (6,))
    # Orientation distortion (modest smooth shift)
    p["dth"] = rng.uniform(-0.14, 0.14, (6,)) * min(oblique, 1.25)
    # Position-dependent attenuation gain (global + per-lung offset/depth)
    p["gain_g"] = rng.uniform(-0.10, 0.10, (6,)) * min(oblique, 1.20)
    p["gain_l"] = rng.uniform(-0.08, 0.08, (2, 2)) * min(oblique, 1.20)
    return p


def _apply_site_calibration(reports, sp):
    """Map nominal reports (N, 4, 6) to site-calibrated parameters (N, 4, 6) in float64."""
    rep = reports.astype(np.float64)
    x = rep[:, :, 0]
    y = rep[:, :, 1]
    s1 = rep[:, :, 2]
    s2 = rep[:, :, 3]
    th = rep[:, :, 4]
    a = rep[:, :, 5]

    lung = (x >= 32.0).astype(np.int64)
    side = np.where(lung == 0, -1.0, 1.0)
    xg = (x - 31.5) / 18.0
    yg = (y - 31.5) / 20.0
    dp = (a - 0.09) / 0.03
    elong = (s1 - s2) / (s1 + s2)
    c2 = np.cos(2.0 * th)
    s2t = np.sin(2.0 * th)

    q1 = xg * xg - 0.30
    q2 = xg * yg
    q3 = yg * yg - 0.30

    # Global smooth spatial distortion + global position-dependent parallax
    dx = (
        sp["g_lin"][0, 0] * xg
        + sp["g_lin"][0, 1] * yg
        + sp["g_quad"][0, 0] * q1
        + sp["g_quad"][0, 1] * q2
        + sp["g_quad"][0, 2] * q3
        + dp * (sp["par_xy"][0, 0] * xg + sp["par_xy"][0, 1] * yg)
    )
    dy = (
        sp["g_lin"][1, 0] * xg
        + sp["g_lin"][1, 1] * yg
        + sp["g_quad"][1, 0] * q1
        + sp["g_quad"][1, 1] * q2
        + sp["g_quad"][1, 2] * q3
        + dp * (sp["par_xy"][1, 0] * xg + sp["par_xy"][1, 1] * yg)
    )

    for l in (0, 1):
        m = lung == l
        if not np.any(m):
            continue
        dx[m] += (
            sp["base"][l, 0]
            + sp["l_skew"][l, 0, 0] * yg[m]
            + sp["l_skew"][l, 0, 1] * (xg[m] * xg[m])
            + dp[m] * sp["par0"][l, 0]
            + elong[m] * (sp["mount"][l, 0, 0] * c2[m] + sp["mount"][l, 0, 1] * s2t[m])
        )
        dy[m] += (
            sp["base"][l, 1]
            + sp["l_skew"][l, 1, 0] * yg[m]
            + sp["l_skew"][l, 1, 1] * (xg[m] * xg[m])
            + dp[m] * sp["par0"][l, 1]
            + elong[m] * (sp["mount"][l, 1, 0] * c2[m] + sp["mount"][l, 1, 1] * s2t[m])
        )

    cx_cal = x + dx
    cy_cal = y + dy

    lm1 = np.clip(
        sp["mag1"][0]
        + sp["mag1"][1] * xg
        + sp["mag1"][2] * yg
        + sp["mag1"][3] * side
        + sp["mag1"][4] * dp
        + sp["mag1"][5] * c2,
        -0.22,
        0.22,
    )
    lm2 = np.clip(
        sp["mag2"][0]
        + sp["mag2"][1] * xg
        + sp["mag2"][2] * yg
        + sp["mag2"][3] * side
        + sp["mag2"][4] * dp
        + sp["mag2"][5] * s2t,
        -0.22,
        0.22,
    )
    s1_cal = s1 * np.exp(lm1)
    s2_cal = s2 * np.exp(lm2)

    dth = np.clip(
        sp["dth"][0]
        + sp["dth"][1] * xg
        + sp["dth"][2] * yg
        + sp["dth"][3] * side
        + sp["dth"][4] * c2
        + sp["dth"][5] * s2t,
        -0.28,
        0.28,
    )
    th_cal = th + dth

    lg = (
        sp["gain_g"][0]
        + sp["gain_g"][1] * xg
        + sp["gain_g"][2] * yg
        + sp["gain_g"][3] * q1
        + sp["gain_g"][4] * q3
        + sp["gain_g"][5] * dp
    )
    for l in (0, 1):
        m = lung == l
        if np.any(m):
            lg[m] += sp["gain_l"][l, 0] + sp["gain_l"][l, 1] * dp[m]
    a_cal = a * np.exp(np.clip(lg, -0.22, 0.22))

    return np.stack([cx_cal, cy_cal, s1_cal, s2_cal, th_cal, a_cal], axis=-1)


def _sample_reports(rng, count, sp, regime, cohort):
    """Sample nominal reports (count, 4, 6) with separated per-lung observations and shuffled rows."""
    out = np.zeros((count, 4, 6), dtype=np.float64)
    is_periph = regime == "peripheral_clipping" and cohort == "paired"
    is_crowd = regime == "compound_crowding" and cohort == "paired"

    for i in range(count):
        rows = []
        for lung in (0, 1):
            pts = []
            tries = 0
            while len(pts) < 2 and tries < 200:
                tries += 1
                if is_periph and len(pts) == 0:
                    # Place at least one per lung close to detector periphery (still interior)
                    if rng.random() < 0.5:
                        cx = rng.uniform(8.8, 13.8) if lung == 0 else rng.uniform(50.2, 55.2)
                        cy = rng.uniform(9.5, 54.5)
                    else:
                        cx = rng.uniform(9.5, 25.5) if lung == 0 else rng.uniform(38.5, 54.5)
                        cy = rng.uniform(8.8, 14.0) if rng.random() < 0.5 else rng.uniform(50.0, 55.2)
                else:
                    cx = rng.uniform(11.5, 26.0) if lung == 0 else rng.uniform(38.0, 52.5)
                    cy = rng.uniform(11.5, 52.5)

                s1 = rng.uniform(1.85, 4.90)
                s2 = rng.uniform(0.90, min(3.42, s1))
                th = rng.uniform(-0.5 * math.pi, 0.5 * math.pi)
                peak = rng.uniform(0.058, 0.12)
                cand = np.array([[[cx, cy, s1, s2, th, peak]]], dtype=np.float64)
                cal_c = _apply_site_calibration(cand, sp)[0, 0]

                # Ensure calibrated coordinates stay well inside detector for cal/report-only
                margin = 5.5 if cohort != "paired" else 3.5
                if not (margin <= cal_c[0] <= 63.0 - margin and margin <= cal_c[1] <= 63.0 - margin):
                    continue

                if len(pts) == 1:
                    prev_nom, prev_cal = pts[0]
                    d_nom = math.hypot(cx - prev_nom[0], cy - prev_nom[1])
                    d_cal = math.hypot(cal_c[0] - prev_cal[0], cal_c[1] - prev_cal[1])
                    if is_crowd:
                        if not (7.2 <= d_nom <= 14.5 and d_cal >= 5.5):
                            continue
                    else:
                        min_nom = 11.0 if cohort != "paired" else 10.0
                        min_cal = 7.5 if cohort != "paired" else 6.5
                        if d_nom < min_nom or d_cal < min_cal:
                            continue
                pts.append(([cx, cy, s1, s2, th, peak], cal_c))

            # Fallback if rejection sampling exhausted
            while len(pts) < 2:
                cx = (15.0 + 7.0 * len(pts)) if lung == 0 else (41.0 + 7.0 * len(pts))
                cy = 20.0 + 22.0 * len(pts)
                s1 = rng.uniform(2.0, 4.2)
                s2 = rng.uniform(1.0, min(3.0, s1))
                th = rng.uniform(-0.5 * math.pi, 0.5 * math.pi)
                peak = rng.uniform(0.06, 0.115)
                pts.append(([cx, cy, s1, s2, th, peak], None))

            rows.append(pts[0][0])
            rows.append(pts[1][0])

        perm = rng.permutation(4)
        for k, idx in enumerate(perm):
            out[i, k] = rows[idx]

    return out.astype(np.float32)


def _sample_packet_programs(rng, regime):
    """Sample two interleaved motion programs for a 64-study packet."""
    n0 = int(rng.integers(24, 41))
    labels = np.array([0] * n0 + [1] * (64 - n0), dtype=np.int64)
    rng.shuffle(labels)

    phi0 = rng.uniform(0.0, 2.0 * math.pi)
    phi1 = phi0 + math.pi + rng.uniform(-0.58, 0.58)
    r_lo = 5.5 if regime == "peripheral_clipping" else 4.0
    r0 = rng.uniform(r_lo, 8.0)
    r1 = rng.uniform(r_lo, 8.0)
    v = np.array(
        [
            [r0 * math.cos(phi0), r0 * math.sin(phi0)],
            [r1 * math.cos(phi1), r1 * math.sin(phi1)],
        ],
        dtype=np.float64,
    )

    h = np.zeros((2, 2), dtype=np.float64)
    h_lo = 3.0 if regime == "peripheral_clipping" else 2.5
    for p_idx, phi in enumerate((phi0, phi1)):
        hm = rng.uniform(h_lo, 3.75)
        delta = rng.uniform(0.82, math.pi - 0.82) * (1.0 if rng.random() < 0.5 else -1.0)
        psi = phi + delta
        h[p_idx, 0] = hm * math.cos(psi)
        h[p_idx, 1] = hm * math.sin(psi)

    g_low = rng.uniform(0.70, 0.86)
    g_high = rng.uniform(1.14, 1.30)
    g = np.array([g_low, g_high], dtype=np.float64)
    if rng.random() < 0.5:
        g = g[::-1].copy()

    if regime == "cancellation":
        b_sign = -1.0
        b_mag = rng.uniform(0.55, 0.90, size=2)
    elif regime == "additive_persistence":
        b_sign = 1.0
        b_mag = rng.uniform(0.55, 0.90, size=2)
    elif regime == "compound_crowding":
        b_sign = -1.0 if rng.random() < 0.5 else 1.0
        b_mag = rng.uniform(0.45, 0.88, size=2)
    else:
        b_sign = -1.0 if rng.random() < 0.5 else 1.0
        b_mag = rng.uniform(0.35, 0.90, size=2)
    b = b_sign * b_mag

    return labels, v, h, g, b


def _generate_artifacts_and_noise(rng, n_studies, regime, labels, h_progs, g_progs):
    """Generate structured nuisance field N(u) for a packet of 64 studies."""
    N = np.zeros((n_studies, 64, 64), dtype=np.float64)
    xn = (_X64 - 31.5) / 31.5
    yn = (_Y64 - 31.5) / 31.5

    heavy_clutter = regime == "anatomical_and_device_clutter"
    med_clutter = regime == "compound_crowding"

    bias_scale = 0.013 if heavy_clutter else (0.009 if med_clutter else 0.007)
    rib_scale = 0.013 if heavy_clutter else (0.009 if med_clutter else 0.006)
    soft_scale = 0.020 if heavy_clutter else (0.013 if med_clutter else 0.010)

    for i in range(n_studies):
        # 1. Smooth nonuniform subtraction bias
        c = rng.normal(0.0, 1.0, 6)
        bias = (
            c[0] * 0.4
            + c[1] * xn
            + c[2] * yn
            + c[3] * (xn * xn - 0.33)
            + c[4] * (yn * yn - 0.33)
            + c[5] * xn * yn
        )
        bias_rms = np.sqrt(np.mean(bias * bias)) + 1e-12
        bias *= rng.uniform(0.6, 1.3) * bias_scale / bias_rms

        # 2. Residual ribs (arched periodic bands across lungs)
        rib_period = rng.uniform(9.5, 13.0)
        rib_phase = rng.uniform(0.0, 2.0 * math.pi)
        rib_curve = rng.uniform(0.006, 0.014)
        rib_env = np.exp(-0.5 * ((_Y64 - 31.5) / 22.0) ** 2) * (
            1.0 - 0.65 * np.exp(-0.5 * ((_X64 - 31.5) / 5.5) ** 2)
        )
        ribs = rng.uniform(0.6, 1.25) * rib_scale * rib_env * np.sin(
            2.0 * math.pi * (_Y64 - rib_curve * (_X64 - 31.5) ** 2) / rib_period + rib_phase
        )

        # 3. Residual soft tissue (mediastinum + diaphragm)
        med_x = 31.5 + rng.uniform(-2.0, 2.0)
        med_w = rng.uniform(3.2, 5.2)
        med_sign = rng.choice([-1.0, 1.0])
        mediastinum = (
            med_sign
            * rng.uniform(0.5, 1.15)
            * soft_scale
            * np.exp(-0.5 * ((_X64 - med_x) / med_w) ** 2)
            * (0.6 + 0.4 * yn)
        )
        diaph_y = rng.uniform(53.0, 58.0) - 0.004 * (_X64 - 31.5) ** 2
        diaph_sign = rng.choice([-1.0, 1.0])
        diaphragm = (
            diaph_sign
            * rng.uniform(0.5, 1.15)
            * soft_scale
            * (1.0 / (1.0 + np.exp(-(_Y64 - diaph_y) / 2.2)))
        )

        field = bias + ribs + mediastinum + diaphragm

        # 4. Devices (thin lines/tubes and small ECG markers)
        n_lines = int(rng.integers(1, 3)) if heavy_clutter else (1 if rng.random() < (0.55 if med_clutter else 0.30) else 0)
        for _ in range(n_lines):
            x0, y0 = rng.uniform(8.0, 56.0), rng.uniform(8.0, 56.0)
            ang = rng.uniform(0.0, math.pi)
            length = rng.uniform(16.0, 36.0)
            width = rng.uniform(0.75, 1.15)
            amp = rng.choice([-1.0, 1.0]) * rng.uniform(0.025, 0.055 if heavy_clutter else 0.042)
            dx = _X64 - x0
            dy = _Y64 - y0
            along = dx * math.cos(ang) + dy * math.sin(ang)
            perp = -dx * math.sin(ang) + dy * math.cos(ang)
            seg_dist = np.maximum(0.0, np.abs(along) - 0.5 * length)
            field += amp * np.exp(-0.5 * ((perp / width) ** 2 + (seg_dist / 1.5) ** 2))

        n_markers = int(rng.integers(1, 3)) if heavy_clutter else (1 if rng.random() < (0.45 if med_clutter else 0.25) else 0)
        for _ in range(n_markers):
            mx, my = rng.uniform(8.0, 56.0), rng.uniform(8.0, 56.0)
            mw = rng.uniform(0.95, 1.35)
            mamp = rng.choice([-1.0, 1.0]) * rng.uniform(0.030, 0.060 if heavy_clutter else 0.045)
            field += mamp * np.exp(-0.5 * (((_X64 - mx) ** 2 + (_Y64 - my) ** 2) / (mw * mw)))

        # 5. Unreported distractor opacities (static or dual-pulse)
        if heavy_clutter:
            n_dist = 1 if rng.random() < 0.65 else 2
        elif med_clutter:
            n_dist = 1 if rng.random() < 0.70 else 2
        else:
            n_dist = 1 if rng.random() < 0.35 else 0
        p_idx = labels[i]
        hp = h_progs[p_idx]
        gp = g_progs[p_idx]
        for _ in range(n_dist):
            dcx = rng.uniform(9.0, 55.0)
            dcy = rng.uniform(9.0, 55.0)
            ds1 = rng.uniform(1.8, 4.2)
            ds2 = rng.uniform(0.95, min(3.0, ds1))
            dth = rng.uniform(-0.5 * math.pi, 0.5 * math.pi)
            damp = rng.uniform(0.038, 0.075 if (heavy_clutter or med_clutter) else 0.065)
            if rng.random() < 0.5:
                # Dual-pulse unreported current opacity
                c1 = _render_gaussians(
                    np.array([[dcx + hp[0]]]),
                    np.array([[dcy + hp[1]]]),
                    np.array([[ds1]]),
                    np.array([[ds2]]),
                    np.array([[dth]]),
                    np.array([[damp]]),
                )[0, 0].reshape(64, 64)
                c2 = _render_gaussians(
                    np.array([[dcx - hp[0]]]),
                    np.array([[dcy - hp[1]]]),
                    np.array([[ds1]]),
                    np.array([[ds2]]),
                    np.array([[dth]]),
                    np.array([[damp]]),
                )[0, 0].reshape(64, 64)
                field += 0.5 * gp * (c1 + c2)
            else:
                # Static / prior unreported opacity
                sign_d = 1.0 if rng.random() < 0.65 else -1.0
                c0 = _render_gaussians(
                    np.array([[dcx]]),
                    np.array([[dcy]]),
                    np.array([[ds1]]),
                    np.array([[ds2]]),
                    np.array([[dth]]),
                    np.array([[damp]]),
                )[0, 0].reshape(64, 64)
                field += sign_d * c0

        # 6. Correlated measurement noise: 0.008 - 0.009 RMS
        white = rng.standard_normal((64, 64))
        corr = gaussian_filter(white, sigma=rng.uniform(0.8, 1.15), mode="reflect")
        corr_rms = np.sqrt(np.mean(corr * corr)) + 1e-12
        target_rms = rng.uniform(0.008, 0.009)
        corr *= target_rms / corr_rms

        N[i] = field + corr

    return N


def generate_site(site_meta):
    """Deterministically generate one complete site: archive, report-only, and 4 paired packets."""
    rng = np.random.default_rng(site_meta["seed"])
    regime = site_meta["regime"]
    sp = _sample_site_params(rng, regime)

    # 1. Calibration archive (96 pairs, all 4 rows present, ~0.003 RMS noise)
    cal_reports = _sample_reports(rng, 96, sp, regime, cohort="cal")
    cal_base = _apply_site_calibration(cal_reports, sp)
    cal_cx = cal_base[:, :, 0] + rng.normal(0.0, 0.23, (96, 4))
    cal_cy = cal_base[:, :, 1] + rng.normal(0.0, 0.23, (96, 4))
    cal_s1 = cal_base[:, :, 2] * np.exp(np.clip(rng.normal(0.0, 0.05, (96, 4)), -0.18, 0.18))
    cal_s2 = cal_base[:, :, 3] * np.exp(np.clip(rng.normal(0.0, 0.05, (96, 4)), -0.18, 0.18))
    cal_th = cal_base[:, :, 4] + rng.normal(0.0, 0.06, (96, 4))
    cal_a = cal_base[:, :, 5] * np.exp(np.clip(rng.normal(0.0, 0.05, (96, 4)), -0.18, 0.18))
    cal_clean = _render_gaussians(cal_cx, cal_cy, cal_s1, cal_s2, cal_th, cal_a).sum(axis=1).reshape(96, 64, 64)
    cal_noise = rng.normal(0.0, 0.003, (96, 64, 64))
    cal_images = np.ascontiguousarray((cal_clean + cal_noise).astype(np.float32))

    # 2. Report-only held-out cohort (256 studies, noise-free target including individual deviations)
    ro_reports = _sample_reports(rng, 256, sp, regime, cohort="report_only")
    ro_base = _apply_site_calibration(ro_reports, sp)
    ro_cx = ro_base[:, :, 0] + rng.normal(0.0, 0.23, (256, 4))
    ro_cy = ro_base[:, :, 1] + rng.normal(0.0, 0.23, (256, 4))
    ro_s1 = ro_base[:, :, 2] * np.exp(np.clip(rng.normal(0.0, 0.05, (256, 4)), -0.18, 0.18))
    ro_s2 = ro_base[:, :, 3] * np.exp(np.clip(rng.normal(0.0, 0.05, (256, 4)), -0.18, 0.18))
    ro_th = ro_base[:, :, 4] + rng.normal(0.0, 0.06, (256, 4))
    ro_a = ro_base[:, :, 5] * np.exp(np.clip(rng.normal(0.0, 0.05, (256, 4)), -0.18, 0.18))
    ro_clean = _render_gaussians(ro_cx, ro_cy, ro_s1, ro_s2, ro_th, ro_a).sum(axis=1).reshape(256, 64, 64)
    ro_clean = np.ascontiguousarray(ro_clean.astype(np.float32))

    # 3. Four paired acquisition packets (64 studies each)
    packets = []
    prior_prob = 0.80 if regime in ("cancellation", "additive_persistence") else 0.65
    ind_pos_std = 0.78 if regime == "compound_crowding" else 0.68
    wp_std = 0.14 if regime == "compound_crowding" else 0.12
    th_std = 0.15 if regime == "compound_crowding" else 0.13

    for _pkt_idx in range(4):
        pkt_reports = _sample_reports(rng, 64, sp, regime, cohort="paired")
        base = _apply_site_calibration(pkt_reports, sp)
        labels, v_progs, h_progs, g_progs, b_progs = _sample_packet_programs(rng, regime)

        # Current support: 2..4 rows present per study
        curr_mask = np.zeros((64, 4), dtype=bool)
        for i in range(64):
            k_pres = int(rng.choice([2, 3, 4], p=[0.35, 0.40, 0.25]))
            chosen = rng.choice(4, size=k_pres, replace=False)
            curr_mask[i, chosen] = True
        # Ensure at least one absent row exists in packet
        if curr_mask.all():
            curr_mask[0, 0] = False

        # Prior support: independent of current support
        prior_mask = rng.random((64, 4)) < prior_prob

        # Common per-study trigger shift (~0.8 px std per coord)
        trig = rng.normal(0.0, 0.8, (64, 1, 2))
        v_study = v_progs[labels][:, None, :]  # (64, 1, 2)
        h_study = h_progs[labels][:, None, :]  # (64, 1, 2)
        g_study = g_progs[labels][:, None, None]  # (64, 1, 1)
        b_study = b_progs[labels][:, None, None]  # (64, 1, 1)

        # Current midpoint parameters
        raw_cx = base[:, :, 0] + v_study[:, :, 0] + trig[:, :, 0] + rng.normal(0.0, ind_pos_std, (64, 4))
        raw_cy = base[:, :, 1] + v_study[:, :, 1] + trig[:, :, 1] + rng.normal(0.0, ind_pos_std, (64, 4))
        mid_cx = _saturate_coord(raw_cx)
        mid_cy = _saturate_coord(raw_cy)
        mid_s1 = base[:, :, 2] * np.exp(np.clip(rng.normal(0.0, wp_std, (64, 4)), -0.35, 0.35))
        mid_s2 = base[:, :, 3] * np.exp(np.clip(rng.normal(0.0, wp_std, (64, 4)), -0.35, 0.35))
        mid_th = base[:, :, 4] + rng.normal(0.0, th_std, (64, 4))
        mid_a = base[:, :, 5] * np.exp(np.clip(rng.normal(0.0, wp_std, (64, 4)), -0.35, 0.35))
        mid_a = np.where(curr_mask, mid_a, 0.0)

        # Clean sharp midpoint T_j in float64, with mass cap at 27.5 before pulse generation
        T_clean = _render_gaussians(mid_cx, mid_cy, mid_s1, mid_s2, mid_th, mid_a)
        masses = T_clean.sum(axis=-1)
        scale_cap = np.where(masses > 27.5, 27.5 / np.maximum(masses, 1e-12), 1.0)
        mid_a_capped = mid_a * scale_cap
        T_clean = T_clean * scale_cap[:, :, None]

        # Dual equal pulses evaluated before cropping to detector
        T_plus = _render_gaussians(
            mid_cx + h_study[:, :, 0],
            mid_cy + h_study[:, :, 1],
            mid_s1,
            mid_s2,
            mid_th,
            mid_a_capped,
        )
        T_minus = _render_gaussians(
            mid_cx - h_study[:, :, 0],
            mid_cy - h_study[:, :, 1],
            mid_s1,
            mid_s2,
            mid_th,
            mid_a_capped,
        )
        curr_signal = 0.5 * g_study * (T_plus + T_minus).sum(axis=1).reshape(64, 64, 64)

        # Prior R_j in calibration frame with independent small errors
        pr_cx = base[:, :, 0] + rng.normal(0.0, 0.23, (64, 4))
        pr_cy = base[:, :, 1] + rng.normal(0.0, 0.23, (64, 4))
        pr_s1 = base[:, :, 2] * np.exp(np.clip(rng.normal(0.0, 0.05, (64, 4)), -0.18, 0.18))
        pr_s2 = base[:, :, 3] * np.exp(np.clip(rng.normal(0.0, 0.05, (64, 4)), -0.18, 0.18))
        pr_th = base[:, :, 4] + rng.normal(0.0, 0.06, (64, 4))
        pr_a = base[:, :, 5] * np.exp(np.clip(rng.normal(0.0, 0.05, (64, 4)), -0.18, 0.18))
        pr_a = np.where(prior_mask, pr_a, 0.0)
        R_sum = _render_gaussians(pr_cx, pr_cy, pr_s1, pr_s2, pr_th, pr_a).sum(axis=1).reshape(64, 64, 64)
        prior_signal = b_study * R_sum

        N_field = _generate_artifacts_and_noise(rng, 64, regime, labels, h_progs, g_progs)
        paired_images = np.ascontiguousarray((curr_signal + prior_signal + N_field).astype(np.float32))

        packets.append(
            {
                "images": paired_images,
                "reports": np.ascontiguousarray(pkt_reports.astype(np.float32)),
                "T_clean": T_clean,  # float64, shape (64, 4, 4096)
            }
        )

    return {
        "site_meta": site_meta,
        "cal_images": cal_images,
        "cal_reports": np.ascontiguousarray(cal_reports.astype(np.float32)),
        "ro_reports": np.ascontiguousarray(ro_reports.astype(np.float32)),
        "ro_clean": ro_clean,
        "packets": packets,
    }
