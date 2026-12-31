"""Independent hidden multi-regime synthetic CBCT neck surface generator.

Strictly derived from CONTRACT.md specifications:
- 6 hidden clinical/physical regimes x 48 courses (16 at horizon 5, 16 at 10, 16 at 15) = 288 courses (1440 scans).
- 4 edge/boundary interface courses + 1 repeat of course 0 for exact determinism = 5 courses (25 scans).
- Total: 1465 scan calls.
"""
import math
import numpy as np
from scipy.special import erf, erfc


ALL_FRACTIONS = (1, 3, 5, 8, 10, 12, 15)
HORIZON_FRACTIONS = {
    5: (1, 3, 5),
    10: (1, 3, 5, 8, 10),
    15: (1, 3, 5, 8, 10, 12, 15),
}

REGIME_NAMES = (
    "shell_contact",
    "eccentric_rings",
    "focal_loss",
    "large_setup_motion",
    "missing_and_scatter",
    "combined_stress",
)

OFFSET = np.arange(-16.0, 17.0, 1.0, dtype=np.float64)


def _smooth_periodic_field(rng, z, a, max_z_mode=2, max_a_mode=4, decay_a=1.45):
    """Zero-mean smooth 2D field on (Z, A), periodic in azimuth, smooth in z."""
    u = np.linspace(-1.0, 1.0, z, dtype=np.float64)[:, None]
    theta = (2.0 * np.pi * np.arange(a, dtype=np.float64) / a)[None, :]
    z_basis = [np.ones((z, 1), dtype=np.float64)]
    for kz in range(1, max_z_mode + 1):
        z_basis.append(np.cos(0.5 * np.pi * kz * (u + 1.0)))
    field = np.zeros((z, a), dtype=np.float64)
    for kz, zb in enumerate(z_basis):
        wz = 1.0 / ((1.0 + kz) ** 1.15)
        field += wz * rng.normal(0.0, 0.45) * zb
        for ka in range(1, max_a_mode + 1):
            wa = wz / (ka ** decay_a)
            c1, c2 = rng.normal(0.0, wa, size=2)
            field += zb * (c1 * np.cos(ka * theta) + c2 * np.sin(ka * theta))
    std = float(np.std(field))
    if std > 1e-12:
        field = (field - float(np.mean(field))) / std
    return field


def _sample_distinct_frequencies(rng, n_harm, f_min=0.53, f_max=1.88, min_sep=0.25):
    """Sample n_harm resolvable angular frequencies (rad/mm) for periods ~3.3-11.9 mm."""
    for _ in range(120):
        cand = np.sort(rng.uniform(f_min, f_max, size=n_harm))
        if n_harm == 1 or np.min(np.diff(cand)) >= min_sep:
            return cand
    edges = np.linspace(f_min, f_max, n_harm + 1)
    return np.array([rng.uniform(edges[i] + 0.03, edges[i + 1] - 0.03) for i in range(n_harm)])


def _intersect_transformed_polygon(r_plan, dx_z, dy_z, phi_z):
    """Exact ray-polygon intersection in scanner coordinates for every slice.

    Each planning vertex P_k = (r_plan[i,k] cos th_k, r_plan[i,k] sin th_k) moves to
    Q_k = R(phi_i) P_k + (dx_i, dy_i). Returns scanner radius along each ray th_j.
    """
    z, a = r_plan.shape
    theta = 2.0 * np.pi * np.arange(a, dtype=np.float64) / a
    ct = np.cos(theta)
    st = np.sin(theta)

    px = r_plan * ct[None, :]
    py = r_plan * st[None, :]

    cp = np.cos(phi_z)[:, None]
    sp = np.sin(phi_z)[:, None]
    qx = px * cp - py * sp + dx_z[:, None]
    qy = px * sp + py * cp + dy_z[:, None]

    qx_next = np.roll(qx, -1, axis=1)
    qy_next = np.roll(qy, -1, axis=1)

    r_scan = np.empty((z, a), dtype=np.float64)
    for i in range(z):
        x0 = qx[i][None, :] * ct[:, None] + qy[i][None, :] * st[:, None]
        y0 = -qx[i][None, :] * st[:, None] + qy[i][None, :] * ct[:, None]
        x1 = qx_next[i][None, :] * ct[:, None] + qy_next[i][None, :] * st[:, None]
        y1 = -qx_next[i][None, :] * st[:, None] + qy_next[i][None, :] * ct[:, None]

        cross = (y0 <= 0.0) & (y1 > 0.0)
        dy = np.where(cross, y1 - y0, 1.0)
        s = np.where(cross, -y0 / dy, 0.0)
        rx = x0 + s * (x1 - x0)
        valid = cross & (rx > 0.0)
        r_scan[i] = np.min(np.where(valid, rx, np.inf), axis=1)
    return r_scan


def _make_anchors(rng, z):
    """Create 24 well-conditioned bony landmarks stratified across slab z."""
    z_max = 3.0 * (z - 1)
    levels = np.linspace(0.0, z_max, 6, dtype=np.float64)
    anchors = np.empty((24, 3), dtype=np.float64)
    idx = 0
    for lv_i, zv in enumerate(levels):
        base_ang = rng.uniform(0.0, 2.0 * np.pi) + 0.35 * lv_i
        for k in range(4):
            ang = base_ang + k * (0.5 * np.pi) + rng.uniform(-0.22, 0.22)
            rad = rng.uniform(16.0, 34.0)
            anchors[idx, 0] = rad * math.cos(ang)
            anchors[idx, 1] = rad * math.sin(ang)
            anchors[idx, 2] = zv
            idx += 1
    return anchors


def _generate_anatomy_course(rng, z, a, fractions, regime, edge_mode=None):
    """Generate realistic head-and-neck planning anatomy and latent surfaces Y[T, Z, A]."""
    theta = 2.0 * np.pi * np.arange(a, dtype=np.float64) / a
    u = np.linspace(-1.0, 1.0, z, dtype=np.float64)
    u2 = u[:, None]
    th2 = theta[None, :]

    # Realistic head-and-neck contour: mid-neck waist, inferior lateral trapezius/shoulder flare,
    # superior AP jaw/occiput elongation.
    base_rx = rng.uniform(62.0, 71.0)
    base_ry = rng.uniform(48.0, 56.0)
    rx_z = (
        base_rx
        + rng.uniform(5.0, 9.0) * np.maximum(0.0, -u2) ** 1.25
        - rng.uniform(1.5, 4.0) * np.maximum(0.0, u2)
    )
    ry_z = (
        base_ry
        + rng.uniform(5.0, 9.0) * np.maximum(0.0, u2) ** 1.25
        + rng.uniform(1.5, 3.5) * np.maximum(0.0, -u2)
    )
    ell = (rx_z * ry_z) / np.hypot(ry_z * np.cos(th2), rx_z * np.sin(th2))
    asym = (
        rng.uniform(1.2, 3.2) * np.sin(th2) * u2
        + rng.uniform(0.5, 1.6) * np.cos(3.0 * th2 + rng.uniform(0.0, 2.0 * np.pi))
        + 1.2 * _smooth_periodic_field(rng, z, a, max_z_mode=2, max_a_mode=3, decay_a=1.6)
    )
    plan = np.clip(ell + asym, 44.0, 86.0)

    jaw_i = int(rng.integers(max(7, int(round(0.68 * z))), z - 1))
    jaw = np.array([[rng.uniform(-4.0, 4.0), rng.uniform(-34.0, -24.0), 3.0 * jaw_i]], dtype=np.float64)

    # Target (PTV) envelope: close to skin on bilateral arcs (|cos th| > 0.60).
    bilateral = np.abs(np.cos(th2))
    bilat_margin = rng.uniform(1.5, 3.5) if regime in ("focal_loss", "combined_stress") else rng.uniform(2.0, 4.5)
    target_margin = (
        bilat_margin
        + (1.0 - bilateral) * rng.uniform(5.5, 9.0)
        + 0.65 * _smooth_periodic_field(rng, z, a, max_z_mode=2, max_a_mode=3, decay_a=1.6)
    )
    target_margin = np.clip(target_margin, 1.2, 15.0)
    target = np.clip(plan - target_margin, 24.0, plan - 1.0)

    # Nominal thermoplastic mask inner surface in planning coordinates.
    if regime == "shell_contact" or edge_mode == "heavy_missing":
        mask_gap_base = rng.uniform(0.75, 2.05)
    elif regime == "combined_stress":
        mask_gap_base = rng.uniform(1.05, 2.45)
    else:
        mask_gap_base = rng.uniform(1.65, 3.45)
    mask_gap = np.clip(
        mask_gap_base + 0.40 * _smooth_periodic_field(rng, z, a, max_z_mode=2, max_a_mode=3, decay_a=1.5),
        0.30,
        4.8,
    )
    mask = plan + mask_gap

    thickness = np.array(rng.uniform(1.8, 2.6), dtype=np.float64)
    plastic_base = rng.uniform(0.50, 0.75)
    plastic = np.clip(
        plastic_base + 0.055 * _smooth_periodic_field(rng, z, a, max_z_mode=2, max_a_mode=3, decay_a=1.4),
        0.36,
        0.85,
    )

    t_len = len(fractions)
    fx_arr = np.asarray(fractions, dtype=np.float64)

    # 1. Gradual diffuse tissue loss.
    diff_amp = rng.uniform(1.6, 4.4)
    diff_pow = rng.uniform(0.82, 1.22)
    diff_spatial = np.clip(
        1.0 + 0.28 * _smooth_periodic_field(rng, z, a, max_z_mode=2, max_a_mode=3, decay_a=1.45),
        0.45,
        1.65,
    )

    # 2. Faster localized focal regression (sharp nodal/tumor lobes).
    if regime == "focal_loss" or edge_mode == "extreme_deform":
        n_focal = int(rng.integers(1, 3))
        foc_amp_range = (4.8, 8.4) if edge_mode != "extreme_deform" else (7.5, 9.8)
        sig_th_range = (0.16, 0.27)
        sig_u_range = (0.20, 0.38)
    elif regime == "combined_stress":
        n_focal = int(rng.integers(1, 3))
        foc_amp_range = (3.2, 6.0)
        sig_th_range = (0.17, 0.29)
        sig_u_range = (0.22, 0.40)
    else:
        n_focal = int(rng.integers(1, 3))
        foc_amp_range = (2.0, 4.8)
        sig_th_range = (0.18, 0.32)
        sig_u_range = (0.24, 0.44)

    focal_terms = []
    for _ in range(n_focal):
        side = 0.0 if rng.random() < 0.5 else np.pi
        th_c = (side + rng.uniform(-0.75, 0.75)) % (2.0 * np.pi)
        u_c = rng.uniform(-0.62, 0.62)
        sig_th = rng.uniform(*sig_th_range)
        sig_u = rng.uniform(*sig_u_range)
        amp = rng.uniform(*foc_amp_range)
        tau = rng.uniform(3.2, 7.2)
        dth = np.angle(np.exp(1j * (th2 - th_c)))
        lobe = np.exp(-0.5 * (dth / sig_th) ** 2 - 0.5 * ((u2 - u_c) / sig_u) ** 2)
        focal_terms.append((amp, tau, lobe))

    # 3. Transient swelling (radiation edema).
    if regime in ("shell_contact", "combined_stress") or edge_mode == "extreme_deform":
        swell_amp = rng.uniform(1.6, 3.4)
    else:
        swell_amp = rng.uniform(0.9, 2.8)
    swell_tau = rng.uniform(3.0, 7.5)
    sw_th = rng.uniform(0.0, 2.0 * np.pi)
    sw_u = rng.uniform(-0.52, 0.52)
    sw_lobe = np.exp(
        -0.5 * (np.angle(np.exp(1j * (th2 - sw_th))) / rng.uniform(0.38, 0.80)) ** 2
        - 0.5 * ((u2 - sw_u) / rng.uniform(0.32, 0.62)) ** 2
    )

    # 4. Scan-specific smooth soft tissue motion (swallowing / residual posture sway).
    if regime in ("missing_and_scatter", "combined_stress"):
        sway_amp = rng.uniform(0.45, 0.85)
    else:
        sway_amp = rng.uniform(0.38, 0.72)

    y_true = np.empty((t_len, z, a), dtype=np.float64)
    for t_idx, f in enumerate(fx_arr):
        delta = -diff_amp * ((f / 15.0) ** diff_pow) * diff_spatial
        for amp, tau, lobe in focal_terms:
            delta = delta - amp * (1.0 - math.exp(-f / tau)) * lobe
        swell_t = (f / swell_tau) * math.exp(1.0 - f / swell_tau)
        delta = delta + swell_amp * swell_t * sw_lobe
        sway = sway_amp * _smooth_periodic_field(rng, z, a, max_z_mode=2, max_a_mode=4, decay_a=1.55)
        delta = np.clip(delta + sway, -11.2, 5.5)
        y_true[t_idx] = np.clip(plan + delta, 24.0, 114.0)

    anchors = _make_anchors(rng, z)
    return {
        "plan": plan,
        "target": target,
        "mask": mask,
        "jaw": jaw,
        "anchors": anchors,
        "thickness": thickness,
        "plastic": plastic,
        "y_true": y_true,
    }


def _sample_setup_motion(rng, z, anchors, regime, edge_mode=None):
    """Sample slice-dependent affine-z bending/twist strictly within CONTRACT limits."""
    u_slice = np.linspace(-1.0, 1.0, z, dtype=np.float64)
    z_mid = 1.5 * (z - 1)
    z_half = max(1.5 * (z - 1), 1.0)
    u_anc = (anchors[:, 2] - z_mid) / z_half

    if edge_mode == "zero_motion":
        dx0 = dy0 = ddx = ddy = phi0 = dphi = 0.0
        n_outliers = 0
    elif edge_mode == "extreme_motion":
        dx0 = rng.choice([-1.0, 1.0]) * 1.85
        dy0 = rng.choice([-1.0, 1.0]) * 1.85
        ang = rng.uniform(0.0, 2.0 * np.pi)
        ddx, ddy = 1.85 * math.cos(ang), 1.85 * math.sin(ang)
        phi0 = rng.choice([-1.0, 1.0]) * 0.061
        dphi = rng.choice([-1.0, 1.0]) * 0.026
        n_outliers = 6
    elif regime in ("large_setup_motion", "combined_stress"):
        dx0 = rng.uniform(-1.84, 1.84)
        dy0 = rng.uniform(-1.84, 1.84)
        bend_r = rng.uniform(1.15, 1.84)
        bend_ang = rng.uniform(0.0, 2.0 * np.pi)
        ddx, ddy = bend_r * math.cos(bend_ang), bend_r * math.sin(bend_ang)
        phi0 = rng.uniform(-0.0605, 0.0605)
        dphi = rng.uniform(-0.0258, 0.0258)
        n_outliers = int(rng.integers(5, 8))
    else:
        dx0 = rng.uniform(-1.35, 1.35)
        dy0 = rng.uniform(-1.35, 1.35)
        bend_r = rng.uniform(0.45, 1.30)
        bend_ang = rng.uniform(0.0, 2.0 * np.pi)
        ddx, ddy = bend_r * math.cos(bend_ang), bend_r * math.sin(bend_ang)
        phi0 = rng.uniform(-0.045, 0.045)
        dphi = rng.uniform(-0.019, 0.019)
        n_outliers = int(rng.integers(3, 6))

    dx_z = dx0 + u_slice * ddx
    dy_z = dy0 + u_slice * ddy
    phi_z = phi0 + u_slice * dphi

    dx_a = dx0 + u_anc * ddx
    dy_a = dy0 + u_anc * ddy
    phi_a = phi0 + u_anc * dphi
    cp = np.cos(phi_a)
    sp = np.sin(phi_a)
    xa, ya = anchors[:, 0], anchors[:, 1]
    xs = xa * cp - ya * sp + dx_a
    ys = xa * sp + ya * cp + dy_a
    bone = np.column_stack((xs - xa, ys - ya))

    if edge_mode != "zero_motion":
        bone += rng.normal(0.0, 0.11, size=bone.shape)
        if n_outliers > 0:
            out_idx = rng.choice(24, size=n_outliers, replace=False)
            bias_mag = rng.uniform(2.8, 6.0)
            bias_ang = rng.uniform(0.0, 2.0 * np.pi)
            bias_vec = np.array([bias_mag * math.cos(bias_ang), bias_mag * math.sin(bias_ang)])
            bone[out_idx] += bias_vec[None, :] + rng.normal(0.0, 0.38, size=(n_outliers, 2))

    return dx_z, dy_z, phi_z, bone[None, :, :]


def _synthesize_cbct_scan(rng, course_geom, y_scan, dx_z, dy_z, phi_z, regime, edge_mode=None):
    """Forward CBCT radial profile simulator strictly adhering to CONTRACT.md."""
    plan = course_geom["plan"]
    mask = course_geom["mask"]
    thickness = float(course_geom["thickness"])
    plastic = course_geom["plastic"]
    z, a = plan.shape
    theta = 2.0 * np.pi * np.arange(a, dtype=np.float64) / a
    u = np.linspace(-1.0, 1.0, z, dtype=np.float64)

    r_skin_scan = _intersect_transformed_polygon(y_scan, dx_z, dy_z, phi_z)

    # Shell fixed near `mask` with smooth zero-mean offsets; yields outward cleanly, never cuts skin.
    sh_std = 0.36 if regime in ("shell_contact", "combined_stress") else 0.28
    shell_shift = sh_std * _smooth_periodic_field(rng, z, a, max_z_mode=2, max_a_mode=3, decay_a=1.55)
    r_shell_nom = mask + shell_shift
    push = np.maximum(0.0, r_skin_scan - r_shell_nom)
    r_shell_in = np.maximum(
        r_shell_nom + 0.14 * np.roll(push, 1, axis=1) + 0.14 * np.roll(push, -1, axis=1),
        r_skin_scan + 0.04,
    )

    thick_local = thickness * np.clip(
        1.0 + 0.045 * _smooth_periodic_field(rng, z, a, max_z_mode=2, max_a_mode=3, decay_a=1.55),
        0.88,
        1.12,
    )
    r_shell_out = r_shell_in + thick_local

    # Material contrast with local uncertainty of order 0.1 (in 1000 HU units).
    p_local = np.clip(
        plastic
        + 0.090 * _smooth_periodic_field(rng, z, a, max_z_mode=2, max_a_mode=4, decay_a=1.35)
        + rng.normal(0.0, 0.045, size=(z, a)),
        0.15,
        0.95,
    )

    # Nominal PSF blur ~1 mm with small local variation.
    sigma_nom = float(rng.uniform(0.88, 1.26))
    sigma_local = sigma_nom * np.clip(
        1.0 + 0.065 * _smooth_periodic_field(rng, z, a, max_z_mode=2, max_a_mode=3, decay_a=1.45),
        0.84,
        1.18,
    )
    inv_s2 = 1.0 / (math.sqrt(2.0) * sigma_local[:, :, None])

    r_samp = plan[:, :, None] + OFFSET[None, None, :]

    f_tissue = 0.5 * erfc((r_samp - r_skin_scan[:, :, None]) * inv_s2)
    f_shell = 0.5 * (
        erf((r_samp - r_shell_in[:, :, None]) * inv_s2)
        - erf((r_samp - r_shell_out[:, :, None]) * inv_s2)
    )
    hu_clean = -1000.0 + 1000.0 * f_tissue + 1000.0 * p_local[:, :, None] * f_shell

    # Local gain & shading (several percent).
    gain = np.clip(
        1.0 + 0.036 * _smooth_periodic_field(rng, z, a, max_z_mode=2, max_a_mode=3, decay_a=1.45),
        0.90,
        1.10,
    )
    shade_0 = 30.0 * _smooth_periodic_field(rng, z, a, max_z_mode=2, max_a_mode=3, decay_a=1.45)
    hu = -1000.0 + gain[:, :, None] * (hu_clean + 1000.0) + shade_0[:, :, None]

    # Concentric ring artifacts with unknown affinely z-varying eccentric axis.
    if regime == "eccentric_rings" or edge_mode == "extreme_deform":
        c0_r = rng.uniform(2.5, 4.0)
        dc_r = rng.uniform(1.05, 1.65)
        ring_rms = rng.uniform(260.0, 305.0)
        n_harm = 4
    elif regime == "combined_stress":
        c0_r = rng.uniform(2.0, 3.8)
        dc_r = rng.uniform(0.75, 1.58)
        ring_rms = rng.uniform(240.0, 290.0)
        n_harm = 4
    else:
        c0_r = rng.uniform(1.3, 3.5)
        dc_r = rng.uniform(0.35, 1.35)
        ring_rms = rng.uniform(210.0, 270.0)
        n_harm = int(rng.integers(3, 5))

    c0_ang = rng.uniform(0.0, 2.0 * np.pi)
    dc_ang = rng.uniform(0.0, 2.0 * np.pi)
    cx_z = c0_r * math.cos(c0_ang) + u * (dc_r * math.cos(dc_ang))
    cy_z = c0_r * math.sin(c0_ang) + u * (dc_r * math.sin(dc_ang))

    xs = r_samp * np.cos(theta)[None, :, None]
    ys = r_samp * np.sin(theta)[None, :, None]
    rho = np.hypot(xs - cx_z[:, None, None], ys - cy_z[:, None, None])

    freqs = _sample_distinct_frequencies(rng, n_harm, f_min=0.53, f_max=1.88, min_sep=0.25)
    phases = rng.uniform(0.0, 2.0 * np.pi, size=n_harm)
    weights = rng.uniform(0.50, 1.25, size=n_harm)
    ring_raw = np.zeros_like(hu)
    for m in range(n_harm):
        env_z = np.clip(
            1.0 + rng.uniform(-0.26, 0.26) * u + rng.uniform(-0.16, 0.16) * (u ** 2 - 1.0 / 3.0),
            0.45,
            1.55,
        )
        ring_raw += weights[m] * env_z[:, None, None] * np.cos(freqs[m] * rho + phases[m])
    r_std = float(np.std(ring_raw))
    if r_std > 1e-8:
        hu += ring_raw * (ring_rms / r_std)

    # Occasional localized oscillatory streaks.
    if regime in ("missing_and_scatter", "combined_stress") or edge_mode == "heavy_missing":
        n_streaks = int(rng.integers(1, 3))
    else:
        n_streaks = int(rng.integers(0, 2))
    for _ in range(n_streaks):
        sz_c = rng.uniform(0.0, z - 1.0)
        sz_w = rng.uniform(0.9, 1.9)
        st_c = rng.uniform(0.0, 2.0 * np.pi)
        st_w = rng.uniform(0.08, 0.17)
        st_amp = rng.uniform(145.0, 255.0)
        st_per = rng.uniform(3.4, 8.5)
        st_ph = rng.uniform(0.0, 2.0 * np.pi)
        z_idx = np.arange(z, dtype=np.float64)[:, None]
        dth = np.angle(np.exp(1j * (theta[None, :] - st_c)))
        mask_st = np.exp(-0.5 * ((z_idx - sz_c) / sz_w) ** 2 - 0.5 * (dth / st_w) ** 2)
        osc = np.cos(2.0 * np.pi * OFFSET / st_per + st_ph)
        hu += st_amp * mask_st[:, :, None] * osc[None, None, :]

    # Measurement noise (~100 HU).
    noise_sd = rng.uniform(100.0, 114.0) if regime == "missing_and_scatter" else rng.uniform(92.0, 108.0)
    hu += rng.normal(0.0, noise_sd, size=hu.shape)

    # Missing FOV sectors and scattered missing rays.
    miss = np.zeros((z, a), dtype=bool)
    if edge_mode == "heavy_missing":
        n_sectors, sec_w_range, scat_p = 2, (4, 8), 0.045
    elif regime == "missing_and_scatter":
        n_sectors, sec_w_range, scat_p = 2, (3, 7), rng.uniform(0.025, 0.050)
    elif regime == "combined_stress":
        n_sectors, sec_w_range, scat_p = 1, (4, 7), rng.uniform(0.018, 0.036)
    else:
        n_sectors, sec_w_range, scat_p = 1, (2, 6), rng.uniform(0.010, 0.022)

    for _ in range(n_sectors):
        start_j = int(rng.integers(0, a))
        width_j = int(rng.integers(sec_w_range[0], sec_w_range[1]))
        z_start = int(rng.integers(0, max(1, z // 3)))
        z_end = int(rng.integers(min(z, z_start + max(4, z // 2)), z + 1))
        cols = (start_j + np.arange(width_j)) % a
        miss[z_start:z_end, cols] = True

    miss |= rng.random((z, a)) < scat_p
    hu[miss, :] = np.nan

    return hu[None, :, :, :], np.array([sigma_nom], dtype=np.float64)


def generate_course(seed, regime, horizon, z=None, a=None, edge_mode=None):
    """Generate one complete deterministic course with all scans and latent Y."""
    rng = np.random.default_rng(seed)
    if z is None:
        z = int(rng.integers(16, 23))
    if a is None:
        a = int(rng.choice([64, 72, 80, 88]))
    fractions = HORIZON_FRACTIONS[horizon]

    geom = _generate_anatomy_course(rng, z, a, fractions, regime, edge_mode=edge_mode)
    scans = []
    for t_idx, fx in enumerate(fractions):
        dx_z, dy_z, phi_z, bone = _sample_setup_motion(rng, z, geom["anchors"], regime, edge_mode=edge_mode)
        hu, sigma = _synthesize_cbct_scan(rng, geom, geom["y_true"][t_idx], dx_z, dy_z, phi_z, regime, edge_mode=edge_mode)
        scans.append({
            "fx": np.array([fx], dtype=np.int64),
            "bone": bone,
            "hu": hu,
            "sigma": sigma,
        })

    return {
        "regime": regime,
        "horizon": horizon,
        "fractions": fractions,
        "z": z,
        "a": a,
        "plan": geom["plan"],
        "target": geom["target"],
        "mask": geom["mask"],
        "jaw": geom["jaw"],
        "anchors": geom["anchors"],
        "thickness": geom["thickness"],
        "plastic": geom["plastic"],
        "offset": OFFSET,
        "y_true": geom["y_true"],
        "scans": scans,
    }


def build_suite_spec(master_seed=2026123101):
    """Build deterministic metadata schedule for 288 scored courses + 5 edge runs (1465 scans)."""
    ss = np.random.SeedSequence(master_seed)
    child_seeds = ss.spawn(292)

    scored_specs = []
    idx = 0
    for regime in REGIME_NAMES:
        for horizon in (5, 10, 15):
            for k in range(16):
                scored_specs.append({
                    "id": f"{regime}_h{horizon}_{k:02d}",
                    "regime": regime,
                    "horizon": horizon,
                    "seed": child_seeds[idx],
                    "z": None,
                    "a": None,
                    "edge_mode": None,
                })
                idx += 1

    edge_specs = [
        {"id": "edge_0_min_zero_motion", "regime": "edge", "horizon": 10, "seed": child_seeds[idx], "z": 16, "a": 64, "edge_mode": "zero_motion"},
        {"id": "edge_1_max_extreme_motion", "regime": "edge", "horizon": 10, "seed": child_seeds[idx + 1], "z": 22, "a": 88, "edge_mode": "extreme_motion"},
        {"id": "edge_2_min_heavy_missing", "regime": "edge", "horizon": 5, "seed": child_seeds[idx + 2], "z": 16, "a": 64, "edge_mode": "heavy_missing"},
        {"id": "edge_3_max_extreme_deform", "regime": "edge", "horizon": 15, "seed": child_seeds[idx + 3], "z": 22, "a": 88, "edge_mode": "extreme_deform"},
        {"id": "edge_4_determinism_repeat", "regime": "edge", "horizon": 10, "seed": child_seeds[idx], "z": 16, "a": 64, "edge_mode": "zero_motion"},
    ]
    return scored_specs, edge_specs
