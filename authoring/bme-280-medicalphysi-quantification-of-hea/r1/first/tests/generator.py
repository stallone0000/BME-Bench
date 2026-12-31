"""Six-regime streaming CBCT phantom generator strictly from CONTRACT.md."""
import numpy as np
from scipy.special import erfc

FX_ALL = np.array([1, 3, 5, 8, 10, 12, 15], dtype=np.int64)
HORIZONS = (5, 10, 15)
BASE_SEED = 12837000


def translate_and_intersect(Y, dx, dy, yaw):
    """Exact ray-polygon intersection after translating planning contour Y (Z, A) and rotating each section."""
    Z, A = Y.shape
    theta = 2.0 * np.pi * np.arange(A) / A
    ct, st = np.cos(theta), np.sin(theta)
    out = np.empty_like(Y, dtype=np.float64)
    for i in range(Z):
        qx = Y[i] * np.cos(theta + yaw[i]) + dx[i]
        qy = Y[i] * np.sin(theta + yaw[i]) + dy[i]
        phi = np.mod(np.arctan2(qy, qx), 2.0 * np.pi)
        m0 = int(np.argmin(phi))
        phi_r = np.roll(phi, -m0)
        qx_r = np.roll(qx, -m0)
        qy_r = np.roll(qy, -m0)
        if not np.all(np.diff(phi_r) > 0):
            raise ValueError(f"Translated contour not star-shaped on slice {i}")
        phi_ext = np.concatenate(([phi_r[-1] - 2.0 * np.pi], phi_r, [phi_r[0] + 2.0 * np.pi]))
        qx_ext = np.concatenate(([qx_r[-1]], qx_r, [qx_r[0]]))
        qy_ext = np.concatenate(([qy_r[-1]], qy_r, [qy_r[0]]))
        idx = np.searchsorted(phi_ext, theta, side="right") - 1
        ax, ay = qx_ext[idx], qy_ext[idx]
        ex, ey = qx_ext[idx + 1] - ax, qy_ext[idx + 1] - ay
        denom = ct * ey - st * ex
        num = ax * ey - ay * ex
        out[i] = num / denom
    return out


def _smooth_field(rng, Z, A, z_modes=3, a_modes=4, scale=1.0, zero_mean=False):
    """Generate a smooth RMS-normalized random field periodic in azimuth and smooth in z."""
    z_norm = np.linspace(0.0, 1.0, Z)[:, None]
    theta = (2.0 * np.pi * np.arange(A) / A)[None, :]
    f = np.zeros((Z, A), dtype=np.float64)
    for kz in range(z_modes):
        gz = np.cos(np.pi * kz * z_norm) if kz % 2 == 0 else np.sin(np.pi * kz * z_norm)
        for ka in range(a_modes):
            if zero_mean and kz == 0 and ka == 0:
                continue
            w = 1.0 / ((1.0 + 0.7 * kz) * (1.0 + 0.6 * ka))
            if ka == 0:
                f += w * rng.normal() * gz
            else:
                f += w * (rng.normal() * np.cos(ka * theta) + rng.normal() * np.sin(ka * theta)) * gz
    if zero_mean:
        f = f - np.mean(f)
    rms = float(np.sqrt(np.mean(f * f)))
    if rms > 1e-12:
        f = f * (scale / rms)
    return f


def _ang_dist(theta, center):
    return np.mod(theta - center + np.pi, 2.0 * np.pi) - np.pi


BASE = dict(
    diffuse=(1.7, 3.7), focal=(3.2, 6.4), swell=(1.3, 3.1), posture=(.32, .75),
    mask_gap=(1.0, 2.6), shell_off=.36, thickness=(1.9, 2.5), plastic_range=(.53, .81), plastic_unc=.07,
    ring_rms=(185., 260.), ring_n=(3, 5), streak_n=(2, 4), streak_amp=(190., 335.),
    sigma_range=(.92, 1.18), sigma_var=.05, noise=(88., 110.),
    gain_std=.038, shade_std=29., shift_max=1.85, bone_noise=.105, bone_out=(4, 6), bone_bias=(2.8, 5.2),
    miss_sectors=(1, 2), miss_width=(3, 5), miss_scatter=.03,
    bend=1.35, twist=.043, eccentric=2.6, drift=1.05, focal_narrow=True)
REGIME_SPECS = [
    dict(BASE, name="contact", mask_gap=(.35,1.35), swell=(2.4,4.2), plastic_range=(.61,.86)),
    dict(BASE, name="eccentric", ring_rms=(240.,315.), eccentric=3.4, drift=1.65),
    dict(BASE, name="regression", focal=(5.5,8.3), diffuse=(2.0,4.), miss_width=(4,6)),
    dict(BASE, name="flexion", high_ellipticity=True, bend=1.85, twist=.061, bone_out=(5,7)),
    dict(BASE, name="scatter", streak_n=(4,7), noise=(100.,120.), sigma_range=(1.06,1.32)),
    dict(BASE, name="mixed", mask_gap=(.7,1.85), focal=(4.,7.), drift=1.4, bend=1.6, posture=(.55,1.)),
]
COURSES_PER_HORIZON = 8


def generate_course(spec, F, seed, force_Z=None, force_A=None, force_zero_shift=False, force_max_shift=False):
    rng = np.random.default_rng(seed)
    Z = int(force_Z) if force_Z is not None else int(rng.integers(16, 23))
    A = int(force_A) if force_A is not None else int(rng.choice([64, 72, 80, 88]))
    fx = FX_ALL[FX_ALL <= F].copy()
    T = len(fx)

    z_idx = np.arange(Z, dtype=np.float64)
    z_norm = z_idx / max(Z - 1, 1)
    theta = 2.0 * np.pi * np.arange(A) / A

    r0 = rng.uniform(55.0, 67.0)
    ellip = rng.uniform(6.5, 11.0) if spec.get("high_ellipticity") else rng.uniform(4.8, 8.8)
    ap_asym = rng.uniform(1.5, 4.0)
    taper = rng.uniform(-2.8, 2.8) * (z_norm - 0.5) + rng.uniform(1.5, 3.8) * (z_norm - 0.45) ** 2
    plan = (
        r0
        + taper[:, None]
        + ellip * np.cos(2.0 * theta + rng.uniform(-0.15, 0.15))[None, :]
        + ap_asym * np.sin(theta + rng.uniform(-0.2, 0.2))[None, :]
        + rng.uniform(0.8, 2.2) * np.cos(3.0 * theta + rng.uniform(0.0, 2.0 * np.pi))[None, :]
        + _smooth_field(rng, Z, A, z_modes=3, a_modes=4, scale=1.2)
    )
    plan = np.clip(plan, 42.0, 84.0)

    i_jaw = int(rng.integers(max(8, Z - 4), Z - 1))
    j_ant = int(round(0.75 * A)) % A
    jaw = np.array([[rng.uniform(-2.0, 2.0), -plan[i_jaw, j_ant] * 0.85, 3.0 * i_jaw]], dtype=np.float64)

    base_margin = rng.uniform(3.2, 6.2)
    bilat = np.abs(np.cos(theta))[None, :]
    margin = base_margin - 1.5 * bilat + _smooth_field(rng, Z, A, z_modes=2, a_modes=3, scale=0.8)
    margin = np.clip(margin, 1.8, 10.0)
    target = plan - margin

    gap_lo, gap_hi = spec["mask_gap"]
    nom_gap = rng.uniform(gap_lo, gap_hi) + _smooth_field(rng, Z, A, z_modes=2, a_modes=3, scale=0.40)
    nom_gap = np.clip(nom_gap, 0.3, 6.0)
    mask = plan + nom_gap

    thickness = np.array(rng.uniform(*spec["thickness"]), dtype=np.float64)
    p_lo, p_hi = spec["plastic_range"]
    plastic = np.clip(
        rng.uniform(p_lo + 0.05, p_hi - 0.05) + _smooth_field(rng, Z, A, z_modes=2, a_modes=3, scale=0.05),
        0.35,
        0.90,
    )
    pl_base_err = _smooth_field(rng, Z, A, z_modes=3, a_modes=5, scale=spec["plastic_unc"] * 0.8, zero_mean=True)

    diff_amp = rng.uniform(*spec["diffuse"])
    diff_pow = rng.uniform(0.85, 1.25)
    diff_spatial = np.clip(1.0 + _smooth_field(rng, Z, A, z_modes=2, a_modes=3, scale=0.22), 0.35, 1.65)

    n_focal = 2 if (spec["focal"][1] > 4.0 and rng.random() < 0.5) else 1
    focal_bumps = []
    for _ in range(n_focal):
        f_amp = rng.uniform(*spec["focal"])
        if rng.random() < 0.7:
            f_th = (0.0 if rng.random() < 0.5 else np.pi) + rng.uniform(-0.7, 0.7)
        else:
            f_th = rng.uniform(0.0, 2.0 * np.pi)
        f_z = rng.uniform(3.5, Z - 4.5)
        sig_th = rng.uniform(0.18, 0.28) if spec.get("focal_narrow") else rng.uniform(0.25, 0.45)
        sig_z = rng.uniform(2.0, 3.8)
        tau = rng.uniform(4.0, 9.0)
        dth = _ang_dist(theta[None, :], f_th)
        dz = z_idx[:, None] - f_z
        spatial = np.exp(-0.5 * (dth / sig_th) ** 2 - 0.5 * (dz / sig_z) ** 2)
        focal_bumps.append((f_amp, tau, spatial))

    sw_amp = rng.uniform(*spec["swell"])
    sw_peak = rng.uniform(3.0, 6.5)
    sw_w = rng.uniform(2.5, 4.5)
    sw_th = rng.uniform(0.0, 2.0 * np.pi)
    sw_z = rng.uniform(3.0, Z - 3.0)
    sw_spatial = np.exp(
        -0.5 * (_ang_dist(theta[None, :], sw_th) / rng.uniform(0.45, 0.95)) ** 2
        - 0.5 * ((z_idx[:, None] - sw_z) / rng.uniform(3.0, 5.5)) ** 2
    )

    Y = np.empty((T, Z, A), dtype=np.float64)
    for t_idx, f_val in enumerate(fx):
        d_diff = -diff_amp * ((f_val / 15.0) ** diff_pow) * diff_spatial
        d_foc = np.zeros((Z, A), dtype=np.float64)
        for f_amp, tau, spatial in focal_bumps:
            time_fac = (1.0 - np.exp(-f_val / tau)) / (1.0 - np.exp(-15.0 / tau))
            d_foc -= f_amp * time_fac * spatial
        sw_time = np.exp(-0.5 * ((f_val - sw_peak) / sw_w) ** 2) - np.exp(-0.5 * ((0.0 - sw_peak) / sw_w) ** 2)
        sw_time = max(0.0, sw_time) / max(1e-6, 1.0 - np.exp(-0.5 * ((0.0 - sw_peak) / sw_w) ** 2))
        d_sw = sw_amp * sw_time * sw_spatial
        p_amp = rng.uniform(*spec["posture"])
        d_post = _smooth_field(rng, Z, A, z_modes=2, a_modes=3, scale=p_amp * 0.45)

        delta = np.clip(d_diff + d_foc + d_sw + d_post, -10.8, 6.8)
        Y[t_idx] = np.clip(plan + delta, 25.0, 115.0)

    # Three axial groups of eight bony features. Pairs can be mistracked together.
    u = 2*z_norm - 1
    indices = np.repeat([0, (Z-1)//2, Z-1], 8)
    alpha = np.arange(24)*np.pi/4 + rng.uniform(-.22,.22,24)
    arm = rng.uniform(17., 29.,24)
    anchors = np.column_stack((arm*np.cos(alpha), arm*np.sin(alpha)+7., 3.*indices))
    bone = np.empty((T,24,2))
    poses = []
    def vector(scale):
        angle = rng.uniform(0,2*np.pi)
        return scale*rng.uniform(.52,1.)*np.array([np.cos(angle),np.sin(angle)])
    for t_idx in range(T):
        xy = rng.uniform(-spec['shift_max'], spec['shift_max'], 2)
        lean = vector(spec['bend'])
        yaw = rng.uniform(-spec['twist'],spec['twist']) + u*rng.uniform(-.026,.026)
        shifts = xy + u[:,None]*lean
        if force_zero_shift:
            shifts[:] = 0
            yaw[:] = 0
        if force_max_shift:
            shifts = [1.85,-1.85] + u[:,None]*[1.8,0.]
            yaw = .061 + .026*u
        poses.append((*shifts.T,yaw))
        x,y = anchors[:,:2].T
        sn,cs = np.sin(yaw[indices]),np.cos(yaw[indices])
        pts = shifts[indices] + np.column_stack(((cs-1)*x-sn*y,sn*x+(cs-1)*y))
        pts += rng.normal(0,spec['bone_noise'],pts.shape)
        n_out = rng.integers(spec['bone_out'][0],spec['bone_out'][1]+1)
        out_idx = rng.choice(24,size=n_out,replace=False)
        pts[out_idx] += vector(rng.uniform(*spec['bone_bias'])) + rng.normal(0,.23,(n_out,2))
        bone[t_idx] = pts

    # Reconstruction axis changes abruptly following recalibration.
    change = rng.integers(1,T)
    axis = vector(spec["eccentric"])
    tilt = vector(spec["drift"])
    offset = np.arange(-16.0, 17.0, dtype=np.float64)
    s_abs = plan[:, :, None] + offset[None, None, :]
    sigma = rng.uniform(*spec["sigma_range"], size=T)
    hu = np.empty((T, Z, A, 33), dtype=np.float64)
    inv_sqrt2 = 1.0 / np.sqrt(2.0)

    for t_idx in range(T):
        r_scan = translate_and_intersect(Y[t_idx], *poses[t_idx])
        shell_off = _smooth_field(rng, Z, A, z_modes=2, a_modes=3, scale=spec["shell_off"])
        r_shell_nom = mask + shell_off
        r_shell_in = np.maximum(r_shell_nom, r_scan)
        th_eff = float(thickness) * (1.0 + _smooth_field(rng, Z, A, z_modes=2, a_modes=2, scale=0.02, zero_mean=True))
        r_shell_out = r_shell_in + np.clip(th_eff, 1.0, 4.0)

        sig_eff = sigma[t_idx] * (
            1.0 + np.clip(_smooth_field(rng, Z, A, z_modes=2, a_modes=3, scale=spec["sigma_var"], zero_mean=True), -0.12, 0.12)
        )
        pl_eff = np.clip(
            plastic + pl_base_err + _smooth_field(rng, Z, A, z_modes=2, a_modes=4, scale=spec["plastic_unc"] * 0.4, zero_mean=True),
            0.20,
            0.95,
        )

        s_e = sig_eff[:, :, None]
        T_prof = 0.5 * erfc((s_abs - r_scan[:, :, None]) * inv_sqrt2 / s_e)
        S_prof = pl_eff[:, :, None] * 0.5 * (
            erfc((r_shell_in[:, :, None] - s_abs) * inv_sqrt2 / s_e)
            - erfc((r_shell_out[:, :, None] - s_abs) * inv_sqrt2 / s_e)
        )

        gain = 1.0 + np.clip(_smooth_field(rng, Z, A, z_modes=2, a_modes=3, scale=spec["gain_std"]), -0.10, 0.10)
        shade_dc = _smooth_field(rng, Z, A, z_modes=2, a_modes=3, scale=spec["shade_std"])
        shade_sl = _smooth_field(rng, Z, A, z_modes=2, a_modes=2, scale=1.0)
        shading = shade_dc[:, :, None] + shade_sl[:, :, None] * (offset[None, None, :] / 16.0)

        prof = -1000.0 + 1000.0 * gain[:, :, None] * (T_prof + S_prof) + shading

        if t_idx == change:
            axis, tilt = vector(spec["eccentric"]), vector(spec["drift"])
        center = axis + u[:,None]*tilt + rng.normal(0,.12,2)
        rho = np.hypot(s_abs*np.cos(theta)[None,:,None] - center[:,0,None,None],
                       s_abs*np.sin(theta)[None,:,None] - center[:,1,None,None])
        n_rings = int(rng.integers(spec["ring_n"][0], spec["ring_n"][1] + 1))
        target_rms = rng.uniform(*spec["ring_rms"])
        weights = rng.dirichlet(np.ones(n_rings))
        ring_field = np.zeros((Z, A, 33), dtype=np.float64)
        for m in range(n_rings):
            lam = rng.uniform(3.2, 12.0)
            phase = rng.uniform(0.0, 2.0 * np.pi)
            a_z = (
                1.0
                + rng.uniform(-0.30, 0.30) * np.cos(np.pi * z_norm + rng.uniform(0.0, 2.0 * np.pi))
                + rng.uniform(-0.15, 0.15) * np.cos(2.0 * np.pi * z_norm + rng.uniform(0.0, 2.0 * np.pi))
            )
            amp_m = np.sqrt(2.0) * target_rms * np.sqrt(weights[m])
            ring_field += (amp_m * a_z[:, None, None]) * np.cos(2.0 * np.pi * rho / lam + phase)
        prof += ring_field

        n_streaks = int(rng.integers(spec["streak_n"][0], spec["streak_n"][1] + 1))
        for _ in range(n_streaks):
            st_amp = rng.uniform(*spec["streak_amp"])
            st_z = rng.uniform(0.0, Z - 1.0)
            st_th = rng.uniform(0.0, 2.0 * np.pi)
            st_wz = rng.uniform(0.8, 2.0)
            st_wth = rng.uniform(0.08, 0.18)
            st_lam = rng.uniform(2.5, 6.0)
            st_ph = rng.uniform(0.0, 2.0 * np.pi)
            st_env = np.exp(-0.5 * ((z_idx[:, None] - st_z) / st_wz) ** 2 - 0.5 * (_ang_dist(theta[None, :], st_th) / st_wth) ** 2)
            st_osc = np.cos(2.0 * np.pi * offset / st_lam + st_ph) * np.exp(-0.5 * (offset / 10.0) ** 2)
            prof += st_amp * st_env[:, :, None] * st_osc[None, None, :]

        noise_std = rng.uniform(*spec["noise"])
        prof += rng.normal(0.0, noise_std, size=prof.shape)

        miss = rng.random((Z, A)) < spec["miss_scatter"]
        n_sec = int(rng.integers(spec["miss_sectors"][0], spec["miss_sectors"][1] + 1))
        for _ in range(n_sec):
            w_ang = int(rng.integers(spec["miss_width"][0], spec["miss_width"][1] + 1))
            j0 = int(rng.integers(0, A))
            z_lo = int(rng.integers(0, max(1, Z // 3)))
            z_hi = int(rng.integers(max(z_lo + 4, 2 * Z // 3), Z + 1))
            cols = (j0 + np.arange(w_ang)) % A
            miss[z_lo:z_hi, cols] = True
        prof[miss, :] = np.nan
        hu[t_idx] = prof

    case = dict(
        plan=plan,
        target=target,
        mask=mask,
        jaw=jaw,
        fx=fx,
        bone=bone,
        anchors=anchors,
        offset=offset,
        hu=hu,
        sigma=sigma,
        thickness=thickness,
        plastic=plastic,
    )
    return case, Y


def iter_suite_courses():
    """Yield (regime_idx, regime_name, horizon_F, course_idx, case_id, case, Y) for all 144 courses."""
    for r_i, spec in enumerate(REGIME_SPECS):
        for f_i, F in enumerate(HORIZONS):
            for c_i in range(COURSES_PER_HORIZON):
                seed = BASE_SEED + r_i * 1000 + f_i * 100 + c_i
                case, Y = generate_course(spec, F, seed)
                case_id = f"{spec['name']}_F{F:02d}_c{c_i}"
                yield r_i, spec["name"], F, c_i, case_id, case, Y


def generate_boundary_cases():
    """Dedicated boundary/edge stress cases covering min/max grids, zero/max shifts, and deep protrusion."""
    cases = []
    # 1. Minimum grid Z=16, A=64, zero shift, F=5
    c1, y1 = generate_course(REGIME_SPECS[0], 5, BASE_SEED + 90001, force_Z=16, force_A=64, force_zero_shift=True)
    cases.append(("B01_min_grid_zero_shift", c1, y1))
    # 2. Maximum grid Z=22, A=88, maximal flexion, F=15
    c2, y2 = generate_course(REGIME_SPECS[3], 15, BASE_SEED + 90002, force_Z=22, force_A=88, force_max_shift=True)
    cases.append(("B02_max_grid_max_shift", c2, y2))
    # 3. Deep focal regression > 10 mm causing bilateral target protrusion, F=15
    c3, y3 = generate_course(REGIME_SPECS[2], 15, BASE_SEED + 90003, force_Z=18, force_A=72)
    cases.append(("B03_deep_protrusion_focal", c3, y3))
    # 4. Tight contact + severe rings on Z=20, A=80, F=10
    c4, y4 = generate_course(REGIME_SPECS[5], 10, BASE_SEED + 90004, force_Z=20, force_A=80)
    cases.append(("B04_tight_contact_rings_stress", c4, y4))
    return cases
