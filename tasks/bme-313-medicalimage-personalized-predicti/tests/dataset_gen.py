"""Hidden multi-regime cohort generator and exact physical replay operator."""
import numpy as np
from scipy.ndimage import gaussian_filter

SHAPE = (17, 17, 15)
DX = 2.5
H = 0.025


def make_xyz(shape=SHAPE):
    xyz = np.moveaxis(np.indices(shape), 0, -1)
    return DX * (xyz - (np.array(shape, dtype=np.float64) - 1.0) / 2.0)


def replay_pde(phi, P, xyz, theta):
    """Exact float64 forward Euler discrete balance at steps 32, 40, 48."""
    D = float(theta[0])
    R = float(theta[1])
    c = np.asarray(theta[2:5], dtype=np.float64)
    inv_dx2 = 1.0 / (DX * DX)
    gx = np.minimum(phi[:-1, :, :], phi[1:, :, :]) * 0.5 * (P[:-1, :, :] + P[1:, :, :]) * inv_dx2
    gy = np.minimum(phi[:, :-1, :], phi[:, 1:, :]) * 0.5 * (P[:, :-1, :] + P[:, 1:, :]) * inv_dx2
    gz = np.minimum(phi[:, :, :-1], phi[:, :, 1:]) * 0.5 * (P[:, :, :-1] + P[:, :, 1:]) * inv_dx2
    inv_phi = 1.0 / phi

    r2 = np.sum((xyz - c[None, None, None, :]) ** 2, axis=-1)
    u = 0.1 * np.exp(-0.1 * r2)
    frames = []
    for step in range(1, 49):
        flux = np.zeros_like(u)
        fx = gx * (u[1:, :, :] - u[:-1, :, :])
        flux[:-1, :, :] += fx
        flux[1:, :, :] -= fx
        fy = gy * (u[:, 1:, :] - u[:, :-1, :])
        flux[:, :-1, :] += fy
        flux[:, 1:, :] -= fy
        fz = gz * (u[:, :, 1:] - u[:, :, :-1])
        flux[:, :, :-1] += fz
        flux[:, :, 1:] -= fz
        u = u + H * ((D * inv_phi * flux) + R * u * (1.0 - u))
        if step in (32, 40, 48):
            frames.append(u.copy())
    return np.stack(frames, axis=0)


def blur_kernel_1d(sigma):
    r = int(np.floor(3.0 * sigma + 0.5))
    if r <= 0 or sigma <= 0.0:
        return np.array([1.0], dtype=np.float64)
    k = np.arange(-r, r + 1, dtype=np.float64)
    g = np.exp(-0.5 * (k / sigma) ** 2)
    return g / np.sum(g)


def separable_blur_zero(vol, sigma):
    g = blur_kernel_1d(sigma)
    if len(g) == 1:
        return vol.copy()
    r = len(g) // 2
    out = vol
    for axis in range(3):
        pad_width = [(0, 0), (0, 0), (0, 0)]
        pad_width[axis] = (r, r)
        padded = np.pad(out, pad_width, mode="constant", constant_values=0.0)
        res = np.zeros_like(out)
        n = out.shape[axis]
        for j, w in enumerate(g):
            sl = [slice(None), slice(None), slice(None)]
            sl[axis] = slice(j, j + n)
            res += w * padded[tuple(sl)]
        out = res
    return out


def trilinear_shift_zero(vol, delta):
    nx, ny, nz = vol.shape
    ix = np.arange(nx, dtype=np.float64) - float(delta[0])
    iy = np.arange(ny, dtype=np.float64) - float(delta[1])
    iz = np.arange(nz, dtype=np.float64) - float(delta[2])

    def ax(coords, n):
        i0 = np.floor(coords).astype(np.int64)
        f = coords - i0
        i1 = i0 + 1
        w0 = np.where((i0 >= 0) & (i0 < n), 1.0 - f, 0.0)
        w1 = np.where((i1 >= 0) & (i1 < n), f, 0.0)
        return np.clip(i0, 0, n - 1), np.clip(i1, 0, n - 1), w0, w1

    x0, x1, wx0, wx1 = ax(ix, nx)
    y0, y1, wy0, wy1 = ax(iy, ny)
    z0, z1, wz0, wz1 = ax(iz, nz)
    vx = wx0[:, None, None] * vol[x0, :, :] + wx1[:, None, None] * vol[x1, :, :]
    vxy = wy0[None, :, None] * vx[:, y0, :] + wy1[None, :, None] * vx[:, y1, :]
    return wz0[None, None, :] * vxy[:, :, z0] + wz1[None, None, :] * vxy[:, :, z1]


def corr_noise(rng, shape, rms, sigma_corr=0.60, frac_corr=0.50, heavy=False):
    if heavy:
        z_ind = rng.standard_t(df=4.5, size=shape)
        z_raw = rng.standard_t(df=4.5, size=shape)
    else:
        z_ind = rng.normal(0.0, 1.0, shape)
        z_raw = rng.normal(0.0, 1.0, shape)
    z_ind /= np.std(z_ind) + 1e-12
    z_cor = gaussian_filter(z_raw, sigma=sigma_corr, mode="reflect")
    z_cor /= np.std(z_cor) + 1e-12
    z = np.sqrt(1.0 - frac_corr) * z_ind + np.sqrt(frac_corr) * z_cor
    z *= rms / (np.std(z) + 1e-12)
    return z


def make_anatomy(rng, xyz, anat_kind, c):
    rx = rng.uniform(20.5, 22.5)
    ry = rng.uniform(20.5, 22.5)
    rz = rng.uniform(18.0, 20.0)
    r_ext = np.sqrt((xyz[..., 0] / rx) ** 2 + (xyz[..., 1] / ry) ** 2 + (xyz[..., 2] / rz) ** 2)
    phi_env = np.clip(0.005 + 0.995 / (1.0 + np.exp(10.0 * (r_ext - 0.98))), 0.005, 1.0)

    if anat_kind == "cortex_ventricle":
        phi = phi_env.copy()
        d = rng.normal(size=3)
        d /= np.linalg.norm(d) + 1e-12
        vc = np.clip(c + d * rng.uniform(8.0, 11.5), -13.0, 13.0)
        rv = np.sqrt(
            ((xyz[..., 0] - vc[0]) / rng.uniform(3.2, 4.8)) ** 2
            + ((xyz[..., 1] - vc[1]) / rng.uniform(4.2, 6.2)) ** 2
            + ((xyz[..., 2] - vc[2]) / rng.uniform(3.2, 4.8)) ** 2
        )
        phi_v = np.clip(0.005 + 0.995 / (1.0 + np.exp(-8.0 * (rv - 1.0))), 0.005, 1.0)
        phi = np.minimum(phi, phi_v)
        f = gaussian_filter(rng.normal(size=SHAPE), sigma=1.8)
        P = np.where((r_ext < 0.78) & (f > -0.35), 0.78 + 0.22 * np.tanh(f), 0.18 + 0.28 * (0.5 + 0.5 * np.tanh(f)))
        P = np.clip(P, 0.1, 1.0)

    elif anat_kind == "resection_cavity":
        phi = phi_env.copy()
        d = rng.normal(size=3)
        d /= np.linalg.norm(d) + 1e-12
        cav_c = c + d * rng.uniform(6.0, 8.8)
        cav_r = rng.uniform(3.2, 4.8)
        rc = np.linalg.norm(xyz - cav_c, axis=-1)
        phi_cav = np.clip(0.005 + 0.995 / (1.0 + np.exp(-(rc - cav_r) / 0.55)), 0.005, 1.0)
        phi = np.minimum(phi, phi_cav)
        n_dir = rng.normal(size=3)
        n_dir /= np.linalg.norm(n_dir) + 1e-12
        proj = np.tensordot(xyz - c, n_dir, axes=([-1], [0]))
        f = gaussian_filter(rng.normal(size=SHAPE), sigma=1.6)
        P = np.clip(0.22 + 0.68 / (1.0 + np.exp(-(np.abs(proj) - 3.8) / 1.4)) + 0.10 * np.tanh(f), 0.1, 1.0)

    elif anat_kind == "hetero_wm_gm":
        phi = phi_env.copy()
        f1 = gaussian_filter(rng.normal(size=SHAPE), sigma=1.4)
        P = np.clip(0.12 + 0.88 / (1.0 + np.exp(-2.8 * f1)), 0.1, 1.0)
        s_dir = rng.normal(size=3)
        s_dir /= np.linalg.norm(s_dir) + 1e-12
        s_off = rng.uniform(7.5, 12.0)
        sd = np.abs(np.tensordot(xyz - c, s_dir, axes=([-1], [0])) - s_off)
        phi = np.minimum(phi, np.clip(0.04 + 0.96 / (1.0 + np.exp(-(sd - 1.7) / 0.5)), 0.005, 1.0))

    else:
        phi = phi_env.copy()
        axis = int(rng.integers(0, 3))
        side = 1.0 if c[axis] < 0 else -1.0
        wall = c[axis] + side * rng.uniform(6.5, 9.5)
        dist = side * (xyz[..., axis] - wall)
        phi_w = np.clip(0.005 + 0.995 / (1.0 + np.exp(dist / 0.65)), 0.005, 1.0)
        phi = np.minimum(phi, phi_w)
        g_dir = rng.normal(size=3)
        g_dir /= np.linalg.norm(g_dir) + 1e-12
        f2 = gaussian_filter(rng.normal(size=SHAPE), sigma=1.5)
        P = np.clip(0.55 + 0.35 * np.tanh(np.tensordot(xyz, g_dir, axes=([-1], [0])) / 7.0) + 0.12 * np.tanh(f2), 0.1, 1.0)

    return np.clip(phi, 0.005, 1.0), np.clip(P, 0.1, 1.0)


GROUP_SPECS = [
    (0,  "G01_baseline_cortex",        "cortex_ventricle", (7.0, 17.0), (8.5, 13.5), 6.0, (0.00, 0.25), (1.5, 5.0), (0.45, 0.70), (0.00, 0.35), (0.000, 0.008), (0.02, 0.08), (0.045, 0.058), (0.010, 0.012), "none",   False, 0.000),
    (1,  "G02_deep_necrotic_void",     "cortex_ventricle", (7.0, 17.0), (8.5, 13.5), 6.0, (0.72, 0.95), (1.4, 4.0), (0.45, 0.72), (0.05, 0.45), (0.002, 0.010), (0.03, 0.11), (0.048, 0.062), (0.010, 0.013), "none",   False, 0.000),
    (2,  "G03_steep_void_high_p",      "hetero_wm_gm",     (7.0, 17.0), (8.5, 13.5), 6.0, (0.68, 0.95), (4.5, 7.9), (0.45, 0.75), (0.05, 0.50), (0.003, 0.012), (0.03, 0.12), (0.048, 0.062), (0.010, 0.013), "none",   False, 0.000),
    (3,  "G04_large_pet_shift",        "resection_cavity", (7.0, 17.0), (8.5, 13.5), 6.0, (0.20, 0.65), (1.5, 5.0), (0.50, 0.80), (0.42, 0.76), (0.002, 0.011), (0.03, 0.12), (0.045, 0.058), (0.010, 0.012), "none",   False, 0.000),
    (4,  "G05_heavy_psf_blur",         "cortex_ventricle", (8.0, 18.0), (8.5, 13.5), 6.0, (0.20, 0.70), (1.5, 5.5), (0.80, 1.05), (0.10, 0.50), (0.002, 0.012), (0.02, 0.10), (0.045, 0.058), (0.010, 0.012), "none",   False, 0.000),
    (5,  "G06_strong_affine_gain_bg",  "hetero_wm_gm",     (7.0, 17.0), (8.5, 13.5), 6.0, (0.30, 0.78), (1.5, 6.0), (0.45, 0.75), (0.10, 0.50), (0.013, 0.0178),(0.11, 0.168),(0.048, 0.062), (0.010, 0.013), "none",   False, 0.000),
    (6,  "G07_cavity_wraparound",      "resection_cavity", (6.5, 18.0), (8.5, 13.5), 6.5, (0.40, 0.85), (1.5, 6.0), (0.48, 0.78), (0.20, 0.65), (0.004, 0.014), (0.04, 0.13), (0.048, 0.062), (0.010, 0.013), "none",   False, 0.000),
    (7,  "G08_partial_pet_slabs",      "cortex_ventricle", (7.0, 17.0), (8.5, 13.5), 6.0, (0.25, 0.75), (1.5, 6.0), (0.45, 0.75), (0.10, 0.50), (0.003, 0.012), (0.03, 0.12), (0.048, 0.062), (0.010, 0.013), "slab25", False, 0.000),
    (8,  "G09_high_noise_broken_nest", "hetero_wm_gm",     (7.0, 17.0), (8.5, 13.5), 6.0, (0.30, 0.80), (1.5, 6.0), (0.45, 0.75), (0.15, 0.55), (0.003, 0.012), (0.03, 0.12), (0.072, 0.088), (0.010, 0.013), "none",   True,  0.006),
    (9,  "G10_sulcal_barrier_dropout", "barrier_wall",     (7.0, 17.5), (8.5, 13.5), 6.5, (0.35, 0.82), (1.5, 6.0), (0.48, 0.78), (0.15, 0.58), (0.004, 0.014), (0.04, 0.13), (0.048, 0.062), (0.010, 0.013), "rand20", False, 0.000),
    (10, "G11_parameter_extremes",     "cortex_ventricle", (5.2, 18.8), (8.1, 13.9), 9.0, (0.20, 0.90), (1.2, 7.5), (0.45, 0.82), (0.10, 0.60), (0.004, 0.015), (0.03, 0.14), (0.048, 0.062), (0.010, 0.013), "none",   False, 0.000),
    (11, "G12_joint_adversarial",      "resection_cavity", (6.5, 18.0), (8.2, 13.8), 6.5, (0.60, 0.94), (2.0, 7.0), (0.58, 0.90), (0.35, 0.72), (0.011, 0.017), (0.08, 0.155),(0.058, 0.074), (0.011, 0.0145),"slab18", True,  0.004),
]


def generate_subject(rng, spec, subj_idx):
    xyz = make_xyz()
    (
        gid, gname, anat, d_r, r_r, c_l, a_r, p_r, s_r,
        d_r_mag, g_r, bg_r, m_rms_r, p_rms_r, drop_m, heavy, flip_rate,
    ) = spec

    for _attempt in range(60):
        if gid == 10:
            D = rng.uniform(5.2, 7.5) if rng.random() < 0.5 else rng.uniform(15.5, 18.8)
            R = rng.uniform(8.1, 9.6) if rng.random() < 0.5 else rng.uniform(12.4, 13.9)
            th1 = rng.uniform(0.205, 0.27) if rng.random() < 0.5 else rng.uniform(0.43, 0.495)
            th2 = rng.uniform(0.505, 0.57) if rng.random() < 0.5 else rng.uniform(0.73, 0.795)
        else:
            D = rng.uniform(*d_r)
            R = rng.uniform(*r_r)
            th1 = rng.uniform(0.22, 0.48)
            th2 = rng.uniform(0.52, 0.78)
        c = np.clip(rng.uniform(-c_l, c_l, size=3), -11.8, 11.8)

        phi, P = make_anatomy(rng, xyz, anat, c)
        ci = np.clip(np.round(c / DX + (np.array(SHAPE) - 1.0) / 2.0).astype(int), 0, np.array(SHAPE) - 1)
        if phi[tuple(ci)] < 0.75:
            continue

        theta_true = np.array([D, R, c[0], c[1], c[2], th1, th2], dtype=np.float64)
        frames_true = replay_pde(phi, P, xyz, theta_true)
        w08 = phi * frames_true[0]
        w10 = phi * frames_true[1]
        w12 = phi * frames_true[2]
        m_tissue = phi >= 0.5
        clean_flair = m_tissue & (w10 > th1)
        clean_core = m_tissue & (w10 > th2)
        if clean_flair.sum() < 90 or clean_core.sum() < 40 or float(np.max(w10)) < 0.85:
            continue

        m_rms = rng.uniform(*m_rms_r)
        e_sh = corr_noise(rng, SHAPE, m_rms * 0.58, sigma_corr=0.60, frac_corr=0.55, heavy=heavy)
        e_1 = corr_noise(rng, SHAPE, m_rms * 0.81, sigma_corr=0.60, frac_corr=0.45, heavy=heavy)
        e_2 = corr_noise(rng, SHAPE, m_rms * 0.81, sigma_corr=0.60, frac_corr=0.45, heavy=heavy)
        flair = m_tissue & ((w10 + e_sh + e_1) > th1)
        core = m_tissue & ((w10 + e_sh + e_2) > th2)
        if flip_rate > 0.0:
            near_f = m_tissue & (np.abs(w10 - th1) < 0.25)
            near_c = m_tissue & (np.abs(w10 - th2) < 0.25)
            flair = np.where(near_f & (rng.random(SHAPE) < flip_rate), ~flair, flair)
            core = np.where(near_c & (rng.random(SHAPE) < flip_rate), ~core, core)

        alpha = rng.uniform(*a_r)
        p_exp = rng.uniform(*p_r)
        sigma = rng.uniform(*s_r)
        signs = rng.choice([-1.0, 1.0], size=3)
        delta = np.clip(signs * rng.uniform(d_r_mag[0], d_r_mag[1], size=3), -0.78, 0.78)
        g0 = rng.uniform(0.81, 1.19)
        gd = rng.normal(size=3)
        gd /= np.linalg.norm(gd) + 1e-12
        g_vec = gd * rng.uniform(*g_r)
        bg = rng.uniform(*bg_r)

        act = w10 * (1.0 - alpha * np.power(np.clip(w10, 0.0, 1.0), p_exp))
        blurred = separable_blur_zero(act, sigma)
        shifted = trilinear_shift_zero(blurred, delta)
        gain = g0 + np.tensordot(xyz, g_vec, axes=([-1], [0]))
        p_rms = rng.uniform(*p_rms_r)
        pet_noise = corr_noise(rng, SHAPE, p_rms, sigma_corr=0.55, frac_corr=0.35, heavy=False)
        pet = np.clip(gain * shifted - bg + pet_noise, 0.0, 1.0)

        valid = np.ones(SHAPE, dtype=bool)
        if drop_m == "slab25":
            axis_d = int(rng.integers(0, 3))
            n_ax = SHAPE[axis_d]
            k_drop = 3 if n_ax == 15 else 4
            idx_d = rng.choice(n_ax, size=k_drop, replace=False)
            sl = [slice(None), slice(None), slice(None)]
            sl[axis_d] = idx_d
            valid[tuple(sl)] = False
        elif drop_m == "slab18":
            idx_d = rng.choice(15, size=2, replace=False)
            valid[:, :, idx_d] = False
            valid[rng.random(SHAPE) < 0.06] = False
        elif drop_m == "rand20":
            valid[rng.random(SHAPE) < 0.20] = False
        pet[~valid] = 0.0

        if int((valid & (pet > 0.0)).sum()) < 70:
            continue

        return {
            "group_id": gid,
            "group_name": gname,
            "subject_id": f"{gname}_s{subj_idx:02d}",
            "obs": {
                "phi": phi,
                "P": P,
                "flair": flair.astype(bool),
                "core": core.astype(bool),
                "pet": pet,
                "valid": valid.astype(bool),
                "sigma": float(sigma),
            },
            "truth": {
                "theta": theta_true,
                "frames": frames_true,
                "w08": w08,
                "w10": w10,
                "w12": w12,
            },
        }
    raise RuntimeError(f"Failed to generate valid subject for {gname}")


def generate_probe_subject(seed=99137):
    """Well-conditioned mid-range subject for anti-bypass and determinism probes."""
    rng = np.random.default_rng(seed)
    xyz = make_xyz()
    D, R = 11.5, 11.0
    c = np.array([1.5, -2.0, 1.0], dtype=np.float64)
    th1, th2 = 0.35, 0.65
    phi, P = make_anatomy(rng, xyz, "cortex_ventricle", c)
    theta_true = np.array([D, R, c[0], c[1], c[2], th1, th2], dtype=np.float64)
    frames_true = replay_pde(phi, P, xyz, theta_true)
    w10 = phi * frames_true[1]
    m_tissue = phi >= 0.5
    e_sh = corr_noise(rng, SHAPE, 0.03, sigma_corr=0.6, frac_corr=0.5)
    flair = m_tissue & ((w10 + e_sh + corr_noise(rng, SHAPE, 0.04, 0.6, 0.4)) > th1)
    core = m_tissue & ((w10 + e_sh + corr_noise(rng, SHAPE, 0.04, 0.6, 0.4)) > th2)
    act = w10 * (1.0 - 0.55 * np.power(np.clip(w10, 0.0, 1.0), 3.0))
    sigma = 0.65
    delta = np.array([0.32, -0.28, 0.22], dtype=np.float64)
    shifted = trilinear_shift_zero(separable_blur_zero(act, sigma), delta)
    gain = 1.02 + np.tensordot(xyz, np.array([0.006, -0.005, 0.004]), axes=([-1], [0]))
    pet = np.clip(gain * shifted - 0.06 + corr_noise(rng, SHAPE, 0.011, 0.55, 0.35), 0.0, 1.0)
    valid = np.ones(SHAPE, dtype=bool)
    return {
        "obs": {
            "phi": phi,
            "P": P,
            "flair": flair.astype(bool),
            "core": core.astype(bool),
            "pet": pet,
            "valid": valid,
            "sigma": float(sigma),
        },
        "truth": {
            "theta": theta_true,
            "frames": frames_true,
        },
    }


def generate_cohort(n_per_group=24, seed=20260313):
    rng = np.random.default_rng(seed)
    subjects = []
    for spec in GROUP_SPECS:
        for j in range(n_per_group):
            subjects.append(generate_subject(rng, spec, j))
    order = rng.permutation(len(subjects))
    return subjects, order
