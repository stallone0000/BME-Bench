"""Independent hidden physical workload generator for two-helix cylindrical dynamics."""
import numpy as np
from scipy.sparse import csr_matrix
from scipy.sparse.linalg import spsolve

GLY_INDICES = np.array([2, 8, 12, 17, 23, 30], dtype=np.int64)

REGIME_SPECS = [
    {"id": 0, "name": "regime_0_fpos_tilt_curv", "f_sign": +1.0, "sub": 0},
    {"id": 1, "name": "regime_1_fpos_angular_patch", "f_sign": +1.0, "sub": 1},
    {"id": 2, "name": "regime_2_fpos_severe_dirloss", "f_sign": +1.0, "sub": 2},
    {"id": 3, "name": "regime_3_fneg_tilt_curv", "f_sign": -1.0, "sub": 0},
    {"id": 4, "name": "regime_4_fneg_angular_patch", "f_sign": -1.0, "sub": 1},
    {"id": 5, "name": "regime_5_fneg_severe_dirloss", "f_sign": -1.0, "sub": 2},
]


def make_grid_basis(N, M):
    x = np.linspace(-1.0, 1.0, N, dtype=np.float64)[:, None]
    phi = (2.0 * np.pi * np.arange(M, dtype=np.float64) / M)[None, :]
    X = np.broadcast_to(x, (N, M))
    PHI = np.broadcast_to(phi, (N, M))
    B_U = np.stack([X, X * X, X * np.cos(PHI), X * np.sin(PHI)], axis=-1)
    Xi = X[1:-1]
    PHIi = PHI[1:-1]
    B_L = np.stack([np.ones_like(Xi), Xi, np.cos(PHIi), np.sin(PHIi)], axis=-1)
    return X, PHI, B_U, B_L


def solve_exact_committor(F, D_rad, D_lat):
    """Solve exact discrete backward Kolmogorov equation on N x M cylindrical grid."""
    N, M = F.shape
    Fs = F - np.mean(F)
    w_rad = D_rad * np.exp(-0.5 * (Fs[:-1, :] + Fs[1:, :]))
    w_lat = D_lat * np.exp(-0.5 * (Fs + np.roll(Fs, -1, axis=1)))

    n_int = (N - 2) * M
    ii_grid, jj_grid = np.meshgrid(np.arange(N - 2), np.arange(M), indexing="ij")
    idx = (ii_grid * M + jj_grid).ravel()

    w_up = w_rad[:-1, :].ravel()
    w_dn = w_rad[1:, :].ravel()
    w_rt = w_lat[1:-1, :].ravel()
    w_lt = np.roll(w_lat[1:-1, :], 1, axis=1).ravel()
    diag = w_up + w_dn + w_rt + w_lt

    mask_up = (ii_grid > 0).ravel()
    mask_dn = (ii_grid < N - 3).ravel()
    mask_b = (ii_grid == N - 3).ravel()

    j_rt = ((jj_grid + 1) % M).ravel()
    j_lt = ((jj_grid - 1) % M).ravel()
    idx_rt = ii_grid.ravel() * M + j_rt
    idx_lt = ii_grid.ravel() * M + j_lt

    rows = np.concatenate([idx, idx[mask_up], idx[mask_dn], idx, idx])
    cols = np.concatenate([idx, idx[mask_up] - M, idx[mask_dn] + M, idx_rt, idx_lt])
    vals = np.concatenate([diag, -w_up[mask_up], -w_dn[mask_dn], -w_rt, -w_lt])
    A = csr_matrix((vals, (rows, cols)), shape=(n_int, n_int))

    rhs = np.zeros(n_int, dtype=np.float64)
    rhs[idx[mask_b]] = w_dn[mask_b]
    p_int = spsolve(A, rhs)

    # Numerical residual sanity check
    res_inf = float(np.max(np.abs(A @ p_int - rhs)))
    if not np.isfinite(res_inf) or res_inf > 1e-10:
        raise RuntimeError(f"Committor linear solve residual too large: {res_inf}")

    p = np.zeros((N, M), dtype=np.float64)
    p[1:-1, :] = p_int.reshape(N - 2, M)
    p[-1, :] = 1.0
    return p


def compute_c_star(p_int, cap):
    """Exact minimum of sum(v_i * (p_i - 0.5)^2) over v >= 0, sum(v) = 1, v_i <= cap_i."""
    d2 = (p_int.ravel() - 0.5) ** 2
    order = np.argsort(d2, kind="mergesort")
    rem = 1.0
    cost = 0.0
    for k in order:
        take = cap[k] if cap[k] < rem else rem
        cost += take * d2[k]
        rem -= take
        if rem <= 1e-15:
            break
    return float(cost)


def generate_cv_3d(rng, N, M, X, PHI, phi0):
    """Generate 77-channel coarse two-helix configuration descriptors on N x M grid."""
    n_res = 37
    r_idx = np.arange(n_res, dtype=np.float64)
    z_local = (r_idx - 18.0) * 0.15
    alpha_bb = r_idx * (2.0 * np.pi / 3.6)
    alpha_sc = alpha_bb + 0.35

    r_bb = np.full(n_res, 0.23, dtype=np.float64)
    r_sc = np.full(n_res, 0.48, dtype=np.float64)
    r_sc[GLY_INDICES] = r_bb[GLY_INDICES]
    alpha_sc[GLY_INDICES] = alpha_bb[GLY_INDICES]

    d_sep = rng.uniform(2.55, 3.05)
    d_dim = rng.uniform(0.78, 1.02)
    d_center = (
        0.5 * (1.0 - X) * d_sep
        + 0.5 * (1.0 + X) * d_dim
        + rng.uniform(-0.08, 0.08) * np.cos(PHI - phi0) * (0.5 + 0.5 * X)
        + rng.uniform(-0.05, 0.05) * np.sin(2.0 * (PHI - phi0)) * (0.5 + 0.5 * X)
    )
    d_center = np.clip(d_center, 0.65, 3.50)

    t1_base = rng.uniform(0.14, 0.34)
    t2_base = rng.uniform(0.14, 0.34)
    theta1 = np.clip(
        t1_base
        + rng.uniform(0.05, 0.22) * (0.5 * (1.0 + X))
        + rng.uniform(-0.08, 0.08) * np.cos(PHI - phi0 + rng.uniform(-0.5, 0.5)),
        0.03,
        0.85,
    )
    theta2 = np.clip(
        t2_base
        + rng.uniform(0.05, 0.22) * (0.5 * (1.0 + X))
        + rng.uniform(-0.08, 0.08) * np.sin(PHI - phi0 + rng.uniform(-0.5, 0.5)),
        0.03,
        0.85,
    )

    psi1 = rng.uniform(0.0, 2.0 * np.pi)
    psi2 = psi1 + np.pi + rng.uniform(-0.5, 0.5)
    phase1 = rng.uniform(0.0, 2.0 * np.pi)
    phase2 = phase1 + (PHI - phi0)

    def helix_coords(cx, theta, psi, phase_grid, rad, ang_off):
        ct = np.cos(theta)[..., None]
        st = np.sin(theta)[..., None]
        cp = np.cos(psi)
        sp = np.sin(psi)
        ang = phase_grid[..., None] + ang_off[None, None, :]
        ca = np.cos(ang)
        sa = np.sin(ang)
        rl = rad[None, None, :]
        zl = z_local[None, None, :]
        px = cx[..., None] + zl * (st * cp) + rl * (ca * (ct * cp) - sa * sp)
        py = zl * (st * sp) + rl * (ca * (ct * sp) + sa * cp)
        pz = zl * ct + rl * (-ca * st)
        return px, py, pz

    p1x, p1y, p1z = helix_coords(-0.5 * d_center, theta1, psi1, np.full((N, M), phase1), r_bb, alpha_bb)
    p2x, p2y, p2z = helix_coords(+0.5 * d_center, theta2, psi2, phase2, r_bb, alpha_bb)
    d_bb = np.sqrt((p1x - p2x) ** 2 + (p1y - p2y) ** 2 + (p1z - p2z) ** 2)

    s1x, s1y, s1z = helix_coords(-0.5 * d_center, theta1, psi1, np.full((N, M), phase1), r_sc, alpha_sc)
    s2x, s2y, s2z = helix_coords(+0.5 * d_center, theta2, psi2, phase2, r_sc, alpha_sc)
    d_sc = np.sqrt((s1x - s2x) ** 2 + (s1y - s2y) ** 2 + (s1z - s2z) ** 2)
    d_sc[..., GLY_INDICES] = d_bb[..., GLY_INDICES]

    def switch(d):
        return 1.0 / (1.0 + (d / 1.7) ** 12)

    cv = np.empty((N, M, 77), dtype=np.float64)
    cv[..., :37] = switch(d_bb)
    cv[..., 37:74] = switch(d_sc)
    cv[..., 74] = switch(d_center)
    cv[..., 75] = theta1
    cv[..., 76] = theta2
    return cv


def generate_window(rng, regime_id, setting_id, N=21, M=20, n_pairs=3200, basis=None):
    """Generate one independent hidden window strictly satisfying all contract bounds."""
    if basis is None:
        X, PHI, B_U, B_L = make_grid_basis(N, M)
    else:
        X, PHI, B_U, B_L = basis

    phi0 = rng.uniform(0.0, 2.0 * np.pi)
    cv = generate_cv_3d(rng, N, M, X, PHI, phi0)

    # Physical settings (0..5):
    # 0: narrow barrier, 1: competing channels, 2: anisotropic diffusion,
    # 3: sparse exposure, 4: off-center shooting, 5: combined multi-stress
    x0 = rng.uniform(-0.22, 0.22)
    w_bar = rng.uniform(0.15, 0.21) if setting_id in (0, 5) else rng.uniform(0.22, 0.36)
    barrier = rng.uniform(2.1, 3.3) if setting_id in (0, 5) else rng.uniform(1.8, 3.0)
    wall = rng.uniform(0.55, 1.25)
    tilt = rng.uniform(-0.80, 0.80)

    if setting_id in (1, 5):
        ang1 = rng.uniform(0.55, 1.15)
        ang2 = rng.uniform(0.75, 1.40)
        phase2 = rng.uniform(-0.45, 0.45)
    else:
        ang1 = rng.uniform(0.40, 1.25)
        ang2 = rng.uniform(0.20, 0.75)
        phase2 = rng.uniform(0.0, 2.0 * np.pi)

    sc_contacts = cv[..., 37:74].mean(axis=-1)
    sc_contacts = (sc_contacts - sc_contacts.mean()) / (sc_contacts.std() + 1e-8)
    tilt_couple = (cv[..., 75] - cv[..., 75].mean()) - (cv[..., 76] - cv[..., 76].mean())

    F = (
        barrier * np.exp(-0.5 * ((X - x0) / w_bar) ** 2)
        + wall * (X ** 2)
        + tilt * X
        + ang1 * np.cos(PHI - phi0) * (0.3 + 0.7 * np.exp(-0.5 * ((X - x0) / 0.55) ** 2))
        + ang2 * np.cos(2.0 * (PHI - phi0) + phase2) * (0.45 + 0.45 * X)
        + rng.uniform(-0.35, 0.35) * sc_contacts
        + rng.uniform(-0.60, 0.60) * tilt_couple
    )

    for _ in range(2):
        bx = rng.uniform(-0.50, 0.50)
        bphi = rng.uniform(0.0, 2.0 * np.pi)
        dphi = np.angle(np.exp(1j * (PHI - bphi)))
        F += rng.uniform(-0.65, 0.65) * np.exp(-0.5 * ((X - bx) / 0.24) ** 2 - 0.5 * (dphi / 0.58) ** 2)
    F -= F.mean()

    X_rad = 0.5 * (X[:-1] + X[1:])
    PHI_rad = PHI[:-1]
    PHI_lat = PHI + np.pi / M
    if setting_id in (2, 5):
        aniso = rng.choice([-1.0, 1.0]) * rng.uniform(0.65, 1.05)
    else:
        aniso = rng.uniform(-0.45, 0.45)

    log_base = np.log(2.1) + rng.uniform(-0.20, 0.20)
    log_Drad = (
        log_base
        + 0.5 * aniso
        + rng.uniform(-0.40, 0.40) * X_rad
        + rng.uniform(0.18, 0.50) * np.cos(PHI_rad - phi0 + rng.uniform(-0.8, 0.8))
    )
    log_Dlat = (
        log_base
        - 0.5 * aniso
        + rng.uniform(-0.40, 0.40) * X
        + rng.uniform(0.18, 0.50) * np.cos(PHI_lat - phi0 + rng.uniform(-0.8, 0.8))
    )
    D_rad = np.exp(log_Drad)
    D_lat = np.exp(log_Dlat)

    p = solve_exact_committor(F, D_rad, D_lat)
    p_int = p[1:-1]
    pi = np.exp(-(F[1:-1] - F[1:-1].min()))
    pi /= pi.sum()
    rho = pi * p_int * (1.0 - p_int)
    rho /= rho.sum()

    spec = REGIME_SPECS[regime_id]
    f_sign = spec["f_sign"]
    sub_reg = spec["sub"]
    if sub_reg == 0:
        a = rng.choice([-1.0, 1.0]) * rng.uniform(0.65, 1.42)
        b = rng.uniform(-1.35, 1.35)
        r_cd = rng.uniform(0.25, 0.95)
        f = f_sign * rng.uniform(0.85, 1.55)
        g = rng.uniform(-1.10, 1.10)
        r_hk = rng.uniform(0.25, 1.00)
        q_base = rng.uniform(0.07, 0.13)
    elif sub_reg == 1:
        a = rng.uniform(-1.10, 1.10)
        b = rng.uniform(-1.10, 1.10)
        r_cd = rng.uniform(0.85, 1.42)
        f = f_sign * rng.uniform(0.75, 1.45)
        g = rng.choice([-1.0, 1.0]) * rng.uniform(0.60, 1.50)
        r_hk = rng.uniform(0.70, 1.50)
        q_base = rng.uniform(0.08, 0.14)
    else:
        a = rng.choice([-1.0, 1.0]) * rng.uniform(0.55, 1.45)
        b = rng.choice([-1.0, 1.0]) * rng.uniform(0.55, 1.45)
        r_cd = rng.uniform(0.60, 1.42)
        f = f_sign * rng.uniform(1.05, 1.72)
        g = rng.uniform(-1.40, 1.40)
        r_hk = rng.uniform(0.50, 1.50)
        q_base = rng.uniform(0.09, 0.15)

    ang_cd = rng.uniform(0.0, 2.0 * np.pi)
    c, d = r_cd * np.cos(ang_cd), r_cd * np.sin(ang_cd)
    ang_hk = rng.uniform(0.0, 2.0 * np.pi)
    h, k = r_hk * np.cos(ang_hk), r_hk * np.sin(ang_hk)

    # Strict contract bound assertions
    assert abs(a) <= 1.5 and abs(b) <= 1.5 and np.hypot(c, d) <= 1.5
    assert abs(f) <= 1.8 and abs(g) <= 1.8 and np.hypot(h, k) <= 1.8

    u_coef = np.array([a, b, c, d], dtype=np.float64)
    l_coef = np.array([f, g, h, k], dtype=np.float64)
    U = np.tensordot(B_U, u_coef, axes=([-1], [0]))
    L = np.tensordot(B_L, l_coef, axes=([-1], [0]))

    Ft = F + U
    rates = np.zeros((N, M, 4), dtype=np.float64)
    rates[1:, :, 0] = D_rad * np.exp(0.5 * (Ft[1:, :] - Ft[:-1, :]))
    rates[:-1, :, 1] = D_rad * np.exp(0.5 * (Ft[:-1, :] - Ft[1:, :]))
    rates[:, :, 2] = np.roll(D_lat, 1, axis=1) * np.exp(0.5 * (Ft - np.roll(Ft, 1, axis=1)))
    rates[:, :, 3] = D_lat * np.exp(0.5 * (Ft - np.roll(Ft, -1, axis=1)))

    exp_mean = 105.0
    exp_bias = np.exp(
        rng.uniform(-0.55, 0.55) * X
        + rng.uniform(-0.45, 0.45) * np.cos(PHI - rng.uniform(0.0, 2.0 * np.pi))
    )
    exposure = exp_mean * exp_bias / exp_bias.mean() * rng.uniform(0.70, 1.30, size=(N, M))
    exposure = np.clip(exposure, 8.0, 200.0)
    sf = 0.09 if setting_id in (3, 5) else 0.025
    zero_mask = rng.random((N, M)) < sf
    exposure[zero_mask] = 0.0

    # Degraded capture probability map <= 0.20, degraded fraction in [0.04, 0.32]
    q_map = np.clip(
        q_base * (1.0 + 0.35 * np.cos(PHI - rng.uniform(0.0, 2.0 * np.pi)) * (0.5 + 0.5 * X)),
        0.01,
        0.20,
    )
    q_map = np.broadcast_to(q_map[..., None], (N, M, 4)).copy()
    if sub_reg == 2:
        dir_mult = rng.uniform(0.72, 1.28, size=4)
        q_map = np.clip(q_map * dir_mult[None, None, :], 0.01, 0.20)
    degraded = rng.random((N, M, 4)) < q_map
    gamma = np.where(degraded, rng.uniform(0.05, 0.30, size=(N, M, 4)), 1.0)

    lam_counts = exposure[..., None] * rates * gamma
    lam_counts[0, :, 0] = 0.0
    lam_counts[-1, :, 1] = 0.0
    counts = rng.poisson(lam_counts).astype(np.int64)

    # Shooting sites & retained pairs
    X_int = X[1:-1]
    PHI_int = PHI[1:-1]
    if setting_id in (4, 5):
        cx = rng.choice([-1.0, 1.0]) * rng.uniform(0.30, 0.58)
        bg = 0.16
    else:
        cx = rng.uniform(-0.35, 0.35)
        bg = 0.26
    cphi = rng.uniform(0.0, 2.0 * np.pi)
    dphi_s = np.angle(np.exp(1j * (PHI_int - cphi)))
    shot_w = bg + (1.0 - bg) * np.exp(-0.5 * ((X_int - cx) / 0.42) ** 2 - 0.35 * (dphi_s ** 2))
    shot_w /= shot_w.sum()

    n_site = rng.multinomial(n_pairs, shot_w.ravel())
    site_ids = np.repeat(np.arange(M, (N - 1) * M, dtype=np.int64), n_site)
    rng.shuffle(site_ids)

    p_flat = p_int.ravel()
    L_flat = L.ravel()
    w0 = (1.0 - p_flat) ** 2
    w1 = 2.0 * np.exp(L_flat) * p_flat * (1.0 - p_flat)
    w2 = p_flat ** 2
    Z = w0 + w1 + w2
    pr0 = w0 / Z
    pr1 = w1 / Z

    int_idx = site_ids - M
    u_rand = rng.random(n_pairs)
    y = np.where(u_rand < pr0[int_idx], 0, np.where(u_rand < pr0[int_idx] + pr1[int_idx], 1, 2))
    ends = np.column_stack([2 - y, y]).astype(np.float64)

    stock = 4.0 + n_site.astype(np.float64)
    cap = 2.5 * stock / stock.sum()
    c_star = compute_c_star(p_int, cap)

    return {
        "cv": cv,
        "exposure": exposure,
        "counts": counts,
        "ids": site_ids,
        "ends": ends,
        "p_int": p_int,
        "pi": pi,
        "rho": rho,
        "cap": cap,
        "c_star": c_star,
        "regime_id": regime_id,
        "setting_id": setting_id,
    }


def generate_full_suite(seed=2026123047, per_regime=144, N=21, M=20, n_pairs=3200):
    """Generate shuffled 6 x per_regime hidden evaluation suite."""
    rng = np.random.default_rng(seed)
    basis = make_grid_basis(N, M)
    total = 6 * per_regime

    cv_all = np.empty((total, N, M, 77), dtype=np.float64)
    exp_all = np.empty((total, N, M), dtype=np.float64)
    cnt_all = np.empty((total, N, M, 4), dtype=np.int64)
    ids_all = np.empty((total, n_pairs), dtype=np.int64)
    ends_all = np.empty((total, n_pairs, 2), dtype=np.float64)

    p_all = np.empty((total, N - 2, M), dtype=np.float64)
    pi_all = np.empty((total, N - 2, M), dtype=np.float64)
    rho_all = np.empty((total, N - 2, M), dtype=np.float64)
    cap_all = np.empty((total, (N - 2) * M), dtype=np.float64)
    cstar_all = np.empty((total,), dtype=np.float64)
    reg_all = np.empty((total,), dtype=np.int64)
    settings = np.empty_like(reg_all)

    order = rng.permutation(total)
    idx = 0
    for reg_id in range(6):
        for k in range(per_regime):
            w = generate_window(rng, reg_id, k % 6, N=N, M=M, n_pairs=n_pairs, basis=basis)
            slot = int(order[idx])
            cv_all[slot] = w["cv"]
            exp_all[slot] = w["exposure"]
            cnt_all[slot] = w["counts"]
            ids_all[slot] = w["ids"]
            ends_all[slot] = w["ends"]
            p_all[slot] = w["p_int"]
            pi_all[slot] = w["pi"]
            rho_all[slot] = w["rho"]
            cap_all[slot] = w["cap"]
            cstar_all[slot] = w["c_star"]
            reg_all[slot] = reg_id
            settings[slot] = w["setting_id"]
            idx += 1

    return {
        "inputs": {
            "cv": cv_all,
            "exposure": exp_all,
            "counts": cnt_all,
            "ids": ids_all,
            "ends": ends_all,
        },
        "truth": {
            "p_int": p_all,
            "pi": pi_all,
            "rho": rho_all,
            "cap": cap_all,
            "c_star": cstar_all,
            "regime_id": reg_all,
            "setting_id": settings,
        },
    }
