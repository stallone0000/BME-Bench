"""Deterministic hidden workload generator and exact ground-truth solver."""
import numpy as np
from scipy.sparse import csc_matrix
from scipy.sparse.linalg import spsolve

N_RES = 37
RES_Z = (np.arange(N_RES, dtype=np.float64) - 18.0) * 0.15
RES_ANG = np.arange(N_RES, dtype=np.float64) * np.deg2rad(100.0)
GLY_MASK = np.zeros(N_RES, dtype=bool)
GLY_MASK[[4, 8, 17, 21]] = True

PHYS_NAMES = (
    "narrow_barrier",
    "competing_channels",
    "anisotropic_diffusion",
    "sparse_exposure",
    "off_center_shooting",
    "combined_stress",
)
ACQ_NAMES = (
    "acq_pos_linear",
    "acq_pos_angular",
    "acq_pos_heavy_loss",
    "acq_neg_linear",
    "acq_neg_angular",
    "acq_neg_heavy_loss",
)


def _grid_cache(n, m):
    ig, jg = np.meshgrid(np.arange(n), np.arange(m), indexing="ij")
    x_full = 2.0 * ig / (n - 1.0) - 1.0
    phi_full = 2.0 * np.pi * jg / m
    ii, jj = np.meshgrid(np.arange(n - 2), np.arange(m), indexing="ij")
    idx = (ii * m + jj).ravel()
    return {
        "ig": ig,
        "jg": jg,
        "x_full": x_full,
        "phi_full": phi_full,
        "x_int": x_full[1:-1],
        "phi_int": phi_full[1:-1],
        "idx": idx,
        "mask_up": (ii > 0).ravel(),
        "mask_dn": (ii < n - 3).ravel(),
        "mask_b": (ii == n - 3).ravel(),
        "idx_lt": (ii * m + ((jj - 1) % m)).ravel(),
        "idx_rt": (ii * m + ((jj + 1) % m)).ravel(),
    }


def solve_exact_process(F, Dr, Dc, g=None):
    """Solve exact released committor p and interior equilibrium pi in float64."""
    n, m = F.shape
    if g is None:
        g = _grid_cache(n, m)
    n_int = (n - 2) * m
    Gr = Dr * np.exp(-0.5 * (F[:-1] + F[1:]))
    Gc = Dc * np.exp(-0.5 * (F + np.roll(F, -1, axis=1)))
    g_up = Gr[:-1, :].ravel()
    g_dn = Gr[1:, :].ravel()
    g_lt = np.roll(Gc[1:-1, :], 1, axis=1).ravel()
    g_rt = Gc[1:-1, :].ravel()
    diag = g_up + g_dn + g_lt + g_rt

    idx = g["idx"]
    mu = g["mask_up"]
    md = g["mask_dn"]
    r = np.concatenate([idx, idx[mu], idx[md], idx, idx])
    c = np.concatenate([idx, idx[mu] - m, idx[md] + m, g["idx_lt"], g["idx_rt"]])
    v = np.concatenate([diag, -g_up[mu], -g_dn[md], -g_lt, -g_rt])
    A = csc_matrix((v, (r, c)), shape=(n_int, n_int))
    rhs = np.zeros(n_int, dtype=np.float64)
    rhs[idx[g["mask_b"]]] = g_dn[g["mask_b"]]
    p = spsolve(A, rhs).reshape(n - 2, m)
    p = np.clip(p, 1e-15, 1.0 - 1e-15)

    lp = -F[1:-1]
    lp = lp - lp.max()
    pi = np.exp(lp)
    pi /= pi.sum()
    return p, pi


def make_helix_cv(rng, n, m, phi0, competing=False):
    """Generate two-helix coarse configuration descriptors (n, m, 77) float64."""
    ig, jg = np.meshgrid(np.arange(n), np.arange(m), indexing="ij")
    s = ig / (n - 1.0)
    phi = 2.0 * np.pi * jg / m - phi0

    dc = rng.uniform(2.60, 2.95) * (1.0 - s) + rng.uniform(0.82, 1.02) * s
    dc += rng.uniform(0.03, 0.08) * np.cos(phi + rng.uniform(0.0, 2.0 * np.pi)) * (1.0 - 0.5 * s)
    if competing:
        dc += rng.uniform(0.04, 0.09) * np.cos(2.0 * phi + rng.uniform(0.0, np.pi))
    dc = np.clip(dc, 0.65, 3.40)

    t1 = np.clip(
        rng.uniform(0.18, 0.34)
        + rng.uniform(-0.08, 0.12) * s
        + rng.uniform(0.03, 0.07) * np.cos(phi + rng.uniform(0.0, 2.0 * np.pi)),
        0.06,
        0.68,
    )
    t2 = np.clip(
        rng.uniform(0.18, 0.34)
        + rng.uniform(-0.08, 0.12) * s
        + rng.uniform(0.03, 0.07) * np.sin(phi + rng.uniform(0.0, 2.0 * np.pi)),
        0.06,
        0.68,
    )

    az1 = rng.uniform(0.0, 2.0 * np.pi) + 0.30 * np.sin(phi)
    az2 = az1 + np.pi + rng.uniform(-0.50, 0.50) + 0.25 * np.cos(phi)
    u1 = np.stack([np.sin(t1) * np.cos(az1), np.sin(t1) * np.sin(az1), np.cos(t1)], axis=-1)
    u2 = np.stack([np.sin(t2) * np.cos(az2), np.sin(t2) * np.sin(az2), np.cos(t2)], axis=-1)

    z_ref = np.array([0.0, 0.0, 1.0])
    e1a = np.cross(u1, z_ref)
    e1a /= np.maximum(np.linalg.norm(e1a, axis=-1, keepdims=True), 1e-8)
    e1b = np.cross(u1, e1a)
    e2a = np.cross(u2, z_ref)
    e2a /= np.maximum(np.linalg.norm(e2a, axis=-1, keepdims=True), 1e-8)
    e2b = np.cross(u2, e2a)

    c1 = np.zeros((n, m, 3), dtype=np.float64)
    c1[..., 0] = -0.5 * dc
    c2 = np.zeros((n, m, 3), dtype=np.float64)
    c2[..., 0] = +0.5 * dc

    spin1 = 0.5 * phi + rng.uniform(0.0, 2.0 * np.pi)
    spin2 = -0.5 * phi + rng.uniform(0.0, 2.0 * np.pi)
    sc_off = rng.uniform(0.40, 0.54, size=N_RES)
    sc_off[GLY_MASK] = 0.23

    ang1 = spin1[..., None] + RES_ANG[None, None, :]
    ang2 = spin2[..., None] + RES_ANG[None, None, :]
    rad1 = np.cos(ang1)[..., None] * e1a[:, :, None, :] + np.sin(ang1)[..., None] * e1b[:, :, None, :]
    rad2 = np.cos(ang2)[..., None] * e2a[:, :, None, :] + np.sin(ang2)[..., None] * e2b[:, :, None, :]
    ax1 = RES_Z[None, None, :, None] * u1[:, :, None, :]
    ax2 = RES_Z[None, None, :, None] * u2[:, :, None, :]

    d_bb = np.linalg.norm((c1[:, :, None, :] + ax1 + 0.23 * rad1) - (c2[:, :, None, :] + ax2 + 0.23 * rad2), axis=-1)
    d_sc = np.linalg.norm(
        (c1[:, :, None, :] + ax1 + sc_off[None, None, :, None] * rad1)
        - (c2[:, :, None, :] + ax2 + sc_off[None, None, :, None] * rad2),
        axis=-1,
    )

    cv = np.empty((n, m, 77), dtype=np.float64)
    cv[..., :37] = 1.0 / (1.0 + (d_bb / 1.7) ** 12)
    cv[..., 37:74] = 1.0 / (1.0 + (d_sc / 1.7) ** 12)
    cv[..., 74] = 1.0 / (1.0 + (dc / 1.7) ** 12)
    cv[..., 75] = t1
    cv[..., 76] = t2
    return cv


def compute_budget_and_cstar(p_true, ids, n, m):
    """Exact per-site restart stock cap and greedy optimal C* (no tolerance)."""
    n_int = (n - 2) * m
    site_int = ids - m
    stock = 4.0 + np.bincount(site_int, minlength=n_int).astype(np.float64)
    cap = 2.5 * stock / stock.sum()
    c = ((p_true - 0.5) ** 2).ravel()
    order = np.argsort(c, kind="mergesort")
    vstar = np.zeros(n_int, dtype=np.float64)
    rem = 1.0
    for idx in order:
        take = cap[idx] if cap[idx] < rem else rem
        vstar[idx] = take
        rem -= take
        if rem <= 0.0:
            break
    cstar = float(np.dot(vstar, c))
    return cap, cstar


def generate_single_window(rng, n, m, n_pairs, phys_id, acq_id, g=None, extreme_probe=False):
    """Generate one window strictly complying with all contract specifications."""
    if g is None:
        g = _grid_cache(n, m)
    x_full = g["x_full"]
    phi_full = g["phi_full"]
    x_int = g["x_int"]
    phi_int = g["phi_int"]
    n_int = (n - 2) * m

    phys = PHYS_NAMES[phys_id]
    narrow = phys in ("narrow_barrier", "combined_stress")
    competing = phys in ("competing_channels", "combined_stress")
    aniso = phys in ("anisotropic_diffusion", "combined_stress")
    sparse = phys in ("sparse_exposure", "combined_stress")
    offcenter = phys in ("off_center_shooting", "combined_stress")
    comb = phys == "combined_stress"

    phi0 = rng.uniform(0.0, 2.0 * np.pi)
    ph = phi_full - phi0
    cv = make_helix_cv(rng, n, m, phi0, competing=competing)

    # Free energy F in thermal units
    w_b = rng.uniform(0.20, 0.26) if narrow else rng.uniform(0.36, 0.50)
    h_b = rng.uniform(1.50, 1.98) if narrow else rng.uniform(1.20, 1.75)
    x0 = rng.uniform(-0.15, 0.15)
    F = h_b * np.exp(-0.5 * ((x_full - x0) / w_b) ** 2)
    F += rng.uniform(-0.45, 0.45) * x_full + rng.uniform(-0.20, 0.20) * (x_full ** 2)
    sc_pack = cv[..., 37:74].mean(axis=-1)
    tilt_e = cv[..., 75] ** 2 + cv[..., 76] ** 2
    F += rng.uniform(-0.55, -0.15) * sc_pack + rng.uniform(0.20, 0.65) * tilt_e

    if competing:
        psi2 = rng.uniform(0.0, np.pi)
        F += rng.uniform(0.15, 0.40) * np.cos(ph)
        F += rng.uniform(0.85, 1.25) * np.cos(2.0 * (ph - psi2)) * (0.45 + 0.55 * np.exp(-(x_full ** 2) / 0.5))
        F += rng.uniform(0.30, 0.60) * np.sin(2.0 * (ph - psi2)) * x_full * np.exp(-(x_full ** 2) / 0.45)
    else:
        F += rng.uniform(0.45, 0.85) * np.cos(ph)
        F += rng.uniform(-0.25, 0.25) * np.cos(2.0 * ph + rng.uniform(0.0, np.pi))

    for _ in range(2):
        xc = rng.uniform(-0.55, 0.55)
        pc = rng.uniform(0.0, 2.0 * np.pi)
        amp = rng.uniform(-0.35, 0.35)
        dphi = np.angle(np.exp(1j * (phi_full - pc)))
        F += amp * np.exp(-0.5 * ((x_full - xc) / 0.28) ** 2 - 0.5 * (dphi / 0.65) ** 2)
    F -= F.mean()

    # Positive symmetric edge mobilities in inverse ns
    Dr_base = rng.uniform(16.0, 24.0)
    dc_ratio = rng.uniform(0.16, 0.28)
    xr = 0.5 * (x_full[:-1] + x_full[1:])
    pr = ph[:-1]
    pc = 0.5 * (ph + np.roll(ph, -1, axis=1))
    logDr = np.log(Dr_base) + rng.uniform(-0.25, 0.25) * xr + rng.uniform(-0.18, 0.18) * np.cos(pr + rng.uniform(0.0, 2.0 * np.pi))
    logDc = np.log(Dr_base * dc_ratio) + rng.uniform(-0.25, 0.25) * x_full + rng.uniform(-0.18, 0.18) * np.cos(pc + rng.uniform(0.0, 2.0 * np.pi))
    if aniso:
        shift = rng.choice([-1.0, 1.0]) * rng.uniform(0.45, 0.75)
        logDr += 0.30 * shift + rng.uniform(-0.32, 0.32) * np.sin(2.0 * pr) + rng.uniform(-0.25, 0.25) * xr * np.cos(pr)
        logDc -= 0.50 * shift + rng.uniform(-0.32, 0.32) * np.cos(2.0 * pc) + rng.uniform(-0.25, 0.25) * x_full * np.sin(pc)
    Dr = np.exp(logDr)
    Dc = np.exp(logDc)

    p_true, pi_true = solve_exact_process(F, Dr, Dc, g=g)

    # Acquisition protocol parameters (3 with f > 0, 3 with f < 0)
    acq_sign = 1.0 if acq_id < 3 else -1.0
    sub = acq_id % 3
    if extreme_probe:
        a, b = 1.5, -1.5
        r_cd = 1.5
        f = -1.8
        g_l = 1.8
        r_hk = 1.8
        loss_p = np.full((n, m), 0.20, dtype=np.float64)
        gam_lo, gam_hi = 0.04, 0.08
    elif sub == 0:
        a = rng.choice([-1.0, 1.0]) * rng.uniform(0.75, 1.42)
        b = rng.choice([-1.0, 1.0]) * rng.uniform(0.55, 1.38)
        r_cd = rng.uniform(0.30, 0.90)
        f = acq_sign * rng.uniform(0.45, 1.05)
        g_l = rng.uniform(-0.95, 0.95)
        r_hk = rng.uniform(0.25, 0.85)
        loss_p = np.clip(0.06 + 0.08 * (0.5 + 0.5 * x_full * rng.choice([-1.0, 1.0])), 0.0, 0.20)
        gam_lo, gam_hi = 0.05, 0.31
    elif sub == 1:
        a = rng.uniform(-1.05, 1.05)
        b = rng.uniform(-1.05, 1.05)
        r_cd = rng.uniform(0.85, 1.44)
        f = acq_sign * rng.uniform(0.50, 1.15)
        g_l = rng.uniform(-0.90, 0.90)
        r_hk = rng.uniform(0.85, 1.45)
        loss_p = np.clip(0.04 + 0.13 * (0.5 + 0.5 * np.cos(phi_full - rng.uniform(0.0, 2.0 * np.pi))), 0.0, 0.20)
        gam_lo, gam_hi = 0.04, 0.30
    else:
        a = rng.uniform(-1.35, 1.35)
        b = rng.uniform(-1.35, 1.35)
        r_cd = rng.uniform(0.45, 1.35)
        f = acq_sign * rng.uniform(0.40, 1.00)
        g_l = rng.choice([-1.0, 1.0]) * rng.uniform(0.60, 1.25)
        r_hk = rng.uniform(0.35, 1.10)
        loss_p = np.clip(0.09 + 0.08 * (0.5 + 0.5 * np.sin(phi_full + rng.uniform(0.0, 2.0 * np.pi))), 0.0, 0.20)
        gam_lo, gam_hi = 0.04, 0.26

    ang_cd = rng.uniform(0.0, 2.0 * np.pi)
    c_u, d_u = r_cd * np.cos(ang_cd), r_cd * np.sin(ang_cd)
    ang_hk = rng.uniform(0.0, 2.0 * np.pi)
    h_l, k_l = r_hk * np.cos(ang_hk), r_hk * np.sin(ang_hk)
    U = x_full * (a + b * x_full + c_u * np.cos(phi_full) + d_u * np.sin(phi_full))
    L_int = f + g_l * x_int + h_l * np.cos(phi_int) + k_l * np.sin(phi_int)

    # Exposure schedule in [0, 200] ns
    exp_bias = np.exp(
        rng.uniform(-0.32, 0.32) * x_full
        + rng.uniform(-0.25, 0.25) * np.cos(phi_full + rng.uniform(0.0, 2.0 * np.pi))
    )
    exposure = rng.uniform(110.0, 138.0) * exp_bias * rng.uniform(0.80, 1.20, size=(n, m))
    if extreme_probe:
        exposure[0, 0] = 0.0
        exposure[-1, m // 2] = 0.0
        exposure[n // 2, 1] = 0.0
        exposure[n // 2, m - 2] = 0.0
    elif sparse:
        cand_z = ((g["ig"] + g["jg"]) % 2) == int(rng.integers(0, 2))
        u_sp = rng.random((n, m))
        z_prob = 0.07 if comb else 0.10
        exposure[cand_z & (u_sp < z_prob)] = 0.0
        exposure[(exposure > 0.0) & (u_sp < 0.26)] *= 0.20
    exposure = np.clip(exposure, 0.0, 200.0).astype(np.float64)

    # Short-run Poisson jump counts
    F_short = F + U
    rates = np.zeros((n, m, 4), dtype=np.float64)
    rates[1:, :, 0] = Dr * np.exp(0.5 * (F_short[1:] - F_short[:-1]))
    rates[:-1, :, 1] = Dr * np.exp(0.5 * (F_short[:-1] - F_short[1:]))
    rates[:, :, 2] = np.roll(Dc, 1, axis=1) * np.exp(0.5 * (F_short - np.roll(F_short, 1, axis=1)))
    rates[:, :, 3] = Dc * np.exp(0.5 * (F_short - np.roll(F_short, -1, axis=1)))

    degraded = rng.random((n, m, 4)) < loss_p[:, :, None]
    gamma = np.ones((n, m, 4), dtype=np.float64)
    if degraded.any():
        gamma[degraded] = rng.uniform(gam_lo, gam_hi, size=int(degraded.sum()))
    counts = rng.poisson(exposure[:, :, None] * rates * gamma).astype(np.int64)
    counts[0, :, 0] = 0
    counts[-1, :, 1] = 0

    # Long-run first-passage pairs under released dynamics with archive bias L
    base_q = 0.14 + (p_true * (1.0 - p_true)) ** 0.55
    if offcenter:
        xs = rng.choice([-1.0, 1.0]) * rng.uniform(0.35, 0.55)
        ps_ang = rng.uniform(0.0, 2.0 * np.pi)
        q_site = base_q * (0.35 + np.exp(-0.5 * ((x_int - xs) / 0.45) ** 2 + 0.45 * np.cos(phi_int - ps_ang)))
    else:
        q_site = base_q * (0.78 + 0.28 * np.cos(phi_int + rng.uniform(0.0, 2.0 * np.pi)))
    q_site = q_site.ravel()
    q_site /= q_site.sum()

    site_idx = rng.choice(n_int, size=n_pairs, p=q_site).astype(np.int64)
    p_s = p_true.ravel()[site_idx]
    L_s = L_int.ravel()[site_idx]
    w0 = (1.0 - p_s) ** 2
    w1 = 2.0 * np.exp(L_s) * p_s * (1.0 - p_s)
    w2 = p_s ** 2
    Z = w0 + w1 + w2
    u_r = rng.random(n_pairs)
    nB = np.where(u_r < w0 / Z, 0, np.where(u_r < (w0 + w1) / Z, 1, 2))
    ends = np.column_stack([2 - nB, nB]).astype(np.float64)
    ids = site_idx + m

    # Contract invariant checks
    assert abs(a) <= 1.5 + 1e-12 and abs(b) <= 1.5 + 1e-12 and np.hypot(c_u, d_u) <= 1.5 + 1e-12
    assert abs(f) <= 1.8 + 1e-12 and abs(g_l) <= 1.8 + 1e-12 and np.hypot(h_l, k_l) <= 1.8 + 1e-12
    assert np.all(loss_p <= 0.20 + 1e-12)
    assert np.all((gamma == 1.0) | ((gamma >= 0.04) & (gamma <= 0.32)))
    assert np.all((exposure >= 0.0) & (exposure <= 200.0))
    assert np.all(counts[0, :, 0] == 0) and np.all(counts[-1, :, 1] == 0)
    assert np.all(counts[exposure == 0.0] == 0)
    assert np.all((ids >= m) & (ids < (n - 1) * m))
    assert np.allclose(ends.sum(axis=1), 2.0)

    cap, cstar = compute_budget_and_cstar(p_true, ids, n, m)
    rho_true = (pi_true * p_true * (1.0 - p_true)).ravel()
    rho_true /= rho_true.sum()

    return {
        "cv": cv,
        "exposure": exposure,
        "counts": counts,
        "ids": ids,
        "ends": ends,
        "p_true": p_true,
        "pi_true": pi_true,
        "rho_true": rho_true,
        "cap": cap,
        "cstar": cstar,
        "phys_id": phys_id,
        "acq_id": acq_id,
    }


def generate_benchmark_batch(seed=2026123105):
    """Generate the full 864-window hidden benchmark (6 acq x 6 phys x 24, shuffled)."""
    n, m, n_pairs = 21, 20, 3200
    n_win = 6 * 6 * 24
    rng = np.random.default_rng(seed)
    g = _grid_cache(n, m)

    # Construct balanced 6x6x24 cells and apply a hidden deterministic permutation
    cells = [(a, p) for a in range(6) for p in range(6) for _ in range(24)]
    perm = rng.permutation(n_win)

    cv_all = np.empty((n_win, n, m, 77), dtype=np.float64)
    exp_all = np.empty((n_win, n, m), dtype=np.float64)
    cnt_all = np.empty((n_win, n, m, 4), dtype=np.int64)
    ids_all = np.empty((n_win, n_pairs), dtype=np.int64)
    ends_all = np.empty((n_win, n_pairs, 2), dtype=np.float64)

    p_true = np.empty((n_win, n - 2, m), dtype=np.float64)
    pi_true = np.empty((n_win, n - 2, m), dtype=np.float64)
    rho_true = np.empty((n_win, (n - 2) * m), dtype=np.float64)
    cap_all = np.empty((n_win, (n - 2) * m), dtype=np.float64)
    cstar_all = np.empty(n_win, dtype=np.float64)
    acq_ids = np.empty(n_win, dtype=np.int64)
    phys_ids = np.empty(n_win, dtype=np.int64)

    for out_idx, cell_idx in enumerate(perm):
        acq_id, phys_id = cells[int(cell_idx)]
        w = generate_single_window(rng, n, m, n_pairs, phys_id, acq_id, g=g)
        cv_all[out_idx] = w["cv"]
        exp_all[out_idx] = w["exposure"]
        cnt_all[out_idx] = w["counts"]
        ids_all[out_idx] = w["ids"]
        ends_all[out_idx] = w["ends"]
        p_true[out_idx] = w["p_true"]
        pi_true[out_idx] = w["pi_true"]
        rho_true[out_idx] = w["rho_true"]
        cap_all[out_idx] = w["cap"]
        cstar_all[out_idx] = w["cstar"]
        acq_ids[out_idx] = acq_id
        phys_ids[out_idx] = phys_id

    obs = {
        "cv": cv_all,
        "exposure": exp_all,
        "counts": cnt_all,
        "ids": ids_all,
        "ends": ends_all,
    }
    truth = {
        "p_true": p_true,
        "pi_true": pi_true,
        "rho_true": rho_true,
        "cap": cap_all,
        "cstar": cstar_all,
        "acq_ids": acq_ids,
        "phys_ids": phys_ids,
    }
    return obs, truth


def generate_probe_windows(seed=2026123199):
    """Generate hidden interface probe windows (N=9,M=8,48 pairs + general + edge case)."""
    rng = np.random.default_rng(seed)
    w_a = generate_single_window(rng, 9, 8, 48, phys_id=5, acq_id=0)
    w_b = generate_single_window(rng, 9, 8, 48, phys_id=2, acq_id=4)
    w_gen = generate_single_window(rng, 11, 12, 80, phys_id=1, acq_id=3)
    w_ext = generate_single_window(rng, 9, 8, 48, phys_id=3, acq_id=5, extreme_probe=True)
    return {"win_a": w_a, "win_b": w_b, "win_gen": w_gen, "win_ext": w_ext}
