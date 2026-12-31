"""Independent synthetic nine-field pelvic IMRT phantom generator."""

import numpy as np
from scipy.ndimage import gaussian_filter
from scipy.optimize import minimize
from scipy.sparse import csr_matrix, diags

PX = 5.0 * (np.arange(32, dtype=np.float64) - 15.5)
PY = 5.0 * (np.arange(32, dtype=np.float64) - 15.5)
PZ = 5.0 * (np.arange(12, dtype=np.float64) - 5.5)
UC = 5.0 * (np.arange(16, dtype=np.float64) - 7.5)
GRID_Y, GRID_X = np.meshgrid(PY, PX, indexing="ij")
GRID_Z3, GRID_Y3, GRID_X3 = np.meshgrid(PZ, PY, PX, indexing="ij")
Z_NORM = (np.arange(12, dtype=np.float64) - 5.5) / 5.5
U_NORM = (np.arange(16, dtype=np.float64) - 7.5) / 7.5
ZN2, UN2 = np.meshgrid(Z_NORM, U_NORM, indexing="ij")

# 12 physical regimes x 12 cases per regime = 144 independent cases.
REGIMES = [
    dict(
        name="R01_standard_pelvis",
        body_rx=(66.0, 73.0),
        body_ry=(50.0, 56.0),
        ptv_shift=4.0,
        concave=False,
        hip_rho=1.65,
        gas=False,
        oar_w=(3.2, 2.2, 1.4),
        beam_w_std=0.16,
        ang_jit=3.0,
        unsorted=False,
        wrap=False,
        mod_amp=0.22,
        gain_std=0.24,
        tilt_std=0.14,
        rel_noise=0.060,
        add_noise=0.012,
        imp_rate=0.012,
        nan_cols=(0, 1),
        nan_pix=0.018,
        valid_frac=0.84,
        dose_corr=0.0082,
        dose_ind=0.0068,
        dose_out_rate=0.009,
    ),
    dict(
        name="R02_offcenter_obese",
        body_rx=(71.0, 76.0),
        body_ry=(55.0, 61.0),
        ptv_shift=9.5,
        concave=False,
        hip_rho=1.75,
        gas=False,
        oar_w=(3.5, 2.5, 1.5),
        beam_w_std=0.18,
        ang_jit=4.0,
        unsorted=False,
        wrap=False,
        mod_amp=0.23,
        gain_std=0.26,
        tilt_std=0.15,
        rel_noise=0.062,
        add_noise=0.013,
        imp_rate=0.014,
        nan_cols=(0, 1),
        nan_pix=0.020,
        valid_frac=0.82,
        dose_corr=0.0086,
        dose_ind=0.0070,
        dose_out_rate=0.011,
    ),
    dict(
        name="R03_concave_rectal",
        body_rx=(65.0, 72.0),
        body_ry=(49.0, 55.0),
        ptv_shift=4.5,
        concave=True,
        hip_rho=1.65,
        gas=False,
        oar_w=(5.5, 2.5, 1.4),
        beam_w_std=0.18,
        ang_jit=3.5,
        unsorted=False,
        wrap=False,
        mod_amp=0.25,
        gain_std=0.25,
        tilt_std=0.15,
        rel_noise=0.062,
        add_noise=0.013,
        imp_rate=0.014,
        nan_cols=(0, 1),
        nan_pix=0.020,
        valid_frac=0.82,
        dose_corr=0.0086,
        dose_ind=0.0070,
        dose_out_rate=0.011,
    ),
    dict(
        name="R04_hip_prosthesis",
        body_rx=(67.0, 74.0),
        body_ry=(50.0, 56.0),
        ptv_shift=4.5,
        concave=False,
        hip_rho=2.45,
        gas=False,
        oar_w=(3.5, 2.2, 4.5),
        beam_w_std=0.22,
        ang_jit=4.0,
        unsorted=False,
        wrap=False,
        mod_amp=0.24,
        gain_std=0.26,
        tilt_std=0.15,
        rel_noise=0.062,
        add_noise=0.013,
        imp_rate=0.014,
        nan_cols=(0, 1),
        nan_pix=0.020,
        valid_frac=0.82,
        dose_corr=0.0086,
        dose_ind=0.0070,
        dose_out_rate=0.011,
    ),
    dict(
        name="R05_rectal_gas",
        body_rx=(65.0, 73.0),
        body_ry=(50.0, 56.0),
        ptv_shift=4.5,
        concave=False,
        hip_rho=1.70,
        gas=True,
        oar_w=(3.8, 2.4, 1.5),
        beam_w_std=0.18,
        ang_jit=4.0,
        unsorted=False,
        wrap=False,
        mod_amp=0.24,
        gain_std=0.25,
        tilt_std=0.15,
        rel_noise=0.062,
        add_noise=0.013,
        imp_rate=0.014,
        nan_cols=(0, 1),
        nan_pix=0.020,
        valid_frac=0.82,
        dose_corr=0.0086,
        dose_ind=0.0070,
        dose_out_rate=0.012,
    ),
    dict(
        name="R06_aggressive_oar",
        body_rx=(66.0, 73.0),
        body_ry=(50.0, 56.0),
        ptv_shift=5.0,
        concave=True,
        hip_rho=1.80,
        gas=False,
        oar_w=(6.5, 4.5, 3.0),
        beam_w_std=0.26,
        ang_jit=4.5,
        unsorted=False,
        wrap=False,
        mod_amp=0.26,
        gain_std=0.26,
        tilt_std=0.16,
        rel_noise=0.062,
        add_noise=0.013,
        imp_rate=0.014,
        nan_cols=(0, 1),
        nan_pix=0.020,
        valid_frac=0.82,
        dose_corr=0.0086,
        dose_ind=0.0070,
        dose_out_rate=0.011,
    ),
    dict(
        name="R07_unsorted_wrapped",
        body_rx=(65.0, 73.0),
        body_ry=(50.0, 56.0),
        ptv_shift=5.5,
        concave=False,
        hip_rho=1.70,
        gas=False,
        oar_w=(3.5, 2.5, 1.6),
        beam_w_std=0.20,
        ang_jit=9.0,
        unsorted=True,
        wrap=True,
        mod_amp=0.25,
        gain_std=0.26,
        tilt_std=0.16,
        rel_noise=0.062,
        add_noise=0.013,
        imp_rate=0.014,
        nan_cols=(0, 1),
        nan_pix=0.020,
        valid_frac=0.82,
        dose_corr=0.0086,
        dose_ind=0.0070,
        dose_out_rate=0.011,
    ),
    dict(
        name="R08_high_modulation",
        body_rx=(66.0, 73.0),
        body_ry=(50.0, 56.0),
        ptv_shift=4.5,
        concave=True,
        hip_rho=1.70,
        gas=False,
        oar_w=(4.5, 3.5, 2.0),
        beam_w_std=0.22,
        ang_jit=4.0,
        unsorted=False,
        wrap=False,
        mod_amp=0.30,
        gain_std=0.26,
        tilt_std=0.16,
        rel_noise=0.063,
        add_noise=0.013,
        imp_rate=0.014,
        nan_cols=(0, 1),
        nan_pix=0.020,
        valid_frac=0.82,
        dose_corr=0.0086,
        dose_ind=0.0070,
        dose_out_rate=0.011,
    ),
    dict(
        name="R09_extreme_gain_tilt",
        body_rx=(66.0, 73.0),
        body_ry=(50.0, 56.0),
        ptv_shift=5.0,
        concave=False,
        hip_rho=1.75,
        gas=False,
        oar_w=(3.5, 2.5, 1.6),
        beam_w_std=0.20,
        ang_jit=5.0,
        unsorted=True,
        wrap=False,
        mod_amp=0.24,
        gain_std=0.38,
        tilt_std=0.26,
        rel_noise=0.064,
        add_noise=0.013,
        imp_rate=0.016,
        nan_cols=(0, 1),
        nan_pix=0.020,
        valid_frac=0.82,
        dose_corr=0.0086,
        dose_ind=0.0070,
        dose_out_rate=0.011,
    ),
    dict(
        name="R10_missing_cols_impulses",
        body_rx=(66.0, 73.0),
        body_ry=(50.0, 56.0),
        ptv_shift=4.5,
        concave=False,
        hip_rho=1.70,
        gas=False,
        oar_w=(3.5, 2.5, 1.5),
        beam_w_std=0.20,
        ang_jit=4.0,
        unsorted=False,
        wrap=False,
        mod_amp=0.24,
        gain_std=0.26,
        tilt_std=0.16,
        rel_noise=0.064,
        add_noise=0.013,
        imp_rate=0.028,
        nan_cols=(1, 2),
        nan_pix=0.036,
        valid_frac=0.82,
        dose_corr=0.0086,
        dose_ind=0.0070,
        dose_out_rate=0.011,
    ),
    dict(
        name="R11_sparse_noisy_dose",
        body_rx=(66.0, 73.0),
        body_ry=(50.0, 56.0),
        ptv_shift=5.0,
        concave=False,
        hip_rho=1.75,
        gas=True,
        oar_w=(3.5, 2.5, 1.6),
        beam_w_std=0.20,
        ang_jit=4.5,
        unsorted=False,
        wrap=False,
        mod_amp=0.24,
        gain_std=0.26,
        tilt_std=0.16,
        rel_noise=0.060,
        add_noise=0.012,
        imp_rate=0.014,
        nan_cols=(0, 1),
        nan_pix=0.020,
        valid_frac=0.73,
        dose_corr=0.0100,
        dose_ind=0.0080,
        dose_out_rate=0.020,
    ),
    dict(
        name="R12_combined_stress",
        body_rx=(68.0, 75.0),
        body_ry=(52.0, 58.0),
        ptv_shift=7.0,
        concave=True,
        hip_rho=2.10,
        gas=True,
        oar_w=(4.5, 3.2, 2.2),
        beam_w_std=0.22,
        ang_jit=7.5,
        unsorted=True,
        wrap=True,
        mod_amp=0.26,
        gain_std=0.30,
        tilt_std=0.20,
        rel_noise=0.064,
        add_noise=0.013,
        imp_rate=0.020,
        nan_cols=(1, 2),
        nan_pix=0.028,
        valid_frac=0.76,
        dose_corr=0.0092,
        dose_ind=0.0076,
        dose_out_rate=0.016,
    ),
]


def _radiological_depth(density: np.ndarray, theta_deg: float) -> np.ndarray:
    rad = np.deg2rad(theta_deg)
    dx, dy = -np.sin(rad), np.cos(rad)
    ds_vox = 0.7
    ds_mm = ds_vox * 5.0
    base_x = np.arange(32, dtype=np.float64)[None, :]
    base_y = np.arange(32, dtype=np.float64)[:, None]
    depth = np.zeros_like(density, dtype=np.float64)
    for k in range(48):
        dist = (k + 0.5) * ds_vox
        sx = base_x - dist * dx
        sy = base_y - dist * dy
        inb = (sx >= 0.0) & (sx <= 31.0) & (sy >= 0.0) & (sy <= 31.0)
        if not inb.any():
            break
        ix = np.clip(np.floor(sx).astype(np.int32), 0, 30)
        iy = np.clip(np.floor(sy).astype(np.int32), 0, 30)
        fx = np.clip(sx - ix, 0.0, 1.0)
        fy = np.clip(sy - iy, 0.0, 1.0)
        val = (
            density[:, iy, ix] * ((1.0 - fy) * (1.0 - fx) * inb)
            + density[:, iy, ix + 1] * ((1.0 - fy) * fx * inb)
            + density[:, iy + 1, ix] * (fy * (1.0 - fx) * inb)
            + density[:, iy + 1, ix + 1] * (fy * fx * inb)
        )
        depth += val * ds_mm
    return depth


def _build_operator_and_projections(
    density: np.ndarray,
    ptv: np.ndarray,
    body: np.ndarray,
    angles: np.ndarray,
    mu_att: float,
    sigma_u0: float = 3.35,
    sigma_z: float = 2.45,
):
    rows_list, cols_list, vals_list = [], [], []
    body_idx = np.flatnonzero(body.ravel())
    bz_all = body_idx // 1024
    rem = body_idx % 1024
    by_all = rem // 32
    bx_all = rem % 32
    px_b, py_b = PX[bx_all], PY[by_all]

    dz = PZ[:, None] - PZ[None, :]
    kz_full = np.exp(-0.5 * (dz / sigma_z) ** 2)
    kz_full[np.abs(dz) > 6.0] = 0.0
    kz_full /= kz_full.sum(axis=0, keepdims=True)

    dens_proj = np.zeros((9, 12, 16), dtype=np.float64)
    ptv_proj = np.zeros((9, 12, 16), dtype=np.float64)
    aperture = np.zeros((9, 12, 16), dtype=np.float64)

    sad = 1000.0
    scale_unit = 0.145  # fixed phantom MU density scale aligned with frozen FieldNet

    for b, deg in enumerate(angles):
        rad = np.deg2rad(deg)
        c, s_sin = np.cos(rad), np.sin(rad)
        lat_all = px_b * c + py_b * s_sin
        t_all = -px_b * s_sin + py_b * c

        rd_all = _radiological_depth(density, float(deg))[bz_all, by_all, bx_all]
        buildup = 1.0 - 0.12 * np.exp(-rd_all / 5.0)
        atten = np.exp(-mu_att * rd_all)
        inv_sq = (sad / (sad + t_all)) ** 2
        depth_fac = scale_unit * buildup * atten * inv_sq

        sig_u = sigma_u0 + 0.006 * rd_all
        du = lat_all[:, None] - UC[None, :]
        ku = np.exp(-0.5 * (du / sig_u[:, None]) ** 2)
        ku[np.abs(du) > 15.0] = 0.0

        for dz_off in (-1, 0, 1):
            zb = bz_all + dz_off
            v_idx = np.flatnonzero((zb >= 0) & (zb < 12))
            if v_idx.size == 0:
                continue
            w_base = depth_fac[v_idx] * kz_full[bz_all[v_idx], zb[v_idx]]
            ku_sub = ku[v_idx]
            nz_r, nz_u = np.nonzero(ku_sub > 1e-4)
            if nz_r.size == 0:
                continue
            rows_list.append(body_idx[v_idx[nz_r]])
            cols_list.append(b * 192 + zb[v_idx[nz_r]] * 16 + nz_u)
            vals_list.append(w_base[nz_r] * ku_sub[nz_r, nz_u])

        lat_grid = GRID_X * c + GRID_Y * s_sin
        proj_w = np.exp(-0.5 * ((lat_grid[:, :, None] - UC[None, None, :]) / 3.0) ** 2)
        denom = np.maximum(proj_w.sum(axis=(0, 1)), 1e-8)
        dens_proj[b] = np.einsum("zyx,yxu->zu", density, proj_w) / denom
        ptv_line = np.einsum("zyx,yxu->zu", ptv.astype(np.float64), proj_w)
        ptv_proj[b] = ptv_line / denom
        ap = np.clip(ptv_line / 1.8, 0.0, 1.0)
        ap = gaussian_filter(ap, sigma=(0.6, 0.7))
        ap = np.clip(ap / max(ap.max(), 1e-8) * 1.15, 0.0, 1.0)
        ap[ap < 0.03] = 0.0
        aperture[b] = ap

    A = csr_matrix(
        (
            np.concatenate(vals_list),
            (np.concatenate(rows_list), np.concatenate(cols_list)),
        ),
        shape=(12288, 1728),
        dtype=np.float64,
    )
    return A, dens_proj, ptv_proj, aperture


def generate_case(regime_idx: int, case_idx: int, predict_fn):
    """Deterministically generate one independent synthetic IMRT case."""
    cfg = REGIMES[regime_idx]
    seed = 7919 * (regime_idx + 1) + 101 * (case_idx + 1) + 202604
    rng = np.random.default_rng(seed)

    rx = rng.uniform(*cfg["body_rx"])
    ry = rng.uniform(*cfg["body_ry"])
    bx0 = rng.uniform(-3.0, 3.0)
    by0 = rng.uniform(-2.0, 2.0)
    body = (((GRID_X3 - bx0) / rx) ** 2 + ((GRID_Y3 - by0) / ry) ** 2) <= 1.0
    density = np.zeros((12, 32, 32), dtype=np.float64)
    density[body] = np.clip(1.0 + rng.normal(0.0, 0.02, size=int(body.sum())), 0.5, 1.5)

    hip_x = rx * 0.63
    hip_l = (
        ((GRID_X3 + hip_x - bx0) / 13.5) ** 2
        + ((GRID_Y3 - by0 - 2.0) / 13.5) ** 2
        + (GRID_Z3 / 22.0) ** 2
    ) <= 1.0
    hip_r = (
        ((GRID_X3 - hip_x - bx0) / 13.5) ** 2
        + ((GRID_Y3 - by0 - 2.0) / 13.5) ** 2
        + (GRID_Z3 / 22.0) ** 2
    ) <= 1.0
    hips = body & (hip_l | hip_r)
    if cfg["hip_rho"] > 2.0 and rng.random() < 0.5:
        density[body & hip_l] = cfg["hip_rho"]
        density[body & hip_r] = 1.65
    else:
        density[hips] = cfg["hip_rho"]

    px0 = rng.uniform(-cfg["ptv_shift"], cfg["ptv_shift"])
    py0 = rng.uniform(-cfg["ptv_shift"] * 0.7, cfg["ptv_shift"] * 0.7)
    pz0 = rng.uniform(-3.0, 3.0)
    prx = rng.uniform(16.0, 21.0)
    pry = rng.uniform(13.5, 17.5)
    prz = rng.uniform(14.0, 18.0)
    ptv = (
        ((GRID_X3 - px0) / prx) ** 2
        + ((GRID_Y3 - py0) / pry) ** 2
        + ((GRID_Z3 - pz0) / prz) ** 2
    ) <= 1.0

    rec_x = px0 + rng.uniform(-3.0, 3.0)
    rec_y = py0 + pry + rng.uniform(2.5, 6.0)
    rectum = (
        ((GRID_X3 - rec_x) / 11.5) ** 2
        + ((GRID_Y3 - rec_y) / 11.0) ** 2
        + (GRID_Z3 / 24.0) ** 2
    ) <= 1.0
    if cfg["concave"]:
        notch = (
            ((GRID_X3 - rec_x) / 12.5) ** 2
            + ((GRID_Y3 - (rec_y - 3.5)) / 10.0) ** 2
            + (GRID_Z3 / 24.0) ** 2
        ) <= 1.0
        ptv = (ptv & (~notch)) | (
            (
                ((GRID_X3 - px0) / (prx * 0.9)) ** 2
                + ((GRID_Y3 - (py0 - 4.0)) / (pry * 0.75)) ** 2
                + ((GRID_Z3 - pz0) / prz) ** 2
            )
            <= 1.0
        )

    bla_x = px0 + rng.uniform(-4.0, 4.0)
    bla_y = py0 - pry - rng.uniform(4.0, 8.0)
    bladder = (
        ((GRID_X3 - bla_x) / 16.5) ** 2
        + ((GRID_Y3 - bla_y) / 12.0) ** 2
        + ((GRID_Z3 - 3.0) / 18.0) ** 2
    ) <= 1.0

    ptv &= body
    rectum &= body & (~ptv)
    bladder &= body & (~ptv)
    hips_o = hips & (~ptv)
    organ = rectum | bladder | hips_o

    if cfg["gas"]:
        gas = (
            ((GRID_X3 - (rec_x + rng.uniform(-4.0, 4.0))) / 9.5) ** 2
            + ((GRID_Y3 - (rec_y + rng.uniform(-3.0, 4.0))) / 8.5) ** 2
            + ((GRID_Z3 - rng.uniform(-8.0, 8.0)) / 12.0) ** 2
        ) <= 1.0
        density[body & gas] = rng.uniform(0.12, 0.28)

    base_offset = rng.uniform(350.0, 365.0) if cfg["wrap"] else rng.uniform(0.0, 40.0)
    angles = (
        base_offset
        + np.arange(9, dtype=np.float64) * 40.0
        + rng.uniform(-cfg["ang_jit"], cfg["ang_jit"], size=9)
    ) % 360.0
    if cfg["unsorted"]:
        angles = angles[rng.permutation(9)]

    mu_att = rng.uniform(0.0122, 0.0138)
    A, dens_proj, ptv_proj, aperture = _build_operator_and_projections(
        density, ptv, body, angles, mu_att=mu_att
    )

    # Physical MLC fluence parameterization: F = aperture * M, where M >= 0 is smooth modulation.
    ap_mask = aperture > 0.0
    active = np.flatnonzero(ap_mask.ravel())
    ap_act = aperture.ravel()[active]
    A_eff = A[:, active] @ diags(ap_act)

    A_ptv = A_eff[np.flatnonzero(ptv.ravel())]
    A_rec = A_eff[np.flatnonzero(rectum.ravel())] if rectum.any() else None
    A_bla = A_eff[np.flatnonzero(bladder.ravel())] if bladder.any() else None
    A_hip = A_eff[np.flatnonzero(hips_o.ravel())] if hips_o.any() else None
    bod_m = body & (~ptv) & (~organ)
    A_bod = A_eff[np.flatnonzero(bod_m.ravel())] if bod_m.any() else None

    beam_w = np.exp(rng.normal(0.0, cfg["beam_w_std"], size=9))
    mod = np.ones((9, 12, 16), dtype=np.float64)
    for b in range(9):
        sm = gaussian_filter(rng.normal(0.0, 1.0, size=(12, 16)), sigma=(1.15, 1.20))
        sm /= max(float(sm.std()), 1e-6)
        c_lobe = rng.normal(0.0, 0.20)
        mod[b] = np.clip(
            1.0 + cfg["mod_amp"] * sm + c_lobe * UN2 * np.sin(0.8 * ZN2 + b),
            0.40,
            1.75,
        )
    m_target = (beam_w[:, None, None] * mod).ravel()[active]
    w_rec, w_bla, w_hip = cfg["oar_w"]

    # Active-neighbor masks for smooth modulation inside open aperture
    z_pair = ap_mask[:, 1:, :] & ap_mask[:, :-1, :]
    u_pair = ap_mask[:, :, 1:] & ap_mask[:, :, :-1]

    def obj(m_vec):
        r_ptv = (A_ptv @ m_vec) - 1.0
        f = 12.0 * float(np.mean(r_ptv ** 2))
        g = (24.0 / r_ptv.size) * (A_ptv.T @ r_ptv)
        for A_o, w_o, thr in (
            (A_rec, w_rec, 0.35),
            (A_bla, w_bla, 0.40),
            (A_hip, w_hip, 0.35),
            (A_bod, 0.7, 0.58),
        ):
            if A_o is not None:
                o = np.maximum((A_o @ m_vec) - thr, 0.0)
                f += w_o * float(np.mean(o ** 2))
                g += (2.0 * w_o / o.size) * (A_o.T @ o)

        Mfull = np.zeros(1728, dtype=np.float64)
        Mfull[active] = m_vec
        M3 = Mfull.reshape(9, 12, 16)
        dz_d = (M3[:, 1:, :] - M3[:, :-1, :]) * z_pair
        du_d = (M3[:, :, 1:] - M3[:, :, :-1]) * u_pair
        lam_s = 0.014
        f += lam_s * float(np.sum(dz_d ** 2) + np.sum(du_d ** 2))
        G3 = np.zeros_like(M3)
        G3[:, 1:, :] += 2.0 * lam_s * dz_d
        G3[:, :-1, :] -= 2.0 * lam_s * dz_d
        G3[:, :, 1:] += 2.0 * lam_s * du_d
        G3[:, :, :-1] -= 2.0 * lam_s * du_d
        g += G3.ravel()[active]

        f += 0.025 * float(np.sum((m_vec - m_target) ** 2))
        g += 0.050 * (m_vec - m_target)
        return f, g

    res = minimize(
        obj,
        np.clip(m_target, 0.2, 2.0),
        jac=True,
        method="L-BFGS-B",
        bounds=[(0.15, 2.1)] * active.size,
        options={"maxiter": 45},
    )
    F = np.zeros(1728, dtype=np.float64)
    F[active] = ap_act * res.x
    F = F.reshape(9, 12, 16)
    T = (A @ F.ravel()).reshape(12, 32, 32)
    F /= float(T[ptv].mean())
    T = (A @ F.ravel()).reshape(12, 32, 32)

    # Incomplete noisy dose prior with local failures and zero-clipping
    valid = rng.random((12, 32, 32)) < cfg["valid_frac"]
    for _ in range(2):
        hz = int(rng.integers(1, 9))
        hy = int(rng.integers(7, 22))
        hx = int(rng.integers(7, 22))
        valid[hz : hz + 2, hy : hy + 4, hx : hx + 4] = False
    if valid[ptv].sum() < 20:
        valid[ptv] = True
    if valid[organ].sum() < 20:
        valid[organ] = True

    corr_noise = gaussian_filter(rng.normal(0.0, 1.0, size=(12, 32, 32)), sigma=0.75)
    corr_noise *= cfg["dose_corr"] / max(float(corr_noise.std()), 1e-6)
    dose = T + corr_noise + rng.normal(0.0, cfg["dose_ind"], size=(12, 32, 32))
    out_mask = valid & (rng.random((12, 32, 32)) < cfg["dose_out_rate"])
    if out_mask.any():
        n_out = int(out_mask.sum())
        dose[out_mask] += rng.choice([-1.0, 1.0], size=n_out) * rng.uniform(
            0.10, 0.30, size=n_out
        )
    dose = np.maximum(dose, 0.0)
    dose[~valid] = 0.0

    # Ray-mean beam projection of sampled dose for frozen FieldNet predictor
    dose_proj = np.zeros((9, 12, 16), dtype=np.float64)
    for b, deg in enumerate(angles):
        rad = np.deg2rad(deg)
        c, s_sin = np.cos(rad), np.sin(rad)
        lat_grid = GRID_X * c + GRID_Y * s_sin
        proj_w = np.exp(-0.5 * ((lat_grid[:, :, None] - UC[None, None, :]) / 3.0) ** 2)
        denom = np.maximum(proj_w.sum(axis=(0, 1)), 1e-8)
        dose_proj[b] = np.einsum("zyx,yxu->zu", dose, proj_w) / denom
    anatomy = np.stack([dens_proj, ptv_proj, dose_proj], axis=1)
    nominal = np.asarray(predict_fn(anatomy, angles), dtype=np.float64)

    # Corrupted drafts: bijective permutation, lateral flips, planar log-gain, noise, impulses, clip, NaNs
    perm = rng.permutation(9)
    flips = rng.random(9) < 0.5
    drafts = np.zeros((9, 12, 16), dtype=np.float64)
    for k in range(9):
        fb = F[perm[k]].copy()
        if flips[k]:
            fb = fb[:, ::-1]
        c0 = float(np.clip(rng.normal(0.0, cfg["gain_std"]), -0.55, 0.55))
        cz = float(np.clip(rng.normal(0.0, cfg["tilt_std"]), -0.35, 0.35))
        cu = float(np.clip(rng.normal(0.0, cfg["tilt_std"]), -0.35, 0.35))
        y = fb * np.exp(c0 + cz * ZN2 + cu * UN2)
        y = y * (1.0 + rng.normal(0.0, cfg["rel_noise"], size=(12, 16))) + rng.normal(
            0.0, cfg["add_noise"], size=(12, 16)
        )
        imp = rng.random((12, 16)) < cfg["imp_rate"]
        if imp.any():
            n_imp = int(imp.sum())
            y[imp] += rng.choice([-1.0, 1.0], size=n_imp) * rng.uniform(
                0.45, 1.60, size=n_imp
            )
        y = np.maximum(y, 0.0)
        lo_c, hi_c = cfg["nan_cols"]
        n_cols = int(rng.integers(lo_c, hi_c + 1))
        if n_cols > 0:
            y[:, rng.choice(16, size=n_cols, replace=False)] = np.nan
        y[rng.random((12, 16)) < cfg["nan_pix"]] = np.nan
        drafts[k] = y

    inputs = dict(
        A=A,
        dose=dose,
        valid=valid.astype(bool),
        ptv=ptv.astype(bool),
        organ=organ.astype(bool),
        angles=angles.astype(np.float64),
        nominal=nominal.astype(np.float64),
        drafts=drafts.astype(np.float64),
        aperture=aperture.astype(np.float64),
    )
    truth = dict(F=F.astype(np.float64), T=T.astype(np.float64))
    return inputs, truth
