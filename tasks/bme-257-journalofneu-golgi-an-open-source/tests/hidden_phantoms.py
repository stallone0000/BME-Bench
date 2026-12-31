"""Independent 12-regime hidden peripheral nerve cuff phantom generator and reference scorer."""
from __future__ import annotations

import numpy as np
from scipy.ndimage import gaussian_filter1d

AMPLITUDES = np.geomspace(0.025, 6.4, 17)

LIMITS = {
    "drive_pooled": 0.00364,
    "drive_worst": 0.004335,
    "threshold_pooled": 0.01118,
    "threshold_worst": 0.01345,
    "miss_pooled": 0.00194,
    "miss_worst": 0.00216,
    "false_pooled": 0.00120,
    "false_worst": 0.00182,
    "curve_pooled": 0.01125,
    "curve_worst": 0.01310,
}

REGIMES = [
    dict(
        name="nominal_balanced",
        cuff_r=1.45, dz=2.0, bank_disp=1.0, mix_alpha=1.2, mix_corner_prob=0.0,
        gain_sigma=0.25, sweep_sigma=0.22, sweep_df=10.0,
        noise_sigma=0.034, out_rate=0.07, out_dir_bias=0.90, out_lo=0.35, out_hi=0.85,
        miss_rate=0.08, gap_rate=0.02, width_mode="full",
        curve_amp=0.14, interleave=0.30, diam_spread=1.0, rho_ind_sigma=0.20, tau_ind_sigma=0.25,
    ),
    dict(
        name="large_displacement_mix",
        cuff_r=1.50, dz=2.1, bank_disp=1.30, mix_alpha=0.60, mix_corner_prob=0.35,
        gain_sigma=0.30, sweep_sigma=0.24, sweep_df=8.0,
        noise_sigma=0.036, out_rate=0.08, out_dir_bias=0.90, out_lo=0.35, out_hi=0.90,
        miss_rate=0.09, gap_rate=0.03, width_mode="full",
        curve_amp=0.18, interleave=0.35, diam_spread=1.0, rho_ind_sigma=0.22, tau_ind_sigma=0.26,
    ),
    dict(
        name="extreme_contact_coupling",
        cuff_r=1.40, dz=1.9, bank_disp=1.05, mix_alpha=1.0, mix_corner_prob=0.15,
        gain_sigma=0.52, sweep_sigma=0.24, sweep_df=8.0,
        noise_sigma=0.036, out_rate=0.08, out_dir_bias=0.90, out_lo=0.35, out_hi=0.90,
        miss_rate=0.09, gap_rate=0.03, width_mode="full",
        curve_amp=0.16, interleave=0.35, diam_spread=1.0, rho_ind_sigma=0.22, tau_ind_sigma=0.26,
    ),
    dict(
        name="heavy_sweep_offsets",
        cuff_r=1.48, dz=2.0, bank_disp=1.10, mix_alpha=0.9, mix_corner_prob=0.10,
        gain_sigma=0.32, sweep_sigma=0.40, sweep_df=3.5,
        noise_sigma=0.037, out_rate=0.09, out_dir_bias=0.92, out_lo=0.35, out_hi=0.95,
        miss_rate=0.10, gap_rate=0.04, width_mode="full",
        curve_amp=0.16, interleave=0.35, diam_spread=1.0, rho_ind_sigma=0.22, tau_ind_sigma=0.26,
    ),
    dict(
        name="high_directional_spike_errors",
        cuff_r=1.45, dz=2.0, bank_disp=1.05, mix_alpha=1.0, mix_corner_prob=0.10,
        gain_sigma=0.30, sweep_sigma=0.25, sweep_df=6.0,
        noise_sigma=0.036, out_rate=0.16, out_dir_bias=0.97, out_lo=0.32, out_hi=1.05,
        miss_rate=0.09, gap_rate=0.03, width_mode="full",
        curve_amp=0.16, interleave=0.35, diam_spread=1.0, rho_ind_sigma=0.22, tau_ind_sigma=0.26,
    ),
    dict(
        name="asymmetric_crosstalk_bursts",
        cuff_r=1.42, dz=1.95, bank_disp=1.10, mix_alpha=0.85, mix_corner_prob=0.15,
        gain_sigma=0.32, sweep_sigma=0.26, sweep_df=5.0,
        noise_sigma=0.036, out_rate=0.15, out_dir_bias=0.98, out_lo=0.30, out_hi=0.95,
        miss_rate=0.09, gap_rate=0.04, width_mode="full",
        curve_amp=0.18, interleave=0.45, diam_spread=1.0, rho_ind_sigma=0.22, tau_ind_sigma=0.28,
        burst_crosstalk=True,
    ),
    dict(
        name="heavy_missing_and_epoch_gaps",
        cuff_r=1.48, dz=2.05, bank_disp=1.05, mix_alpha=1.0, mix_corner_prob=0.15,
        gain_sigma=0.30, sweep_sigma=0.26, sweep_df=6.0,
        noise_sigma=0.036, out_rate=0.09, out_dir_bias=0.92, out_lo=0.35, out_hi=0.90,
        miss_rate=0.20, gap_rate=0.12, width_mode="full",
        curve_amp=0.16, interleave=0.35, diam_spread=1.0, rho_ind_sigma=0.22, tau_ind_sigma=0.26,
    ),
    dict(
        name="width_extrapolation_stress",
        cuff_r=1.45, dz=2.0, bank_disp=1.05, mix_alpha=1.0, mix_corner_prob=0.10,
        gain_sigma=0.28, sweep_sigma=0.24, sweep_df=7.0,
        noise_sigma=0.034, out_rate=0.10, out_dir_bias=0.94, out_lo=0.35, out_hi=0.95,
        miss_rate=0.09, gap_rate=0.03, width_mode="narrow_mid",
        curve_amp=0.16, interleave=0.35, diam_spread=1.0, rho_ind_sigma=0.22, tau_ind_sigma=0.32,
    ),
    dict(
        name="curved_interleaved_branches",
        cuff_r=1.38, dz=1.85, bank_disp=1.15, mix_alpha=0.85, mix_corner_prob=0.20,
        gain_sigma=0.35, sweep_sigma=0.24, sweep_df=7.0,
        noise_sigma=0.036, out_rate=0.10, out_dir_bias=0.93, out_lo=0.35, out_hi=0.95,
        miss_rate=0.09, gap_rate=0.04, width_mode="full",
        curve_amp=0.28, interleave=0.50, diam_spread=1.0, rho_ind_sigma=0.22, tau_ind_sigma=0.26,
    ),
    dict(
        name="wide_diameter_chronaxie_spread",
        cuff_r=1.52, dz=2.10, bank_disp=1.05, mix_alpha=1.0, mix_corner_prob=0.15,
        gain_sigma=0.32, sweep_sigma=0.25, sweep_df=7.0,
        noise_sigma=0.038, out_rate=0.10, out_dir_bias=0.93, out_lo=0.35, out_hi=0.95,
        miss_rate=0.09, gap_rate=0.03, width_mode="full",
        curve_amp=0.16, interleave=0.35, diam_spread=1.35, rho_ind_sigma=0.32, tau_ind_sigma=0.38,
    ),
    dict(
        name="coupled_drift_and_outliers",
        cuff_r=1.44, dz=1.95, bank_disp=1.20, mix_alpha=0.70, mix_corner_prob=0.25,
        gain_sigma=0.40, sweep_sigma=0.34, sweep_df=4.5,
        noise_sigma=0.036, out_rate=0.14, out_dir_bias=0.96, out_lo=0.32, out_hi=1.00,
        miss_rate=0.13, gap_rate=0.06, width_mode="skew_short",
        curve_amp=0.22, interleave=0.42, diam_spread=1.15, rho_ind_sigma=0.25, tau_ind_sigma=0.30,
    ),
    dict(
        name="high_scatter_low_snr",
        cuff_r=1.46, dz=2.00, bank_disp=1.05, mix_alpha=0.95, mix_corner_prob=0.10,
        gain_sigma=0.32, sweep_sigma=0.28, sweep_df=6.0,
        noise_sigma=0.045, out_rate=0.10, out_dir_bias=0.93, out_lo=0.35, out_hi=0.95,
        miss_rate=0.10, gap_rate=0.03, width_mode="full",
        curve_amp=0.16, interleave=0.35, diam_spread=1.0, rho_ind_sigma=0.24, tau_ind_sigma=0.28,
    ),
]


def _ref_taper(s_um: np.ndarray, frac: float = 0.2) -> np.ndarray:
    s = np.asarray(s_um, float)
    s = s - s.min()
    L = s.max()
    if L <= 0:
        return np.ones_like(s)
    a = max(frac * L, 1e-9)
    w = np.ones_like(s)
    lo = s < a
    hi = s > (L - a)
    w[lo] = 0.5 * (1.0 - np.cos(np.pi * s[lo] / a))
    w[hi] = 0.5 * (1.0 - np.cos(np.pi * (L - s[hi]) / a))
    return w


def ref_load_af(paths_flat: np.ndarray, path_lengths: np.ndarray, Ve_mat: np.ndarray):
    Ve = np.asarray(Ve_mat, float)
    flat = np.asarray(paths_flat, float)
    lens = np.asarray(path_lengths, int)
    off = np.concatenate([[0], np.cumsum(lens)]).astype(int)
    AF = np.zeros_like(Ve)
    starts = [0]
    keep = []
    for i in range(len(lens)):
        sl = slice(off[i], off[i + 1])
        p = flat[sl]
        s = np.concatenate([[0.0], np.cumsum(np.linalg.norm(np.diff(p, axis=0), axis=1))])
        ve = gaussian_filter1d(Ve[sl] * _ref_taper(s * 1000.0)[:, None], 1.2, axis=0, mode="nearest")
        d1 = np.gradient(ve, s, axis=0)
        AF[sl] = np.gradient(d1, s, axis=0)
        valid = (s >= 0.2 * s[-1]) & (s <= 0.8 * s[-1])
        keep.append(valid)
        starts.append(starts[-1] + int(valid.sum()))
    return AF[np.concatenate(keep)].reshape(-1, 4, 20), np.array(starts)


def ref_drives(bank: np.ndarray, offsets: np.ndarray, mix: np.ndarray, gain: np.ndarray, patterns: np.ndarray):
    result = []
    starts = offsets[:-1]
    for m, g, w in zip(mix, gain, patterns):
        AF = np.einsum("b,nbc->nc", m, bank)
        af = np.abs(AF @ (g[:, None] * w.T))
        result.append(np.maximum.reduceat(af, starts, axis=0))
    return np.maximum(result, 1e-6)


def ref_thresholds(peak: np.ndarray, width: np.ndarray, rho: np.ndarray, tau: np.ndarray):
    return rho[None, :, None] * (1.0 + tau[None, :, None] / width[:, None, :]) / peak


def ref_summarize(th: np.ndarray, branch: np.ndarray, amplitudes: np.ndarray):
    activated = (th[..., None] <= amplitudes).transpose(1, 0, 2, 3).reshape(len(branch), -1)
    m0 = branch == 0
    m1 = branch == 1
    r0 = activated[m0].mean(axis=0).astype(np.float64)
    r1 = activated[m1].mean(axis=0).astype(np.float64)
    R = np.stack([r0, r1], axis=0)
    denom = r0 + r1
    S = np.zeros_like(r0)
    nz = denom > 0
    S[nz] = (r1[nz] - r0[nz]) / denom[nz]
    return activated, R, S


def _normalize_pattern(w: np.ndarray) -> np.ndarray:
    pos = np.maximum(w, 0.0)
    neg = np.maximum(-w, 0.0)
    sp = pos.sum()
    sn = neg.sum()
    if sp <= 0 or sn <= 0:
        raise ValueError("Pattern must have both positive and negative contacts")
    return pos / sp - neg / sn


def _sample_pattern(rng: np.random.Generator, kind: str) -> np.ndarray:
    w = np.zeros(20, dtype=np.float64)
    if kind == "bipolar":
        sub = int(rng.integers(0, 3))
        if sub == 0:
            j = int(rng.integers(0, 5))
            r1, r2 = rng.choice(4, size=2, replace=False)
            w[5 * r1 + j] = -1.0
            w[5 * r2 + j] = 1.0
        elif sub == 1:
            r = int(rng.integers(0, 4))
            j1, j2 = rng.choice(5, size=2, replace=False)
            w[5 * r + j1] = -1.0
            w[5 * r + j2] = 1.0
        else:
            c1, c2 = rng.choice(20, size=2, replace=False)
            w[c1] = -1.0
            w[c2] = 1.0
    elif kind == "guarded":
        sub = int(rng.integers(0, 3))
        if sub == 0:
            r = int(rng.choice([1, 2]))
            j = int(rng.integers(0, 5))
            s = float(rng.uniform(0.3, 0.7))
            sgn = float(rng.choice([-1.0, 1.0]))
            w[5 * r + j] = -sgn
            w[5 * (r - 1) + j] = sgn * s
            w[5 * (r + 1) + j] = sgn * (1.0 - s)
        elif sub == 1:
            r = int(rng.integers(0, 4))
            j = int(rng.integers(0, 5))
            s = float(rng.uniform(0.3, 0.7))
            sgn = float(rng.choice([-1.0, 1.0]))
            w[5 * r + j] = -sgn
            w[5 * r + ((j - 1) % 5)] = sgn * s
            w[5 * r + ((j + 1) % 5)] = sgn * (1.0 - s)
        else:
            r = int(rng.choice([1, 2]))
            j = int(rng.integers(0, 5))
            sgn = float(rng.choice([-1.0, 1.0]))
            guards = [5 * (r - 1) + j, 5 * (r + 1) + j, 5 * r + ((j - 1) % 5), 5 * r + ((j + 1) % 5)]
            wts = rng.dirichlet(np.ones(4) * 2.0)
            w[5 * r + j] = -sgn
            for g, wt in zip(guards, wts):
                w[g] = sgn * wt
    else:
        n_neg = int(rng.integers(2, 5))
        n_pos = int(rng.integers(2, 6))
        idx = rng.choice(20, size=n_neg + n_pos, replace=False)
        w[idx[:n_neg]] = -rng.dirichlet(np.ones(n_neg) * 1.5)
        w[idx[n_neg:]] = rng.dirichlet(np.ones(n_pos) * 1.5)
    return _normalize_pattern(w)


def _generate_patterns_cal(rng: np.random.Generator, E: int, M: int) -> np.ndarray:
    patterns = np.zeros((E, M, 20), dtype=np.float64)
    for e in range(E):
        rows = []
        for c in range(20):
            r, _ = divmod(c, 5)
            w = np.zeros(20, dtype=np.float64)
            w[c] = -1.0
            other_rows = [rr for rr in range(4) if rr != r]
            ret_pool = [5 * rr + jj for rr in other_rows for jj in range(5)]
            ret = rng.choice(ret_pool, size=4, replace=False)
            w[ret] = rng.dirichlet(np.ones(4) * 3.0)
            rows.append(_normalize_pattern(w))
        kinds = ["bipolar"] * 24 + ["guarded"] * 26 + ["distributed"] * (M - 20 - 50)
        for kind in kinds:
            rows.append(_sample_pattern(rng, kind))
        order = rng.permutation(M)
        patterns[e] = np.asarray(rows, dtype=np.float64)[order]
    return patterns


def _generate_patterns_test(rng: np.random.Generator, E: int, M_test: int) -> np.ndarray:
    patterns = np.zeros((E, M_test, 20), dtype=np.float64)
    kinds = ["bipolar"] * 16 + ["guarded"] * 16 + ["distributed"] * (M_test - 32)
    for e in range(E):
        rows = [_sample_pattern(rng, k) for k in kinds]
        patterns[e] = np.asarray(rows, dtype=np.float64)[rng.permutation(M_test)]
    return patterns


def _generate_widths_cal(rng: np.random.Generator, E: int, M: int, mode: str) -> np.ndarray:
    if mode == "narrow_mid":
        w = np.zeros((E, M), dtype=np.float64)
        for e in range(E):
            n_edge = 18
            edges = np.concatenate([
                np.exp(rng.uniform(np.log(48.0), np.log(80.0), n_edge // 2)),
                np.exp(rng.uniform(np.log(360.0), np.log(620.0), n_edge - n_edge // 2)),
            ])
            mid = np.exp(rng.uniform(np.log(85.0), np.log(340.0), M - n_edge))
            vals = np.concatenate([edges, mid])
            w[e] = vals[rng.permutation(M)]
        return w
    if mode == "skew_short":
        u = rng.beta(1.3, 2.2, size=(E, M))
        return np.exp(np.log(48.0) + u * (np.log(620.0) - np.log(48.0)))
    return np.exp(rng.uniform(np.log(48.0), np.log(620.0), size=(E, M)))


def _generate_widths_test(rng: np.random.Generator, E: int, M_test: int) -> np.ndarray:
    w = np.zeros((E, M_test), dtype=np.float64)
    for e in range(E):
        lo = np.exp(rng.uniform(np.log(35.0), np.log(60.0), 8))
        hi = np.exp(rng.uniform(np.log(550.0), np.log(920.0), 8))
        mid = np.exp(rng.uniform(np.log(60.0), np.log(550.0), M_test - 16))
        vals = np.concatenate([lo, mid, hi])
        w[e] = vals[rng.permutation(M_test)]
    return w


def generate_preparation(regime_idx: int, prep_idx: int, base_seed: int = 20260700):
    cfg = REGIMES[regime_idx]
    seed = base_seed + regime_idx * 1000 + prep_idx * 37
    rng = np.random.default_rng(seed)

    E, F, M, M_test, L = 3, 72, 96, 48, 83
    N = F * L

    cuff_r = cfg["cuff_r"] * float(rng.uniform(0.95, 1.05))
    dz = cfg["dz"] * float(rng.uniform(0.95, 1.05))
    theta0 = float(rng.uniform(0.0, 2.0 * np.pi / 5.0))
    row_z = (np.arange(4) - 1.5) * dz
    col_th = theta0 + np.arange(5) * (2.0 * np.pi / 5.0)

    disp = cfg["bank_disp"]
    bank_shifts = [
        (0.0, 0.0, 0.0, 0.0, 0.0, 0.0),
        (
            float(rng.uniform(-0.08, 0.08)) * disp,
            float(rng.uniform(-0.08, 0.08)) * disp,
            float(rng.uniform(0.42, 0.62)) * disp,
            float(rng.uniform(0.06, 0.13)) * disp,
            float(rng.uniform(-0.03, 0.03)) * disp,
            float(rng.uniform(-0.03, 0.03)) * disp,
        ),
        (
            float(rng.uniform(0.10, 0.18)) * disp * float(rng.choice([-1, 1])),
            float(rng.uniform(-0.10, 0.10)) * disp,
            float(rng.uniform(-0.28, -0.14)) * disp,
            float(rng.uniform(0.18, 0.28)) * disp,
            float(rng.uniform(-0.03, 0.03)) * disp,
            float(rng.uniform(-0.03, 0.03)) * disp,
        ),
        (
            float(rng.uniform(-0.14, 0.14)) * disp,
            float(rng.uniform(0.10, 0.18)) * disp * float(rng.choice([-1, 1])),
            float(rng.uniform(-0.55, -0.35)) * disp,
            float(rng.uniform(-0.24, -0.14)) * disp,
            float(rng.uniform(-0.03, 0.03)) * disp,
            float(rng.uniform(-0.03, 0.03)) * disp,
        ),
    ]

    contacts = np.zeros((4, 20, 3), dtype=np.float64)
    contacts_img = np.zeros((4, 20, 3), dtype=np.float64)
    for b, (sdx, sdy, sdz, sdth, tx, ty) in enumerate(bank_shifts):
        for r in range(4):
            for j in range(5):
                c = 5 * r + j
                th = col_th[j] + sdth
                zr = row_z[r] + sdz
                xc = cuff_r * np.cos(th) + sdx + tx * zr
                yc = cuff_r * np.sin(th) + sdy + ty * zr
                contacts[b, c] = (xc, yc, zr)
                contacts_img[b, c] = (
                    1.38 * cuff_r * np.cos(th) + sdx + tx * zr,
                    1.38 * cuff_r * np.sin(th) + sdy + ty * zr,
                    zr,
                )

    nerve_r = cuff_r * 0.76
    z_grid = np.linspace(-10.25, 10.25, L)
    fasc_angles = rng.uniform(0, 2 * np.pi) + np.array([0.0, 2.1, 4.2])
    fasc_radii = rng.uniform(0.32, 0.48, size=3) * nerve_r
    fasc_centers = np.column_stack([fasc_radii * np.cos(fasc_angles), fasc_radii * np.sin(fasc_angles)])
    fasc_rad_local = 0.36 * nerve_r

    xyz_list = []
    branch = np.zeros(F, dtype=np.int64)
    twist_global = float(rng.uniform(0.03, 0.08)) * float(rng.choice([-1.0, 1.0]))
    curve_amp = cfg["curve_amp"]
    interleave = cfg["interleave"]

    for f in range(F):
        fa = f % 3
        if fa == 0:
            branch[f] = 0 if rng.random() < interleave * 0.5 else 1
        elif fa == 1:
            branch[f] = 1 if rng.random() < interleave * 0.7 else 0
        else:
            branch[f] = 1 if rng.random() < interleave * 0.35 else 0

        u_r = np.sqrt(rng.uniform(0.04, 1.0)) * fasc_rad_local
        u_a = rng.uniform(0.0, 2.0 * np.pi)
        x0 = fasc_centers[fa, 0] + u_r * np.cos(u_a)
        y0 = fasc_centers[fa, 1] + u_r * np.sin(u_a)
        rn = np.hypot(x0, y0)
        if rn > 0.90 * nerve_r:
            x0 *= 0.90 * nerve_r / rn
            y0 *= 0.90 * nerve_r / rn

        tw = twist_global + float(rng.normal(0.0, 0.012))
        ang = tw * z_grid
        ca, sa = np.cos(ang), np.sin(ang)
        kx = float(rng.uniform(0.22, 0.45))
        ky = float(rng.uniform(0.22, 0.45))
        phx = float(rng.uniform(0.0, 2.0 * np.pi))
        phy = float(rng.uniform(0.0, 2.0 * np.pi))
        ax = curve_amp * float(rng.uniform(0.4, 1.0))
        ay = curve_amp * float(rng.uniform(0.4, 1.0))
        xf = x0 * ca - y0 * sa + ax * np.sin(kx * z_grid + phx)
        yf = x0 * sa + y0 * ca + ay * np.cos(ky * z_grid + phy)
        rf = np.hypot(xf, yf)
        rmax = 0.82 * cuff_r
        over = rf > rmax
        if np.any(over):
            xf[over] *= rmax / rf[over]
            yf[over] *= rmax / rf[over]
        xyz_list.append(np.column_stack([xf, yf, z_grid]))

    if branch.sum() < 20:
        idx = rng.choice(np.where(branch == 0)[0], size=20 - int(branch.sum()), replace=False)
        branch[idx] = 1
    elif (F - branch.sum()) < 20:
        idx = rng.choice(np.where(branch == 1)[0], size=20 - int(F - branch.sum()), replace=False)
        branch[idx] = 0

    xyz = np.vstack(xyz_list).astype(np.float64)
    lengths = np.full(F, L, dtype=np.int64)

    sigma_z = float(rng.uniform(0.45, 0.58))
    sigma_r = float(rng.uniform(0.18, 0.28))
    gamma = sigma_r / sigma_z
    a0 = float(rng.uniform(0.32, 0.42))
    scale = 1000.0 / (4.0 * np.pi * np.sqrt(sigma_r * sigma_z)) * 2.1

    ve = np.empty((N, 80), dtype=np.float64)
    for b in range(4):
        c_pos = contacts[b]
        ci_pos = contacts_img[b]
        dx = xyz[:, 0:1] - c_pos[None, :, 0]
        dy = xyz[:, 1:2] - c_pos[None, :, 1]
        dz_ = xyz[:, 2:3] - c_pos[None, :, 2]
        r1 = np.sqrt(dx * dx + dy * dy + gamma * dz_ * dz_ + a0 * a0)

        dxi = xyz[:, 0:1] - ci_pos[None, :, 0]
        dyi = xyz[:, 1:2] - ci_pos[None, :, 1]
        r2 = np.sqrt(dxi * dxi + dyi * dyi + gamma * dz_ * dz_ + a0 * a0)
        ve[:, 20 * b : 20 * (b + 1)] = scale * (1.0 / r1 + 0.45 / r2)

    if cfg["diam_spread"] > 1.1:
        u = rng.uniform(0.0, 1.0, size=F)
        diam = np.where(u < 0.45, rng.uniform(2.7, 6.5, size=F), rng.uniform(7.5, 14.8, size=F))
    else:
        diam = np.clip(rng.lognormal(mean=np.log(7.5), sigma=0.35, size=F), 2.6, 14.8)
    diam = np.clip(diam * np.where(branch == 1, rng.uniform(0.95, 1.12), 1.0), 2.5, 15.0)

    alpha_d = float(rng.uniform(0.90, 1.25))
    beta_d = float(rng.uniform(0.20, 0.50))
    rho0 = float(rng.uniform(15.5, 24.5))
    tau0 = float(rng.uniform(140.0, 220.0))
    rho = rho0 * (diam / 7.5) ** (-alpha_d) * np.exp(rng.normal(0.0, cfg["rho_ind_sigma"], size=F))
    tau = tau0 * (diam / 7.5) ** (-beta_d) * np.exp(rng.normal(0.0, cfg["tau_ind_sigma"], size=F))
    rho = np.clip(rho, 2.0, 165.0)
    tau = np.clip(tau, 25.0, 1050.0)

    mix = np.zeros((E, 4), dtype=np.float64)
    for e in range(E):
        if rng.random() < cfg["mix_corner_prob"]:
            dom = int(rng.integers(0, 4))
            m = rng.dirichlet(np.full(4, 0.25))
            m[dom] += 1.5
            m /= m.sum()
        else:
            m = rng.dirichlet(np.full(4, cfg["mix_alpha"]))
        mix[e] = m / m.sum()

    gain = np.zeros((E, 20), dtype=np.float64)
    for e in range(E):
        g = np.exp(rng.normal(0.0, cfg["gain_sigma"], size=20))
        g = np.clip(g, 0.26, 3.10)
        for _ in range(10):
            g = np.clip(g / g.mean(), 0.22, 3.40)
        gain[e] = g / g.mean()

    pattern_cal = _generate_patterns_cal(rng, E, M)
    width_cal = _generate_widths_cal(rng, E, M, cfg["width_mode"])
    pattern_test = _generate_patterns_test(rng, E, M_test)
    width_test = _generate_widths_test(rng, E, M_test)

    bank, offsets = ref_load_af(xyz, lengths, ve)
    peak_cal = ref_drives(bank, offsets, mix, gain, pattern_cal)
    th_cal_clean = ref_thresholds(peak_cal, width_cal, rho, tau)

    log_y = np.log(th_cal_clean)

    sweep_off = np.zeros((E, M), dtype=np.float64)
    for e in range(E):
        raw = rng.standard_t(df=cfg["sweep_df"], size=M)
        raw = raw / np.std(raw) * cfg["sweep_sigma"]
        t = np.linspace(0, 2 * np.pi, M)
        drift = 0.25 * cfg["sweep_sigma"] * np.sin(t + rng.uniform(0, 2 * np.pi))
        s = raw + drift
        s -= s.mean()
        sweep_off[e] = s
    log_y = log_y + sweep_off[:, None, :]

    log_y = log_y + rng.normal(0.0, cfg["noise_sigma"], size=(E, F, M))

    fiber_dir = rng.choice([-1.0, 1.0], size=F)
    fiber_out_mult = rng.uniform(0.6, 1.5, size=F)
    out_mask = np.zeros((E, F, M), dtype=bool)
    if cfg.get("burst_crosstalk", False):
        for e in range(E):
            for f in range(F):
                p_base = cfg["out_rate"] * 0.65 * fiber_out_mult[f]
                out_mask[e, f] = rng.random(M) < p_base
                n_burst = int(rng.integers(1, 3))
                for _ in range(n_burst):
                    blen = int(rng.integers(3, 8))
                    bstart = int(rng.integers(0, M - blen))
                    out_mask[e, f, bstart : bstart + blen] = True
    else:
        probs = np.clip(cfg["out_rate"] * fiber_out_mult[None, :, None], 0.01, 0.30)
        out_mask = rng.random((E, F, M)) < probs

    for e in range(E):
        for f in range(F):
            if out_mask[e, f].mean() > 0.32:
                idx_on = np.where(out_mask[e, f])[0]
                drop = rng.choice(idx_on, size=len(idx_on) - int(0.28 * M), replace=False)
                out_mask[e, f, drop] = False

    n_out = int(out_mask.sum())
    if n_out > 0:
        mags = rng.uniform(cfg["out_lo"], cfg["out_hi"], size=n_out)
        ef_idx = np.where(out_mask)
        signs = fiber_dir[ef_idx[1]].copy()
        flip = rng.random(n_out) > cfg["out_dir_bias"]
        signs[flip] *= -1.0
        log_y[out_mask] += signs * mags

    measured = np.exp(log_y)

    miss_mask = rng.random((E, F, M)) < cfg["miss_rate"]
    n_gaps = int(round(cfg["gap_rate"] * E * F))
    if n_gaps > 0:
        gap_fibers = rng.choice(F, size=min(n_gaps, F), replace=False)
        for f in gap_fibers:
            ge = int(rng.integers(0, E))
            miss_mask[ge, f, :] = True

    for e in range(E):
        for m in range(M):
            obs = np.where(~miss_mask[e, :, m])[0]
            if len(obs) < 30:
                miss_inds = np.where(miss_mask[e, :, m])[0]
                restore = rng.choice(miss_inds, size=30 - len(obs), replace=False)
                miss_mask[e, restore, m] = False
    for f in range(F):
        obs_tot = int((~miss_mask[:, f, :]).sum())
        if obs_tot < 60:
            miss_inds = np.where(miss_mask[0, f, :])[0]
            restore = rng.choice(miss_inds, size=min(len(miss_inds), 60 - obs_tot), replace=False)
            miss_mask[0, f, restore] = False

    measured[miss_mask] = np.nan

    study = dict(
        xyz=xyz,
        lengths=lengths,
        ve=ve,
        branch=branch,
        diameter=diam.astype(np.float64),
        pattern=pattern_cal,
        width=width_cal,
        measured=measured,
    )
    truth = dict(
        mix=mix,
        gain=gain,
        rho=rho,
        tau=tau,
        pattern_test=pattern_test,
        width_test=width_test,
    )
    return study, truth


def score_preparation(study: dict, truth: dict, pred: dict) -> dict:
    bank, offsets = ref_load_af(study["xyz"], study["lengths"], study["ve"])
    D_true = ref_drives(bank, offsets, truth["mix"], truth["gain"], truth["pattern_test"])
    D_hat = ref_drives(bank, offsets, pred["mix"], pred["gain"], truth["pattern_test"])

    T_true = ref_thresholds(D_true, truth["width_test"], truth["rho"], truth["tau"])
    T_hat = ref_thresholds(D_hat, truth["width_test"], pred["rho"], pred["tau"])

    drive = float(np.sqrt(np.sum((D_hat - D_true) ** 2) / np.sum(D_true ** 2)))
    T_true_c = np.clip(T_true, 0.025, 6.4)
    T_hat_c = np.clip(T_hat, 0.025, 6.4)
    threshold = float(np.sqrt(np.mean((np.log(T_hat_c) - np.log(T_true_c)) ** 2)))

    act_t, R_t, S_t = ref_summarize(T_true, study["branch"], AMPLITUDES)
    act_h, R_h, S_h = ref_summarize(T_hat, study["branch"], AMPLITUDES)

    n_pos = int(act_t.sum())
    n_neg = int((~act_t).sum())
    if n_pos == 0 or n_neg == 0:
        raise RuntimeError("Invalid preparation: missing active or silent class")
    miss = float(np.sum(act_t & (~act_h)) / n_pos)
    false = float(np.sum((~act_t) & act_h) / n_neg)

    mask = (R_t[0] + R_t[1]) >= 0.4
    if int(mask.sum()) == 0:
        raise RuntimeError("Invalid preparation: empty selectivity mask")
    curve = float(np.sqrt(0.5 * np.mean((R_h - R_t) ** 2) + 0.5 * np.mean((S_h[mask] - S_t[mask]) ** 2)))

    return dict(
        drive=drive,
        threshold=threshold,
        miss=miss,
        false=false,
        curve=curve,
    )
