"""Independent hidden phantom generator for cuff calibration benchmark.

Generates:
  - 2 full-size interface probes (standard + high-missingness stress probe)
  - 6 adversarial regimes x 16 preparations = 96 scored studies

Strictly adheres to CONTRACT.md without referencing any solution code.
"""
from __future__ import annotations

import numpy as np
from scipy.ndimage import gaussian_filter1d

# Mirror of frozen forward operator (used internally by generator/scorer)
def _taper(s_um: np.ndarray, frac: float = 0.2) -> np.ndarray:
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


def load_af_ref(paths_flat: np.ndarray, path_lengths: np.ndarray, ve_mat: np.ndarray):
    Ve = np.asarray(ve_mat, float)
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
        ve = gaussian_filter1d(Ve[sl] * _taper(s * 1000.0)[:, None], 1.2, axis=0, mode="nearest")
        d1 = np.gradient(ve, s, axis=0)
        AF[sl] = np.gradient(d1, s, axis=0)
        valid = (s >= 0.2 * s[-1]) & (s <= 0.8 * s[-1])
        keep.append(valid)
        starts.append(starts[-1] + int(valid.sum()))
    return AF[np.concatenate(keep)].reshape(-1, 4, 20), np.array(starts, dtype=np.int64)


def drives_ref(bank: np.ndarray, offsets: np.ndarray, mix: np.ndarray, gain: np.ndarray, patterns: np.ndarray) -> np.ndarray:
    result = []
    for m, g, w in zip(mix, gain, patterns):
        AF = np.einsum("b,nbc->nc", m, bank)
        af = np.abs(AF @ (g[:, None] * w.T))
        result.append(np.maximum.reduceat(af, offsets[:-1], axis=0))
    return np.maximum(np.asarray(result, dtype=np.float64), 1e-6)


def thresholds_ref(peak: np.ndarray, width: np.ndarray, rho: np.ndarray, tau: np.ndarray) -> np.ndarray:
    return rho[None, :, None] * (1.0 + tau[None, :, None] / width[:, None, :]) / peak


REGIME_SPECS = [
    dict(
        name="r0_balanced_multi_artifact",
        seed_base=10100,
        sigma_eps=0.040,
        q_rate=0.075,
        q_burst_prob=0.38,
        q_pref_prob=0.85,
        q_mag=(0.32, 0.90),
        hz_rms=(0.12, 0.16),
        hz_width_corr=(0.25, 0.45),
        hz_block_step=0.45,
        a_rms=(0.16, 0.24),
        a_heavy_prob=0.08,
        mon_avail=0.65,
        mon_fault_rate=0.08,
        mon_fault_mag=(0.15, 0.40),
        relabel_prob=0.55,
        full_derange_prob=0.30,
        miss_rate=0.05,
        miss_tracks=(2, 4),
        mix_mode="interior",
        gain_spread=0.36,
        curvature=1.0,
        rho_scale=1.05,
    ),
    dict(
        name="r1_heavy_relabel_bursts",
        seed_base=20200,
        sigma_eps=0.039,
        q_rate=0.115,
        q_burst_prob=0.55,
        q_pref_prob=0.90,
        q_mag=(0.38, 1.05),
        hz_rms=(0.12, 0.17),
        hz_width_corr=(0.25, 0.50),
        hz_block_step=0.50,
        a_rms=(0.18, 0.26),
        a_heavy_prob=0.10,
        mon_avail=0.60,
        mon_fault_rate=0.10,
        mon_fault_mag=(0.18, 0.45),
        relabel_prob=0.92,
        full_derange_prob=0.75,
        miss_rate=0.05,
        miss_tracks=(2, 4),
        mix_mode="interior",
        gain_spread=0.38,
        curvature=1.1,
        rho_scale=1.08,
    ),
    dict(
        name="r2_width_coupled_artifact",
        seed_base=30300,
        sigma_eps=0.040,
        q_rate=0.08,
        q_burst_prob=0.40,
        q_pref_prob=0.85,
        q_mag=(0.32, 0.95),
        hz_rms=(0.18, 0.23),
        hz_width_corr=(0.62, 0.78),
        hz_block_step=0.80,
        a_rms=(0.18, 0.26),
        a_heavy_prob=0.08,
        mon_avail=0.60,
        mon_fault_rate=0.10,
        mon_fault_mag=(0.15, 0.45),
        relabel_prob=0.65,
        full_derange_prob=0.45,
        miss_rate=0.05,
        miss_tracks=(2, 4),
        mix_mode="interior",
        gain_spread=0.38,
        curvature=1.0,
        rho_scale=1.02,
    ),
    dict(
        name="r3_drift_and_monitor_faults",
        seed_base=40400,
        sigma_eps=0.039,
        q_rate=0.085,
        q_burst_prob=0.42,
        q_pref_prob=0.86,
        q_mag=(0.34, 0.95),
        hz_rms=(0.13, 0.18),
        hz_width_corr=(0.30, 0.50),
        hz_block_step=0.55,
        a_rms=(0.28, 0.40),
        a_heavy_prob=0.20,
        mon_avail=0.55,
        mon_fault_rate=0.22,
        mon_fault_mag=(0.22, 0.62),
        relabel_prob=0.65,
        full_derange_prob=0.40,
        miss_rate=0.06,
        miss_tracks=(2, 5),
        mix_mode="interior",
        gain_spread=0.40,
        curvature=1.0,
        rho_scale=1.04,
    ),
    dict(
        name="r4_extreme_cuff_coupling",
        seed_base=50500,
        sigma_eps=0.038,
        q_rate=0.08,
        q_burst_prob=0.42,
        q_pref_prob=0.85,
        q_mag=(0.32, 0.92),
        hz_rms=(0.13, 0.18),
        hz_width_corr=(0.30, 0.50),
        hz_block_step=0.50,
        a_rms=(0.18, 0.28),
        a_heavy_prob=0.10,
        mon_avail=0.60,
        mon_fault_rate=0.10,
        mon_fault_mag=(0.18, 0.45),
        relabel_prob=0.65,
        full_derange_prob=0.45,
        miss_rate=0.05,
        miss_tracks=(2, 4),
        mix_mode="boundary",
        gain_spread=0.52,
        curvature=1.45,
        rho_scale=1.18,
    ),
    dict(
        name="r5_high_dropout_asymmetric",
        seed_base=60600,
        sigma_eps=0.039,
        q_rate=0.105,
        q_burst_prob=0.55,
        q_pref_prob=0.92,
        q_mag=(0.35, 1.00),
        hz_rms=(0.13, 0.18),
        hz_width_corr=(0.35, 0.55),
        hz_block_step=0.60,
        a_rms=(0.18, 0.28),
        a_heavy_prob=0.12,
        mon_avail=0.55,
        mon_fault_rate=0.12,
        mon_fault_mag=(0.18, 0.50),
        relabel_prob=0.70,
        full_derange_prob=0.50,
        miss_rate=0.10,
        miss_tracks=(6, 9),
        mix_mode="mixed",
        gain_spread=0.40,
        curvature=1.15,
        rho_scale=0.82,
    ),
]


def _make_geometry_and_ve(rng: np.random.Generator, F: int, L: int, curvature: float):
    """Build curved fascicular fibers in a snug 4-row x 5-column insulated cuff and 4 displaced banks."""
    R_cuff = float(rng.uniform(1.10, 1.30))
    R_nerve = R_cuff - float(rng.uniform(0.18, 0.26))
    z_grid = np.linspace(-11.5, 11.5, L)

    # 3 or 4 fascicles
    n_fasc = int(rng.choice([3, 4]))
    base_ang = float(rng.uniform(0.0, 2.0 * np.pi))
    fasc_r = R_nerve * float(rng.uniform(0.48, 0.58))
    fasc_centers = np.array([
        [fasc_r * np.cos(base_ang + 2.0 * np.pi * k / n_fasc),
         fasc_r * np.sin(base_ang + 2.0 * np.pi * k / n_fasc)]
        for k in range(n_fasc)
    ])
    fasc_rad = R_nerve * (0.42 if n_fasc == 3 else 0.36)

    # Assign fibers to fascicles and branches (target vs trunk)
    fasc_id = np.arange(F) % n_fasc
    rng.shuffle(fasc_id)
    target_fascs = set(rng.choice(n_fasc, size=max(1, n_fasc // 2), replace=False).tolist())
    branch = np.zeros(F, dtype=np.int64)
    for f in range(F):
        is_t = fasc_id[f] in target_fascs
        if rng.random() < 0.22:
            is_t = not is_t
        branch[f] = 1 if is_t else 0
    # Guarantee both branches well populated
    if branch.sum() < 24:
        idx = np.where(branch == 0)[0]
        branch[rng.choice(idx, size=24 - int(branch.sum()), replace=False)] = 1
    elif (F - branch.sum()) < 24:
        idx = np.where(branch == 1)[0]
        branch[rng.choice(idx, size=24 - int(F - branch.sum()), replace=False)] = 0

    # Global nerve bend + helical twist
    twist = float(rng.uniform(-0.35, 0.35)) * curvature
    bend_x = float(rng.uniform(-0.11, 0.11)) * curvature
    bend_y = float(rng.uniform(-0.11, 0.11)) * curvature
    bend_ph_x = float(rng.uniform(0.0, 2.0 * np.pi))
    bend_ph_y = float(rng.uniform(0.0, 2.0 * np.pi))

    xyz_list = []
    placed_xy = []
    for f in range(F):
        cx, cy = fasc_centers[fasc_id[f]]
        best_xy = None
        best_min_d = -1.0
        for _ in range(40):
            rr = fasc_rad * np.sqrt(rng.uniform(0.02, 0.96))
            aa = rng.uniform(0.0, 2.0 * np.pi)
            x0 = cx + rr * np.cos(aa)
            y0 = cy + rr * np.sin(aa)
            norm0 = np.hypot(x0, y0)
            if norm0 > R_nerve * 0.95:
                x0 *= (R_nerve * 0.95) / norm0
                y0 *= (R_nerve * 0.95) / norm0
            if not placed_xy:
                best_xy = (x0, y0)
                break
            d_min = min(np.hypot(x0 - px0, y0 - py0) for px0, py0 in placed_xy)
            if d_min >= 0.12:
                best_xy = (x0, y0)
                break
            if d_min > best_min_d:
                best_min_d = d_min
                best_xy = (x0, y0)
        x0, y0 = best_xy
        placed_xy.append((x0, y0))

        z = z_grid + rng.uniform(-0.06, 0.06)
        ang_z = twist * (z / 11.5) + float(rng.uniform(-0.06, 0.06)) * curvature * np.sin(np.pi * z / 11.5)
        ca, sa = np.cos(ang_z), np.sin(ang_z)
        xr = x0 * ca - y0 * sa
        yr = x0 * sa + y0 * ca

        fx_w = float(rng.uniform(-0.04, 0.04)) * curvature
        fy_w = float(rng.uniform(-0.04, 0.04)) * curvature
        ph = float(rng.uniform(0.0, 2.0 * np.pi))
        xs = xr + bend_x * np.sin(np.pi * z / 13.0 + bend_ph_x) + fx_w * np.cos(np.pi * z / 8.0 + ph)
        ys = yr + bend_y * np.cos(np.pi * z / 13.0 + bend_ph_y) + fy_w * np.sin(np.pi * z / 8.0 + ph)

        rad_xy = np.hypot(xs, ys)
        max_r = R_cuff - 0.16
        over = rad_xy > max_r
        if np.any(over):
            scale = max_r / rad_xy[over]
            xs[over] *= scale
            ys[over] *= scale

        xyz_list.append(np.column_stack([xs, ys, z]))

    xyz = np.vstack(xyz_list).astype(np.float64)
    lengths = np.full(F, L, dtype=np.int64)

    # Cuff contact coordinates: 4 axial rows x 5 angular columns
    row_z = np.array([-3.9, -1.3, 1.3, 3.9], dtype=np.float64) * float(rng.uniform(0.95, 1.06))
    theta0 = float(rng.uniform(0.0, 2.0 * np.pi / 5.0))
    col_ang = theta0 + np.arange(5, dtype=np.float64) * (2.0 * np.pi / 5.0)

    # 4 displaced array banks with matched contact IDs:
    # nominal, eccentric/tilted-x, rotated/eccentric-y, and counter-rotated/tilted-axial
    # (dx, dy, dz, dtheta, tilt_x, tilt_y) where tilt shifts contacts radially with row z
    bank_disps = [
        (0.0, 0.0, 0.0, 0.0, 0.0, 0.0),
        (float(rng.uniform(0.11, 0.18)) * float(rng.choice([-1.0, 1.0])),
         float(rng.uniform(-0.08, 0.08)),
         float(rng.uniform(0.32, 0.52)),
         float(rng.uniform(0.16, 0.26)),
         float(rng.uniform(0.03, 0.06)) * float(rng.choice([-1.0, 1.0])),
         float(rng.uniform(-0.03, 0.03))),
        (float(rng.uniform(-0.08, 0.08)),
         float(rng.uniform(0.11, 0.18)) * float(rng.choice([-1.0, 1.0])),
         float(rng.uniform(-0.25, 0.25)),
         float(rng.uniform(-0.28, -0.18)),
         float(rng.uniform(-0.03, 0.03)),
         float(rng.uniform(0.03, 0.06)) * float(rng.choice([-1.0, 1.0]))),
        (float(rng.uniform(0.09, 0.15)) * float(rng.choice([-1.0, 1.0])),
         float(rng.uniform(0.09, 0.15)) * float(rng.choice([-1.0, 1.0])),
         float(rng.uniform(-0.52, -0.32)),
         float(rng.uniform(0.28, 0.40)) * float(rng.choice([-1.0, 1.0])),
         float(rng.uniform(0.03, 0.05)) * float(rng.choice([-1.0, 1.0])),
         float(rng.uniform(0.03, 0.05)) * float(rng.choice([-1.0, 1.0]))),
    ]

    aniso = float(rng.uniform(1.8, 2.6))
    r_pad2 = float(rng.uniform(0.16, 0.22)) ** 2
    scale_ve = float(rng.uniform(650.0, 850.0))

    N = F * L
    ve = np.empty((N, 80), dtype=np.float64)
    px, py, pz = xyz[:, 0:1], xyz[:, 1:2], xyz[:, 2:3]

    for b, (dx_b, dy_b, dz_b, dth_b, tx_b, ty_b) in enumerate(bank_disps):
        cx_arr = np.empty(20, dtype=np.float64)
        cy_arr = np.empty(20, dtype=np.float64)
        cz_arr = np.empty(20, dtype=np.float64)
        for r in range(4):
            zr = row_z[r]
            for j in range(5):
                c = 5 * r + j
                ang = col_ang[j] + dth_b
                cx_arr[c] = R_cuff * np.cos(ang) + dx_b + tx_b * zr
                cy_arr[c] = R_cuff * np.sin(ang) + dy_b + ty_b * zr
                cz_arr[c] = zr + dz_b
        dx = px - cx_arr[None, :]
        dy = py - cy_arr[None, :]
        dz = pz - cz_arr[None, :]
        d_eff = np.sqrt(aniso * (dx * dx + dy * dy) + dz * dz + r_pad2)
        cuff_env = 1.0 / (1.0 + 0.025 * np.maximum(np.abs(pz) - 6.0, 0.0) ** 2)
        ve[:, 20 * b : 20 * (b + 1)] = (scale_ve / d_eff) * cuff_env

    return xyz, lengths, ve, branch


def _make_patterns(rng: np.random.Generator, E: int, M: int, is_test: bool = False) -> np.ndarray:
    """Generate balanced bipolar, guarded, and distributed current-steering patterns."""
    patterns = np.zeros((E, M, 20), dtype=np.float64)
    for e in range(E):
        # For calibration, stratify across blocks of 24 so every block probes all rows & columns
        n_blocks = M // 24 if (not is_test and M % 24 == 0) else 1
        blk_len = M // n_blocks
        for blk in range(n_blocks):
            # Build a diverse schedule inside each block
            c_perm = rng.permutation(20)
            for idx in range(blk_len):
                j = blk * blk_len + idx
                w = np.zeros(20, dtype=np.float64)
                kind = idx % 3  # balanced 1/3 bipolar, 1/3 guarded, 1/3 distributed
                if kind == 0:
                    # Bipolar: pick primary contact from permuted cycle so every contact is exercised
                    c1 = int(c_perm[idx % 20])
                    r1, j1 = divmod(c1, 5)
                    mode = int(rng.integers(0, 4))
                    if mode == 0:
                        r2 = (r1 + int(rng.choice([1, -1]))) % 4
                        c2 = 5 * r2 + j1
                    elif mode == 1:
                        j2 = (j1 + int(rng.choice([1, 2, 3, 4]))) % 5
                        c2 = 5 * r1 + j2
                    elif mode == 2:
                        r2 = (r1 + int(rng.choice([1, 2, 3]))) % 4
                        j2 = (j1 + int(rng.choice([1, -1]))) % 5
                        c2 = 5 * r2 + j2
                    else:
                        c2 = int(rng.integers(0, 20))
                        while c2 == c1:
                            c2 = int(rng.integers(0, 20))
                    sign = float(rng.choice([-1.0, 1.0]))
                    w[c1] = sign
                    w[c2] = -sign
                elif kind == 1:
                    # Guarded (tripolar / multi-guard)
                    c0 = int(c_perm[(idx + 7) % 20])
                    r0, j0 = divmod(c0, 5)
                    sign = float(rng.choice([-1.0, 1.0]))
                    w[c0] = sign
                    guards = []
                    if r0 > 0:
                        guards.append(5 * (r0 - 1) + j0)
                    if r0 < 3:
                        guards.append(5 * (r0 + 1) + j0)
                    guards.append(5 * r0 + ((j0 + 1) % 5))
                    guards.append(5 * r0 + ((j0 - 1) % 5))
                    # Use 2 to 4 guards with asymmetric or symmetric weights
                    n_g = min(len(guards), int(rng.integers(2, len(guards) + 1)))
                    chosen = rng.choice(guards, size=n_g, replace=False)
                    gw = rng.dirichlet(np.full(n_g, 2.5))
                    w[chosen] = -sign * gw
                else:
                    # Distributed multi-contact steering (4 to 10 contacts)
                    n_pos = int(rng.integers(2, 6))
                    n_neg = int(rng.integers(2, 6))
                    chosen = rng.choice(20, size=n_pos + n_neg, replace=False)
                    pos_c = chosen[:n_pos]
                    neg_c = chosen[n_pos:]
                    w[pos_c] = rng.dirichlet(np.full(n_pos, 1.4))
                    w[neg_c] = -rng.dirichlet(np.full(n_neg, 1.4))
                # Exact normalization guard
                pos_s = np.maximum(w, 0.0).sum()
                neg_s = -np.minimum(w, 0.0).sum()
                w = np.where(w > 0, w / pos_s, np.where(w < 0, w / neg_s, 0.0))
                patterns[e, j] = w
            # Shuffle within each block so pattern types are mixed across even/odd monitor pairs
            perm_blk = rng.permutation(blk_len)
            patterns[e, blk * blk_len : (blk + 1) * blk_len] = patterns[e, blk * blk_len : (blk + 1) * blk_len][perm_blk]
    return patterns


def _make_widths(rng: np.random.Generator, E: int, M: int, lo: float, hi: float, stratified_blocks: bool = True) -> np.ndarray:
    widths = np.empty((E, M), dtype=np.float64)
    for e in range(E):
        if stratified_blocks and M % 24 == 0:
            for b in range(M // 24):
                # Stratified log-uniform widths across each block of 24
                u = (np.arange(24) + rng.uniform(0.05, 0.95, size=24)) / 24.0
                rng.shuffle(u)
                widths[e, 24 * b : 24 * (b + 1)] = lo * (hi / lo) ** u
        else:
            u = (np.arange(M) + rng.uniform(0.05, 0.95, size=M)) / M
            rng.shuffle(u)
            widths[e] = lo * (hi / lo) ** u
    return widths


def _sample_mix(rng: np.random.Generator, E: int, mode: str) -> np.ndarray:
    mix = np.zeros((E, 4), dtype=np.float64)
    for e in range(E):
        if mode == "boundary":
            kind = int(rng.choice([0, 1, 2]))
            if kind == 0:
                # 2 active banks, 2 exact zeros
                act = rng.choice(4, size=2, replace=False)
                v = rng.dirichlet([1.5, 1.5])
                mix[e, act] = v
            elif kind == 1:
                # 1 dominant bank or pure bank
                act = rng.choice(4, size=2, replace=False)
                if rng.random() < 0.35:
                    mix[e, act[0]] = 1.0
                else:
                    w0 = float(rng.uniform(0.75, 0.94))
                    mix[e, act[0]] = w0
                    mix[e, act[1]] = 1.0 - w0
            else:
                # 3 active banks, 1 zero
                act = rng.choice(4, size=3, replace=False)
                mix[e, act] = rng.dirichlet([1.2, 1.2, 1.2])
        elif mode == "mixed" and e == 1:
            act = rng.choice(4, size=2, replace=False)
            mix[e, act] = rng.dirichlet([1.5, 1.5])
        else:
            mix[e] = rng.dirichlet([1.4, 1.4, 1.4, 1.4])
        mix[e] /= mix[e].sum()
    return mix


def _sample_gain(rng: np.random.Generator, E: int, spread: float) -> np.ndarray:
    gain = np.empty((E, 20), dtype=np.float64)
    for e in range(E):
        for _ in range(50):
            # Mix of smooth row/column contact impedance gradient + individual contact fouling
            raw = rng.normal(0.0, spread, size=20)
            if spread > 0.55:
                # Add a couple strongly fouled low-gain and high-gain contacts
                fouled = rng.choice(20, size=3, replace=False)
                raw[fouled[:2]] = rng.uniform(-1.25, -0.80, size=2)
                raw[fouled[2]] = rng.uniform(0.75, 1.05)
            g = np.exp(raw)
            g = g / g.mean()
            g = np.clip(g, 0.22, 3.35)
            # Re-normalize mean to 1 while staying strictly inside [0.2, 3.5]
            for _ in range(10):
                g = np.clip(g / g.mean(), 0.22, 3.35)
            if abs(g.mean() - 1.0) < 1e-10 and g.min() >= 0.21 and g.max() <= 3.40:
                gain[e] = g
                break
        else:
            g = np.ones(20, dtype=np.float64)
            gain[e] = g
    return gain


def _derangement(rng: np.random.Generator, n: int) -> np.ndarray:
    while True:
        p = rng.permutation(n)
        if np.all(p != np.arange(n)):
            return p


def _sample_permutations(rng: np.random.Generator, E: int, pool: np.ndarray, relabel_prob: float, full_derange_prob: float) -> np.ndarray:
    """Return pi of shape (E, 4, F) where pi[e, b, slot] = true_fiber."""
    F = len(pool)
    pi = np.tile(np.arange(F, dtype=np.int64), (E, 4, 1))
    pool_members = [np.where(pool == p)[0] for p in range(12)]
    for e in range(E):
        for b in range(1, 4):
            pi[e, b] = pi[e, b - 1].copy()
            for members in pool_members:
                if rng.random() < relabel_prob:
                    m = len(members)
                    if rng.random() < full_derange_prob:
                        loc = _derangement(rng, m)
                    else:
                        # Partial swap / 3-cycle
                        loc = np.arange(m)
                        k = int(rng.choice([2, 3, 4]))
                        sub = rng.choice(m, size=k, replace=False)
                        loc[sub] = np.roll(sub, 1)
                    pi[e, b, members] = pi[e, b, members[loc]]
    return pi


def generate_study(spec: dict, seed: int, probe_stress: bool = False):
    """Generate one complete (study, truth) preparation pair."""
    rng = np.random.default_rng(seed)
    E, F, M, L, M_test = 3, 72, 96, 83, 48

    xyz, lengths, ve, branch = _make_geometry_and_ve(rng, F, L, spec["curvature"])
    bank, offsets = load_af_ref(xyz, lengths, ve)

    # Fiber diameters in [2.5, 15.0] um
    u_d = rng.uniform(0.0, 1.0, size=F)
    diameter = (2.7 * (14.5 / 2.7) ** u_d).astype(np.float64)
    rng.shuffle(diameter)

    # 12 pools of 6 fibers grouped by noisy apparent conduction speed (~diameter)
    order_speed = np.argsort(diameter * np.exp(rng.normal(0.0, 0.08, size=F)))
    pool_ids = rng.permutation(12)
    pool = np.empty(F, dtype=np.int64)
    for k in range(12):
        pool[order_speed[6 * k : 6 * (k + 1)]] = pool_ids[k]

    # True epoch fields
    mix = _sample_mix(rng, E, spec["mix_mode"])
    gain = _sample_gain(rng, E, spec["gain_spread"])

    # Calibration and test sweeps
    pattern = _make_patterns(rng, E, M, is_test=False)
    width = _make_widths(rng, E, M, 48.0, 620.0, stratified_blocks=True)
    test_pattern = _make_patterns(rng, E, M_test, is_test=True)
    test_width = _make_widths(rng, E, M_test, 35.0, 920.0, stratified_blocks=False)

    # Compute clean drives to scale rho cleanly into [0.025, 6.4] mA realistic range
    D_cal = drives_ref(bank, offsets, mix, gain, pattern)
    D_test = drives_ref(bank, offsets, mix, gain, test_pattern)
    med_D = float(np.median(D_test))

    # Fiber excitability: smaller fibers harder to excite, with individual scatter
    rho_base = (med_D * 0.33 * spec["rho_scale"]) * (diameter / 6.5) ** (-1.05)
    rho = np.clip(rho_base * np.exp(rng.normal(0.0, 0.22, size=F)), 1.2, 160.0).astype(np.float64)
    tau_base = 175.0 * (diameter / 6.5) ** (-0.30)
    tau = np.clip(tau_base * np.exp(rng.normal(0.0, 0.26, size=F)), 22.0, 980.0).astype(np.float64)

    # Verify non-degenerate test activation classes and selectivity mask >= 0.4
    T_test = thresholds_ref(D_test, test_width, rho, tau)
    amps = np.geomspace(0.025, 6.4, 17)
    act = T_test[..., None] <= amps
    r0 = act[:, branch == 0, :, :].mean(axis=1)
    r1 = act[:, branch == 1, :, :].mean(axis=1)
    assert np.any((r0 + r1) >= 0.4), "Empty selectivity mask"
    assert np.any(T_test < 6.4) and np.any(T_test > 0.025), "Degenerate activation classes"

    T_cal = thresholds_ref(D_cal, width, rho, tau)
    log_T = np.log(T_cal)

    # Recording nuisance processes per epoch
    a = np.zeros((E, M), dtype=np.float64)
    monitor = np.full((E, M // 2), np.nan, dtype=np.float64)
    h = np.zeros((E, F), dtype=np.float64)
    z = np.zeros((E, M), dtype=np.float64)
    eps = rng.normal(0.0, spec["sigma_eps"], size=(E, F, M))
    q = np.zeros((E, F, M), dtype=np.float64)

    t_idx = np.linspace(0.0, 1.0, M)
    for e in range(E):
        # 1. Sweep error a[e]: drift + step shifts + heavy tails, exact zero sum
        drift = (
            rng.normal(0, 1.0) * np.sin(2.0 * np.pi * t_idx + rng.uniform(0, 2 * np.pi))
            + 0.6 * rng.normal(0, 1.0) * np.cos(4.0 * np.pi * t_idx + rng.uniform(0, 2 * np.pi))
            + np.cumsum(rng.normal(0, 0.12, size=M))
        )
        # Block/step shifts
        steps = np.repeat(rng.normal(0, 0.7, size=4), 24)
        raw_a = drift + steps + rng.normal(0, 0.45, size=M)
        raw_a -= raw_a.mean()
        target_a_rms = float(rng.uniform(*spec["a_rms"]))
        raw_a *= target_a_rms / (np.sqrt(np.mean(raw_a ** 2)) + 1e-12)
        # Heavy-tailed outliers in a
        heavy_mask = rng.random(M) < spec["a_heavy_prob"]
        raw_a[heavy_mask] += rng.choice([-1.0, 1.0], size=int(heavy_mask.sum())) * rng.uniform(0.35, 0.85, size=int(heavy_mask.sum()))
        raw_a -= raw_a.mean()
        a[e] = raw_a

        # 2. Differential monitor on pairs (2k, 2k+1)
        avail = rng.random(M // 2) < spec["mon_avail"]
        diffs = a[e, 1::2] - a[e, 0::2] + rng.normal(0.0, 0.012, size=M // 2)
        fault_mask = avail & (rng.random(M // 2) < spec["mon_fault_rate"])
        if np.any(fault_mask):
            f_sign = rng.choice([-1.0, 1.0], size=int(fault_mask.sum()))
            diffs[fault_mask] += f_sign * rng.uniform(*spec["mon_fault_mag"], size=int(fault_mask.sum()))
        monitor[e, avail] = diffs[avail]

        # 3. Rank-1 differential recording artifact h[e, f] * z[e, j]
        he = rng.normal(0.0, 1.0, size=F)
        he -= he.mean()
        he /= np.sqrt(np.mean(he ** 2)) + 1e-12
        h[e] = he

        lw = np.log(width[e])
        lw_z = (lw - lw.mean()) / (lw.std() + 1e-12)
        blk_z = np.repeat(rng.normal(0.0, 1.0, size=4), 24)
        blk_z -= blk_z.mean()
        blk_z /= np.sqrt(np.mean(blk_z ** 2)) + 1e-12
        ind_z = rng.normal(0.0, 1.0, size=M) + 0.6 * np.sin(2.0 * np.pi * t_idx + rng.uniform(0, 2 * np.pi))
        ind_z += spec["hz_block_step"] * blk_z
        # Orthogonalize ind_z against lw_z to control correlation cleanly
        ind_z -= ind_z.mean()
        ind_z -= (np.dot(ind_z, lw_z) / (np.dot(lw_z, lw_z) + 1e-12)) * lw_z
        ind_z /= np.sqrt(np.mean(ind_z ** 2)) + 1e-12

        rho_w = float(rng.uniform(*spec["hz_width_corr"])) * float(rng.choice([-1.0, 1.0]))
        ze = rho_w * lw_z + np.sqrt(max(1.0 - rho_w * rho_w, 0.05)) * ind_z
        ze -= ze.mean()
        target_hz_rms = float(rng.uniform(*spec["hz_rms"]))
        ze *= target_hz_rms / (np.sqrt(np.mean(ze ** 2)) + 1e-12)
        z[e] = ze

        # 4. Intermittent asymmetric spike-sorting error q[e, f, j]
        pref_sign = rng.choice([-1.0, 1.0], size=F)
        for f in range(F):
            j = 0
            while j < M:
                if rng.random() < spec["q_rate"] * (0.45 if spec["q_burst_prob"] > 0.5 else 0.70):
                    if rng.random() < spec["q_burst_prob"]:
                        blen = int(rng.integers(2, 5))
                    else:
                        blen = 1
                    sgn = pref_sign[f] if (rng.random() < spec["q_pref_prob"]) else -pref_sign[f]
                    mag = rng.uniform(*spec["q_mag"], size=min(blen, M - j))
                    q[e, f, j : j + blen] = sgn * mag
                    j += blen + 1
                else:
                    j += 1

    # Assemble fiber-space log measurements
    log_Y_fiber = log_T + a[:, None, :] + h[:, :, None] * z[:, None, :] + eps + q

    # Missingness in fiber space (travels with track under permutation!)
    missing = rng.random((E, F, M)) < spec["miss_rate"]
    # Short burst dropouts
    for e in range(E):
        for f in range(F):
            if rng.random() < 0.12:
                st = int(rng.integers(0, M - 4))
                missing[e, f, st : st + int(rng.integers(2, 5))] = True

    # Whole fiber-epoch missing tracks (ensure every fiber has >= 1 observed epoch in scored studies)
    lo_tr, hi_tr = spec["miss_tracks"]
    n_tracks = int(rng.integers(lo_tr, hi_tr + 1))
    obs_epochs_per_fiber = np.full(F, E, dtype=np.int64)
    for _ in range(n_tracks):
        cands = np.where(obs_epochs_per_fiber >= 2)[0]
        if len(cands) == 0:
            break
        f_pick = int(rng.choice(cands))
        e_cands = [e for e in range(E) if not np.all(missing[e, f_pick])]
        if not e_cands:
            continue
        e_pick = int(rng.choice(e_cands))
        missing[e_pick, f_pick, :] = True
        obs_epochs_per_fiber[f_pick] -= 1

    if probe_stress:
        # Probe 2 stress: extra missing tracks (including 1 fiber missing in all 3 epochs)
        # AND a sweep with >= 40 missing slots (48 missing slots)
        missing[:, 0, :] = True
        missing[0, 1:5, :] = True
        missing[1, 5:9, :] = True
        missing[2, 9:13, :] = True
        missing[1, :48, 37] = True
        monitor[2, :] = np.nan

    log_Y_fiber[missing] = np.nan

    # Within-pool block permutations pi[e, b, slot] = true_fiber
    pi = _sample_permutations(rng, E, pool, spec["relabel_prob"], spec["full_derange_prob"])
    measured = np.empty((E, F, M), dtype=np.float64)
    for e in range(E):
        for b in range(4):
            sl = slice(24 * b, 24 * (b + 1))
            measured[e, :, sl] = np.exp(log_Y_fiber[e, pi[e, b], sl])

    study = dict(
        xyz=xyz,
        lengths=lengths,
        ve=ve,
        branch=branch,
        diameter=diameter,
        pattern=pattern,
        width=width,
        pool=pool,
        measured=measured,
        monitor=monitor,
    )
    truth = dict(
        mix=mix,
        gain=gain,
        rho=rho,
        tau=tau,
        test_pattern=test_pattern,
        test_width=test_width,
        regime=spec["name"],
    )
    return study, truth


def generate_probes():
    p1_study, p1_truth = generate_study(REGIME_SPECS[0], seed=90001, probe_stress=False)
    p2_study, p2_truth = generate_study(REGIME_SPECS[5], seed=90002, probe_stress=True)
    return (p1_study, p1_truth), (p2_study, p2_truth)


def generate_all_scored():
    """Return list of 96 (regime_idx, prep_idx, study, truth) tuples."""
    items = []
    for r_idx, spec in enumerate(REGIME_SPECS):
        for p_idx in range(16):
            study, truth = generate_study(spec, seed=spec["seed_base"] + p_idx, probe_stress=False)
            items.append((r_idx, p_idx, study, truth))
    return items
