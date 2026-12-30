"""Independent hidden biophysical phantom generator and exact forward model.

Strictly derived from CONTRACT.md specifications for visual fMRI field recovery
with nonlinear contrast adaptation, paired-plane readout mixing, spatiotemporal
physiological noise, unmarked slab faults, censoring, and discrete eye-tracker
epoch registration.
"""
import numpy as np

GRID_1D = np.linspace(-3.5, 3.5, 8, dtype=np.float64)
_XX, _YY = np.meshgrid(GRID_1D, GRID_1D)
GX = np.ascontiguousarray(_XX.ravel(), dtype=np.float64)
GY = np.ascontiguousarray(_YY.ravel(), dtype=np.float64)
GRID_PTS = np.ascontiguousarray(np.stack([GX, GY], axis=1), dtype=np.float64)

POOLED_LIMITS = {
    "W": 0.039,
    "X": 0.224,
    "diff": 0.39,
    "S": 0.077,
    "D": 0.0745,
    "C": 0.159,
}

REGIME_LIMITS = {
    "W": 0.0467,
    "X": 0.259,
    "diff": 0.435,
    "S": 0.087,
    "D": 0.0915,
    "C": 0.185,
}

HRF_STD = (
    (4.5, 12.0, 0.90, 1.00, 6.0),
    (5.5, 14.0, 1.00, 1.00, 6.0),
    (6.7, 16.0, 1.10, 1.10, 5.5),
)
HRF_FAST_HET = (
    (3.8, 10.5, 0.80, 0.90, 5.5),
    (5.3, 13.5, 1.00, 1.00, 6.0),
    (7.0, 16.5, 1.15, 1.15, 5.2),
)
HRF_SLOW = (
    (4.8, 12.5, 0.95, 1.00, 6.0),
    (5.9, 14.8, 1.05, 1.10, 5.8),
    (7.1, 17.0, 1.15, 1.15, 5.2),
)

_BASE_CFG = {
    "L": 5,
    "sigma_lo": 0.58,
    "sigma_hi": 0.89,
    "gaze_span": 1.15,
    "ell": 1.42,
    "r_ch": 0.35,
    "aniso": 1.0,
    "theta": 0.0,
    "nugget": 0.006,
    "noise_lo": 0.110,
    "noise_hi": 0.140,
    "mode_std": 0.34,
    "rho": 0.34,
    "loc_isi_lo": 2.4,
    "loc_isi_hi": 3.1,
    "loc_hrf_scale": 1.38,
    "isi_lo": 1.75,
    "isi_hi": 2.25,
    "test_hrf_scale": 1.0,
    "tail_sec": 10.5,
    "hrf_params": HRF_STD,
    "tau_adapt": 3.0,
    "str_lo": 1.20,
    "str_hi": 1.80,
    "n_seg": 3,
    "leak_lo": 0.06,
    "leak_hi": 0.36,
    "nuis_std": 1.5,
    "fault_rate": 0.04,
    "fault_std_lo": 1.2,
    "fault_std_hi": 1.8,
    "censor_rate": 0.07,
    "censor_burst": False,
}


def _cfg(**overrides):
    out = dict(_BASE_CFG)
    out.update(overrides)
    return out


REGIMES = [
    ("R01_nominal_balanced", _cfg()),
    ("R02_strong_adaptation", _cfg(tau_adapt=4.8, str_lo=1.85, str_hi=2.55, noise_lo=0.105, noise_hi=0.132)),
    ("R03_severe_slice_leakage", _cfg(n_seg=5, leak_lo=0.04, leak_hi=0.43, noise_lo=0.106, noise_hi=0.135)),
    ("R04_heavy_slice_faults", _cfg(fault_rate=0.078, fault_std_lo=1.4, fault_std_hi=2.0, noise_lo=0.102, noise_hi=0.130)),
    ("R05_high_ar1_temporal", _cfg(rho=0.66, censor_rate=0.09, noise_lo=0.108, noise_hi=0.136)),
    ("R06_strong_spatial_modes", _cfg(L=8, mode_std=0.85, noise_lo=0.106, noise_hi=0.134)),
    ("R07_rapid_overlap_hrf", _cfg(isi_lo=1.55, isi_hi=2.05, hrf_params=HRF_FAST_HET, noise_lo=0.102, noise_hi=0.130)),
    ("R08_heavy_censoring_trunc", _cfg(censor_rate=0.16, censor_burst=True, tail_sec=7.5, noise_lo=0.100, noise_hi=0.128)),
    ("R09_large_gaze_peripheral", _cfg(gaze_span=1.65, sigma_lo=0.58, sigma_hi=0.86, noise_lo=0.102, noise_hi=0.130)),
    ("R10_anisotropic_prior", _cfg(ell=1.48, r_ch=0.58, aniso=1.45, theta=0.65, nugget=0.0055, noise_lo=0.115, noise_hi=0.144)),
    ("R11_strong_nuisance_drift", _cfg(nuis_std=3.5, rho=0.45, noise_lo=0.108, noise_hi=0.136)),
    ("R12_joint_multimechanism", _cfg(
        L=6, mode_std=0.58, rho=0.58, tau_adapt=4.0, str_lo=1.50, str_hi=2.10,
        n_seg=4, leak_lo=0.05, leak_hi=0.40, fault_rate=0.065, fault_std_lo=1.4, fault_std_hi=1.9,
        censor_rate=0.11, nuis_std=2.2, noise_lo=0.098, noise_hi=0.124, hrf_params=HRF_SLOW,
    )),
]

SUBJECTS_PER_REGIME = 3


def exact_maps(scan, W):
    """Exact unit-sum pRF maps M[J, V, 128] scaled by W[V, 2]."""
    xy = np.asarray(scan["xy"], dtype=np.float64)
    sigma = np.asarray(scan["sigma"], dtype=np.float64)
    gaze = np.asarray(scan["gaze"], dtype=np.float64)
    W = np.asarray(W, dtype=np.float64)

    cx = gaze[:, None, 0] + xy[None, :, 0]
    cy = gaze[:, None, 1] + xy[None, :, 1]
    dx = GX[None, None, :] - cx[:, :, None]
    dy = GY[None, None, :] - cy[:, :, None]
    d2 = dx * dx + dy * dy
    inv2s2 = 1.0 / (2.0 * (sigma[None, :, None] ** 2))
    logp = -d2 * inv2s2
    logp -= np.max(logp, axis=2, keepdims=True)
    phi = np.exp(logp)
    phi /= np.sum(phi, axis=2, keepdims=True)

    J, V, _ = phi.shape
    M = np.empty((J, V, 128), dtype=np.float64)
    M[:, :, :64] = phi * W[None, :, 0:1]
    M[:, :, 64:] = phi * W[None, :, 1:2]
    return np.ascontiguousarray(M, dtype=np.float64)


def simulate_run_clean(M, U, run, offsets_r, group):
    """Exact contrast adaptation S[E, V] and clean tissue BOLD D[T, V]."""
    slot = run["slot"]
    epoch = run["epoch"]
    look = run["look"]
    options = run["options"]
    h = run["h"]
    retain = run["retain"]
    strength = run["strength"]
    E = len(slot)
    V = M.shape[1]
    T = h.shape[1]

    j = options[offsets_r[epoch], look]
    d = np.einsum("evk,ek->ev", M[j], U[slot], optimize=True)
    S = np.zeros((E, V), dtype=np.float64)
    b = np.empty((E, V), dtype=np.float64)
    for e in range(E):
        b[e] = d[e] / (1.0 + strength * S[e])
        if e < E - 1:
            d2 = d[e] * d[e]
            S[e + 1] = retain[e] * S[e] + (1.0 - retain[e]) * (d2 / (0.64 + d2))

    D = np.empty((T, V), dtype=np.float64)
    for g in range(h.shape[0]):
        mask = group == g
        if np.any(mask):
            D[:, mask] = h[g] @ b[:, mask]
    return d, S, b, D


def apply_mixing(D, f):
    """Paired-plane mixing A[t, v] = (1 - f[t]) D[t, v] + f[t] D[t, p(v)]."""
    half = D.shape[1] // 2
    A = np.empty_like(D)
    fcol = f[:, None]
    A[:, :half] = (1.0 - fcol) * D[:, :half] + fcol * D[:, half:]
    A[:, half:] = (1.0 - fcol) * D[:, half:] + fcol * D[:, :half]
    return A


def spatial_differences(X):
    """Concatenated horizontal (right-left) and vertical (upper-lower) diffs."""
    Xg = np.asarray(X, dtype=np.float64).reshape(-1, 2, 8, 8)
    dh = Xg[:, :, :, 1:] - Xg[:, :, :, :-1]
    dv = Xg[:, :, 1:, :] - Xg[:, :, :-1, :]
    return np.concatenate([dh.ravel(), dv.ravel()])


def _double_gamma_hrf(t_rel, peak_delay, under_delay, peak_disp, under_disp, ratio, scale):
    out = np.zeros_like(t_rel, dtype=np.float64)
    pos = t_rel > 0.0
    tp = t_rel[pos]
    a1 = peak_delay / peak_disp
    a2 = under_delay / under_disp
    g1 = (tp ** (a1 - 1.0)) * np.exp(-tp / peak_disp)
    if len(g1) and np.max(g1) > 0.0:
        g1 /= np.max(g1)
    g2 = (tp ** (a2 - 1.0)) * np.exp(-tp / under_disp)
    if len(g2) and np.max(g2) > 0.0:
        g2 /= np.max(g2)
    out[pos] = g1 - g2 / ratio

    grid = np.linspace(0.05, 25.0, 500)
    gg1 = (grid ** (a1 - 1.0)) * np.exp(-grid / peak_disp)
    gg1 /= np.max(gg1)
    gg2 = (grid ** (a2 - 1.0)) * np.exp(-grid / under_disp)
    gg2 /= np.max(gg2)
    peak = np.max(gg1 - gg2 / ratio)
    return scale * (out / peak)


def _make_cov(ell, r_ch, aniso, theta, nugget):
    c, s = np.cos(theta), np.sin(theta)
    rot = np.array([[c, -s], [s, c]], dtype=np.float64)
    p_rot = GRID_PTS @ rot.T
    dx = (p_rot[:, None, 0] - p_rot[None, :, 0]) / (ell * aniso)
    dy = (p_rot[:, None, 1] - p_rot[None, :, 1]) / (ell / aniso)
    d2 = dx * dx + dy * dy
    K0 = np.exp(-0.5 * d2) + nugget * np.eye(64, dtype=np.float64)
    d_inv = 1.0 / np.sqrt(np.diag(K0))
    K0 = K0 * d_inv[:, None] * d_inv[None, :]
    cov = np.block([[K0, r_ch * K0], [r_ch * K0, K0]])
    return np.ascontiguousarray(0.5 * (cov + cov.T), dtype=np.float64)


def _sample_fields(rng, cov, n):
    L = np.linalg.cholesky(cov)
    while True:
        U = rng.normal(size=(n, 128)) @ L.T
        if np.max(np.abs(U)) < 7.0:
            return np.ascontiguousarray(U, dtype=np.float64)


def make_subject(seed, cfg):
    """Generate one full-scale hidden subject strictly adhering to CONTRACT.md."""
    rng = np.random.default_rng(seed)
    V, J, R, B, K, F, G, P, N, E_loc = 384, 25, 3, 2, 5, 5, 3, 6, 48, 72
    L = int(cfg["L"])

    # Stratified visual field layout across 16 slabs (24 voxels/slab),
    # pairing slab s with slab s+8 across diagonally opposite tiles.
    tile_coords = [(-2.625 + tx * 1.75, -2.625 + ty * 1.75) for ty in range(4) for tx in range(4)]
    order = list(range(8)) + list(range(15, 7, -1))
    xy = np.empty((V, 2), dtype=np.float64)
    for s in range(16):
        cx, cy = tile_coords[order[s]]
        xy[24 * s : 24 * (s + 1), 0] = np.clip(cx + rng.uniform(-1.05, 1.05, 24), -3.5, 3.5)
        xy[24 * s : 24 * (s + 1), 1] = np.clip(cy + rng.uniform(-1.05, 1.05, 24), -3.5, 3.5)
    xy = np.ascontiguousarray(xy, dtype=np.float64)

    sigma = np.ascontiguousarray(rng.uniform(cfg["sigma_lo"], cfg["sigma_hi"], size=V), dtype=np.float64)
    group = np.ascontiguousarray(rng.integers(0, G, size=V, dtype=np.int64), dtype=np.int64)

    w_mag = rng.uniform(0.65, 1.35, size=V)
    w_ang = rng.uniform(0.0, 2.0 * np.pi, size=V)
    W_true = np.ascontiguousarray(
        np.column_stack([w_mag * np.cos(w_ang), w_mag * np.sin(w_ang)]), dtype=np.float64
    )

    span = float(cfg["gaze_span"])
    g5 = np.linspace(-span, span, 5, dtype=np.float64)
    gx5, gy5 = np.meshgrid(g5, g5)
    gaze = np.ascontiguousarray(np.column_stack([gx5.ravel(), gy5.ravel()]), dtype=np.float64)

    cov = _make_cov(cfg["ell"], cfg["r_ch"], cfg["aniso"], cfg["theta"], cfg["nugget"])
    known = _sample_fields(rng, cov, E_loc)
    X_true = _sample_fields(rng, cov, N)

    noise = np.ascontiguousarray(rng.uniform(cfg["noise_lo"], cfg["noise_hi"], size=V), dtype=np.float64)
    modes = np.ascontiguousarray(rng.normal(0.0, cfg["mode_std"], size=(V, L)) / np.sqrt(L), dtype=np.float64)
    rho = np.array(float(cfg["rho"]), dtype=np.float64)

    shared_geom = {"xy": xy, "sigma": sigma, "gaze": gaze}
    M_true = exact_maps(shared_geom, W_true)

    def make_run(U, is_localizer, run_idx):
        E = U.shape[0]
        slot = np.ascontiguousarray(rng.permutation(E), dtype=np.int64)
        split = E // 2 + int(rng.integers(-3, 4))
        epoch = np.zeros(E, dtype=np.int64)
        epoch[split:] = 1
        look = np.ascontiguousarray(rng.integers(0, F, size=E), dtype=np.int64)

        perm_rows = rng.permutation(5)
        perm_cols = rng.permutation(5)
        options = np.empty((K, F), dtype=np.int64)
        for k_i in range(K):
            for f_i in range(F):
                options[k_i, f_i] = int(perm_rows[k_i] * 5 + perm_cols[f_i])

        if is_localizer or run_idx == 0:
            o_true = np.zeros(B, dtype=np.int64)
        else:
            o_true = rng.integers(0, K, size=B, dtype=np.int64)
            if np.all(o_true == 0):
                o_true[int(rng.integers(0, B))] = int(rng.integers(1, K))

        if is_localizer:
            isis = rng.uniform(cfg["loc_isi_lo"], cfg["loc_isi_hi"], size=E - 1)
            h_scale = float(cfg["loc_hrf_scale"])
        else:
            isis = rng.uniform(cfg["isi_lo"], cfg["isi_hi"], size=E - 1)
            h_scale = float(cfg["test_hrf_scale"])
        onsets = np.concatenate([[1.0 + rng.uniform(0.0, 0.8)], 1.0 + np.cumsum(isis)])
        T = int(np.ceil(onsets[-1] + cfg["tail_sec"]))
        t_grid = np.arange(T, dtype=np.float64)

        h = np.empty((G, T, E), dtype=np.float64)
        for g_i in range(G):
            pd, ud, pdisp, udisp, rat = cfg["hrf_params"][g_i]
            h[g_i] = _double_gamma_hrf(t_grid[:, None] - onsets[None, :], pd, ud, pdisp, udisp, rat, h_scale)
        h = np.ascontiguousarray(h, dtype=np.float64)

        retain = np.ascontiguousarray(np.clip(np.exp(-isis / cfg["tau_adapt"]), 0.08, 0.92), dtype=np.float64)
        strength = np.ascontiguousarray(rng.uniform(cfg["str_lo"], cfg["str_hi"], size=V), dtype=np.float64)

        n_seg = int(cfg["n_seg"])
        edges = np.linspace(0, T, n_seg + 1, dtype=np.int64)
        segment = np.empty(T, dtype=np.int64)
        for s_i in range(n_seg):
            segment[edges[s_i] : edges[s_i + 1]] = s_i
        t_norm = np.linspace(0.0, 2.0 * np.pi, T)
        base_lo = cfg["leak_lo"] + 0.02 * np.sin(t_norm + rng.uniform(0.0, 2.0 * np.pi))
        base_hi = cfg["leak_hi"] + 0.02 * np.cos(t_norm + rng.uniform(0.0, 2.0 * np.pi))
        leak = np.column_stack([np.clip(base_lo, 0.01, 0.48), np.clip(base_hi, 0.01, 0.48)])
        if rng.random() < 0.5:
            leak = leak[:, ::-1].copy()
        leak = np.ascontiguousarray(leak, dtype=np.float64)

        u_true = rng.integers(0, 2, size=n_seg, dtype=np.int64)
        if n_seg >= 2 and np.all(u_true == u_true[0]):
            u_true[int(rng.integers(0, n_seg))] = 1 - u_true[0]
        f_true = leak[np.arange(T), u_true[segment]]

        run_geom = {
            "slot": slot, "epoch": epoch, "look": look, "options": options,
            "h": h, "retain": retain, "strength": strength,
        }
        _, S_true, _, D_true = simulate_run_clean(M_true, U, run_geom, o_true, group)
        A_true = apply_mixing(D_true, f_true)

        t_lin = np.linspace(-1.0, 1.0, T)
        t_quad = t_lin * t_lin - np.mean(t_lin * t_lin)
        t_quad /= np.std(t_quad) + 1e-12
        ph = rng.uniform(0.0, 2.0 * np.pi)
        resp1 = np.sin(2.0 * np.pi * 0.13 * t_grid + ph)
        resp2 = np.cos(2.0 * np.pi * 0.13 * t_grid + ph)
        mot = np.zeros(T, dtype=np.float64)
        for ti in range(1, T):
            mot[ti] = 0.85 * mot[ti - 1] + rng.normal(0.0, 0.5)
        mot = (mot - np.mean(mot)) / (np.std(mot) + 1e-12)
        z = np.ascontiguousarray(np.column_stack([np.ones(T), t_lin, t_quad, resp1, resp2, mot]), dtype=np.float64)
        beta = rng.normal(0.0, cfg["nuis_std"], size=(P, V))

        r_val = float(rho)
        sq = np.sqrt(max(0.0, 1.0 - r_val * r_val))
        e_ind = np.empty((T, V), dtype=np.float64)
        e_mod = np.empty((T, L), dtype=np.float64)
        e_ind[0] = rng.normal(size=V)
        e_mod[0] = rng.normal(size=L)
        for ti in range(1, T):
            e_ind[ti] = r_val * e_ind[ti - 1] + sq * rng.normal(size=V)
            e_mod[ti] = r_val * e_mod[ti - 1] + sq * rng.normal(size=L)
        eps = e_ind * noise[None, :] + e_mod @ modes.T

        fault = np.zeros((T, V), dtype=np.float64)
        fault_mask = rng.random(size=(T, 16)) < cfg["fault_rate"]
        for ti in range(T):
            for sl in range(16):
                if fault_mask[ti, sl]:
                    fstd = rng.uniform(cfg["fault_std_lo"], cfg["fault_std_hi"])
                    fault[ti, 24 * sl : 24 * (sl + 1)] = rng.normal(0.0, fstd, size=24)

        keep = np.ones(T, dtype=bool)
        n_censor = int(round(cfg["censor_rate"] * T))
        if cfg["censor_burst"]:
            while int(np.sum(~keep)) < n_censor:
                start = int(rng.integers(2, max(3, T - 4)))
                blen = int(rng.integers(2, 5))
                keep[start : min(T, start + blen)] = False
        elif n_censor > 0:
            keep[rng.choice(T, size=n_censor, replace=False)] = False

        y = A_true + z @ beta + eps + fault
        y[~keep] = 0.0
        y = np.ascontiguousarray(y, dtype=np.float64)

        run_dict = {
            "slot": slot, "epoch": epoch, "look": look, "options": options,
            "h": h, "retain": retain, "strength": strength, "segment": segment,
            "leak": leak, "z": z, "keep": keep, "y": y,
        }
        truth_run = {"o_true": o_true, "u_true": u_true, "S_true": S_true, "D_true": D_true}
        return run_dict, truth_run

    loc_run, _ = make_run(known, True, 0)
    test_runs, test_truths = [], []
    for r_i in range(R):
        rd, td = make_run(X_true, False, r_i)
        test_runs.append(rd)
        test_truths.append(td)

    context = np.ascontiguousarray(rng.normal(size=(4, N, 2, 32)), dtype=np.float64)
    shared = {
        "xy": xy, "sigma": sigma, "group": group, "gaze": gaze,
        "cov": cov, "noise": noise, "modes": modes, "rho": rho,
    }
    localizer = dict(shared, runs=[loc_run], known=known)
    scan = dict(shared, runs=test_runs, context=context)
    O_true = np.ascontiguousarray(np.stack([td["o_true"] for td in test_truths], axis=0), dtype=np.int64)
    truth = {
        "W": W_true,
        "M": M_true,
        "O": O_true,
        "X": X_true,
        "test_truths": test_truths,
    }
    return localizer, scan, truth


def make_smoke_fixture():
    """Shape-only smoke fixture strictly matching CONTRACT.md smoke dimensions."""
    rng = np.random.default_rng(77113)
    V, J, R, B, K, F, P, L, G, E, N, T = 6, 1, 1, 1, 1, 1, 1, 1, 2, 4, 4, 11
    shared = {
        "xy": np.ascontiguousarray(rng.normal(0.0, 1.0, size=(V, 2)), dtype=np.float64),
        "sigma": np.ascontiguousarray(np.full(V, 1.0, dtype=np.float64)),
        "group": np.ascontiguousarray(np.arange(V, dtype=np.int64) % G),
        "noise": np.ascontiguousarray(np.full(V, 0.5, dtype=np.float64)),
        "modes": np.ascontiguousarray(np.full((V, L), 0.2, dtype=np.float64)),
        "rho": np.array(0.15, dtype=np.float64),
        "gaze": np.ascontiguousarray(np.zeros((J, 2), dtype=np.float64)),
        "cov": np.ascontiguousarray(np.eye(128, dtype=np.float64)),
    }

    def make_smoke_run():
        return {
            "slot": np.ascontiguousarray(np.arange(E, dtype=np.int64)),
            "epoch": np.ascontiguousarray(np.zeros(E, dtype=np.int64)),
            "look": np.ascontiguousarray(np.zeros(E, dtype=np.int64)),
            "options": np.ascontiguousarray(np.zeros((K, F), dtype=np.int64)),
            "h": np.ascontiguousarray(rng.normal(0.0, 0.5, size=(G, T, E)), dtype=np.float64),
            "retain": np.ascontiguousarray(np.full(E - 1, 0.5, dtype=np.float64)),
            "strength": np.ascontiguousarray(np.ones(V, dtype=np.float64)),
            "segment": np.ascontiguousarray(np.zeros(T, dtype=np.int64)),
            "leak": np.ascontiguousarray(np.zeros((T, 2), dtype=np.float64)),
            "z": np.ascontiguousarray(np.ones((T, P), dtype=np.float64)),
            "keep": np.ascontiguousarray(np.ones(T, dtype=bool)),
            "y": np.ascontiguousarray(rng.normal(0.0, 0.5, size=(T, V)), dtype=np.float64),
        }

    loc = dict(shared, runs=[make_smoke_run()], known=np.ascontiguousarray(rng.normal(size=(E, 128)), dtype=np.float64))
    scan = dict(shared, runs=[make_smoke_run()], context=np.ascontiguousarray(rng.normal(size=(4, N, 2, 32)), dtype=np.float64))
    return loc, scan


def make_component_subject():
    """Fresh full-scale subject and arbitrary tuning in [-1.2, 1.2] for component check."""
    loc, scan, _ = make_subject(910001, _BASE_CFG)
    rng = np.random.default_rng(910002)
    V = scan["xy"].shape[0]
    mag = rng.uniform(0.55, 1.15, size=V)
    ang = rng.uniform(0.0, 2.0 * np.pi, size=V)
    W_arb = np.ascontiguousarray(
        np.clip(np.column_stack([mag * np.cos(ang), mag * np.sin(ang)]), -1.2, 1.2),
        dtype=np.float64,
    )
    return loc, scan, W_arb


def scored_subject_specs():
    """Deterministic ordered list of 36 (regime_idx, regime_name, subj_idx, seed, cfg)."""
    specs = []
    for r_idx, (r_name, cfg) in enumerate(REGIMES):
        for s_idx in range(SUBJECTS_PER_REGIME):
            seed = 20260101 + 1000 * r_idx + 17 * s_idx
            specs.append((r_idx, r_name, s_idx, seed, cfg))
    return specs
