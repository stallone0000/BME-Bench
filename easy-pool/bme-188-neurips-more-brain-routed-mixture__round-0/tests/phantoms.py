"""Independent 12-regime biomedical phantom generator and normative math helpers."""

import numpy as np
import scipy.linalg as la

GRID_1D = np.linspace(-3.5, 3.5, 8, dtype=np.float64)
GRID_XX, GRID_YY = np.meshgrid(GRID_1D, GRID_1D)
GRID_X = GRID_XX.ravel()  # [64], row 0 is y=-3.5, col 0 is x=-3.5
GRID_Y = GRID_YY.ravel()  # [64]


def build_unit_prfs(xy, sigma, gaze):
    """Exact unit-sum isotropic Gaussian pRFs on the 8x8 display grid [-3.5, 3.5]^2."""
    cx = xy[None, :, 0] + gaze[:, None, 0]  # [J, V]
    cy = xy[None, :, 1] + gaze[:, None, 1]  # [J, V]
    dx = GRID_X[None, None, :] - cx[:, :, None]  # [J, V, 64]
    dy = GRID_Y[None, None, :] - cy[:, :, None]  # [J, V, 64]
    raw = np.exp(-(dx * dx + dy * dy) / (2.0 * (sigma[None, :, None] ** 2)))
    return raw / raw.sum(axis=-1, keepdims=True)


def build_maps(xy, sigma, gaze, W):
    """Normative M [J, V, 128] for given geometry and tuning W [V, 2]."""
    U = build_unit_prfs(xy, sigma, gaze)
    M = np.empty((U.shape[0], U.shape[1], 128), dtype=np.float64)
    M[:, :, :64] = U * W[None, :, 0:1]
    M[:, :, 64:] = U * W[None, :, 1:2]
    return M


def spatial_diffs(X):
    """Concatenated right-minus-left and upper-minus-lower nearest-neighbor diffs per channel."""
    F = X.reshape(-1, 2, 8, 8)
    dh = F[:, :, :, 1:] - F[:, :, :, :-1]
    dv = F[:, :, 1:, :] - F[:, :, :-1, :]
    return np.concatenate([dh.reshape(F.shape[0], -1), dv.reshape(F.shape[0], -1)], axis=1)


def rel_l2(est, truth):
    """Euclidean norm of (est - truth) divided by Euclidean norm of truth."""
    num = float(np.linalg.norm(est - truth))
    den = float(np.linalg.norm(truth))
    return num / den


def compute_clean_bold(scan, M, O, X):
    """Concatenate clean test BOLD across all retained rows of all test runs and all voxels."""
    parts = []
    group = scan["group"]
    V = len(group)
    for r, run in enumerate(scan["runs"]):
        g_idx = run["options"][O[r, run["epoch"]], run["look"]]
        beta = (M[g_idx] @ X[run["slot"]][:, :, None])[:, :, 0]
        hk = run["h"][:, run["keep"], :]
        cl = np.empty((hk.shape[1], V), dtype=np.float64)
        for g in range(hk.shape[0]):
            vg = group == g
            cl[:, vg] = hk[g] @ beta[:, vg]
        parts.append(cl)
    return np.concatenate(parts, axis=0)


def _double_gamma_hrf(t, a1=6.0, b1=1.0, a2=16.0, b2=1.0, c=1.0 / 6.0, delay=0.0):
    tau = t - delay
    out = np.zeros_like(tau, dtype=np.float64)
    m = tau > 0.0
    tm = tau[m]
    g1 = (tm ** (a1 - 1.0)) * np.exp(-tm / b1)
    g1 /= ((a1 - 1.0) * b1) ** (a1 - 1.0) * np.exp(-(a1 - 1.0))
    g2 = (tm ** (a2 - 1.0)) * np.exp(-tm / b2)
    g2 /= ((a2 - 1.0) * b2) ** (a2 - 1.0) * np.exp(-(a2 - 1.0))
    out[m] = g1 - c * g2
    return out


def _make_hrf_tensor(T, onsets, rng, hrf_spread=1.0, scale=1.0, dur=0.0):
    t = np.arange(T, dtype=np.float64)[:, None]
    params = [
        (4.6 - 0.25 * hrf_spread, 0.85, 14.0, 1.0, 0.14, 0.0),
        (6.0, 1.00, 16.0, 1.0, 0.18, 0.2),
        (7.4 + 0.55 * hrf_spread, 1.12, 18.0, 1.05, 0.24, 0.45 * hrf_spread),
    ]
    h = np.zeros((3, T, len(onsets)), dtype=np.float64)
    grid = np.linspace(0.0, 32.0, 321)
    for g, (a1, b1, a2, b2, c, d) in enumerate(params):
        a1_j = a1 * rng.uniform(0.97, 1.03)
        b1_j = b1 * rng.uniform(0.97, 1.03)
        peak = float(np.max(_double_gamma_hrf(grid, a1=a1_j, b1=b1_j, a2=a2, b2=b2, c=c, delay=d)))
        if dur > 0.0:
            sub = np.linspace(0.0, dur, 3)
            val = sum(
                _double_gamma_hrf(t - (onsets[None, :] + s), a1=a1_j, b1=b1_j, a2=a2, b2=b2, c=c, delay=d)
                for s in sub
            ) / 3.0
        else:
            val = _double_gamma_hrf(t - onsets[None, :], a1=a1_j, b1=b1_j, a2=a2, b2=b2, c=c, delay=d)
        h[g] = scale * (val / peak)
    return h


def _make_cov(ell=1.22, ch_corr=0.35, aniso=1.0, theta=0.0, nugget=0.003, kernel="rbf"):
    coords = np.stack([GRID_X, GRID_Y], axis=-1)
    ct, st = np.cos(theta), np.sin(theta)
    rot_m = np.array([[ct, -st], [st, ct]], dtype=np.float64)
    rot = coords @ rot_m.T
    rot[:, 0] /= ell
    rot[:, 1] /= ell * aniso
    d2 = np.sum((rot[:, None, :] - rot[None, :, :]) ** 2, axis=-1)
    if kernel == "rbf":
        K_sp = (1.0 - nugget) * np.exp(-0.5 * d2) + nugget * np.eye(64)
    elif kernel == "mix":
        K_sp = (1.0 - nugget) * (0.75 * np.exp(-0.5 * d2) + 0.25 * np.exp(-0.18 * d2)) + nugget * np.eye(64)
    else:
        s5 = np.sqrt(5.0 * d2)
        K_sp = (1.0 - nugget) * (1.0 + s5 + (5.0 / 3.0) * d2) * np.exp(-s5) + nugget * np.eye(64)
    C_ch = np.array([[1.0, ch_corr], [ch_corr, 1.0]], dtype=np.float64)
    cov = np.kron(C_ch, K_sp)
    cov = 0.5 * (cov + cov.T)
    return cov


def _make_nuisance(T, rng):
    t = np.linspace(-1.0, 1.0, T, dtype=np.float64)
    z = np.zeros((T, 6), dtype=np.float64)
    z[:, 0] = 1.0
    z[:, 1] = t
    z[:, 2] = 0.5 * (3.0 * t * t - 1.0)
    f1 = rng.uniform(0.06, 0.14)
    p1 = rng.uniform(0.0, 2.0 * np.pi)
    idx = np.arange(T, dtype=np.float64)
    z[:, 3] = np.sin(2.0 * np.pi * f1 * idx + p1)
    z[:, 4] = np.cos(2.0 * np.pi * f1 * idx + p1)
    rw = np.cumsum(rng.normal(0.0, 0.25, size=T))
    rw -= rw.mean()
    rw /= rw.std() + 1e-8
    z[:, 5] = rw
    return z


def _sample_ar1_spatial_noise(T, rho, noise, modes, rng):
    V, L = modes.shape
    innov = rng.normal(size=(T, V)) * noise[None, :] + rng.normal(size=(T, L)) @ modes.T
    eps = np.empty((T, V), dtype=np.float64)
    eps[0] = innov[0]
    s = np.sqrt(max(0.0, 1.0 - rho * rho))
    for t in range(1, T):
        eps[t] = rho * eps[t - 1] + s * innov[t]
    return eps


# 12 distinct adversarial biomedical fMRI regimes (2 subjects each = 24 scored subjects)
REGIMES = [
    dict(
        name="R01_baseline_balanced",
        n_lo=0.150, n_hi=0.215, L=6, m_sd=0.65, rho=0.30, cens=0.05, fp=0.035, fsd=1.40,
        gstep=0.90, isi_l=2.1, isi_t=1.60, lsc=1.50, ell=1.24, ch=0.35, aniso=1.00, kern="rbf",
        nug=0.003, s_lo=0.47, s_hi=0.78, g_sd=2.5, asym=False, hsp=1.0, epsp=24,
    ),
    dict(
        name="R02_high_ar1_censoring",
        n_lo=0.142, n_hi=0.205, L=6, m_sd=0.70, rho=0.66, cens=0.16, fp=0.035, fsd=1.50,
        gstep=0.90, isi_l=2.1, isi_t=1.60, lsc=1.54, ell=1.24, ch=0.30, aniso=1.00, kern="rbf",
        nug=0.003, s_lo=0.47, s_hi=0.78, g_sd=3.0, asym=False, hsp=1.0, epsp=24,
    ),
    dict(
        name="R03_heavy_slice_faults",
        n_lo=0.142, n_hi=0.205, L=6, m_sd=0.65, rho=0.25, cens=0.05, fp=0.082, fsd=1.85,
        gstep=0.90, isi_l=2.1, isi_t=1.60, lsc=1.54, ell=1.24, ch=0.35, aniso=1.00, kern="rbf",
        nug=0.003, s_lo=0.47, s_hi=0.78, g_sd=2.5, asym=False, hsp=1.0, epsp=24,
    ),
    dict(
        name="R04_strong_physio_modes",
        n_lo=0.150, n_hi=0.215, L=10, m_sd=1.35, rho=0.35, cens=0.06, fp=0.040, fsd=1.55,
        gstep=0.90, isi_l=2.1, isi_t=1.60, lsc=1.54, ell=1.24, ch=0.35, aniso=1.00, kern="rbf",
        nug=0.003, s_lo=0.47, s_hi=0.78, g_sd=3.0, asym=False, hsp=1.0, epsp=24,
    ),
    dict(
        name="R05_tight_gaze_shifts",
        n_lo=0.142, n_hi=0.205, L=6, m_sd=0.70, rho=0.30, cens=0.06, fp=0.040, fsd=1.50,
        gstep=0.52, isi_l=2.1, isi_t=1.60, lsc=1.50, ell=1.22, ch=0.30, aniso=1.00, kern="rbf",
        nug=0.003, s_lo=0.46, s_hi=0.76, g_sd=2.5, asym=False, hsp=1.0, epsp=16,
    ),
    dict(
        name="R06_rapid_hrf_overlap",
        n_lo=0.135, n_hi=0.190, L=6, m_sd=0.70, rho=0.40, cens=0.06, fp=0.040, fsd=1.50,
        gstep=0.85, isi_l=2.0, isi_t=1.35, lsc=1.52, ell=1.26, ch=0.35, aniso=1.00, kern="rbf",
        nug=0.003, s_lo=0.47, s_hi=0.78, g_sd=3.0, asym=False, hsp=1.4, epsp=24,
    ),
    dict(
        name="R07_cross_channel_aniso",
        n_lo=0.150, n_hi=0.215, L=6, m_sd=0.70, rho=0.30, cens=0.05, fp=0.040, fsd=1.50,
        gstep=0.90, isi_l=2.1, isi_t=1.60, lsc=1.56, ell=1.14, ch=-0.65, aniso=1.45, kern="rbf",
        nug=0.003, s_lo=0.47, s_hi=0.78, g_sd=2.5, asym=False, hsp=1.0, epsp=24,
    ),
    dict(
        name="R08_broad_prf_deconv",
        n_lo=0.135, n_hi=0.190, L=6, m_sd=0.70, rho=0.30, cens=0.05, fp=0.040, fsd=1.50,
        gstep=0.95, isi_l=2.1, isi_t=1.60, lsc=1.54, ell=1.38, ch=0.40, aniso=1.00, kern="mix",
        nug=0.002, s_lo=0.61, s_hi=0.95, g_sd=2.5, asym=False, hsp=1.0, epsp=24,
    ),
    dict(
        name="R09_asymmetric_coverage",
        n_lo=0.142, n_hi=0.200, L=6, m_sd=0.70, rho=0.30, cens=0.06, fp=0.040, fsd=1.50,
        gstep=1.10, isi_l=2.1, isi_t=1.60, lsc=1.54, ell=1.30, ch=0.35, aniso=1.00, kern="rbf",
        nug=0.003, s_lo=0.49, s_hi=0.80, g_sd=2.5, asym=True, hsp=1.0, epsp=24,
    ),
    dict(
        name="R10_severe_nuisance_hetero",
        n_lo=0.108, n_hi=0.255, L=8, m_sd=0.80, rho=0.45, cens=0.08, fp=0.045, fsd=1.60,
        gstep=0.90, isi_l=2.1, isi_t=1.60, lsc=1.56, ell=1.26, ch=0.35, aniso=1.00, kern="rbf",
        nug=0.003, s_lo=0.47, s_hi=0.78, g_sd=9.0, asym=False, hsp=1.0, epsp=24,
    ),
    dict(
        name="R11_compound_faults_modes",
        n_lo=0.142, n_hi=0.200, L=10, m_sd=1.30, rho=0.35, cens=0.06, fp=0.078, fsd=1.85,
        gstep=0.85, isi_l=2.1, isi_t=1.60, lsc=1.62, ell=1.24, ch=0.45, aniso=1.00, kern="rbf",
        nug=0.003, s_lo=0.47, s_hi=0.78, g_sd=3.5, asym=False, hsp=1.0, epsp=24,
    ),
    dict(
        name="R12_compound_all_stresses",
        n_lo=0.135, n_hi=0.190, L=8, m_sd=1.10, rho=0.60, cens=0.11, fp=0.068, fsd=1.75,
        gstep=0.95, isi_l=2.0, isi_t=1.65, lsc=1.66, ell=1.20, ch=-0.55, aniso=1.35, kern="mix",
        nug=0.003, s_lo=0.49, s_hi=0.82, g_sd=2.5, asym=False, hsp=1.20, epsp=30,
    ),
]


def generate_subject(cfg, seed):
    """Generate one deterministic phantom subject obeying every CONTRACT.md invariant."""
    rng = np.random.default_rng(seed)
    V, J, R, N, E_loc, B, K, F, G, P = 384, 25, 3, 48, 72, 2, 5, 5, 3, 6

    if cfg["asym"]:
        sign = float(rng.choice([-1.0, 1.0]))
        xy = rng.uniform(-3.5, 3.5, size=(V, 2))
        m_sh = rng.random(V) < 0.45
        xy[m_sh, 0] = rng.uniform(-0.3, 3.5, size=int(m_sh.sum())) * sign
    else:
        xy = rng.uniform(-3.6, 3.6, size=(V, 2))
    ecc = np.linalg.norm(xy, axis=1)
    sigma = cfg["s_lo"] + (cfg["s_hi"] - cfg["s_lo"]) * (ecc / 5.0) + rng.uniform(-0.03, 0.03, size=V)
    sigma = np.clip(sigma, 0.42, 1.8)
    group = rng.integers(0, G, size=V, dtype=np.int64)

    g1d = (np.arange(5, dtype=np.float64) - 2.0) * cfg["gstep"]
    gx, gy = np.meshgrid(g1d, g1d)
    gaze = np.stack([gx.ravel(), gy.ravel()], axis=-1) + rng.uniform(-0.03, 0.03, size=(J, 2))

    mag = rng.uniform(0.62, 1.38, size=V)
    ang = rng.uniform(0.0, 2.0 * np.pi, size=V)
    W_true = np.stack([mag * np.cos(ang), mag * np.sin(ang)], axis=-1)

    M_true = build_maps(xy, sigma, gaze, W_true)

    theta = float(rng.uniform(0.0, np.pi))
    cov = _make_cov(
        ell=cfg["ell"], ch_corr=cfg["ch"], aniso=cfg["aniso"], theta=theta, nugget=cfg["nug"], kernel=cfg["kern"]
    )
    L_cov = la.cholesky(cov, lower=True)

    known = rng.normal(size=(E_loc, 128)) @ L_cov.T
    while True:
        X_true = rng.normal(size=(N, 128)) @ L_cov.T
        if float(np.max(np.abs(X_true))) < 7.0:
            break

    noise = rng.uniform(cfg["n_lo"], cfg["n_hi"], size=V)
    L = cfg["L"]
    raw_modes = rng.normal(size=(V, L))
    raw_modes[:, 0] = 1.0 + 0.25 * rng.normal(size=V)
    raw_modes /= np.linalg.norm(raw_modes, axis=0, keepdims=True)
    weights = np.geomspace(1.0, 0.35, L)
    weights /= np.linalg.norm(weights)
    modes = raw_modes * (cfg["m_sd"] * np.sqrt(V) * weights[None, :])
    rho = np.array(cfg["rho"], dtype=np.float64)

    def make_options():
        orig_2d = np.array([[0, 0], [1, 0], [-1, 0], [0, 1], [0, -1]], dtype=np.int64)
        look_2d = np.array([[0, 0], [1, 0], [-1, 0], [0, 1], [0, -1]], dtype=np.int64)
        op = rng.permutation(5)
        lp = rng.permutation(5)
        opts = np.zeros((5, 5), dtype=np.int64)
        for k in range(5):
            for f in range(5):
                ix = int(orig_2d[op[k], 0] + look_2d[lp[f], 0] + 2)
                iy = int(orig_2d[op[k], 1] + look_2d[lp[f], 1] + 2)
                opts[k, f] = iy * 5 + ix
        assert len({tuple(row) for row in opts}) == 5
        return opts

    def make_run(X_fields, O_row, is_loc=False):
        E = X_fields.shape[0]
        isi = cfg["isi_l"] if is_loc else cfg["isi_t"]
        gaps = rng.uniform(0.75 * isi, 1.25 * isi, size=E)
        onsets = np.cumsum(gaps) + rng.uniform(1.0, 2.5)
        T = int(np.ceil(onsets[-1] + 12.0))
        h = _make_hrf_tensor(
            T, onsets, rng, hrf_spread=cfg["hsp"], scale=(cfg["lsc"] if is_loc else 1.0), dur=(1.0 if is_loc else 0.0)
        )
        slot = rng.permutation(E).astype(np.int64)
        epoch = np.zeros(E, dtype=np.int64)
        split = E // 2 if is_loc else cfg["epsp"]
        epoch[split:] = 1
        look = rng.integers(0, F, size=E, dtype=np.int64)
        options = make_options()

        gaze_idx = options[O_row[epoch], look]
        beta = (M_true[gaze_idx] @ X_fields[slot][:, :, None])[:, :, 0]
        clean = np.zeros((T, V), dtype=np.float64)
        for g in range(G):
            vg = group == g
            clean[:, vg] = h[g] @ beta[:, vg]

        while True:
            z = _make_nuisance(T, rng)
            keep = np.ones(T, dtype=bool)
            if cfg["cens"] > 0:
                n_drop = int(round(T * cfg["cens"]))
                while int((~keep).sum()) < n_drop:
                    blen = int(rng.integers(1, 5))
                    pos = int(rng.integers(2, T - 2))
                    keep[pos : min(T - 1, pos + blen)] = False
            if np.linalg.cond(z[keep]) < 50.0:
                break

        gamma = rng.normal(0.0, cfg["g_sd"], size=(P, V))
        eps = _sample_ar1_spatial_noise(T, float(rho), noise, modes, rng)

        fault = np.zeros((T, V), dtype=np.float64)
        fault_mask = rng.random((T, 16)) < cfg["fp"]
        for t in range(T):
            for s in range(16):
                if fault_mask[t, s]:
                    sd = float(np.clip(rng.uniform(0.85 * cfg["fsd"], 1.15 * cfg["fsd"]), 1.0, 2.0))
                    fault[t, 24 * s : 24 * (s + 1)] = rng.normal(0.0, sd, size=24)

        y = clean + z @ gamma + eps + fault
        y[~keep] = 0.0
        run = dict(
            slot=np.ascontiguousarray(slot, dtype=np.int64),
            epoch=np.ascontiguousarray(epoch, dtype=np.int64),
            look=np.ascontiguousarray(look, dtype=np.int64),
            options=np.ascontiguousarray(options, dtype=np.int64),
            h=np.ascontiguousarray(h, dtype=np.float64),
            z=np.ascontiguousarray(z, dtype=np.float64),
            keep=np.ascontiguousarray(keep, dtype=bool),
            y=np.ascontiguousarray(y, dtype=np.float64),
        )
        return run, clean

    loc_run, _ = make_run(known, np.array([0, 0], dtype=np.int64), is_loc=True)
    O_true = np.zeros((R, B), dtype=np.int64)
    O_true[0, :] = 0
    for r in range(1, R):
        O_true[r, 0] = int(rng.integers(0, K))
        O_true[r, 1] = int(rng.integers(0, K))
        if O_true[r, 0] == 0 and O_true[r, 1] == 0:
            O_true[r, int(rng.integers(0, B))] = int(rng.integers(1, K))

    test_runs, clean_tests = [], []
    for r in range(R):
        run, cl = make_run(X_true, O_true[r], is_loc=False)
        test_runs.append(run)
        clean_tests.append(cl)

    def make_shared_copy():
        return dict(
            xy=np.ascontiguousarray(xy.copy(), dtype=np.float64),
            sigma=np.ascontiguousarray(sigma.copy(), dtype=np.float64),
            group=np.ascontiguousarray(group.copy(), dtype=np.int64),
            gaze=np.ascontiguousarray(gaze.copy(), dtype=np.float64),
            cov=np.ascontiguousarray(cov.copy(), dtype=np.float64),
            noise=np.ascontiguousarray(noise.copy(), dtype=np.float64),
            modes=np.ascontiguousarray(modes.copy(), dtype=np.float64),
            rho=np.array(float(rho), dtype=np.float64),
        )

    localizer = dict(make_shared_copy(), runs=[loc_run], known=np.ascontiguousarray(known, dtype=np.float64))
    context = np.ascontiguousarray(rng.normal(size=(4, N, 2, 32)), dtype=np.float64)
    scan = dict(make_shared_copy(), runs=test_runs, context=context)
    truth = dict(
        W=W_true,
        M=M_true,
        O=O_true,
        X=X_true,
        clean_bold=np.concatenate([cl[run["keep"]] for cl, run in zip(clean_tests, test_runs)], axis=0),
    )
    return localizer, scan, truth


def make_smoke_fixture():
    """Shape-only small fixture matching CONTRACT.md smoke specification (B=1, K=F=1)."""
    rng = np.random.default_rng(137)
    shared = dict(
        xy=np.ascontiguousarray(rng.normal(size=(6, 2)), dtype=np.float64),
        sigma=np.ones(6, dtype=np.float64),
        group=np.ascontiguousarray(np.arange(6, dtype=np.int64) % 2, dtype=np.int64),
        noise=np.ones(6, dtype=np.float64),
        modes=np.ones((6, 1), dtype=np.float64),
        rho=np.array(0.15, dtype=np.float64),
        gaze=np.zeros((1, 2), dtype=np.float64),
        cov=np.eye(128, dtype=np.float64),
    )

    def make_small_run():
        return dict(
            y=np.ascontiguousarray(rng.normal(size=(12, 6)), dtype=np.float64),
            h=np.ascontiguousarray(rng.normal(size=(2, 12, 4)), dtype=np.float64),
            z=np.ones((12, 1), dtype=np.float64),
            keep=np.ones(12, dtype=bool),
            epoch=np.zeros(4, dtype=np.int64),
            options=np.array([[0]], dtype=np.int64),
            slot=np.arange(4, dtype=np.int64),
            look=np.zeros(4, dtype=np.int64),
        )

    loc = dict({k: v.copy() for k, v in shared.items()}, runs=[make_small_run()], known=rng.normal(size=(4, 128)))
    scn = dict(
        {k: v.copy() for k, v in shared.items()},
        runs=[make_small_run()],
        context=rng.normal(size=(4, 4, 2, 32)),
    )
    return loc, scn
