"""Independent hidden phantom generator and exact forward physics for verification."""
import numpy as np

THRESHOLDS = {
    "W":  (0.0433, 0.0468),
    "X":  (0.1955, 0.2050),
    "dX": (0.3710, 0.3820),
    "S":  (0.0438, 0.0473),
    "D":  (0.0625, 0.0675),
    "C":  (0.1390, 0.1475),
}

REGIMES = [
    dict(
        name="R0_balanced_coupled",
        noise_range=(0.070, 0.095), mode_L=4, mode_scale=0.064, rho_range=(0.25, 0.40),
        strength_range=(0.55, 0.95), tonic_range=(0.50, 0.90),
        tau_fast=4.8, tau_slow=18.0, rest_range=(0.55, 0.72),
        base_range=(0.14, 0.24), divert_range=(0.22, 0.36),
        leak_base=(0.12, 0.30), n_seg=4, censor_rate=0.07,
        fault_rate=0.035, fault_std=(1.1, 1.5),
        ell=1.26, nugget=0.005, hrf_gain=1.20, isi=(1.9, 2.5),
        shifts=(0, 5, 11), gaze_scale=0.95, sigma_base=(0.52, 0.065),
    ),
    dict(
        name="R1_heavy_carryover_adapt",
        noise_range=(0.061, 0.082), mode_L=4, mode_scale=0.055, rho_range=(0.22, 0.38),
        strength_range=(1.05, 1.65), tonic_range=(1.15, 1.80),
        tau_fast=7.5, tau_slow=28.0, rest_range=(0.74, 0.88),
        base_range=(0.12, 0.22), divert_range=(0.26, 0.42),
        leak_base=(0.12, 0.28), n_seg=4, censor_rate=0.07,
        fault_rate=0.030, fault_std=(1.1, 1.5),
        ell=1.26, nugget=0.005, hrf_gain=1.35, isi=(1.8, 2.3),
        shifts=(0, 4, 10), gaze_scale=0.95, sigma_base=(0.52, 0.065),
    ),
    dict(
        name="R2_venous_drainage_shift",
        noise_range=(0.066, 0.090), mode_L=4, mode_scale=0.062, rho_range=(0.25, 0.42),
        strength_range=(0.55, 0.90), tonic_range=(0.55, 0.95),
        tau_fast=5.0, tau_slow=20.0, rest_range=(0.58, 0.75),
        base_range=(0.26, 0.38), divert_range=(0.34, 0.48),
        leak_base=(0.12, 0.28), n_seg=4, censor_rate=0.07,
        fault_rate=0.035, fault_std=(1.1, 1.5),
        ell=1.26, nugget=0.005, hrf_gain=1.25, isi=(1.9, 2.5),
        shifts=(0, 6, 13), gaze_scale=0.95, sigma_base=(0.52, 0.065),
    ),
    dict(
        name="R3_severe_sms_aliasing",
        noise_range=(0.066, 0.088), mode_L=4, mode_scale=0.060, rho_range=(0.25, 0.40),
        strength_range=(0.55, 0.95), tonic_range=(0.50, 0.90),
        tau_fast=4.8, tau_slow=18.0, rest_range=(0.55, 0.72),
        base_range=(0.14, 0.24), divert_range=(0.22, 0.36),
        leak_base=(0.24, 0.44), n_seg=6, censor_rate=0.08,
        fault_rate=0.035, fault_std=(1.1, 1.5),
        ell=1.26, nugget=0.005, hrf_gain=1.25, isi=(1.9, 2.5),
        shifts=(1, 7, 15), gaze_scale=0.95, sigma_base=(0.52, 0.065),
    ),
    dict(
        name="R4_corr_noise_censoring",
        noise_range=(0.061, 0.082), mode_L=6, mode_scale=0.115, rho_range=(0.55, 0.68),
        strength_range=(0.55, 0.95), tonic_range=(0.50, 0.90),
        tau_fast=5.0, tau_slow=20.0, rest_range=(0.60, 0.76),
        base_range=(0.14, 0.24), divert_range=(0.22, 0.36),
        leak_base=(0.12, 0.30), n_seg=4, censor_rate=0.16,
        fault_rate=0.030, fault_std=(1.1, 1.5),
        ell=1.26, nugget=0.005, hrf_gain=1.25, isi=(1.9, 2.5),
        shifts=(0, 5, 11), gaze_scale=0.95, sigma_base=(0.52, 0.065),
    ),
    dict(
        name="R5_slab_faults_gaze_drift",
        noise_range=(0.065, 0.090), mode_L=4, mode_scale=0.064, rho_range=(0.25, 0.42),
        strength_range=(0.60, 1.00), tonic_range=(0.55, 0.95),
        tau_fast=5.0, tau_slow=20.0, rest_range=(0.58, 0.75),
        base_range=(0.14, 0.24), divert_range=(0.22, 0.36),
        leak_base=(0.14, 0.32), n_seg=5, censor_rate=0.08,
        fault_rate=0.078, fault_std=(1.5, 2.0),
        ell=1.26, nugget=0.005, hrf_gain=1.25, isi=(1.9, 2.5),
        shifts=(2, 8, 14), gaze_scale=1.18, sigma_base=(0.52, 0.065),
    ),
]


def build_maps(xy, sigma, gaze, W):
    g_pts = np.linspace(-3.5, 3.5, 8)
    xx, yy = np.meshgrid(g_pts, g_pts)
    gx, gy = xx.ravel(), yy.ravel()
    cx = gaze[:, None, 0] + xy[None, :, 0]
    cy = gaze[:, None, 1] + xy[None, :, 1]
    d2 = (gx[None, None, :] - cx[:, :, None]) ** 2 + (gy[None, None, :] - cy[:, :, None]) ** 2
    d2_min = d2.min(axis=-1, keepdims=True)
    kern = np.exp(-(d2 - d2_min) / (2.0 * sigma[None, :, None] ** 2))
    g = kern / kern.sum(axis=-1, keepdims=True)
    J, V = gaze.shape[0], xy.shape[0]
    M = np.empty((J, V, 128), dtype=np.float64)
    M[:, :, :64] = g * W[None, :, 0:1]
    M[:, :, 64:] = g * W[None, :, 1:2]
    return np.ascontiguousarray(M)


def forward_runs(runs, group, M, O, U):
    V = M.shape[1]
    S_prev = np.zeros(V, dtype=np.float64)
    D_list, S_list = [], []
    for r, run in enumerate(runs):
        slot = run["slot"]
        j = run["options"][O[r, run["epoch"]], run["look"]]
        E = len(slot)
        d = np.einsum("evk,ek->ev", M[j], U[slot])
        H = (d * d) / (0.64 + d * d)
        strength, tonic = run["strength"], run["tonic"]
        retain, wash = run["retain"], run["wash"]
        base, divert = run["base"], run["divert"]
        drain, h, delayed = run["drain"], run["h"], run["delayed"]
        T = h.shape[1]
        Q_cur = np.zeros(V, dtype=np.float64)
        S_cur = S_prev.copy()
        b = np.empty((E, V), dtype=np.float64)
        B_del = np.empty((E, V), dtype=np.float64)
        S_pre = np.empty((E, V), dtype=np.float64)
        for e in range(E):
            S_pre[e] = S_cur
            be = d[e] / (1.0 + strength * Q_cur + tonic * S_cur)
            b[e] = be
            B_del[e] = be * (base + divert * (0.6 * H[e] + 0.4 * S_cur))
            if e < E - 1:
                Q_cur = retain[e] * Q_cur + (1.0 - retain[e]) * H[e]
            S_cur = wash[e] * S_cur + (1.0 - wash[e]) * H[e]
        S_prev = float(run["rest"]) * S_cur
        b_prompt = b - B_del
        D = np.zeros((T, V), dtype=np.float64)
        for g in range(h.shape[0]):
            idx = np.where(group == g)[0]
            if len(idx):
                D[:, idx] += h[g] @ b_prompt[:, idx]
                D[:, drain[idx]] += delayed[g] @ B_del[:, idx]
        D_list.append(D)
        S_list.append(S_pre)
    return D_list, S_list


def apply_mixing(D, run, u_seg, a_seg):
    seg, leak, alias = run["segment"], run["leak"], run["alias"]
    A = np.empty_like(D)
    for s in range(int(seg.max()) + 1):
        m = (seg == s)
        f = leak[m, u_seg[s]][:, None]
        A[m] = (1.0 - f) * D[m] + f * D[m][:, alias[a_seg[s]]]
    return A


def spatial_diffs(X):
    G = X.reshape(X.shape[0], 2, 8, 8)
    dh = G[:, :, :, 1:] - G[:, :, :, :-1]
    dv = G[:, :, 1:, :] - G[:, :, :-1, :]
    return np.concatenate([dh.ravel(), dv.ravel()])


def rel_err(a, b):
    denom = float(np.linalg.norm(b))
    assert denom > 0.0, "Zero denominator in relative error"
    return float(np.linalg.norm(a - b) / denom)


def _double_gamma(t, peak=5.4, under=14.0, p_disp=0.9, u_disp=1.1, ratio=0.22):
    out = np.zeros_like(t, dtype=np.float64)
    m = t > 0
    tm = t[m]
    a1 = peak / p_disp + 1.0
    a2 = under / u_disp + 1.0
    g1 = np.exp((a1 - 1.0) * np.log(tm / peak) - (tm - peak) / p_disp)
    g2 = np.exp((a2 - 1.0) * np.log(tm / under) - (tm - under) / u_disp)
    val = g1 - ratio * g2
    mx = np.max(np.abs(val)) if val.size else 1.0
    if mx > 0.0:
        val /= mx
    out[m] = val
    return out


def _make_hrf_bank(rng, E, onset_isi, class_params, delayed_shift, hrf_gain):
    onsets = 1.5 + np.cumsum(rng.uniform(onset_isi[0], onset_isi[1], size=E)) - onset_isi[0]
    T = int(np.ceil(onsets[-1] + 17))
    t_grid = np.arange(T, dtype=np.float64)[:, None] - onsets[None, :]
    G = len(class_params)
    h = np.empty((G, T, E), dtype=np.float64)
    delayed = np.empty((G, T, E), dtype=np.float64)
    for g, (pk, un, pd, ud, rat) in enumerate(class_params):
        h[g] = hrf_gain * _double_gamma(t_grid, pk, un, pd, ud, rat)
        delayed[g] = hrf_gain * 0.92 * _double_gamma(
            t_grid - delayed_shift[g], pk + 0.9, un + 2.0, pd * 1.25, ud * 1.2, rat * 0.8
        )
    return np.ascontiguousarray(h), np.ascontiguousarray(delayed), onsets, T


def _make_cov(ell=1.26, cross_ch=0.22, nugget=0.005):
    g_pts = np.linspace(-3.5, 3.5, 8)
    xx, yy = np.meshgrid(g_pts, g_pts)
    pts = np.stack([xx.ravel(), yy.ravel()], axis=-1)
    d2 = np.sum((pts[:, None, :] - pts[None, :, :]) ** 2, axis=-1)
    K = (1.0 - nugget) * np.exp(-d2 / (2.0 * ell * ell)) + nugget * np.eye(64)
    C = np.zeros((128, 128), dtype=np.float64)
    C[:64, :64] = K
    C[64:, 64:] = K
    C[:64, 64:] = cross_ch * K
    C[64:, :64] = cross_ch * K
    return np.ascontiguousarray(C)


def _draw_fields(rng, cov, n):
    L = np.linalg.cholesky(cov)
    while True:
        X = rng.standard_normal((n, 128)) @ L.T
        if np.max(np.abs(X)) < 7.0:
            return np.ascontiguousarray(X)


def _make_within_slab_drain(rng, V=384, slab_size=24):
    drain = np.empty(V, dtype=np.int64)
    for s in range(V // slab_size):
        base = s * slab_size
        while True:
            perm = rng.permutation(slab_size)
            if np.all(perm != np.arange(slab_size)):
                break
        drain[base:base + slab_size] = base + perm
    return drain


def _make_alias(V=384, slab_size=24, shifts=(0, 5, 11)):
    alias = np.empty((3, V), dtype=np.int64)
    n_pairs = (V // slab_size) // 2
    for a, sh in enumerate(shifts):
        for k in range(n_pairs):
            b1 = k * slab_size
            b2 = (k + n_pairs) * slab_size
            for i in range(slab_size):
                j = (i + sh) % slab_size
                alias[a, b1 + i] = b2 + j
                alias[a, b2 + j] = b1 + i
    return alias


def _assert_contract_invariants(localizer, scan, W_true, X_true):
    V = 384
    w_norm = np.linalg.norm(W_true, axis=1)
    assert np.all((w_norm >= 0.6) & (w_norm <= 1.4)), "W norm out of [0.6, 1.4]"
    assert np.max(np.abs(X_true)) < 7.0 and np.max(np.abs(localizer["known"])) < 7.0
    rho = float(scan["rho"])
    assert 0.0 < rho < 0.7 and scan["rho"].shape == ()
    for run in localizer["runs"] + scan["runs"]:
        assert np.all((run["retain"] > 0) & (run["retain"] < 1))
        assert np.all((run["wash"] > 0) & (run["wash"] < 1))
        assert 0.0 < float(run["rest"]) < 1.0 and run["rest"].shape == ()
        assert np.all(run["base"] >= 0) and np.all(run["divert"] >= 0)
        assert np.all(run["base"] + run["divert"] < 1.0)
        assert np.all((run["drain"] // 24) == (np.arange(V) // 24))
        assert len(np.unique(run["drain"])) == V
        for a in range(3):
            p = run["alias"][a]
            assert np.array_equal(p[p], np.arange(V)), "alias not involution"
            assert np.all(((p // 24) ^ 8) == (np.arange(V) // 24)), "alias not paired slab"
        assert np.all((run["leak"] >= 0.0) & (run["leak"] < 0.5))
        assert np.all(run["y"][~run["keep"]] == 0.0)
        opts = run["options"]
        assert len({tuple(row) for row in opts}) == opts.shape[0]


def generate_subject(seed, cfg, W_override=None):
    rng = np.random.default_rng(seed)
    V, J, R, B, K, F, G, N, E_loc, P = 384, 25, 3, 2, 5, 5, 3, 48, 72, 6
    grid_side = 16
    gx = np.linspace(-3.35, 3.35, grid_side)
    gy = np.linspace(-3.35, 3.35, grid_side)
    xx, yy = np.meshgrid(gx, gy)
    base_pts = np.stack([xx.ravel(), yy.ravel()], axis=-1)
    extra_pts = rng.uniform(-3.35, 3.35, size=(V - len(base_pts), 2))
    xy = np.vstack([base_pts, extra_pts]) + rng.normal(0, 0.16, size=(V, 2))
    xy = np.ascontiguousarray(np.clip(xy, -3.5, 3.5))
    rng.shuffle(xy)
    ecc = np.hypot(xy[:, 0], xy[:, 1])
    s0, s1 = cfg["sigma_base"]
    sigma = np.ascontiguousarray(np.clip(s0 + s1 * ecc + rng.uniform(-0.05, 0.05, size=V), 0.42, 0.95))
    group = np.ascontiguousarray(rng.integers(0, G, size=V, dtype=np.int64))

    s = cfg["gaze_scale"]
    origins = np.array([[0.0, 0.0], [s, 0.0], [-s, 0.0], [0.0, s], [0.0, -s]])
    readings = np.array([[0.0, 0.0], [0.55, 0.55], [-0.55, 0.55], [-0.55, -0.55], [0.55, -0.55]])
    gaze = (origins[:, None, :] + readings[None, :, :]).reshape(J, 2)
    gaze += rng.normal(0, 0.05, size=(J, 2))
    gaze_perm = rng.permutation(J)
    gaze = np.ascontiguousarray(gaze[gaze_perm])
    inv_perm = np.argsort(gaze_perm)
    base_options = inv_perm[np.arange(J).reshape(K, F)].astype(np.int64)

    cross_ch = float(rng.uniform(-0.22, 0.28))
    cov = _make_cov(ell=cfg["ell"], cross_ch=cross_ch, nugget=cfg["nugget"])
    known = _draw_fields(rng, cov, E_loc)
    X_true = _draw_fields(rng, cov, N)

    mag = rng.uniform(0.62, 1.38, size=V)
    ang = rng.uniform(0, 2 * np.pi, size=V)
    W_loc = np.ascontiguousarray(np.stack([mag * np.cos(ang), mag * np.sin(ang)], axis=-1))
    W_scan = np.ascontiguousarray(W_override) if W_override is not None else W_loc
    M_loc = build_maps(xy, sigma, gaze, W_loc)
    M_scan = build_maps(xy, sigma, gaze, W_scan)

    noise = np.ascontiguousarray(rng.uniform(cfg["noise_range"][0], cfg["noise_range"][1], size=V))
    L = cfg["mode_L"]
    modes = np.ascontiguousarray(rng.normal(0, cfg["mode_scale"] / np.sqrt(L), size=(V, L)))
    rho = np.array(rng.uniform(cfg["rho_range"][0], cfg["rho_range"][1]), dtype=np.float64)

    class_params = [
        (4.3, 12.0, 0.80, 1.0, 0.20),
        (5.4, 14.0, 0.90, 1.1, 0.24),
        (6.6, 16.5, 1.05, 1.25, 0.26),
    ]
    delayed_shift = [2.0, 2.7, 3.4]

    def make_run_meta(E):
        h, delayed, onsets, T = _make_hrf_bank(rng, E, cfg["isi"], class_params, delayed_shift, cfg["hrf_gain"])
        slot = np.ascontiguousarray(rng.permutation(E).astype(np.int64))
        split = E // 2 + int(rng.integers(-3, 4))
        epoch = np.zeros(E, dtype=np.int64)
        epoch[split:] = 1
        look = np.ascontiguousarray(rng.integers(0, F, size=E, dtype=np.int64))
        opt_rows = np.arange(K)
        opt_rows[1:] = rng.permutation(opt_rows[1:])
        options = np.ascontiguousarray(base_options[opt_rows])

        dt = np.diff(onsets)
        dt_end = max(2.0, float(T - onsets[-1]))
        retain = np.ascontiguousarray(np.exp(-dt / cfg["tau_fast"]))
        wash = np.ascontiguousarray(np.exp(-np.append(dt, dt_end) / cfg["tau_slow"]))
        rest = np.array(rng.uniform(cfg["rest_range"][0], cfg["rest_range"][1]), dtype=np.float64)

        strength = np.ascontiguousarray(rng.uniform(cfg["strength_range"][0], cfg["strength_range"][1], size=V))
        tonic = np.ascontiguousarray(rng.uniform(cfg["tonic_range"][0], cfg["tonic_range"][1], size=V))
        base = np.ascontiguousarray(rng.uniform(cfg["base_range"][0], cfg["base_range"][1], size=V))
        divert = np.ascontiguousarray(rng.uniform(cfg["divert_range"][0], cfg["divert_range"][1], size=V))
        tot = base + divert
        over = tot > 0.90
        if np.any(over):
            scale = 0.88 / tot[over]
            base[over] *= scale
            divert[over] *= scale

        drain = _make_within_slab_drain(rng, V, 24)
        alias = _make_alias(V, 24, shifts=cfg["shifts"])

        n_seg = cfg["n_seg"]
        edges = np.linspace(0, T, n_seg + 1, dtype=np.int64)
        segment = np.zeros(T, dtype=np.int64)
        for s_i in range(n_seg):
            segment[edges[s_i]:edges[s_i + 1]] = s_i

        t_norm = np.linspace(0, 1, T)
        l_lo, l_hi = cfg["leak_base"]
        leak = np.empty((T, 2), dtype=np.float64)
        leak[:, 0] = np.clip(l_lo + 0.04 * np.sin(2 * np.pi * t_norm + rng.uniform(0, 6)), 0.02, 0.46)
        leak[:, 1] = np.clip(l_hi + 0.04 * np.cos(2 * np.pi * t_norm + rng.uniform(0, 6)), 0.08, 0.48)
        u_seg = rng.integers(0, 2, size=n_seg, dtype=np.int64)
        a_seg = rng.integers(0, 3, size=n_seg, dtype=np.int64)

        z = np.empty((T, P), dtype=np.float64)
        z[:, 0] = 1.0
        z[:, 1] = np.linspace(-1.0, 1.0, T)
        z[:, 2] = z[:, 1] ** 2 - 1.0 / 3.0
        z[:, 3] = np.sin(2 * np.pi * 0.14 * np.arange(T))
        z[:, 4] = np.cos(2 * np.pi * 0.14 * np.arange(T))
        z[:, 5] = rng.normal(0, 1.0, size=T)

        keep = np.ones(T, dtype=bool)
        n_censor = int(round(cfg["censor_rate"] * T))
        while int(np.sum(~keep)) < n_censor:
            blen = int(rng.integers(2, 6))
            pos = int(rng.integers(2, T - blen - 2))
            keep[pos:pos + blen] = False

        run = dict(
            slot=slot, epoch=epoch, look=look, options=options,
            h=h, retain=retain, strength=strength, tonic=tonic,
            wash=wash, rest=rest, base=base, divert=divert,
            drain=drain, delayed=delayed, alias=alias,
            segment=segment, leak=leak, z=z, keep=keep,
        )
        return run, u_seg, a_seg

    def add_scanner_obs(run, D, u_seg, a_seg):
        A = apply_mixing(D, run, u_seg, a_seg)
        T = D.shape[0]
        beta = rng.normal(0, 0.8, size=(P, V))
        nuis = run["z"] @ beta
        r_val = float(rho)
        s_ar = np.sqrt(1.0 - r_val ** 2)
        e_ind = np.empty((T, V), dtype=np.float64)
        e_mod = np.empty((T, L), dtype=np.float64)
        e_ind[0] = rng.standard_normal(V)
        e_mod[0] = rng.standard_normal(L)
        for t in range(1, T):
            e_ind[t] = r_val * e_ind[t - 1] + s_ar * rng.standard_normal(V)
            e_mod[t] = r_val * e_mod[t - 1] + s_ar * rng.standard_normal(L)
        eps = e_ind * noise[None, :] + e_mod @ modes.T
        fault = np.zeros((T, V), dtype=np.float64)
        f_mask = rng.random((T, 16)) < cfg["fault_rate"]
        for t_i, sl_i in zip(*np.where(f_mask)):
            f_std = rng.uniform(cfg["fault_std"][0], cfg["fault_std"][1])
            fault[t_i, sl_i * 24:(sl_i + 1) * 24] = rng.normal(0.0, f_std, size=24)
        y = A + nuis + eps + fault
        y[~run["keep"]] = 0.0
        run["y"] = np.ascontiguousarray(y)

    loc_run, loc_u, loc_a = make_run_meta(E_loc)
    D_loc_list, _ = forward_runs([loc_run], group, M_loc, np.zeros((1, B), dtype=np.int64), known)
    add_scanner_obs(loc_run, D_loc_list[0], loc_u, loc_a)

    O_true = np.zeros((R, B), dtype=np.int64)
    for r in range(1, R):
        for b_i in range(B):
            O_true[r, b_i] = rng.integers(0, K)
    if np.all(O_true[1:] == 0):
        O_true[1, 0] = 1
        O_true[2, 1] = 2

    test_runs, test_u, test_a = [], [], []
    for r in range(R):
        tr, us, as_ = make_run_meta(N)
        test_runs.append(tr)
        test_u.append(us)
        test_a.append(as_)
    D_test_list, S_test_list = forward_runs(test_runs, group, M_scan, O_true, X_true)
    for r in range(R):
        add_scanner_obs(test_runs[r], D_test_list[r], test_u[r], test_a[r])

    context = np.ascontiguousarray(rng.normal(0.0, 1.0, size=(4, N, 2, 32)))
    shared = dict(xy=xy, sigma=sigma, group=group, noise=noise, modes=modes, rho=rho, gaze=gaze, cov=cov)
    localizer = dict(shared, runs=[loc_run], known=known)
    scan = dict(shared, runs=test_runs, context=context)
    if W_override is None:
        _assert_contract_invariants(localizer, scan, W_loc, X_true)
    truth = dict(W=W_scan, M=M_scan, O=O_true, X=X_true, D_test=D_test_list, S_test=S_test_list)
    return localizer, scan, truth


def make_smoke_fixture(seed=718801):
    """Contract-compliant smoke fixture: V=6, J=R=B=K=F=P=L=1, G=2, E=N=4, T=11."""
    rng = np.random.default_rng(seed)
    V, T, E, G = 6, 11, 4, 2
    shared = dict(
        xy=np.ascontiguousarray(rng.uniform(-2.0, 2.0, size=(V, 2))),
        sigma=np.full(V, 0.9, dtype=np.float64),
        group=np.array([0, 1, 0, 1, 0, 1], dtype=np.int64),
        noise=np.full(V, 0.2, dtype=np.float64),
        modes=np.full((V, 1), 0.1, dtype=np.float64),
        rho=np.array(0.15, dtype=np.float64),
        gaze=np.zeros((1, 2), dtype=np.float64),
        cov=np.eye(128, dtype=np.float64),
    )

    def make_run():
        return dict(
            slot=np.arange(E, dtype=np.int64),
            epoch=np.zeros(E, dtype=np.int64),
            look=np.zeros(E, dtype=np.int64),
            options=np.array([[0]], dtype=np.int64),
            h=np.ascontiguousarray(rng.normal(0.0, 0.5, size=(G, T, E))),
            retain=np.full(E - 1, 0.55, dtype=np.float64),
            strength=np.full(V, 0.6, dtype=np.float64),
            tonic=np.full(V, 0.5, dtype=np.float64),
            wash=np.full(E, 0.80, dtype=np.float64),
            rest=np.array(0.60, dtype=np.float64),
            base=np.full(V, 0.12, dtype=np.float64),
            divert=np.full(V, 0.25, dtype=np.float64),
            drain=np.array([1, 2, 0, 4, 5, 3], dtype=np.int64),
            delayed=np.ascontiguousarray(rng.normal(0.0, 0.4, size=(G, T, E))),
            alias=np.array([[3, 4, 5, 0, 1, 2]], dtype=np.int64),
            segment=np.zeros(T, dtype=np.int64),
            leak=np.zeros((T, 2), dtype=np.float64),
            z=np.ones((T, 1), dtype=np.float64),
            keep=np.ones(T, dtype=bool),
            y=np.ascontiguousarray(rng.normal(0.0, 0.5, size=(T, V))),
        )

    loc = dict(shared, runs=[make_run()], known=np.ascontiguousarray(rng.normal(size=(E, 128))))
    scan = dict(shared, runs=[make_run()], context=np.ascontiguousarray(rng.normal(size=(4, E, 2, 32))))
    return loc, scan


def make_component_fixture(seed=718802):
    """Fresh full-dimension subject with arbitrary W_arb in [-1.2, 1.2] distinct from localizer."""
    rng = np.random.default_rng(seed + 9999)
    V = 384
    mag = rng.uniform(0.65, 1.15, size=V)
    ang = rng.uniform(0.0, 2.0 * np.pi, size=V)
    W_arb = np.ascontiguousarray(np.clip(np.stack([mag * np.cos(ang), mag * np.sin(ang)], axis=-1), -1.2, 1.2))
    loc, scan, _ = generate_subject(seed, REGIMES[0], W_override=W_arb)
    return loc, scan, W_arb
