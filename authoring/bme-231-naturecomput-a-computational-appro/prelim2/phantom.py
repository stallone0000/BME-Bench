"""Independent biophysical forward simulator and blind hidden cohort generator."""
from pathlib import Path
import numpy as np
from scipy import special as sp_spec

_P_E = [
    -0.05017034,  0.00451531, -0.00794377, -0.00208418, -0.00054697,
     0.00341614, -0.01156433,  0.00194753,  0.00274079, -0.01066769,
]
_P_I = [
    -0.05184978,  0.0061593 , -0.01403522,  0.00166511, -0.0020559 ,
     0.00318432, -0.03112775,  0.00656668,  0.00171829, -0.04516385,
]

REGIMES = ["rest", "adaptation", "inhibitory", "fast_excitation"]
PER = 128


def _ref_fluct(Fe, Fi, Fe_ext, Fi_ext, W, Q_e, tau_e, E_e, Q_i, tau_i, E_i,
               g_L, C_m, E_L, N_tot, p_e, p_i, g, K_ext_e, K_ext_i):
    fe = (Fe + 1e-06) * (1.0 - g) * p_e * N_tot + Fe_ext * K_ext_e
    fi = (Fi + 1e-06) * g * p_i * N_tot + Fi_ext * K_ext_i
    mu_Ge, mu_Gi = (Q_e * tau_e * fe, Q_i * tau_i * fi)
    mu_G = g_L + mu_Ge + mu_Gi
    T_m = C_m / mu_G
    mu_V = (mu_Ge * E_e + mu_Gi * E_i + g_L * E_L - W) / mu_G
    U_e, U_i = (Q_e / mu_G * (E_e - mu_V), Q_i / mu_G * (E_i - mu_V))
    sigma_V = np.sqrt(
        fe * (U_e * tau_e) ** 2 / (2.0 * (tau_e + T_m))
        + fi * (U_i * tau_i) ** 2 / (2.0 * (tau_i + T_m))
    )
    T_V_num = fe * (U_e * tau_e) ** 2 + fi * (U_i * tau_i) ** 2
    T_V_den = fe * (U_e * tau_e) ** 2 / (tau_e + T_m) + fi * (U_i * tau_i) ** 2 / (tau_i + T_m)
    return mu_V, sigma_V, T_V_num / T_V_den


def _ref_thresh(muV, sigmaV, TvN, P):
    V = (muV + 60.0) / 10.0
    S = (sigmaV - 4.0) / 6.0
    T = (TvN - 0.5) / 1.0
    return (
        P[0] + P[1] * V + P[2] * S + P[3] * T
        + P[4] * V ** 2 + P[5] * S ** 2 + P[6] * T ** 2
        + P[7] * V * S + P[8] * V * T + P[9] * S * T
    )


def _ref_tf(fe, fi, fe_ext, W, P, E_L, tau_e, tau_i):
    mu_V, sigma_V, T_V = _ref_fluct(
        fe, fi, fe_ext, 0.0, W, 1.5, tau_e, 0.0, 5.0, tau_i, -80.0,
        10.0, 200.0, E_L, 10000, 0.05, 0.05, 0.2, 400, 0,
    )
    V_thre = _ref_thresh(mu_V, sigma_V, T_V * 10.0 / 200.0, P) * 1e3
    return sp_spec.erfc((V_thre - mu_V) / (np.sqrt(2.0) * sigma_V)) / (2.0 * T_V)


def ref_advance(state, theta, drive):
    e, i, W_e = state
    tau_e, tau_i, b_e, tonic = theta
    E, I = e * 0.001, i * 0.001
    external = np.maximum(0.0, drive + tonic) * 0.001
    dE = (_ref_tf(E, I, external, W_e, _P_E, -64.0, tau_e, tau_i) - E) / 20.0
    dI = (_ref_tf(E, I, external, 0.0, _P_I, -65.0, tau_e, tau_i) - I) / 20.0
    dW = -W_e / 500.0 + b_e * E
    return e + 2500.0 * dE, i + 2500.0 * dI, W_e + 2.5 * dW


def _step_resource(e, x, y, d_res, recovery, use):
    released = x * (-np.expm1(-0.0025 * use * e))
    cleared = y * (-np.expm1(-2.5 / 12.0))
    refilled = d_res * (-np.expm1(-2.5 / recovery))
    x_next = x - released + refilled
    y_next = y + released - cleared
    d_next = d_res + cleared - refilled
    return x_next, y_next, d_next


def bind(i, free, bound, trapped):
    # Site fractions and bath inventory are expressed per regional site capacity.
    transfer = (1.0-bound-trapped) * free * (-np.expm1(-0.009 * i))
    detach = 0.016 * bound
    lock = 0.009 * bound
    return (free + np.mean(detach-transfer, axis=-1, keepdims=True),
            bound+transfer-detach-lock, trapped+lock)


def check_pools(x,y,d,free,bound,trapped,dose):
    if (min(v.min() for v in (x,y,d,free,bound,trapped,1-bound-trapped)) < -1e-12
            or np.max(np.abs(free+(bound+trapped).mean(-1,keepdims=True)-dose)) > 1e-12
            or np.max(np.abs(x+y+d-1)) > 1e-12):
        raise RuntimeError("Reference pool violation")


def sim_conditioning_exact(batch, theta, perturb_drive=0.0):
    drive = batch["drive"]
    b, n, r, ticks = drive.shape
    x = np.ones((b, n), dtype=np.float64)
    y = np.zeros((b, n), dtype=np.float64)
    d_res = np.zeros((b, n), dtype=np.float64)
    w = batch["initial"][:, :, 0, 2].copy()
    signal = np.empty((b, n, r, ticks // 2, 2), dtype=np.float64)
    pars = tuple(theta[..., j] for j in range(4))
    recovery = batch["recovery"]
    use = batch["use"]

    free = np.zeros((b,1))
    bound, trapped = np.zeros_like(x), np.zeros_like(x)
    for ep in range(r):
        free += batch['dose'][:,ep,None]
        e = batch["initial"][:, :, ep, 0].copy()
        i = batch["initial"][:, :, ep, 1].copy()
        w_init = batch["initial"][:, :, ep, 2]
        if ep > 0:
            w = 0.82 * w + 0.18 * w_init
        for t in range(ticks):
            net_drive = drive[:, :, ep, t] - 0.12 * (1.0 - x) * e + perturb_drive
            xn, yn, dn = _step_resource(e, x, y, d_res, recovery, use)
            effective = (pars[0],pars[1]+1.15*(bound+trapped),*pars[2:])
            free,bound,trapped = bind(i,free,bound,trapped)
            e, i, w = ref_advance((e, i, w), effective, net_drive)
            check_pools(xn,yn,dn,free,bound,trapped,batch['dose'][:,:ep+1].sum(1,keepdims=True))
            x, y, d_res = xn, yn, dn
            if t % 2 == 1:
                signal[:, :, ep, t // 2, 0] = np.log1p(e)
                signal[:, :, ep, t // 2, 1] = np.log1p(i)

    # Conservation invariant check (exact up to floating-point roundoff)
    if np.max(np.abs((x + y + d_res) - 1.0)) > 1e-12:
        raise RuntimeError("Resource conservation invariant violated in reference simulator")
    return signal, x, y, d_res, w, free, bound, trapped


def sim_replay_exact(batch, theta, perturb_drive=0.0):
    _, x, y, d_res, w_cond, free, bound, trapped = sim_conditioning_exact(batch, theta, perturb_drive=perturb_drive)
    b, n, l_steps = batch["sham"].shape

    free, bound, trapped = [v[:,None,:] for v in (free,bound,trapped)]
    inventory = batch['dose'].sum(1)[:,None,None]
    # Reconnection boundary rule
    e0 = batch["start"][:, :, 0]
    i0 = batch["start"][:, :, 1]
    w0 = 0.82 * w_cond + 0.18 * batch["start"][:, :, 2]

    e = np.broadcast_to(e0[:, None, :], (b, 2, n)).copy()
    i = np.broadcast_to(i0[:, None, :], (b, 2, n)).copy()
    w = np.broadcast_to(w0[:, None, :], (b, 2, n)).copy()
    x = np.broadcast_to(x[:, None, :], (b, 2, n)).copy()
    y = np.broadcast_to(y[:, None, :], (b, 2, n)).copy()
    d_res = np.broadcast_to(d_res[:, None, :], (b, 2, n)).copy()

    pars = tuple(theta[:, None, :, j] for j in range(4))
    recovery = batch["recovery"][:, None, :]
    use = batch["use"][:, None, :]
    ext = np.stack([batch["sham"], batch["probe"]], axis=1)
    out = np.empty((b, 2, n, l_steps, 3), dtype=np.float64)

    # Sparse tract projection for fast exact delayed summation
    weight = batch["weight"]
    lag = batch["lag"]
    row, col = np.nonzero(weight.reshape(-1, n))
    sub = row // n
    tgt = row % n
    delay = lag[sub, tgt, col]
    wt = weight[sub, tgt, col]

    xe_hist = np.empty((l_steps, b, n, 2), dtype=np.float64)
    for k in range(l_steps):
        xe_hist[k] = (e * x).transpose(0, 2, 1)
        emit_t = np.maximum(0, k - delay)
        src = xe_hist[emit_t, sub, col]
        incoming = np.stack(
            [np.bincount(row, weights=wt * src[:, arm], minlength=b * n).reshape(b, n) for arm in range(2)],
            axis=1,
        )
        u = ext[..., k] + incoming - 0.12 * (1.0 - x) * e + perturb_drive
        xn, yn, dn = _step_resource(e, x, y, d_res, recovery, use)
        effective = (pars[0],pars[1]+1.15*(bound+trapped),*pars[2:])
        free,bound,trapped = bind(i,free,bound,trapped)
        e, i, w = ref_advance((e, i, w), effective, u)
        check_pools(xn,yn,dn,free,bound,trapped,inventory)
        x, y, d_res = xn, yn, dn
        out[..., k, 0] = e
        out[..., k, 1] = i
        out[..., k, 2] = w

    if np.max(np.abs((x + y + d_res) - 1.0)) > 1e-12:
        raise RuntimeError("Resource conservation invariant violated in connected replay")
    return out.transpose(0, 2, 1, 3, 4)


def build_cohort(seed, per=PER, edge=False):
    rng = np.random.default_rng(seed)
    b, n, r, m, k, l_steps = 4 * per, 68, 3, 16, 9, 120
    if edge:
        n, m, l_steps, k = 8, 7, 19, 3

    def setting(*values):
        return np.repeat(np.asarray(values, dtype=np.float64), per, axis=0)

    def normal(*shape):
        return rng.standard_normal((b, *shape))

    # Four cortical regimes: Rest, Elevated adaptation, Prolonged inhibition, Fast excitation
    mean = setting(
        [5.00, 5.50, 23.0, 0.38],
        [5.05, 5.55, 42.0, 0.39],
        [5.00, 5.96, 28.0, 0.44],
        [4.76, 5.32, 26.0, 0.41],
    )
    spread = np.tile(np.array([0.31, 0.51, 10.0, 0.115], dtype=np.float64), (b, 1))
    mean = mean + 0.08 * spread * normal(4)

    # Spatial loadings with unit row norms
    basis = normal(n, k)
    basis /= np.linalg.norm(basis, axis=-1, keepdims=True)
    q = 0.115
    z = np.sqrt(1.0 - q * q) * (basis @ normal(k, 5)) + q * normal(n, 5)
    theta_true = mean[:, None, :] + spread[:, None, :] * np.tanh(0.7 * z[..., :4])
    gain = 1.0 + 0.20 * np.tanh(0.7 * z[..., 4])

    recovery = setting(460.0, 680.0, 390.0, 550.0)[:, None] * rng.uniform(0.85, 1.15, (b, n))
    use = rng.uniform(0.36, 0.64, (b, n))
    initial = rng.uniform([1.0, 3.0, 8.0], [6.0, 12.0, 34.0], (b, n, r, 3))
    start = rng.uniform([1.0, 3.0, 8.0], [5.0, 11.0, 30.0], (b, n, 3))

    # Multi-epoch conditioning pulse trains
    drive_template = np.array([
        [0.0, -0.30, 0.32, -0.21],
        [0.38, -0.23, 0.29, 0.0],
        [-0.26, 0.42, -0.30, 0.38],
    ], dtype=np.float64)
    drive = np.repeat(drive_template, 8, axis=-1)[:, :2 * m] * rng.uniform(0.84, 1.16, (b, n, r, 1))
    drive = drive + 0.03 * normal(n, r, 2 * m)

    drift = setting(1.1, 0.65, 1.65, 0.95) * rng.uniform(0.9, 1.1, b)
    if edge:
        drift[:] = [0.1, 3.0, 1.0, 1.0]

    ang = rng.uniform(-1.0, 1.0, (b, n, r))
    ca, sa = np.cos(ang), np.sin(ang)
    sensor = np.stack([ca, sa, -sa, ca], axis=-1).reshape(b, n, r, 2, 2)
    sensor *= rng.uniform(0.78, 1.30, (b, n, r, 2, 1))

    color = np.zeros_like(sensor)
    color[..., 0, 0] = 1.0
    color[..., 1, 0] = rng.uniform(-0.72, 0.72, (b, n, r))
    color[..., 1, 1] = rng.uniform(0.7, 1.3, (b, n, r))
    color *= 0.009 * rng.uniform(0.72, 1.25, (b, n, r, 1, 1))

    # Time-varying spatial leakage across paired detectors
    leak = rng.uniform(0.08, 0.31, (b, n, r, 2))
    leak = np.repeat(leak, (m + 1) // 2, axis=-1)[..., :m].copy()

    if edge:
        # Adversarial non-invertible symmetric mixture (0.5/0.5), boundary leaks 0.0 and 1.0,
        # and negative rectified conditioning drive
        leak[3, 2, 0, :] = 0.5
        leak[3, 3, 0, :] = 0.5
        leak[3, 4, 2, :] = 0.0
        leak[3, 5, 2, :] = 1.0
        drive[2, :, 0, :4] = -1.5

    # Matched preparation within each optrode bundle.
    initial,drive,use,recovery = [v[:,np.arange(n)//4*4] for v in (initial,drive,use,recovery)]
    dose = rng.dirichlet([2.,3.,2.],size=b) * setting(.51,.65,.43,.57)[:,None]
    if edge:
        dose[1] = [0.,0.,0.]
        dose[2] = [0.,0.,1.]
    batch = dict(
        dose=dose,
        mean=mean.astype(np.float64),
        spread=spread.astype(np.float64),
        basis=basis.astype(np.float64),
        nugget=np.array(q, dtype=np.float64),
        initial=initial.astype(np.float64),
        start=start.astype(np.float64),
        drive=drive.astype(np.float64),
        drift=drift.astype(np.float64),
        recovery=recovery.astype(np.float64),
        use=use.astype(np.float64),
        sensor=sensor.astype(np.float64),
        color=color.astype(np.float64),
        leak=leak.astype(np.float64),
    )

    raw_sig = sim_conditioning_exact(batch, theta_true)[0] * gain[..., None, None, None]
    wiring = rng.random((b,n//4,4)).argsort(axis=-1) + np.arange(0,n,4)[None,:,None]
    raw_sig = raw_sig[np.arange(b)[:,None],wiring.reshape(b,n)]
    partner = np.arange(n) ^ 1
    mixed = (1.0 - leak[..., None]) * raw_sig + leak[..., None] * raw_sig[:, partner]

    scale = drift[:, None, None, None, None]
    t_grid = np.linspace(-1.0, 1.0, m, dtype=np.float64)[:, None]
    noise = scale * (1.6 * normal(n, r, 1, 2) + 0.95 * normal(n, r, 1, 2) * t_grid)
    outlier_sd = np.where(rng.random((b, n, r, m, 2)) < 0.055, 10.0, 1.0)
    noise = noise + normal(n, r, m, 2) * outlier_sd
    obs = mixed @ sensor.swapaxes(-1, -2) + noise @ color.swapaxes(-1, -2)

    mask = rng.random((b, n, r, m)) < 0.10
    gaps = rng.integers(-2 * m, m, size=(b, n, r, 1))
    mask |= (np.arange(m) >= gaps) & (np.arange(m) < gaps + 5)
    obs[mask] = np.nan

    root = Path(__file__).parent
    weight_base = np.loadtxt(root / "weights.txt")[:n, :n]
    np.fill_diagonal(weight_base, 0.0)
    weight_base = weight_base / weight_base.sum(axis=1, keepdims=True)
    weight = weight_base * setting(0.073, 0.094, 0.090, 0.085)[:, None, None]

    lengths = np.loadtxt(root / "tract_lengths.txt")[:n, :n]
    speed = rng.uniform(3.0, 7.0, (b, 1, 1))
    lag = np.maximum(1, np.rint(lengths / (speed * 2.5)).astype(np.int64))

    sham = normal(n, l_steps) * 0.085
    for step in range(1, l_steps):
        sham[..., step] += 0.61 * sham[..., step - 1]
    probe = sham.copy()
    for subj in range(b):
        targets = rng.choice(n, 6, replace=False)
        probe[subj, targets[:4], 4:24] += 1.0
        probe[subj, targets[2:], 64:80] += 0.75

    if edge:
        # Disconnected region (both incoming and outgoing zero)
        weight[0, 0, :] = 0.0
        weight[0, :, 0] = 0.0
        # Long (> L) and short (1) delays
        lag[1, 0, :] = 31
        lag[1, 1, :] = 1
        # Identical arms for symmetry test
        probe[0] = sham[0]
        # Fully missing sweep (entire epoch NaN)
        obs[:, 1, 1, :, :] = np.nan
        # Rectified negative arm input
        sham[2, :, 0] = -1.0

    batch.update(
        weight=weight.astype(np.float64),
        lag=lag.astype(np.int64),
        sham=sham.astype(np.float64),
        probe=probe.astype(np.float64),
        obs=obs.astype(np.float64),
    )
    return batch, theta_true
