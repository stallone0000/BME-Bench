"""Local cortical column. Public units are Hz, ms and pA."""
import numpy
from scipy import special as sp_spec

P_e = [-0.05017034,  0.00451531, -0.00794377, -0.00208418, -0.00054697,
        0.00341614, -0.01156433,  0.00194753,  0.00274079, -0.01066769]
P_i = [-0.05184978,  0.0061593 , -0.01403522,  0.00166511, -0.0020559 ,
        0.00318432, -0.03112775,  0.00656668,  0.00171829, -0.04516385]


def get_fluct_regime_vars(Fe, Fi, Fe_ext, Fi_ext, W, Q_e, tau_e, E_e, Q_i, tau_i, E_i, g_L, C_m, E_L, N_tot, p_connect_e, p_connect_i, g, K_ext_e, K_ext_i):
    fe = (Fe + 1e-06) * (1.0 - g) * p_connect_e * N_tot + Fe_ext * K_ext_e
    fi = (Fi + 1e-06) * g * p_connect_i * N_tot + Fi_ext * K_ext_i
    mu_Ge, mu_Gi = (Q_e * tau_e * fe, Q_i * tau_i * fi)
    mu_G = g_L + mu_Ge + mu_Gi
    T_m = C_m / mu_G
    mu_V = (mu_Ge * E_e + mu_Gi * E_i + g_L * E_L - W) / mu_G
    U_e, U_i = (Q_e / mu_G * (E_e - mu_V), Q_i / mu_G * (E_i - mu_V))
    sigma_V = numpy.sqrt(fe * (U_e * tau_e) ** 2 / (2.0 * (tau_e + T_m)) + fi * (U_i * tau_i) ** 2 / (2.0 * (tau_i + T_m)))
    T_V_numerator = fe * (U_e * tau_e) ** 2 + fi * (U_i * tau_i) ** 2
    T_V_denominator = fe * (U_e * tau_e) ** 2 / (tau_e + T_m) + fi * (U_i * tau_i) ** 2 / (tau_i + T_m)
    T_V = T_V_numerator / T_V_denominator
    return (mu_V, sigma_V, T_V)


def threshold_func(muV, sigmaV, TvN, P0, P1, P2, P3, P4, P5, P6, P7, P8, P9):
    muV0, DmuV0 = (-60.0, 10.0)
    sV0, DsV0 = (4.0, 6.0)
    TvN0, DTvN0 = (0.5, 1.0)
    V = (muV - muV0) / DmuV0
    S = (sigmaV - sV0) / DsV0
    T = (TvN - TvN0) / DTvN0
    return P0 + P1 * V + P2 * S + P3 * T + P4 * V ** 2 + P5 * S ** 2 + P6 * T ** 2 + P7 * V * S + P8 * V * T + P9 * S * T


def estimate_firing_rate(muV, sigmaV, Tv, Vthre):
    return sp_spec.erfc((Vthre - muV) / (numpy.sqrt(2) * sigmaV)) / (2 * Tv)

def TF(fe, fi, fe_ext, W, P, E_L, tau_e, tau_i):
    mu_V, sigma_V, T_V = get_fluct_regime_vars(
        fe, fi, fe_ext, 0., W, 1.5, tau_e, 0., 5., tau_i, -80.,
        10., 200., E_L, 10000, 0.05, 0.05, 0.2, 400, 0)
    V_thre = threshold_func(mu_V, sigma_V, T_V*10./200., *P)
    V_thre *= 1e3
    return estimate_firing_rate(mu_V, sigma_V, T_V, V_thre)


def advance(state, theta, drive):
    """Simultaneous 2.5 ms update. Each argument may contain broadcast arrays."""
    e, i, W_e = state
    tau_e, tau_i, b_e, tonic = theta
    E, I = e * .001, i * .001
    external = numpy.maximum(0., drive + tonic) * .001
    dE = (TF(E, I, external, W_e, P_e, -64., tau_e, tau_i) - E) / 20.
    dI = (TF(E, I, external, 0., P_i, -65., tau_e, tau_i) - I) / 20.
    dW = -W_e / 500. + b_e * E
    return e + 2500.*dE, i + 2500.*dI, W_e + 2.5*dW


def _sim_calib(initial, theta, drive):
    e = numpy.array(initial[..., 0], dtype=numpy.float64, copy=True)
    i = numpy.array(initial[..., 1], dtype=numpy.float64, copy=True)
    w = numpy.array(initial[..., 2], dtype=numpy.float64, copy=True)
    th = (theta[..., 0], theta[..., 1], theta[..., 2], theta[..., 3])
    T = drive.shape[-1]
    M = T // 2
    le = numpy.empty(e.shape + (M,), dtype=numpy.float64)
    li = numpy.empty(i.shape + (M,), dtype=numpy.float64)
    for k in range(T):
        e, i, w = advance((e, i, w), th, drive[..., k])
        if k & 1:
            m = k >> 1
            le[..., m] = numpy.log1p(numpy.maximum(0.0, e))
            li[..., m] = numpy.log1p(numpy.maximum(0.0, i))
    return numpy.stack([le, li], axis=-1)


def identify(batch):
    mean = batch["mean"]
    spread = batch["spread"]
    basis = batch["basis"]
    q = float(batch["nugget"])
    initial = batch["initial"]
    drive = batch["drive"]
    sensor = batch["sensor"]
    color = batch["color"]
    drift = batch["drift"]
    obs = batch["obs"]
    B, N, R, M, _ = obs.shape
    K = basis.shape[2]

    C_inv = numpy.linalg.inv(color)
    CS = numpy.einsum("bnrij,bnrjk->bnrik", C_inv, sensor)
    valid = numpy.isfinite(obs[..., 0]) & numpy.isfinite(obs[..., 1])
    obs_safe = numpy.where(valid[..., None], obs, 0.0)
    y_w = numpy.einsum("bnrij,bnrmj->bnrmi", C_inv, obs_safe)

    tau_m = 2.0 * numpy.arange(M) / (M - 1.0) - 1.0
    drift_mode = 'detrend'
    loss_mode = 'mixture'
    use_spatial = True
    posthoc_shrink = False
    n_outer = 6

    if drift_mode == "exact":
        p_a = 1.0 / ((1.6 * drift) ** 2)
        p_b = 1.0 / ((0.95 * drift) ** 2)
    elif drift_mode == "detrend":
        p_a = numpy.full(B, 1e-8)
        p_b = numpy.full(B, 1e-8)
    else:
        p_a = numpy.full(B, 1e12)
        p_b = numpy.full(B, 1e12)

    if use_spatial:
        inv_q2 = 1.0 / (q * q)
        BtB = numpy.einsum("bnk,bnl->bkl", basis, basis)
        M_k = (q * q / (1.0 - q * q)) * numpy.eye(K)[None] + BtB
        M_k_inv = numpy.linalg.inv(M_k)
        P_prior = inv_q2 * (numpy.eye(N)[None] - numpy.einsum("bnk,bkl,bml->bnm", basis, M_k_inv, basis))
    else:
        P_prior = numpy.broadcast_to(numpy.eye(N)[None], (B, N, N)).copy()

    z = numpy.zeros((B, N, 4), dtype=numpy.float64)
    log_pi1 = numpy.log(0.055) - 0.5 * numpy.log(100.0)
    eps_fd = 1e-4

    def forward_z(z_cur):
        th = mean[:, None, :] + spread[:, None, :] * numpy.tanh(0.7 * z_cur)
        clean = _sim_calib(initial, th[:, :, None, :], drive)
        return numpy.einsum("bnrij,bnrmj->bnrmi", CS, clean)

    idx_n = numpy.arange(N)
    b_idx_n = numpy.arange(B)[:, None]
    t = tau_m[None, None, None, :, None]

    for it in range(n_outer):
        pred = forward_z(z)
        res = (y_w - pred) * valid[..., None]
        omega = valid[..., None].astype(numpy.float64) * numpy.ones((1, 1, 1, 1, 2))
        if loss_mode != "l2":
            for _ in range(2):
                s00 = numpy.sum(omega, axis=3) + p_a[:, None, None, None]
                s01 = numpy.sum(omega * t, axis=3)
                s11 = numpy.sum(omega * t * t, axis=3) + p_b[:, None, None, None]
                r0 = numpy.sum(omega * res, axis=3)
                r1 = numpy.sum(omega * t * res, axis=3)
                det = s00 * s11 - s01 * s01
                a_hat = ((s11 * r0 - s01 * r1) / det)[:, :, :, None, :]
                b_hat = ((-s01 * r0 + s00 * r1) / det)[:, :, :, None, :]
                err_abs = numpy.abs(res - a_hat - b_hat * t)
                delta = 2.0 if it == 0 else 1.5
                hw = numpy.where(err_abs <= delta, 1.0, delta / numpy.maximum(err_abs, 1e-12))
                omega = numpy.where(valid[..., None], hw, 0.0)

        if loss_mode == "mixture":
            n_em = 4 if it > 0 else 2
            v_in = 2.5 if it == 0 else (1.3 if it == 1 else 1.0)
            lp0_base = numpy.log(0.945) - 0.5 * numpy.log(v_in)
            for _ in range(n_em):
                s00 = numpy.sum(omega, axis=3) + p_a[:, None, None, None]
                s01 = numpy.sum(omega * t, axis=3)
                s11 = numpy.sum(omega * t * t, axis=3) + p_b[:, None, None, None]
                r0 = numpy.sum(omega * res, axis=3)
                r1 = numpy.sum(omega * t * res, axis=3)
                det = s00 * s11 - s01 * s01
                a_hat = ((s11 * r0 - s01 * r1) / det)[:, :, :, None, :]
                b_hat = ((-s01 * r0 + s00 * r1) / det)[:, :, :, None, :]
                var_a = s11 / det
                var_b = s00 / det
                cov_ab = -s01 / det
                var_ab_t = (var_a[:, :, :, None, :]
                            + 2.0 * cov_ab[:, :, :, None, :] * t
                            + var_b[:, :, :, None, :] * (t * t))
                e_sq = (res - a_hat - b_hat * t) ** 2 + var_ab_t
                lp0 = lp0_base - 0.5 * (e_sq / v_in)
                lp1 = log_pi1 - 0.5 * (e_sq / 100.0)
                mx = numpy.maximum(lp0, lp1)
                p0 = numpy.exp(lp0 - mx)
                p1 = numpy.exp(lp1 - mx)
                gamma0 = p0 / (p0 + p1)
                omega = numpy.where(valid[..., None], gamma0 / v_in + 0.01 * (1.0 - gamma0), 0.0)
        elif loss_mode == "huber":
            for _ in range(3):
                s00 = numpy.sum(omega, axis=3) + p_a[:, None, None, None]
                s01 = numpy.sum(omega * t, axis=3)
                s11 = numpy.sum(omega * t * t, axis=3) + p_b[:, None, None, None]
                r0 = numpy.sum(omega * res, axis=3)
                r1 = numpy.sum(omega * t * res, axis=3)
                det = s00 * s11 - s01 * s01
                a_hat = ((s11 * r0 - s01 * r1) / det)[:, :, :, None, :]
                b_hat = ((-s01 * r0 + s00 * r1) / det)[:, :, :, None, :]
                err_abs = numpy.abs(res - a_hat - b_hat * t)
                delta = 1.5
                hw = numpy.where(err_abs <= delta, 1.0, delta / numpy.maximum(err_abs, 1e-12))
                omega = numpy.where(valid[..., None], hw, 0.0)

        J = numpy.empty((B, N, R, M, 2, 4), dtype=numpy.float64)
        for p in range(4):
            zp = z.copy()
            zp[:, :, p] += eps_fd
            pred_p = forward_z(zp)
            J[..., p] = ((pred_p - pred) / eps_fd) * valid[..., None]

        w = omega
        s00 = numpy.sum(w, axis=3) + p_a[:, None, None, None]
        s01 = numpy.sum(w * t, axis=3)
        s11 = numpy.sum(w * t * t, axis=3) + p_b[:, None, None, None]
        det = s00 * s11 - s01 * s01
        i00, i01, i11 = s11 / det, -s01 / det, s00 / det

        r0 = numpy.sum(w * res, axis=3)
        r1 = numpy.sum(w * t * res, axis=3)
        a_opt = i00 * r0 + i01 * r1
        b_opt = i01 * r0 + i11 * r1
        Q_res = w * (res - a_opt[:, :, :, None, :] - b_opt[:, :, :, None, :] * t)
        g_data = numpy.einsum("bnrmcp,bnrmc->bnp", J, Q_res)

        wJ = w[..., None] * J
        H1 = numpy.einsum("bnrmcp,bnrmcq->bnpq", J, wJ)
        j0 = numpy.sum(wJ, axis=3)
        j1 = numpy.sum(wJ * t[..., None], axis=3)
        u0 = i00[..., None] * j0 + i01[..., None] * j1
        u1 = i01[..., None] * j0 + i11[..., None] * j1
        H2 = numpy.einsum("bnrcp,bnrcq->bnpq", j0, u0) + numpy.einsum("bnrcp,bnrcq->bnpq", j1, u1)
        H_data = H1 - H2

        g_prior = -numpy.einsum("bnm,bmp->bnp", P_prior, z)
        rhs = g_data + g_prior

        H_tot = numpy.zeros((B, N, 4, N, 4), dtype=numpy.float64)
        H_tot[b_idx_n, idx_n[None, :], :, idx_n[None, :], :] = H_data
        for p in range(4):
            H_tot[:, :, p, :, p] += P_prior
        damp = 0.25 if it == 0 else (0.05 if it == 1 else 0.01)
        for p in range(4):
            H_tot[b_idx_n, idx_n[None, :], p, idx_n[None, :], p] += damp

        dz = numpy.linalg.solve(H_tot.reshape(B, 4 * N, 4 * N), rhs.reshape(B, 4 * N)[..., None])[..., 0].reshape(B, N, 4)
        dz = numpy.clip(dz, -1.2, 1.2)
        z = numpy.clip(z + dz, -4.5, 4.5)

    if posthoc_shrink:
        Sigma = (1.0 - q * q) * numpy.einsum("bnk,bmk->bnm", basis, basis) + (q * q) * numpy.eye(N)[None]
        W_mat = numpy.linalg.solve(Sigma + 0.15 * numpy.eye(N)[None], Sigma)
        z = numpy.einsum("bnm,bmp->bnp", W_mat, z)

    theta_hat = mean[:, None, :] + spread[:, None, :] * numpy.tanh(0.7 * z)
    return numpy.ascontiguousarray(theta_hat, dtype=numpy.float64)
