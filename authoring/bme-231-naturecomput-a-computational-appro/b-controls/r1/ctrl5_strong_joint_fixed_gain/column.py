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


def _sim_cond(batch, theta):
    drive = batch["drive"]
    b, n, r, ticks = drive.shape
    x = numpy.ones((b, n), dtype=numpy.float64)
    y = numpy.zeros((b, n), dtype=numpy.float64)
    d_res = numpy.zeros((b, n), dtype=numpy.float64)
    w = batch["initial"][:, :, 0, 2].copy()
    sig = numpy.empty((b, n, r, ticks // 2, 2), dtype=numpy.float64)
    pars = tuple(theta[..., j] for j in range(4))
    rec = batch["recovery"]
    use = batch["use"]
    c_clr = -numpy.expm1(-2.5 / 12.0)
    c_ref = -numpy.expm1(-2.5 / rec)
    for ep in range(r):
        e = batch["initial"][:, :, ep, 0].copy()
        i = batch["initial"][:, :, ep, 1].copy()
        if ep > 0:
            w = 0.82 * w + 0.18 * batch["initial"][:, :, ep, 2]
        for t in range(ticks):
            u = drive[:, :, ep, t] - 0.12 * (1.0 - x) * e
            rel = x * (-numpy.expm1(-0.0025 * use * e))
            clr = y * c_clr
            ref = d_res * c_ref
            e, i, w = advance((e, i, w), pars, u)
            x, y, d_res = x - rel + ref, y + rel - clr, d_res + clr - ref
            if t % 2 == 1:
                sig[:, :, ep, t // 2, 0] = numpy.log1p(e)
                sig[:, :, ep, t // 2, 1] = numpy.log1p(i)
    return sig


def _gls_drift_apply(res, J, w_inv, drift, t_grid):
    b, n, r, m, c = res.shape
    phi0 = 1.6 * drift[:, None, None, None, None] * numpy.ones((1, 1, 1, m, 1))
    phi1 = 0.95 * drift[:, None, None, None, None] * t_grid[None, None, None, :, None]
    wr = w_inv * res
    a00 = 1.0 + numpy.sum(w_inv * (phi0 * phi0), axis=3)
    a01 = numpy.sum(w_inv * (phi0 * phi1), axis=3)
    a11 = 1.0 + numpy.sum(w_inv * (phi1 * phi1), axis=3)
    det = numpy.maximum(a00 * a11 - a01 * a01, 1e-12)
    ia00, ia01, ia11 = a11 / det, -a01 / det, a00 / det

    p0_r = numpy.sum(phi0 * wr, axis=3)
    p1_r = numpy.sum(phi1 * wr, axis=3)
    u0_r = ia00 * p0_r + ia01 * p1_r
    u1_r = ia01 * p0_r + ia11 * p1_r
    cinv_r = wr - w_inv * (phi0 * u0_r[:, :, :, None, :] + phi1 * u1_r[:, :, :, None, :])

    wJ = w_inv[..., None] * J
    p0_J = numpy.sum(phi0[..., None] * wJ, axis=3)
    p1_J = numpy.sum(phi1[..., None] * wJ, axis=3)
    u0_J = ia00[..., None] * p0_J + ia01[..., None] * p1_J
    u1_J = ia01[..., None] * p0_J + ia11[..., None] * p1_J
    cinv_J = wJ - w_inv[..., None] * (phi0[..., None] * u0_J[:, :, :, None, :, :] + phi1[..., None] * u1_J[:, :, :, None, :, :])
    return cinv_r, cinv_J


def identify(batch):
    b, n, r, m, _ = batch["obs"].shape
    mean = batch["mean"]
    spread = batch["spread"]
    obs = batch["obs"]
    sensor = batch["sensor"]
    color_inv = numpy.linalg.inv(batch["color"])
    M_mat = numpy.einsum("bnrik,bnrkj->bnrij", color_inv, sensor)
    valid = numpy.isfinite(obs[..., 0]) & numpy.isfinite(obs[..., 1])
    obs_w = numpy.where(valid[..., None], numpy.einsum("bnrij,bnrmj->bnrmi", color_inv, numpy.where(valid[..., None], obs, 0.0)), 0.0)
    leak = batch["leak"]
    drift = batch["drift"]
    t_grid = numpy.linspace(-1.0, 1.0, m, dtype=numpy.float64)
    partner = numpy.arange(n) ^ 1

    # Exact spatial precision matrix Sigma^{-1} via Woodbury
    q = float(batch["nugget"])
    B_mat = batch["basis"]  # (B, N, K)
    k_dim = B_mat.shape[2]
    q2 = q * q
    # Sigma = (1-q^2) B B^T + q^2 I -> Sigma^{-1} = (1/q^2) I - (1/q^2) B ((q^2/(1-q^2)) I + B^T B)^{-1} B^T
    BtB = numpy.einsum("bni,bnj->bij", B_mat, B_mat)
    mid = (q2 / (1.0 - q2)) * numpy.eye(k_dim)[None] + BtB
    mid_inv_Bt = numpy.linalg.solve(mid, numpy.swapaxes(B_mat, -1, -2))
    Sigma_inv = (1.0 / q2) * (numpy.eye(n)[None] - numpy.einsum("bnk,bkm->bnm", B_mat, mid_inv_Bt))

    z = numpy.zeros((b, n, 4), dtype=numpy.float64)
    w_irls = valid[..., None].astype(numpy.float64) * numpy.ones((1, 1, 1, 1, 2))
    eps = 2e-3
    lam = 0.5
    log_odds_const = numpy.log((0.055 / 10.0) / 0.945)

    for it in range(10):
        th = mean[:, None, :] + spread[:, None, :] * numpy.tanh(0.7 * z)
        s0 = _sim_cond(batch, th)
        mix0 = (1.0 - leak[..., None]) * s0 + leak[..., None] * s0[:, partner]
        y0 = numpy.einsum("bnrij,bnrmj->bnrmi", M_mat, mix0)
        res = numpy.where(valid[..., None], obs_w - y0, 0.0)

        ds = numpy.empty((b, n, r, m, 2, 4), dtype=numpy.float64)
        for j in range(4):
            zp = z.copy()
            zp[..., j] += eps
            thp = mean[:, None, :] + spread[:, None, :] * numpy.tanh(0.7 * zp)
            ds[..., j] = (_sim_cond(batch, thp) - s0) / eps

        J_self = numpy.einsum("bnrij,bnrmjp->bnrmip", M_mat, (1.0 - leak[..., None, None]) * ds)
        J_part = numpy.einsum("bnrij,bnrmjp->bnrmip", M_mat, leak[..., None, None] * ds[:, partner])

        J8 = numpy.empty((b, n, r, m, 2, 8), dtype=numpy.float64)
        J8[:, 0::2, ..., :4] = J_self[:, 0::2]
        J8[:, 0::2, ..., 4:] = J_part[:, 0::2]
        J8[:, 1::2, ..., :4] = J_part[:, 1::2]
        J8[:, 1::2, ..., 4:] = J_self[:, 1::2]
        J8 = numpy.where(valid[..., None, None], J8, 0.0)

        if it >= 1:
            cinv_r, _ = _gls_drift_apply(res, J8[:, :, :, :, :, :1], w_irls, drift, t_grid)
            innov = numpy.where(w_irls > 1e-12, cinv_r / numpy.maximum(w_irls, 1e-12), 0.0)
            # Exact 2-component mixture posterior expectation of precision
            # p_out = sigmoid(log_odds_const + 0.5 * innov^2 * (1 - 1/100))
            logit = numpy.clip(log_odds_const + 0.495 * innov * innov, -40.0, 40.0)
            p_out = 1.0 / (1.0 + numpy.exp(-logit))
            prec = (1.0 - p_out) * 1.0 + p_out * 0.01
            w_irls = numpy.where(valid[..., None], prec, 0.0)

        cinv_r, cinv_J = _gls_drift_apply(res, J8, w_irls, drift, t_grid)
        H_det = numpy.einsum("bnrmcp,bnrmcq->bnpq", J8, cinv_J)
        g_det = numpy.einsum("bnrmcp,bnrmc->bnp", J8, cinv_r)
        H_pair = H_det[:, 0::2] + H_det[:, 1::2]  # (B, N/2, 8, 8)
        g_pair = g_det[:, 0::2] + g_det[:, 1::2]  # (B, N/2, 8)

        # Assemble full (4N x 4N) joint Hessian with exact spatial prior Sigma^{-1} kron I_4
        # Order: (n, j) -> index 4*n + j
        dim = 4 * n
        H_full = numpy.zeros((b, dim, dim), dtype=numpy.float64)
        g_full = numpy.zeros((b, dim), dtype=numpy.float64)
        # Fill prior blocks: H[4*n1 + j, 4*n2 + j] += Sigma_inv[n1, n2]
        idx_n = numpy.arange(n)
        for j in range(4):
            H_full[:, 4 * idx_n[:, None] + j, 4 * idx_n[None, :] + j] += Sigma_inv
        prior_g = numpy.einsum("bnm,bmj->bnj", Sigma_inv, z).reshape(b, dim)
        g_full -= prior_g

        # Add pairwise likelihood Hessian (8x8 blocks along block diagonal) and gradient
        for p_idx in range(n // 2):
            s = 8 * p_idx
            H_full[:, s:s + 8, s:s + 8] += H_pair[:, p_idx]
            g_full[:, s:s + 8] += g_pair[:, p_idx]
        H_full[:, numpy.arange(dim), numpy.arange(dim)] += lam

        dz = numpy.linalg.solve(H_full, g_full[..., None])[..., 0].reshape(b, n, 4)
        dz = numpy.clip(dz, -0.7, 0.7)
        z = numpy.clip(z + dz, -3.8, 3.8)
        lam = max(0.02, lam * 0.55)

    th = mean[:, None, :] + spread[:, None, :] * numpy.tanh(0.7 * z)
    return numpy.ascontiguousarray(th, dtype=numpy.float64)
