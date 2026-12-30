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


def _sim_naive_no_depl(batch, theta):
    drive = batch["drive"]
    b, n, r, ticks = drive.shape
    sig = numpy.empty((b, n, r, ticks // 2, 2), dtype=numpy.float64)
    pars = tuple(theta[..., j] for j in range(4))
    for ep in range(r):
        e = batch["initial"][:, :, ep, 0].copy()
        i = batch["initial"][:, :, ep, 1].copy()
        w = batch["initial"][:, :, ep, 2].copy()  # ignores 0.82/0.18 carryover & depletion
        for t in range(ticks):
            e, i, w = advance((e, i, w), pars, drive[:, :, ep, t])
            if t % 2 == 1:
                sig[:, :, ep, t // 2, 0] = numpy.log1p(e)
                sig[:, :, ep, t // 2, 1] = numpy.log1p(i)
    return sig


def identify(batch):
    b, n, r, m, _ = batch["obs"].shape
    mean = batch["mean"]
    spread = batch["spread"]
    obs = batch["obs"]
    sensor = batch["sensor"]
    color_inv = numpy.linalg.inv(batch["color"])
    valid = numpy.isfinite(obs[..., 0]) & numpy.isfinite(obs[..., 1])
    obs_clean = numpy.where(valid[..., None], obs, 0.0)

    z = numpy.zeros((b, n, 4), dtype=numpy.float64)
    eps = 1e-3
    for _ in range(5):
        th = mean[:, None, :] + spread[:, None, :] * numpy.tanh(0.7 * z)
        s0 = _sim_naive_no_depl(batch, th)
        y0 = numpy.einsum("bnrij,bnrmj->bnrmi", sensor, s0)
        res = numpy.einsum("bnrij,bnrmj->bnrmi", color_inv, obs_clean - y0)
        res = numpy.where(valid[..., None], res, 0.0)

        J = numpy.empty((b, n, r, m, 2, 4), dtype=numpy.float64)
        for j in range(4):
            zp = z.copy()
            zp[..., j] += eps
            thp = mean[:, None, :] + spread[:, None, :] * numpy.tanh(0.7 * zp)
            sp = _sim_naive_no_depl(batch, thp)
            yp = numpy.einsum("bnrij,bnrmj->bnrmi", sensor, sp)
            dy = numpy.einsum("bnrij,bnrmj->bnrmi", color_inv, yp - y0) / eps
            J[..., j] = numpy.where(valid[..., None], dy, 0.0)

        Jf = J.reshape(b, n, -1, 4)
        rf = res.reshape(b, n, -1)
        H = numpy.einsum("bnki,bnkj->bnij", Jf, Jf) + 1.0 * numpy.eye(4)
        g = numpy.einsum("bnki,bnk->bni", Jf, rf) - z
        dz = numpy.linalg.solve(H, g[..., None])[..., 0]
        z = numpy.clip(z + 0.7 * dz, -4.0, 4.0)

    th = mean[:, None, :] + spread[:, None, :] * numpy.tanh(0.7 * z)
    return numpy.ascontiguousarray(th, dtype=numpy.float64)
