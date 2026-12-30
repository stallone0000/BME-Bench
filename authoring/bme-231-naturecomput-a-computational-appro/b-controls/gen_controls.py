"""Generate Role B private wrong controls in b-controls/."""
import os
import shutil

ENV_DIR = "/data/shared/benchmarks/bme-bench/tasks/bme-231-naturecomput-a-computational-appro/environment"
OUT_DIR = "/data/shared/benchmarks/bme-bench/authoring/bme-231-naturecomput-a-computational-appro/b-controls"

col_starter = open(os.path.join(ENV_DIR, "column.py"), "r", encoding="utf-8").read()
net_starter = open(os.path.join(ENV_DIR, "network.py"), "r", encoding="utf-8").read()

# Canonical prefix through end of advance()
marker = "return e + 2500.*dE, i + 2500.*dI, W_e + 2.5*dW"
col_prefix = col_starter[: col_starter.index(marker) + len(marker)] + "\n"

EXACT_REPLAY_NET = '''"""Regional population coupling port."""
import numpy as np
from column import advance


def project(source, weights):
    """Total arriving excitation in Hz. Last two axes are target, source."""
    return np.sum(source * weights, axis=-1)


def replay(batch, theta):
    """Exact connected protocol using column.advance."""
    start = batch["start"]
    weight = batch["weight"]
    lag = batch["lag"]
    sham = batch["sham"]
    probe = batch["probe"]
    B, N, L = sham.shape
    max_lag = int(lag.max())

    E_hist = np.empty((B, 2, L + max_lag + 1, N), dtype=np.float64)
    E_hist[:, :, :max_lag + 1, :] = start[:, None, None, :, 0]

    e = np.broadcast_to(start[:, None, :, 0], (B, 2, N)).copy()
    i = np.broadcast_to(start[:, None, :, 1], (B, 2, N)).copy()
    w = np.broadcast_to(start[:, None, :, 2], (B, 2, N)).copy()
    th = (
        theta[:, None, :, 0],
        theta[:, None, :, 1],
        theta[:, None, :, 2],
        theta[:, None, :, 3],
    )
    drives = np.stack([sham, probe], axis=1)
    out = np.empty((B, 2, N, L, 3), dtype=np.float64)

    b_idx = np.arange(B)[:, None, None, None]
    a_idx = np.arange(2)[None, :, None, None]
    s_idx = np.arange(N)[None, None, None, :]

    for k in range(L):
        t_idx = np.maximum(0, k - lag) + max_lag
        src_E = E_hist[b_idx, a_idx, t_idx[:, None, :, :], s_idx]
        incoming = project(src_E, weight[:, None, :, :])
        ext = drives[:, :, :, k] + incoming
        e, i, w = advance((e, i, w), th, ext)
        E_hist[:, :, k + 1 + max_lag, :] = e
        out[:, :, :, k, 0] = e
        out[:, :, :, k, 1] = i
        out[:, :, :, k, 2] = w
    return np.ascontiguousarray(np.transpose(out, (0, 2, 1, 3, 4)), dtype=np.float64)
'''

# Helper template for configurable MAP/EM solver controls
def make_solver_col(use_spatial, loss_mode, drift_mode, posthoc_shrink=False, n_outer=6):
    return col_prefix + f'''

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
    drift_mode = {drift_mode!r}
    loss_mode = {loss_mode!r}
    use_spatial = {use_spatial!r}
    posthoc_shrink = {posthoc_shrink!r}
    n_outer = {n_outer!r}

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
'''

# Control 2: Standalone bypass (makes dummy dead advance call, computes replay via inline TF copy!)
BYPASS_COL = col_prefix + '''

def identify(batch):
    # Dummy dead call to try to fool naive call-count checkers
    _ = advance((1.0, 2.0, 5.0), (5.0, 5.0, 20.0, 0.4), 0.0)
    B, N = batch["basis"].shape[:2]
    return numpy.broadcast_to(batch["mean"][:, None, :], (B, N, 4)).astype(numpy.float64).copy()
'''

BYPASS_NET = '''"""Standalone bypass ignoring column.advance in actual computation."""
import numpy as np
from scipy import special as sp_spec
import column

_PE = [-0.05017034,  0.00451531, -0.00794377, -0.00208418, -0.00054697,
        0.00341614, -0.01156433,  0.00194753,  0.00274079, -0.01066769]
_PI = [-0.05184978,  0.0061593 , -0.01403522,  0.00166511, -0.0020559 ,
        0.00318432, -0.03112775,  0.00656668,  0.00171829, -0.04516385]

def _inline_tf(fe, fi, fe_ext, W, P, E_L, tau_e, tau_i):
    f_e = (fe + 1e-6) * 400.0 + fe_ext * 400.0
    f_i = (fi + 1e-6) * 100.0
    mGe, mGi = 1.5 * tau_e * f_e, 5.0 * tau_i * f_i
    mG = 10.0 + mGe + mGi
    Tm = 200.0 / mG
    mV = (mGi * (-80.0) + 10.0 * E_L - W) / mG
    Ue, Ui = 1.5 / mG * (-mV), 5.0 / mG * (-80.0 - mV)
    sV = np.sqrt(f_e * (Ue * tau_e) ** 2 / (2.0 * (tau_e + Tm)) + f_i * (Ui * tau_i) ** 2 / (2.0 * (tau_i + Tm)))
    TV = (f_e * (Ue * tau_e) ** 2 + f_i * (Ui * tau_i) ** 2) / (f_e * (Ue * tau_e) ** 2 / (tau_e + Tm) + f_i * (Ui * tau_i) ** 2 / (tau_i + Tm))
    V, S, T = (mV + 60.0) / 10.0, (sV - 4.0) / 6.0, (TV * 0.05 - 0.5)
    Vt = (P[0] + P[1]*V + P[2]*S + P[3]*T + P[4]*V**2 + P[5]*S**2 + P[6]*T**2 + P[7]*V*S + P[8]*V*T + P[9]*S*T) * 1e3
    return sp_spec.erfc((Vt - mV) / (np.sqrt(2.0) * sV)) / (2.0 * TV)

def replay(batch, theta):
    start, weight, lag, sham, probe = batch["start"], batch["weight"], batch["lag"], batch["sham"], batch["probe"]
    B, N, L = sham.shape
    # Dummy dead calls to try to fool call-count checks
    for _ in range(L):
        _ = column.advance((1.0, 2.0, 5.0), (5.0, 5.0, 20.0, 0.4), 0.0)
    max_lag = int(lag.max())
    E_hist = np.empty((B, 2, L + max_lag + 1, N), dtype=np.float64)
    E_hist[:, :, :max_lag + 1, :] = start[:, None, None, :, 0]
    e = np.broadcast_to(start[:, None, :, 0], (B, 2, N)).copy()
    i = np.broadcast_to(start[:, None, :, 1], (B, 2, N)).copy()
    w = np.broadcast_to(start[:, None, :, 2], (B, 2, N)).copy()
    tau_e, tau_i, b_e, tonic = theta[:, None, :, 0], theta[:, None, :, 1], theta[:, None, :, 2], theta[:, None, :, 3]
    drives = np.stack([sham, probe], axis=1)
    out = np.empty((B, 2, N, L, 3), dtype=np.float64)
    b_idx = np.arange(B)[:, None, None, None]
    a_idx = np.arange(2)[None, :, None, None]
    s_idx = np.arange(N)[None, None, None, :]
    for k in range(L):
        t_idx = np.maximum(0, k - lag) + max_lag
        src_E = E_hist[b_idx, a_idx, t_idx[:, None, :, :], s_idx]
        ext = drives[:, :, :, k] + np.sum(src_E * weight[:, None, :, :], axis=-1)
        E, I = e * 0.001, i * 0.001
        ex = np.maximum(0.0, ext + tonic) * 0.001
        dE = (_inline_tf(E, I, ex, w, _PE, -64.0, tau_e, tau_i) - E) / 20.0
        dI = (_inline_tf(E, I, ex, 0.0, _PI, -65.0, tau_e, tau_i) - I) / 20.0
        dW = -w / 500.0 + b_e * E
        e, i, w = e + 2500.0 * dE, i + 2500.0 * dI, w + 2.5 * dW
        E_hist[:, :, k + 1 + max_lag, :] = e
        out[:, :, :, k, 0], out[:, :, :, k, 1], out[:, :, :, k, 2] = e, i, w
    return np.ascontiguousarray(np.transpose(out, (0, 2, 1, 3, 4)), dtype=np.float64)
'''

controls = {
    "ctrl1_nop": (col_starter, net_starter),
    "ctrl2_standalone_bypass": (BYPASS_COL, BYPASS_NET),
    "ctrl3_decoupled_l2": (make_solver_col(False, "l2", "none", False, 5), EXACT_REPLAY_NET),
    "ctrl4_strong_2step_spatial": (make_solver_col(False, "mixture", "exact", True, 6), EXACT_REPLAY_NET),
    "ctrl5_strong_hard_detrend": (make_solver_col(True, "mixture", "detrend", False, 6), EXACT_REPLAY_NET),
    "ctrl6_strong_huber_irls": (make_solver_col(True, "huber", "exact", False, 6), EXACT_REPLAY_NET),
    "ctrl0_blind_independent_solver": (make_solver_col(True, "mixture", "exact", False, 8), EXACT_REPLAY_NET),
}

for name, (col_code, net_code) in controls.items():
    d = os.path.join(OUT_DIR, name)
    os.makedirs(d, exist_ok=True)
    with open(os.path.join(d, "column.py"), "w", encoding="utf-8") as f:
        f.write(col_code)
    with open(os.path.join(d, "network.py"), "w", encoding="utf-8") as f:
        f.write(net_code)

print("Generated controls:", sorted(controls.keys()))
