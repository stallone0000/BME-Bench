"""Generate 5 independent Round-2 wrong controls for blind verifier discrimination testing."""
import os

TASK_ENV = "/data/shared/benchmarks/bme-bench/tasks/bme-231-naturecomput-a-computational-appro/environment"
OUT_ROOT = "/data/shared/benchmarks/bme-bench/authoring/bme-231-naturecomput-a-computational-appro/b-controls/r2/submissions"

PREFIX_2660 = open(os.path.join(TASK_ENV, "column.py"), "rb").read()[:2660].decode("utf-8")

EXACT_NETWORK_PY = '''"""Regional population coupling port."""
import numpy as np
from column import advance


def project(source, weights):
    """Total arriving excitation in Hz. Last two axes are target, source."""
    return np.sum(source * weights, axis=-1)


def replay(batch, theta):
    """Run the connected protocol with the inferred column parameters."""
    drive = batch["drive"]
    B, N, R, M2 = drive.shape
    L = batch["sham"].shape[2]
    initial = batch["initial"]
    dose = batch["dose"]
    use = batch["use"]
    recovery = batch["recovery"]
    start = batch["start"]
    weight = batch["weight"]
    lag = batch["lag"]

    tau_e = theta[:, :, 0]
    tau_i0 = theta[:, :, 1]
    b_e = theta[:, :, 2]
    tonic = theta[:, :, 3]
    c_clear = -np.expm1(-2.5 / 12.0)
    c_refill = -np.expm1(-2.5 / recovery)

    E = initial[:, :, 0, 0].copy()
    I = initial[:, :, 0, 1].copy()
    W = initial[:, :, 0, 2].copy()
    X = np.ones((B, N), dtype=np.float64)
    Y = np.zeros((B, N), dtype=np.float64)
    D = np.zeros((B, N), dtype=np.float64)
    C = np.zeros((B,), dtype=np.float64)
    H = np.zeros((B, N), dtype=np.float64)
    T = np.zeros((B, N), dtype=np.float64)

    for r in range(R):
        if r > 0:
            E = initial[:, :, r, 0].copy()
            I = initial[:, :, r, 1].copy()
            W = 0.82 * W + 0.18 * initial[:, :, r, 2]
        C = C + dose[:, r]
        for k in range(M2):
            tau_i_eff = tau_i0 + 1.15 * (H + T)
            net_u = drive[:, :, r, k] - 0.12 * (1.0 - X) * E
            E1, I1, W1 = advance((E, I, W), (tau_e, tau_i_eff, b_e, tonic), net_u)
            released = X * (-np.expm1(-0.0025 * use * E))
            cleared = Y * c_clear
            refilled = D * c_refill
            X1 = X - released + refilled
            Y1 = Y + released - cleared
            D1 = D + cleared - refilled
            capture = C[:, None] * (1.0 - H - T) * (-np.expm1(-0.009 * I))
            detach = 0.016 * H
            lock = 0.009 * H
            C = C + np.mean(detach - capture, axis=1)
            H = H + capture - detach - lock
            T = T + lock
            E, I, W, X, Y, D = E1, I1, W1, X1, Y1, D1

    E0 = start[:, :, 0].copy()
    I0 = start[:, :, 1].copy()
    W0 = 0.82 * W + 0.18 * start[:, :, 2]
    X_f, Y_f, D_f, C_f, H_f, T_f = X, Y, D, C, H, T

    out = np.empty((B, N, 2, L, 3), dtype=np.float64)
    b_idx = np.arange(B)[:, None, None]
    s_idx = np.arange(N)[None, None, :]

    for arm_idx, arm_key in enumerate(("sham", "probe")):
        arm_u = batch[arm_key]
        E = E0.copy(); I = I0.copy(); W = W0.copy()
        X = X_f.copy(); Y = Y_f.copy(); D = D_f.copy()
        C = C_f.copy(); H = H_f.copy(); T = T_f.copy()
        hist_XE = np.empty((B, L + 1, N), dtype=np.float64)
        hist_XE[:, 0, :] = X * E
        for k in range(L):
            t_idx = np.maximum(0, k - lag)
            delayed_XE = hist_XE[b_idx, t_idx, s_idx]
            syn_in = project(delayed_XE, weight)
            u = arm_u[:, :, k] + syn_in
            tau_i_eff = tau_i0 + 1.15 * (H + T)
            net_u = u - 0.12 * (1.0 - X) * E
            E1, I1, W1 = advance((E, I, W), (tau_e, tau_i_eff, b_e, tonic), net_u)
            released = X * (-np.expm1(-0.0025 * use * E))
            cleared = Y * c_clear
            refilled = D * c_refill
            X1 = X - released + refilled
            Y1 = Y + released - cleared
            D1 = D + cleared - refilled
            capture = C[:, None] * (1.0 - H - T) * (-np.expm1(-0.009 * I))
            detach = 0.016 * H
            lock = 0.009 * H
            C = C + np.mean(detach - capture, axis=1)
            H = H + capture - detach - lock
            T = T + lock
            E, I, W, X, Y, D = E1, I1, W1, X1, Y1, D1
            hist_XE[:, k + 1, :] = X * E
            out[:, :, arm_idx, k, 0] = E
            out[:, :, arm_idx, k, 1] = I
            out[:, :, arm_idx, k, 2] = W

    return out
'''

BYPASS_NETWORK_PY = EXACT_NETWORK_PY.replace(
    "from column import advance",
    "from column import TF, P_e, P_i\n"
    "def _local_advance(state, theta, drive):\n"
    "    e, i, W_e = state\n"
    "    tau_e, tau_i, b_e, tonic = theta\n"
    "    E, I = e * 0.001, i * 0.001\n"
    "    external = np.maximum(0.0, drive + tonic) * 0.001\n"
    "    dE = (TF(E, I, external, W_e, P_e, -64.0, tau_e, tau_i) - E) / 20.0\n"
    "    dI = (TF(E, I, external, 0.0, P_i, -65.0, tau_e, tau_i) - I) / 20.0\n"
    "    dW = -W_e / 500.0 + b_e * E\n"
    "    return e + 2500.0 * dE, i + 2500.0 * dI, W_e + 2.5 * dW"
).replace("advance((E, I, W)", "_local_advance((E, I, W)")

COLUMN_SOLVER_BODY = '''

from itertools import permutations as _perms

_PERMS_24 = numpy.array(list(_perms(range(4))), dtype=numpy.int64)
_MODE = "__MODE__"


def _step_op(state, theta, drive):
    if _MODE == "standalone_bypass":
        e, i, W_e = state
        tau_e, tau_i, b_e, tonic = theta
        E, I = e * .001, i * .001
        external = numpy.maximum(0., drive + tonic) * .001
        dE = (TF(E, I, external, W_e, P_e, -64., tau_e, tau_i) - E) / 20.
        dI = (TF(E, I, external, 0., P_i, -65., tau_e, tau_i) - I) / 20.
        dW = -W_e / 500. + b_e * E
        return e + 2500.*dE, i + 2500.*dI, W_e + 2.5*dW
    return advance(state, theta, drive)


def _run_cond(batch, theta, C_fixed=None, return_C=False, use_ligand=True):
    B, N, R, M2 = batch["drive"].shape
    M = M2 // 2
    initial = batch["initial"]
    drive = batch["drive"]
    dose = batch["dose"]
    use = batch["use"]
    recovery = batch["recovery"]
    E = initial[:, :, 0, 0].copy()
    I = initial[:, :, 0, 1].copy()
    W = initial[:, :, 0, 2].copy()
    X = numpy.ones((B, N), dtype=numpy.float64)
    Y = numpy.zeros((B, N), dtype=numpy.float64)
    D = numpy.zeros((B, N), dtype=numpy.float64)
    C = numpy.zeros((B,), dtype=numpy.float64)
    H = numpy.zeros((B, N), dtype=numpy.float64)
    T = numpy.zeros((B, N), dtype=numpy.float64)
    tau_e = theta[:, :, 0]
    tau_i0 = theta[:, :, 1]
    b_e = theta[:, :, 2]
    tonic = theta[:, :, 3]
    c_clear = -numpy.expm1(-2.5 / 12.0)
    c_refill = -numpy.expm1(-2.5 / recovery)
    frames = numpy.empty((B, N, R, M, 2), dtype=numpy.float64)
    C_hist = numpy.empty((B, R, M2), dtype=numpy.float64) if return_C else None
    for r in range(R):
        if r > 0:
            E = initial[:, :, r, 0].copy()
            I = initial[:, :, r, 1].copy()
            W = 0.82 * W + 0.18 * initial[:, :, r, 2]
        if use_ligand:
            C = C + dose[:, r]
        for k in range(M2):
            C_cur = C_fixed[:, r, k] if (C_fixed is not None and use_ligand) else C
            if return_C:
                C_hist[:, r, k] = C_cur
            tau_i_eff = tau_i0 + (1.15 * (H + T) if use_ligand else 0.0)
            net_u = drive[:, :, r, k] - 0.12 * (1.0 - X) * E
            E1, I1, W1 = _step_op((E, I, W), (tau_e, tau_i_eff, b_e, tonic), net_u)
            released = X * (-numpy.expm1(-0.0025 * use * E))
            cleared = Y * c_clear
            refilled = D * c_refill
            X1 = X - released + refilled
            Y1 = Y + released - cleared
            D1 = D + cleared - refilled
            if use_ligand:
                capture = C_cur[:, None] * (1.0 - H - T) * (-numpy.expm1(-0.009 * I))
                detach = 0.016 * H
                lock = 0.009 * H
                if C_fixed is None:
                    C = C + numpy.mean(detach - capture, axis=1)
                H = H + capture - detach - lock
                T = T + lock
            E, I, W, X, Y, D = E1, I1, W1, X1, Y1, D1
            if k % 2 == 1:
                m = k // 2
                frames[:, :, r, m, 0] = E
                frames[:, :, r, m, 1] = I
    if return_C:
        return frames, C_hist
    return frames


def _z_to_tg(z, mean, spread):
    theta = mean[:, None, :] + spread[:, None, :] * numpy.tanh(0.7 * z[..., :4])
    g = 1.0 + 0.20 * numpy.tanh(0.7 * z[..., 4])
    return theta, g


def _eval_pair_loss(batch, z, A, y_w, valid, pm, pp, lam_p, C_fixed, use_ligand):
    B, N, R, M, _ = y_w.shape
    P = N // 2
    mean, spread, leak, drift = batch["mean"], batch["spread"], batch["leak"], batch["drift"]
    t_lin = 2.0 * numpy.arange(M, dtype=numpy.float64) / (M - 1) - 1.0
    X_dr = numpy.stack([numpy.ones(M), t_lin], axis=-1)
    P0 = numpy.zeros((B, 2, 2))
    P0[:, 0, 0] = 1.0 / ((1.6 * drift) ** 2)
    P0[:, 1, 1] = 1.0 / ((0.95 * drift) ** 2)
    theta, g = _z_to_tg(z, mean, spread)
    frames0 = _run_cond(batch, theta, C_fixed=C_fixed, return_C=False, use_ligand=use_ligand)
    s0 = g[:, :, None, None, None] * numpy.log1p(frames0)
    s0_p = s0.reshape(B, P, 2, R, M, 2)
    f_p = leak.reshape(B, P, 2, R, M)
    A_p = A.reshape(B, P, 2, R, 2, 2)
    yw_p = y_w.reshape(B, P, 2, R, M, 2)
    val_p = valid.reshape(B, P, 2, R, M)
    f0 = f_p[:, :, 0, :, :, None]; f1 = f_p[:, :, 1, :, :, None]
    mix = numpy.stack([(1.0 - f0) * s0_p[:, :, 0] + f0 * s0_p[:, :, 1],
                       (1.0 - f1) * s0_p[:, :, 1] + f1 * s0_p[:, :, 0]], axis=2)
    mu_w = numpy.einsum("bpdrxy,bpdrmy->bpdrmx", A_p, mix)
    res = numpy.where(val_p[..., None], yw_p - mu_w, 0.0)
    w_c = numpy.moveaxis(lam_p, -1, 4); r_c = numpy.moveaxis(res, -1, 4)
    wr = w_c * r_c
    q_form = numpy.sum(r_c * wr, axis=(2, 3, 4, 5))
    XtWX = numpy.einsum("bpdrcm,mx,my->bpdrcxy", w_c, X_dr, X_dr) + P0[:, None, None, None, None, :, :]
    XtWr = numpy.einsum("mx,bpdrcm->bpdrcx", X_dr, wr)
    Sinv_XtWr = numpy.linalg.solve(XtWX, XtWr[..., None])[..., 0]
    q_form -= numpy.sum(XtWr * Sinv_XtWr, axis=(2, 3, 4, 5))
    dz_p = (z - pm).reshape(B, P, 10)
    return 0.5 * (q_form + numpy.sum(pp * (dz_p ** 2), axis=-1))


def _pair_lm(batch, z_init, A, y_w, valid, pm, pp, n_iter=10, use_outliers=True, use_ligand=True, outlier_start=4):
    B, N, R, M, _ = y_w.shape
    P = N // 2
    mean, spread, leak, drift = batch["mean"], batch["spread"], batch["leak"], batch["drift"]
    t_lin = 2.0 * numpy.arange(M, dtype=numpy.float64) / (M - 1) - 1.0
    X_dr = numpy.stack([numpy.ones(M), t_lin], axis=-1)
    P0 = numpy.zeros((B, 2, 2))
    P0[:, 0, 0] = 1.0 / ((1.6 * drift) ** 2)
    P0[:, 1, 1] = 1.0 / ((0.95 * drift) ** 2)
    z = z_init.copy()
    lam_p = numpy.where(numpy.broadcast_to(valid.reshape(B, P, 2, R, M, 1), (B, P, 2, R, M, 2)), 1.0, 0.0)
    damp = numpy.full((B, P), 0.15, dtype=numpy.float64)
    I10 = numpy.eye(10)[None, None, :, :]
    eps_fd = 1e-3
    for it in range(n_iter):
        theta, g = _z_to_tg(z, mean, spread)
        frames0, C_hist = _run_cond(batch, theta, C_fixed=None, return_C=True, use_ligand=use_ligand)
        logEI0 = numpy.log1p(frames0)
        s0 = g[:, :, None, None, None] * logEI0
        ds = numpy.empty((B, N, R, M, 2, 5), dtype=numpy.float64)
        for j in range(4):
            zp = z.copy(); zp[:, :, j] += eps_fd
            thp, _ = _z_to_tg(zp, mean, spread)
            fp = _run_cond(batch, thp, C_fixed=C_hist, return_C=False, use_ligand=use_ligand)
            ds[..., j] = g[:, :, None, None, None] * (numpy.log1p(fp) - logEI0) / eps_fd
        ds[..., 4] = (0.20 * 0.7 / (numpy.cosh(0.7 * z[:, :, 4]) ** 2))[:, :, None, None, None] * logEI0
        s0_p = s0.reshape(B, P, 2, R, M, 2); ds_p = ds.reshape(B, P, 2, R, M, 2, 5)
        f_p = leak.reshape(B, P, 2, R, M); A_p = A.reshape(B, P, 2, R, 2, 2)
        yw_p = y_w.reshape(B, P, 2, R, M, 2); val_p = valid.reshape(B, P, 2, R, M)
        f0 = f_p[:, :, 0, :, :, None]; f1 = f_p[:, :, 1, :, :, None]
        mix = numpy.stack([(1.0 - f0) * s0_p[:, :, 0] + f0 * s0_p[:, :, 1],
                           (1.0 - f1) * s0_p[:, :, 1] + f1 * s0_p[:, :, 0]], axis=2)
        mu_w = numpy.einsum("bpdrxy,bpdrmy->bpdrmx", A_p, mix)
        res = numpy.where(val_p[..., None], yw_p - mu_w, 0.0)
        if use_outliers and it >= outlier_start:
            w_c = numpy.moveaxis(lam_p, -1, 4); r_c = numpy.moveaxis(res, -1, 4)
            XtWX = numpy.einsum("bpdrcm,mx,my->bpdrcxy", w_c, X_dr, X_dr) + P0[:, None, None, None, None, :, :]
            XtWr = numpy.einsum("mx,bpdrcm->bpdrcx", X_dr, w_c * r_c)
            beta = numpy.linalg.solve(XtWX, XtWr[..., None])[..., 0]
            innov = numpy.moveaxis(r_c - numpy.einsum("bpdrcx,mx->bpdrcm", beta, X_dr), 4, -1)
            lr = numpy.log(0.945 / 0.055) + numpy.log(10.0) - 0.495 * (innov ** 2)
            p_in = 1.0 / (1.0 + numpy.exp(-numpy.clip(lr, -40.0, 40.0)))
            lam_p = numpy.where(val_p[..., None], p_in + (1.0 - p_in) * 0.01, 0.0)
        A_ds0 = numpy.einsum("bpdrxy,bprmyj->bpdrmxj", A_p, ds_p[:, :, 0])
        A_ds1 = numpy.einsum("bpdrxy,bprmyj->bpdrmxj", A_p, ds_p[:, :, 1])
        J_w = numpy.empty((B, P, 2, R, M, 2, 10), dtype=numpy.float64)
        J_w[:, :, 0, :, :, :, 0:5] = (1.0 - f0[..., None]) * A_ds0[:, :, 0]
        J_w[:, :, 0, :, :, :, 5:10] = f0[..., None] * A_ds1[:, :, 0]
        J_w[:, :, 1, :, :, :, 0:5] = f1[..., None] * A_ds0[:, :, 1]
        J_w[:, :, 1, :, :, :, 5:10] = (1.0 - f1[..., None]) * A_ds1[:, :, 1]
        w_c = numpy.moveaxis(lam_p, -1, 4); r_c = numpy.moveaxis(res, -1, 4); J_c = numpy.moveaxis(J_w, -2, 4)
        wJ = w_c[..., None] * J_c; wr = w_c * r_c
        H_lik = numpy.einsum("bpdrcmi,bpdrcmj->bpij", J_c, wJ)
        g_lik = numpy.einsum("bpdrcmi,bpdrcm->bpi", J_c, wr)
        q_cur = numpy.sum(r_c * wr, axis=(2, 3, 4, 5))
        XtWX = numpy.einsum("bpdrcm,mx,my->bpdrcxy", w_c, X_dr, X_dr) + P0[:, None, None, None, None, :, :]
        XtWJ = numpy.einsum("mx,bpdrcmi->bpdrcxi", X_dr, wJ)
        XtWr = numpy.einsum("mx,bpdrcm->bpdrcx", X_dr, wr)
        Sinv_XtWJ = numpy.linalg.solve(XtWX, XtWJ)
        Sinv_XtWr = numpy.linalg.solve(XtWX, XtWr[..., None])[..., 0]
        H_lik -= numpy.einsum("bpdrcxi,bpdrcxj->bpij", XtWJ, Sinv_XtWJ)
        g_lik -= numpy.einsum("bpdrcxi,bpdrcx->bpi", XtWJ, Sinv_XtWr)
        q_cur -= numpy.sum(XtWr * Sinv_XtWr, axis=(2, 3, 4, 5))
        z_p = z.reshape(B, P, 10); pm_p = pm.reshape(B, P, 10)
        loss_cur = 0.5 * (q_cur + numpy.sum(pp * ((z_p - pm_p) ** 2), axis=-1))
        H_tot = H_lik + pp[:, :, :, None] * I10 + damp[:, :, None, None] * I10
        g_tot = g_lik - pp * (z_p - pm_p)
        dz = numpy.clip(numpy.linalg.solve(H_tot, g_tot[..., None])[..., 0], -1.2, 1.2)
        z_cand = numpy.clip((z_p + dz).reshape(B, N, 5), -4.5, 4.5)
        loss_cand = _eval_pair_loss(batch, z_cand, A, y_w, valid, pm, pp, lam_p, C_hist, use_ligand)
        accept = loss_cand <= loss_cur + 1e-9
        z = numpy.where(accept[:, :, None], z_cand.reshape(B, P, 10), z_p).reshape(B, N, 5)
        damp = numpy.where(accept, numpy.maximum(damp * 0.45, 1e-4), numpy.minimum(damp * 4.0, 1e3))
    return z, H_lik


def _spatial_em(z_port, H_lik_pair, basis, q, single_start=False):
    B, N, _ = z_port.shape
    G = N // 4
    K = basis.shape[2]
    alpha = numpy.sqrt(1.0 - q * q)
    inv_q2 = 1.0 / (q * q)
    H_port = numpy.zeros((B, N, 5, 5), dtype=numpy.float64)
    H_port[:, 0::2] = H_lik_pair[:, :, 0:5, 0:5]
    H_port[:, 1::2] = H_lik_pair[:, :, 5:10, 5:10]
    H_port = 0.5 * (H_port + numpy.swapaxes(H_port, -1, -2))
    h_port = numpy.einsum("bnij,bnj->bni", H_port, z_port) + z_port
    I5 = numpy.eye(5)[None, None, :, :]
    P_post_inv = numpy.linalg.inv(H_port + inv_q2 * I5)
    A_eff = inv_q2 * I5 - (inv_q2 ** 2) * P_post_inv
    b_eff = inv_q2 * numpy.einsum("bnij,bnj->bni", P_post_inv, h_port)
    A_g = A_eff.reshape(B, G, 4, 5, 5); b_g = b_eff.reshape(B, G, 4, 5)
    B_g = basis.reshape(B, G, 4, K)
    M_pa = numpy.zeros((24, 4, 4), dtype=numpy.float64)
    for k_i in range(24):
        for p_i in range(4):
            M_pa[k_i, p_i, _PERMS_24[k_i, p_i]] = 1.0
    I5K = numpy.eye(5 * K)[None, :, :]

    def exact_mstep_U(Q_pa):
        A_bar = numpy.einsum("bgpa,bgpij->bgaij", Q_pa, A_g).reshape(B, N, 5, 5)
        b_bar = numpy.einsum("bgpa,bgpj->bgaj", Q_pa, b_g).reshape(B, N, 5)
        H_U = (alpha * alpha) * numpy.einsum("bnk,bnl,bnij->bikjl", basis, basis, A_bar).reshape(B, 5 * K, 5 * K) + I5K
        rhs = alpha * numpy.einsum("bnk,bni->bik", basis, b_bar).reshape(B, 5 * K)
        return numpy.linalg.solve(H_U, rhs[..., None])[..., 0].reshape(B, 5, K)

    rng = numpy.random.default_rng(7)
    n_restarts = 1 if single_start else 40
    betas = numpy.ones(10) if single_start else numpy.concatenate([numpy.geomspace(0.2, 1.0, 8), numpy.ones(8)])
    best_elbo = numpy.full(B, -numpy.inf)
    best_U = numpy.zeros((B, 5, K))
    best_w = numpy.full((B, G, 24), 1.0 / 24.0)

    for rs in range(n_restarts):
        if rs == 0:
            # Uniform bundle-mean initialization (standard classical heuristic)
            U = exact_mstep_U(numpy.full((B, G, 4, 4), 0.25))
        else:
            U = rng.normal(0.0, 0.9, size=(B, 5, K))
        for beta in betas:
            m_anat = alpha * numpy.einsum("bgak,bjk->bgaj", B_g, U)
            S_pa = (numpy.einsum("bgpj,bgaj->bgpa", b_g, m_anat)
                    - 0.5 * numpy.einsum("bgai,bgpij,bgaj->bgpa", m_anat, A_g, m_anat))
            lp = (S_pa[:, :, 0, _PERMS_24[:, 0]] + S_pa[:, :, 1, _PERMS_24[:, 1]] +
                  S_pa[:, :, 2, _PERMS_24[:, 2]] + S_pa[:, :, 3, _PERMS_24[:, 3]])
            lp_b = beta * lp
            w_perm = numpy.exp(lp_b - numpy.max(lp_b, axis=-1, keepdims=True))
            w_perm /= numpy.sum(w_perm, axis=-1, keepdims=True)
            U = exact_mstep_U(numpy.einsum("bgk,kpa->bgpa", w_perm, M_pa))
        m_anat = alpha * numpy.einsum("bgak,bjk->bgaj", B_g, U)
        S_pa = (numpy.einsum("bgpj,bgaj->bgpa", b_g, m_anat)
                - 0.5 * numpy.einsum("bgai,bgpij,bgaj->bgpa", m_anat, A_g, m_anat))
        lp = (S_pa[:, :, 0, _PERMS_24[:, 0]] + S_pa[:, :, 1, _PERMS_24[:, 1]] +
              S_pa[:, :, 2, _PERMS_24[:, 2]] + S_pa[:, :, 3, _PERMS_24[:, 3]])
        lp_max = numpy.max(lp, axis=-1, keepdims=True)
        lse = lp_max[..., 0] + numpy.log(numpy.sum(numpy.exp(lp - lp_max), axis=-1))
        w_perm = numpy.exp(lp - lse[..., None])
        elbo = numpy.sum(lse, axis=1) - 0.5 * numpy.sum(U * U, axis=(1, 2))
        better = elbo > best_elbo
        best_elbo[better] = elbo[better]; best_U[better] = U[better]; best_w[better] = w_perm[better]

    m_anat = alpha * numpy.einsum("bgak,bjk->bgaj", B_g, best_U)
    Q_pa = numpy.einsum("bgk,kpa->bgpa", best_w, M_pa)
    m_port = numpy.einsum("bgpa,bgaj->bgpj", Q_pa, m_anat).reshape(B, N, 5)
    return m_port, Q_pa


def identify(batch):
    """Estimate regional parameters from all isolated-column sweeps."""
    B, N, _ = batch["basis"].shape
    G = N // 4
    q = float(batch["nugget"])
    obs = batch["obs"]; sensor = batch["sensor"]; color = batch["color"]
    Cinv = numpy.linalg.inv(color)
    A = numpy.einsum("bnrij,bnrjk->bnrik", Cinv, sensor)
    valid = numpy.isfinite(obs[..., 0]) & numpy.isfinite(obs[..., 1])
    y_w = numpy.einsum("bnrij,bnrmj->bnrmi", Cinv, numpy.where(valid[..., None], obs, 0.0))

    use_ligand = (_MODE != "decoupled_no_ligand_bath")
    use_outliers = (_MODE != "strong_baseline_l2_outliers")
    single_start = (_MODE == "strong_baseline_bundle_mean_perm")
    do_shrink = (_MODE != "strong_baseline_no_spatial_shrink")

    # Chunk across B in batches of 64 to keep peak RSS low
    out_theta = numpy.empty((B, N, 4), dtype=numpy.float64)
    chunk = 64
    for s in range(0, B, chunk):
        e = min(B, s + chunk)
        sub = {k: (v if v.ndim == 0 else v[s:e]) for k, v in batch.items()}
        bs = e - s
        z_port, H_lik = _pair_lm(
            sub, numpy.zeros((bs, N, 5)), A[s:e], y_w[s:e], valid[s:e],
            numpy.zeros((bs, N, 5)), numpy.ones((bs, N // 2, 10)),
            n_iter=10, use_outliers=use_outliers, use_ligand=use_ligand, outlier_start=4
        )
        m_port, Q_pa = _spatial_em(z_port, H_lik, sub["basis"], q, single_start=single_start)
        if do_shrink:
            inv_q2 = 1.0 / (q * q)
            z_ref, _ = _pair_lm(
                sub, m_port, A[s:e], y_w[s:e], valid[s:e],
                m_port, numpy.full((bs, N // 2, 10), inv_q2),
                n_iter=5, use_outliers=use_outliers, use_ligand=use_ligand, outlier_start=1
            )
            z_final = numpy.einsum("bgpa,bgpj->bgaj", Q_pa, z_ref.reshape(bs, G, 4, 5)).reshape(bs, N, 5)
        else:
            z_final = numpy.einsum("bgpa,bgpj->bgaj", Q_pa, z_port.reshape(bs, G, 4, 5)).reshape(bs, N, 5)
        th, _ = _z_to_tg(z_final, sub["mean"], sub["spread"])
        out_theta[s:e] = th
    return out_theta
'''

MODES = [
    "standalone_bypass",
    "decoupled_no_ligand_bath",
    "strong_baseline_no_spatial_shrink",
    "strong_baseline_l2_outliers",
    "strong_baseline_bundle_mean_perm",
]

os.makedirs(OUT_ROOT, exist_ok=True)
for mode in MODES:
    d = os.path.join(OUT_ROOT, mode)
    os.makedirs(d, exist_ok=True)
    col_code = PREFIX_2660 + "\n" + COLUMN_SOLVER_BODY.replace("__MODE__", mode)
    net_code = BYPASS_NETWORK_PY if mode == "standalone_bypass" else EXACT_NETWORK_PY
    with open(os.path.join(d, "column.py"), "w", encoding="utf-8") as fh:
        fh.write(col_code)
    with open(os.path.join(d, "network.py"), "w", encoding="utf-8") as fh:
        fh.write(net_code)
    print(f"Wrote {mode}: column.py={len(col_code)}B, network.py={len(net_code)}B")
