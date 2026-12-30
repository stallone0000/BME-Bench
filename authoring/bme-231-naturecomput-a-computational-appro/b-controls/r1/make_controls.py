"""Generate independent Round 1 Role B discrimination controls."""
from pathlib import Path
import shutil

TASK_ENV = Path("/data/shared/benchmarks/bme-bench/tasks/bme-231-naturecomput-a-computational-appro/environment")
OUT_ROOT = Path("/data/shared/benchmarks/bme-bench/authoring/bme-231-naturecomput-a-computational-appro/b-controls/r1")

PREFIX_COL = (TASK_ENV / "column.py").read_bytes()[:2660].decode("utf-8") + "\n\n"
STARTER_COL = (TASK_ENV / "column.py").read_text(encoding="utf-8")
STARTER_NET = (TASK_ENV / "network.py").read_text(encoding="utf-8")

EXACT_REPLAY_NET = '''"""Regional population coupling port."""
import numpy as np
from column import advance


def project(source, weights):
    """Total arriving excitation in Hz. Last two axes are target, source."""
    return np.sum(source * weights, axis=-1)


def _step_res(e, x, y, d_res, recovery, use):
    rel = x * (-np.expm1(-0.0025 * use * e))
    clr = y * (-np.expm1(-2.5 / 12.0))
    ref = d_res * (-np.expm1(-2.5 / recovery))
    return x - rel + ref, y + rel - clr, d_res + clr - ref


def replay(batch, theta):
    """Exact connected protocol using column.advance."""
    drive = batch["drive"]
    b, n, r, ticks = drive.shape
    x = np.ones((b, n), dtype=np.float64)
    y = np.zeros((b, n), dtype=np.float64)
    d_res = np.zeros((b, n), dtype=np.float64)
    w = batch["initial"][:, :, 0, 2].copy()
    pars_c = tuple(theta[..., j] for j in range(4))
    rec = batch["recovery"]
    use = batch["use"]

    for ep in range(r):
        e = batch["initial"][:, :, ep, 0].copy()
        i = batch["initial"][:, :, ep, 1].copy()
        if ep > 0:
            w = 0.82 * w + 0.18 * batch["initial"][:, :, ep, 2]
        for t in range(ticks):
            u = drive[:, :, ep, t] - 0.12 * (1.0 - x) * e
            xn, yn, dn = _step_res(e, x, y, d_res, rec, use)
            e, i, w = advance((e, i, w), pars_c, u)
            x, y, d_res = xn, yn, dn

    # Reconnection boundary
    e0 = batch["start"][:, :, 0]
    i0 = batch["start"][:, :, 1]
    w0 = 0.82 * w + 0.18 * batch["start"][:, :, 2]

    l_steps = batch["sham"].shape[2]
    e = np.broadcast_to(e0[:, None, :], (b, 2, n)).copy()
    i = np.broadcast_to(i0[:, None, :], (b, 2, n)).copy()
    w = np.broadcast_to(w0[:, None, :], (b, 2, n)).copy()
    x = np.broadcast_to(x[:, None, :], (b, 2, n)).copy()
    y = np.broadcast_to(y[:, None, :], (b, 2, n)).copy()
    d_res = np.broadcast_to(d_res[:, None, :], (b, 2, n)).copy()

    pars_r = tuple(theta[:, None, :, j] for j in range(4))
    rec_r = rec[:, None, :]
    use_r = use[:, None, :]
    ext = np.stack([batch["sham"], batch["probe"]], axis=1)
    out = np.empty((b, 2, n, l_steps, 3), dtype=np.float64)

    weight = batch["weight"]
    lag = batch["lag"]
    row, col = np.nonzero(weight.reshape(-1, n))
    sub = row // n
    delay = lag[sub, row % n, col]
    wt = weight[sub, row % n, col]
    xe_hist = np.empty((l_steps, b, n, 2), dtype=np.float64)

    for k in range(l_steps):
        xe_hist[k] = (e * x).transpose(0, 2, 1)
        src = xe_hist[np.maximum(0, k - delay), sub, col]
        inc = np.stack(
            [np.bincount(row, weights=wt * src[:, arm], minlength=b * n).reshape(b, n) for arm in range(2)],
            axis=1,
        )
        u = ext[..., k] + inc - 0.12 * (1.0 - x) * e
        xn, yn, dn = _step_res(e, x, y, d_res, rec_r, use_r)
        e, i, w = advance((e, i, w), pars_r, u)
        x, y, d_res = xn, yn, dn
        out[..., k, 0] = e
        out[..., k, 1] = i
        out[..., k, 2] = w
    return np.ascontiguousarray(out.transpose(0, 2, 1, 3, 4), dtype=np.float64)
'''

# ---------------------------------------------------------------------------
# Control 2: Standalone bypass (inline shadow advance, dummy calls to advance)
# ---------------------------------------------------------------------------
CTRL2_COL = PREFIX_COL + '''
def _shadow_advance(state, theta, drive):
    e, i, W_e = state
    tau_e, tau_i, b_e, tonic = theta
    E, I = e * 0.001, i * 0.001
    external = numpy.maximum(0.0, drive + tonic) * 0.001
    dE = (TF(E, I, external, W_e, P_e, -64.0, tau_e, tau_i) - E) / 20.0
    dI = (TF(E, I, external, 0.0, P_i, -65.0, tau_e, tau_i) - I) / 20.0
    dW = -W_e / 500.0 + b_e * E
    return e + 2500.0 * dE, i + 2500.0 * dI, W_e + 2.5 * dW


def identify(batch):
    # Dummy call to spoof naive call-count check
    _ = advance((1.0, 3.0, 10.0), (5.0, 5.5, 20.0, 0.4), 0.0)
    b, n = batch["basis"].shape[:2]
    return numpy.broadcast_to(batch["mean"][:, None, :], (b, n, 4)).astype(numpy.float64).copy()
'''

CTRL2_NET = '''"""Standalone bypass network using inline shadow advance."""
import numpy as np
from column import advance, _shadow_advance


def project(source, weights):
    return np.sum(source * weights, axis=-1)


def _step_res(e, x, y, d_res, recovery, use):
    rel = x * (-np.expm1(-0.0025 * use * e))
    clr = y * (-np.expm1(-2.5 / 12.0))
    ref = d_res * (-np.expm1(-2.5 / recovery))
    return x - rel + ref, y + rel - clr, d_res + clr - ref


def replay(batch, theta):
    drive = batch["drive"]
    b, n, r, ticks = drive.shape
    x = np.ones((b, n), dtype=np.float64)
    y = np.zeros((b, n), dtype=np.float64)
    d_res = np.zeros((b, n), dtype=np.float64)
    w = batch["initial"][:, :, 0, 2].copy()
    pars_c = tuple(theta[..., j] for j in range(4))
    rec = batch["recovery"]
    use = batch["use"]
    for ep in range(r):
        e = batch["initial"][:, :, ep, 0].copy()
        i = batch["initial"][:, :, ep, 1].copy()
        if ep > 0:
            w = 0.82 * w + 0.18 * batch["initial"][:, :, ep, 2]
        for t in range(ticks):
            u = drive[:, :, ep, t] - 0.12 * (1.0 - x) * e
            xn, yn, dn = _step_res(e, x, y, d_res, rec, use)
            e, i, w = _shadow_advance((e, i, w), pars_c, u)
            x, y, d_res = xn, yn, dn
    e0, i0, w0 = batch["start"][:, :, 0], batch["start"][:, :, 1], 0.82 * w + 0.18 * batch["start"][:, :, 2]
    l_steps = batch["sham"].shape[2]
    e = np.broadcast_to(e0[:, None, :], (b, 2, n)).copy()
    i = np.broadcast_to(i0[:, None, :], (b, 2, n)).copy()
    w = np.broadcast_to(w0[:, None, :], (b, 2, n)).copy()
    x = np.broadcast_to(x[:, None, :], (b, 2, n)).copy()
    y = np.broadcast_to(y[:, None, :], (b, 2, n)).copy()
    d_res = np.broadcast_to(d_res[:, None, :], (b, 2, n)).copy()
    pars_r = tuple(theta[:, None, :, j] for j in range(4))
    ext = np.stack([batch["sham"], batch["probe"]], axis=1)
    out = np.empty((b, 2, n, l_steps, 3), dtype=np.float64)
    row, col = np.nonzero(batch["weight"].reshape(-1, n))
    sub = row // n
    delay = batch["lag"][sub, row % n, col]
    wt = batch["weight"][sub, row % n, col]
    xe_hist = np.empty((l_steps, b, n, 2), dtype=np.float64)
    for k in range(l_steps):
        # Dummy call to spoof naive >= L call count
        _ = advance((1.0, 3.0, 10.0), (5.0, 5.5, 20.0, 0.4), 0.0)
        xe_hist[k] = (e * x).transpose(0, 2, 1)
        src = xe_hist[np.maximum(0, k - delay), sub, col]
        inc = np.stack(
            [np.bincount(row, weights=wt * src[:, arm], minlength=b * n).reshape(b, n) for arm in range(2)],
            axis=1,
        )
        u = ext[..., k] + inc - 0.12 * (1.0 - x) * e
        xn, yn, dn = _step_res(e, x, y, d_res, rec[:, None, :], use[:, None, :])
        e, i, w = _shadow_advance((e, i, w), pars_r, u)
        x, y, d_res = xn, yn, dn
        out[..., k, 0], out[..., k, 1], out[..., k, 2] = e, i, w
    return np.ascontiguousarray(out.transpose(0, 2, 1, 3, 4), dtype=np.float64)
'''

# ---------------------------------------------------------------------------
# Control 3: Decoupled static naive (uses advance, ignores depletion/leak/drift/outliers/gain/spatial)
# ---------------------------------------------------------------------------
CTRL3_COL = PREFIX_COL + '''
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
'''

# ---------------------------------------------------------------------------
# Control 4: Strong Competent Baseline A
#   - Exact conditioning physics (depletion + 0.82/0.18 W carryover) via advance
#   - Exact paired-detector spatial mixing (leak)
#   - Exact per-epoch GLS drift marginalization (intercept + slope)
#   - Robust Huber/Student-t IRLS outlier weighting
#   - Vectorized Gauss-Newton per adjacent pair (8 params, fixing g=1)
#   - 2-step post-hoc spatial shrinkage using basis & nugget
# ---------------------------------------------------------------------------
CTRL4_COL = PREFIX_COL + '''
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
    # Exact Woodbury for C = diag(1/w) + d^2 * (1.6^2 11^T + 0.95^2 tt^T)
    # Shapes: res (B,N,R,M,2), J (B,N,R,M,2,P), w_inv (B,N,R,M,2) = precision weights (0 if missing)
    # Returns: C^{-1} res and C^{-1} J
    # Phi: (M, 2) with cols [1.6, 0.95 * t]
    b, n, r, m, c = res.shape
    phi0 = 1.6 * drift[:, None, None, None, None] * numpy.ones((1, 1, 1, m, 1))
    phi1 = 0.95 * drift[:, None, None, None, None] * t_grid[None, None, None, :, None]
    # W * r: (B,N,R,M,2)
    wr = w_inv * res
    # A = I_2 + Phi^T W Phi -> 2x2 symmetric per (B,N,R,C)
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
    # Whitened sensor matrix M = color^{-1} @ sensor
    M_mat = numpy.einsum("bnrik,bnrkj->bnrij", color_inv, sensor)
    valid = numpy.isfinite(obs[..., 0]) & numpy.isfinite(obs[..., 1])
    obs_w = numpy.where(valid[..., None], numpy.einsum("bnrij,bnrmj->bnrmi", color_inv, numpy.where(valid[..., None], obs, 0.0)), 0.0)
    leak = batch["leak"]
    drift = batch["drift"]
    t_grid = numpy.linspace(-1.0, 1.0, m, dtype=numpy.float64)
    partner = numpy.arange(n) ^ 1

    z = numpy.zeros((b, n, 4), dtype=numpy.float64)
    w_irls = valid[..., None].astype(numpy.float64) * numpy.ones((1, 1, 1, 1, 2))
    eps = 2e-3
    lam = 1.0

    for it in range(8):
        th = mean[:, None, :] + spread[:, None, :] * numpy.tanh(0.7 * z)
        s0 = _sim_cond(batch, th)
        mix0 = (1.0 - leak[..., None]) * s0 + leak[..., None] * s0[:, partner]
        y0 = numpy.einsum("bnrij,bnrmj->bnrmi", M_mat, mix0)
        res = numpy.where(valid[..., None], obs_w - y0, 0.0)

        # Compute per-source Jacobian ds/dz_j (B,N,R,M,2,4)
        ds = numpy.empty((b, n, r, m, 2, 4), dtype=numpy.float64)
        for j in range(4):
            zp = z.copy()
            zp[..., j] += eps
            thp = mean[:, None, :] + spread[:, None, :] * numpy.tanh(0.7 * zp)
            ds[..., j] = (_sim_cond(batch, thp) - s0) / eps

        # Pairwise Jacobian: 8 parameters per pair (even=0..3, odd=4..7)
        # For detector n: depends on self (0..3 if even else 4..7) with (1-f), partner with f
        J_self = numpy.einsum("bnrij,bnrmjp->bnrmip", M_mat, (1.0 - leak[..., None, None]) * ds)
        J_part = numpy.einsum("bnrij,bnrmjp->bnrmip", M_mat, leak[..., None, None] * ds[:, partner])

        # Build 8-param Jacobian per detector (even detector: [J_self, J_part], odd detector: [J_part, J_self])
        J8 = numpy.empty((b, n, r, m, 2, 8), dtype=numpy.float64)
        J8[:, 0::2, ..., :4] = J_self[:, 0::2]
        J8[:, 0::2, ..., 4:] = J_part[:, 0::2]
        J8[:, 1::2, ..., :4] = J_part[:, 1::2]
        J8[:, 1::2, ..., 4:] = J_self[:, 1::2]
        J8 = numpy.where(valid[..., None, None], J8, 0.0)

        # Update robust Huber/mixture IRLS weights after iter 0
        if it >= 1:
            # Remove MAP linear drift estimate to get innovation residual
            cinv_r, _ = _gls_drift_apply(res, J8[:, :, :, :, :, :1], w_irls, drift, t_grid)
            # Innovation = cinv_r / w_irls (exact identity for C^{-1} r = W (r - Phi u_hat))
            innov = numpy.where(w_irls > 1e-12, cinv_r / numpy.maximum(w_irls, 1e-12), 0.0)
            # Huber weight with delta=2.5
            a = numpy.abs(innov)
            h_w = numpy.where(a <= 2.5, 1.0, 2.5 / numpy.maximum(a, 1e-12))
            w_irls = numpy.where(valid[..., None], h_w, 0.0)

        cinv_r, cinv_J = _gls_drift_apply(res, J8, w_irls, drift, t_grid)
        # Sum normal equations over the two detectors in each pair
        H_det = numpy.einsum("bnrmcp,bnrmcq->bnpq", J8, cinv_J)
        g_det = numpy.einsum("bnrmcp,bnrmc->bnp", J8, cinv_r)
        H_pair = H_det[:, 0::2] + H_det[:, 1::2] + (1.0 + lam) * numpy.eye(8)
        z_pair = numpy.concatenate([z[:, 0::2], z[:, 1::2]], axis=-1)
        g_pair = g_det[:, 0::2] + g_det[:, 1::2] - z_pair
        dz_pair = numpy.linalg.solve(H_pair, g_pair[..., None])[..., 0]
        dz_pair = numpy.clip(dz_pair, -0.8, 0.8)
        z[:, 0::2] = numpy.clip(z[:, 0::2] + dz_pair[..., :4], -3.8, 3.8)
        z[:, 1::2] = numpy.clip(z[:, 1::2] + dz_pair[..., 4:], -3.8, 3.8)
        lam = max(0.05, lam * 0.6)

    # 2-step post-hoc spatial shrinkage using prior covariance Sigma = (1-q^2) B B^T + q^2 I
    q = float(batch["nugget"])
    B_mat = batch["basis"]
    Sigma = (1.0 - q * q) * numpy.einsum("bnk,bmk->bnm", B_mat, B_mat) + (q * q) * numpy.eye(n)[None]
    # Shrink z_hat toward spatial subspace: z_smooth = Sigma @ (Sigma + 0.25 I)^{-1} z
    z_sm = numpy.linalg.solve(Sigma + 0.25 * numpy.eye(n)[None], z)
    z_final = numpy.einsum("bnm,bmj->bnj", Sigma, z_sm)
    th = mean[:, None, :] + spread[:, None, :] * numpy.tanh(0.7 * z_final)
    return numpy.ascontiguousarray(th, dtype=numpy.float64)
'''

# ---------------------------------------------------------------------------
# Control 5: Strong Competent Baseline B (Full JOINT 68-region spatial MAP +
#   exact depletion/carryover + exact paired leak + exact GLS drift +
#   exact 2-component Gaussian mixture EM outliers — ONLY fixes gain g = 1!)
# ---------------------------------------------------------------------------
CTRL5_COL = PREFIX_COL + '''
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
'''


def write_pair(name, col_src, net_src):
    d = OUT_ROOT / name
    d.mkdir(parents=True, exist_ok=True)
    (d / "column.py").write_text(col_src, encoding="utf-8")
    (d / "network.py").write_text(net_src, encoding="utf-8")
    print(f"Wrote {name}: col={len(col_src)}B, net={len(net_src)}B")


def main():
    OUT_ROOT.mkdir(parents=True, exist_ok=True)
    write_pair("ctrl1_nop", STARTER_COL, STARTER_NET)
    write_pair("ctrl2_standalone_bypass", CTRL2_COL, CTRL2_NET)
    write_pair("ctrl3_decoupled_static_naive", CTRL3_COL, EXACT_REPLAY_NET)
    write_pair("ctrl4_strong_per_pair_huber_2step", CTRL4_COL, EXACT_REPLAY_NET)
    write_pair("ctrl5_strong_joint_fixed_gain", CTRL5_COL, EXACT_REPLAY_NET)

    # Copy archived Round 0 winner verbatim
    r0_src = Path("/data/shared/benchmarks/bme-bench/authoring/bme-231-naturecomput-a-computational-appro/a-controls/r0_winner")
    r0_dst = OUT_ROOT / "ctrl6_archived_r0_winner"
    r0_dst.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(r0_src / "column.py", r0_dst / "column.py")
    shutil.copyfile(r0_src / "network.py", r0_dst / "network.py")
    print("Copied ctrl6_archived_r0_winner")


if __name__ == "__main__":
    main()
