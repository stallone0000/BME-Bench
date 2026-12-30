"""Build 4 independent wrong-control workspaces in b-controls/."""
import os

ENV_DIR = "/data/shared/benchmarks/bme-bench/tasks/bme-205-medicalimage-temporal-diffusion-br/environment"
CTRL_DIR = "/data/shared/benchmarks/bme-bench/authoring/bme-205-medicalimage-temporal-diffusion-br/b-controls"


def _read_prefix(filename):
    with open(os.path.join(ENV_DIR, filename), "r", encoding="utf-8") as f:
        text = f.read()
    marker = "# === extension ==="
    idx = text.index(marker) + len(marker)
    return text[:idx] + "\n"


BOLUS_PREFIX = _read_prefix("bolus_simulation.py")
INFER_PREFIX = _read_prefix("inference.py")


def write_control(name, bolus_ext, infer_ext):
    d = os.path.join(CTRL_DIR, name)
    os.makedirs(d, exist_ok=True)
    with open(os.path.join(d, "bolus_simulation.py"), "w", encoding="utf-8") as f:
        f.write(BOLUS_PREFIX + bolus_ext)
    with open(os.path.join(d, "inference.py"), "w", encoding="utf-8") as f:
        f.write(INFER_PREFIX + infer_ext)


FAST_PROP_HELPER = """
def _fast_propagate(case, q):
    tree = case['tree']
    parent = case['parent']
    group = case['group']
    alpha, speed, spread = case['cal']
    start, beta, gain = q[-3], q[-2], q[-1]
    N = len(tree)
    t0 = np.zeros(N, dtype=np.float64)
    # parent[k] < k + 1 guaranteed by contract
    diff = tree[1:, :3] - tree[parent, :3]
    seg_len = np.sqrt(np.sum(diff * diff, axis=1))
    vel = speed * tree[1:, 3] * q[group]
    dt = np.where(vel > 1e-6, seg_len / vel, np.inf)
    for j in range(1, N):
        t0[j] = t0[parent[j - 1]] + dt[j - 1]
    max_t0 = float(np.max(t0))
    beta_n = beta * (1.0 + spread * (t0 / max_t0 if max_t0 > 0.0 else 0.0))
    # Continuous peak for each node is at t_eff = alpha * beta_n
    peak_t = np.maximum(alpha * beta_n, 1e-6)
    peaks = (peak_t ** alpha) * np.exp(-peak_t / beta_n)
    norm = max(1e-6, float(np.max(peaks)))

    t_eff = case['time'][:, None] - start - t0[None, :]
    pos = t_eff >= 0.0
    te = np.maximum(t_eff, 1e-6)
    vals = np.where(pos, (te ** alpha) * np.exp(-te / beta_n[None, :]), 0.0)
    return t0 + start, vals / norm
"""

# Control 1: nop (untouched starter)
write_control(
    "nop",
    'def fit(*args, **kwargs):\n    raise NotImplementedError("Implement the inverse transport fit here")\n',
    'def estimate(case, fit):\n    raise NotImplementedError("Estimate anatomy motion, vessel motion and transport")\n',
)

# Control 2: standalone-bypass (never calls supplied fit callable; returns valid-shape heuristic)
write_control(
    "standalone_bypass",
    """def fit(*args, **kwargs):
    c = args[0]
    G = int(np.max(c['group'])) + 1
    q = np.ones(G + 3, dtype=np.float64)
    q[-3:] = [0.05, 0.12, 10.0]
    return q
""",
    """def estimate(case, fit):
    T = case['cine'].shape[0]
    G = int(np.max(case['group'])) + 1
    # Bypass: intentionally ignores the supplied `fit` callable!
    q = np.ones(G + 3, dtype=np.float64)
    q[-3:] = [0.05, 0.12, 10.0]
    warp = np.zeros((T, 2, 5), dtype=np.float64)
    shift = np.zeros((T, 2), dtype=np.float64)
    return q, warp, shift
""",
)

# Control 3: decoupled-static
# Naive L2 warp without scatter/device/vessel decoupling; static vessel shift=0; simple L2 transport fit
write_control(
    "decoupled_static",
    "from scipy.optimize import minimize\nfrom scipy.sparse import csr_matrix\n" + FAST_PROP_HELPER + """
def fit(case, deficit_stack):
    G = int(np.max(case['group'])) + 1
    T, H, W = case['cine'].shape
    R = csr_matrix((case['value'], (case['pixel'], case['node'])), shape=(H * W, len(case['tree'])))
    active = np.asarray(R.sum(axis=1)).ravel() > 1e-4

    lb = np.full(G + 3, 0.4, dtype=np.float64)
    ub = np.full(G + 3, 2.0, dtype=np.float64)
    lb[-3:] = [-0.03, 0.055, 5.0]
    ub[-3:] = [0.23, 0.21, 16.0]
    q0 = np.ones(G + 3, dtype=np.float64)
    q0[-3:] = [0.05, 0.12, 10.0]

    if not np.any(active) or np.max(np.abs(deficit_stack)) < 1e-6:
        return q0

    R_sub = R[active]
    RtR = (R_sub.T @ R_sub).toarray()
    y_obs = deficit_stack.reshape(T, H * W)[:, active]
    Rty = (R_sub.T @ y_obs.T).T  # (T, N)
    y2 = float(np.sum(y_obs * y_obs))

    def obj(q):
        _, u = _fast_propagate(case, q)
        gu = q[-1] * u
        return float(np.sum((gu @ RtR) * gu) - 2.0 * np.sum(gu * Rty) + y2)

    res = minimize(obj, q0, method='L-BFGS-B', bounds=list(zip(lb, ub)), options={'maxiter': 35})
    return np.clip(res.x.astype(np.float64), lb, ub)
""",
    """def estimate(case, fit):
    T, H, W = case['cine'].shape
    ref = case['ref']
    cine = case['cine']
    pos, basis = fields(case)
    B_flat = basis.reshape(5, -1)
    gy, gx = np.gradient(ref)

    warp = np.zeros((T, 2, 5), dtype=np.float64)
    bg = np.zeros_like(cine)
    for t in range(T):
        w = np.zeros((2, 5), dtype=np.float64)
        for _ in range(5):
            coords = pos + (w @ B_flat).reshape(pos.shape)
            warped = map_coordinates(ref, coords, order=1, mode='nearest')
            wy = map_coordinates(gy, coords, order=1, mode='nearest')
            wx = map_coordinates(gx, coords, order=1, mode='nearest')
            r = (cine[t] - warped).ravel()
            J = np.vstack([wy.ravel()[None, :] * B_flat, wx.ravel()[None, :] * B_flat]).T
            A = J.T @ J + 1e-3 * np.eye(10)
            dw = np.linalg.solve(A, J.T @ r)
            w = np.clip(w + dw.reshape(2, 5), -5.0, 5.0)
        warp[t] = w
        coords = pos + (w @ B_flat).reshape(pos.shape)
        bg[t] = map_coordinates(ref, coords, order=1, mode='nearest')

    shift = np.zeros((T, 2), dtype=np.float64)
    deficit = np.clip(bg - cine, 0.0, 255.0)
    q = fit(case, deficit)
    return q.astype(np.float64), warp.astype(np.float64), shift.astype(np.float64)
""",
)

# Control 4: strong-competent-baseline
# Competent, bug-free, fast pipeline:
#   - Robust asymmetric-Huber IRLS Gauss-Newton warp + 7-mode smooth scatter per frame
#   - Respiratory 1st+2nd harmonic warp smoothing (misses warp jitter)
#   - Respiratory + cardiac harmonic vessel shift estimation via Gauss-Newton/L-BFGS-B (misses abrupt jumps & jitter)
#   - Robust Huber nonlinear transport optimization in bolus_simulation.fit with coarse-to-fine init
#   - 2 outer refinement passes (warp/scatter -> shift -> q -> refine warp/scatter -> refine shift -> refine q)
write_control(
    "strong_competent_baseline",
    "from scipy.optimize import minimize\nfrom scipy.sparse import csr_matrix\n" + FAST_PROP_HELPER + """
def fit(case, unshifted_deficit, q_init=None):
    G = int(np.max(case['group'])) + 1
    T, H, W = case['cine'].shape
    R = csr_matrix((case['value'], (case['pixel'], case['node'])), shape=(H * W, len(case['tree'])))
    active = np.asarray(R.sum(axis=1)).ravel() > 1e-4

    lb = np.full(G + 3, 0.4, dtype=np.float64)
    ub = np.full(G + 3, 2.0, dtype=np.float64)
    lb[-3:] = [-0.03, 0.055, 5.0]
    ub[-3:] = [0.23, 0.21, 16.0]

    q0 = np.ones(G + 3, dtype=np.float64)
    q0[-3:] = [0.05, 0.12, 10.5]

    if not np.any(active) or np.max(np.abs(unshifted_deficit)) < 1e-4:
        return q0

    R_sub = R[active]
    y_obs = unshifted_deficit.reshape(T, H * W)[:, active]
    sigma = max(float(case['sigma']), 1.0)
    delta = 2.5 * sigma

    def huber_obj(q):
        _, u = _fast_propagate(case, q)
        pred = q[-1] * (R_sub @ u.T).T
        err = pred - y_obs
        ae = np.abs(err)
        loss = np.where(ae <= delta, 0.5 * err * err, delta * (ae - 0.5 * delta))
        return float(np.mean(loss))

    if q_init is None:
        best_q = q0.copy()
        best_val = np.inf
        for st in (-0.01, 0.04, 0.10, 0.16):
            for bt in (0.08, 0.12, 0.17):
                qc = q0.copy()
                qc[-3] = st
                qc[-2] = bt
                _, u = _fast_propagate(case, qc)
                pred_u = (R_sub @ u.T).T
                num = float(np.sum(pred_u * y_obs))
                den = max(float(np.sum(pred_u * pred_u)), 1e-9)
                qc[-1] = float(np.clip(num / den, 5.0, 16.0))
                val = huber_obj(qc)
                if val < best_val:
                    best_val = val
                    best_q = qc
        q_start = best_q
    else:
        q_start = np.clip(np.asarray(q_init, dtype=np.float64), lb, ub)

    res = minimize(
        huber_obj,
        q_start,
        method='L-BFGS-B',
        bounds=list(zip(lb, ub)),
        options={'maxiter': 55, 'ftol': 1e-7},
    )
    return np.clip(res.x.astype(np.float64), lb, ub)
""",
    """from scipy.optimize import minimize as _minimize


def _scatter_basis(H, W):
    y, x = np.indices((H, W), dtype=np.float64)
    u = 2.0 * x / max(W - 1, 1) - 1.0
    v = 2.0 * y / max(H - 1, 1) - 1.0
    S = np.stack([
        np.ones((H, W)), u, v, u * v, u * u, v * v,
        np.cos(0.5 * np.pi * u) * np.cos(0.5 * np.pi * v),
    ], axis=0)
    return S.reshape(S.shape[0], -1)


def _fit_warp_and_scatter(case, vessel_est=None, warp_init=None):
    T, H, W = case['cine'].shape
    ref = case['ref']
    cine = case['cine']
    sigma = max(float(case['sigma']), 1.0)
    pos, basis = fields(case)
    B_flat = basis.reshape(5, -1)
    S_flat = _scatter_basis(H, W)
    n_s = S_flat.shape[0]
    gy, gx = np.gradient(ref)

    warp = np.zeros((T, 2, 5), dtype=np.float64)
    scatter = np.zeros((T, H, W), dtype=np.float64)
    bg = np.zeros((T, H, W), dtype=np.float64)

    for t in range(T):
        target = cine[t] if vessel_est is None else (cine[t] + vessel_est[t])
        w = np.zeros((2, 5), dtype=np.float64) if warp_init is None else warp_init[t].copy()
        sc = np.zeros(n_s, dtype=np.float64)
        for _ in range(6):
            coords = pos + (w @ B_flat).reshape(pos.shape)
            warped = map_coordinates(ref, coords, order=1, mode='nearest')
            wy = map_coordinates(gy, coords, order=1, mode='nearest')
            wx = map_coordinates(gx, coords, order=1, mode='nearest')
            s_img = (sc @ S_flat).reshape(H, W)
            res = (target - warped - s_img).ravel()

            delta = 2.0 * sigma
            wt = np.ones_like(res)
            neg = res < -delta
            pos_out = res > 3.0 * sigma
            wt[neg] = delta / np.maximum(-res[neg], delta)
            wt[pos_out] = (3.0 * sigma) / np.maximum(res[pos_out], 3.0 * sigma)
            sw = np.sqrt(wt)

            J_w = np.vstack([wy.ravel()[None, :] * B_flat, wx.ravel()[None, :] * B_flat]).T
            J = np.hstack([J_w, S_flat.T])
            Jw = J * sw[:, None]
            rw = res * sw
            A = Jw.T @ Jw + 1e-3 * np.eye(10 + n_s)
            step = np.linalg.solve(A, Jw.T @ rw)
            w = np.clip(w + step[:10].reshape(2, 5), -5.0, 5.0)
            sc = sc + step[10:]

        warp[t] = w
        scatter[t] = (sc @ S_flat).reshape(H, W)
        coords = pos + (w @ B_flat).reshape(pos.shape)
        bg[t] = map_coordinates(ref, coords, order=1, mode='nearest')

    # Respiratory 1st + 2nd harmonic projection (competent prior, misses frame jitter)
    if T >= 8:
        pr = case['phase'][:, 0]
        X_h = np.column_stack([np.ones(T), np.cos(pr), np.sin(pr), np.cos(2.0 * pr), np.sin(2.0 * pr)])
        for ax in range(2):
            for k in range(5):
                coef, *_ = np.linalg.lstsq(X_h, warp[:, ax, k], rcond=None)
                warp[:, ax, k] = np.clip(X_h @ coef, -5.0, 5.0)
        for t in range(T):
            coords = pos + (warp[t] @ B_flat).reshape(pos.shape)
            bg[t] = map_coordinates(ref, coords, order=1, mode='nearest')

    return warp, bg, scatter


def _estimate_harmonic_shift(case, deficit, proj_pred, shift_init=None):
    T, H, W = case['cine'].shape
    pos, _ = fields(case)
    sigma = max(float(case['sigma']), 1.0)
    delta = 2.5 * sigma
    pr = case['phase'][:, 0]
    pc = case['phase'][:, 1]
    X = np.column_stack([np.ones(T), np.cos(pr), np.sin(pr), np.cos(pc), np.sin(pc)])
    n_c = X.shape[1]

    if np.max(proj_pred) < 1e-4:
        return np.zeros((T, 2), dtype=np.float64)

    # Precompute spatial gradients of proj_pred per frame
    gy_all = np.zeros_like(proj_pred)
    gx_all = np.zeros_like(proj_pred)
    for t in range(T):
        gy_all[t], gx_all[t] = np.gradient(proj_pred[t])

    if shift_init is None:
        # Quick coarse integer shift search per frame via correlation on active frames, then project to harmonics
        raw_s = np.zeros((T, 2), dtype=np.float64)
        for t in range(T):
            if np.max(proj_pred[t]) < 3.0:
                continue
            best_v = np.inf
            best_d = (0.0, 0.0)
            for dy in range(-4, 5, 2):
                for dx in range(-4, 5, 2):
                    sh = map_coordinates(proj_pred[t], pos - np.array([dy, dx])[:, None, None], order=1, mode='grid-constant', cval=0.0)
                    err = sh - deficit[t]
                    val = float(np.mean(np.minimum(err * err, (3.0 * sigma) ** 2)))
                    if val < best_v:
                        best_v = val
                        best_d = (float(dy), float(dx))
            raw_s[t] = best_d
        w_t = np.max(proj_pred, axis=(1, 2))
        w_t = np.where(w_t > 3.0, w_t, 1e-3)
        sw = np.sqrt(w_t)
        cy, *_ = np.linalg.lstsq(X * sw[:, None], raw_s[:, 0] * sw, rcond=None)
        cx, *_ = np.linalg.lstsq(X * sw[:, None], raw_s[:, 1] * sw, rcond=None)
        params = np.concatenate([cy, cx])
    else:
        cy, *_ = np.linalg.lstsq(X, shift_init[:, 0], rcond=None)
        cx, *_ = np.linalg.lstsq(X, shift_init[:, 1], rcond=None)
        params = np.concatenate([cy, cx])

    for _ in range(7):
        sy = np.clip(X @ params[:n_c], -6.0, 6.0)
        sx = np.clip(X @ params[n_c:], -6.0, 6.0)
        H_mat = 1e-3 * np.eye(2 * n_c)
        g_vec = np.zeros(2 * n_c, dtype=np.float64)
        for t in range(T):
            if np.max(proj_pred[t]) < 1.0:
                continue
            d = np.array([sy[t], sx[t]])[:, None, None]
            sh = map_coordinates(proj_pred[t], pos - d, order=1, mode='grid-constant', cval=0.0)
            wy = -map_coordinates(gy_all[t], pos - d, order=1, mode='grid-constant', cval=0.0)
            wx = -map_coordinates(gx_all[t], pos - d, order=1, mode='grid-constant', cval=0.0)
            r = (deficit[t] - sh).ravel()
            ae = np.abs(r)
            wt = np.where(ae <= delta, 1.0, delta / np.maximum(ae, delta))
            # J_t = [wy * X[t], wx * X[t]]
            w_yy = float(np.sum(wt * wy.ravel() * wy.ravel()))
            w_xx = float(np.sum(wt * wx.ravel() * wx.ravel()))
            w_yx = float(np.sum(wt * wy.ravel() * wx.ravel()))
            g_y = float(np.sum(wt * wy.ravel() * r))
            g_x = float(np.sum(wt * wx.ravel() * r))
            xt = X[t]
            outer = np.outer(xt, xt)
            H_mat[:n_c, :n_c] += w_yy * outer
            H_mat[n_c:, n_c:] += w_xx * outer
            H_mat[:n_c, n_c:] += w_yx * outer
            H_mat[n_c:, :n_c] += w_yx * outer
            g_vec[:n_c] += g_y * xt
            g_vec[n_c:] += g_x * xt
        step = np.linalg.solve(H_mat, g_vec)
        params = params + np.clip(step, -1.5, 1.5)

    sy = np.clip(X @ params[:n_c], -6.0, 6.0)
    sx = np.clip(X @ params[n_c:], -6.0, 6.0)
    return np.column_stack([sy, sx]).astype(np.float64)


def estimate(case, fit):
    T, H, W = case['cine'].shape
    pos, _ = fields(case)
    R = response(case)

    warp, bg, scatter = _fit_warp_and_scatter(case, vessel_est=None)
    deficit = bg + scatter - case['cine']

    q = fit(case, deficit)
    _, curves = flow.propagate(case, q)
    proj = q[-1] * (R @ curves.T).T.reshape(T, H, W)

    shift = _estimate_harmonic_shift(case, deficit, proj)
    unshifted = np.zeros_like(deficit)
    for t in range(T):
        unshifted[t] = map_coordinates(deficit[t], pos + shift[t][:, None, None], order=1, mode='nearest')

    q = fit(case, unshifted, q_init=q)
    _, curves = flow.propagate(case, q)
    proj = q[-1] * (R @ curves.T).T.reshape(T, H, W)

    vessel_est = np.zeros_like(deficit)
    for t in range(T):
        vessel_est[t] = map_coordinates(proj[t], pos - shift[t][:, None, None], order=1, mode='grid-constant', cval=0.0)
    warp, bg, scatter = _fit_warp_and_scatter(case, vessel_est=vessel_est, warp_init=warp)
    deficit = bg + scatter - case['cine']

    shift = _estimate_harmonic_shift(case, deficit, proj, shift_init=shift)
    for t in range(T):
        unshifted[t] = map_coordinates(deficit[t], pos + shift[t][:, None, None], order=1, mode='nearest')
    q = fit(case, unshifted, q_init=q)

    return q.astype(np.float64), warp.astype(np.float64), shift.astype(np.float64)
""",
)
print("Built all 4 wrong controls successfully.")
