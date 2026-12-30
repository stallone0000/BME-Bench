"""Control 4: strong competent classical baseline (exact calibrate + unmix + per-ray erf/linear-bg fit + independent circular smoothing + exact constraint projection, WITHOUT crescent model, gain-weighted joint estimation, quadratic background, coupled disc-cup registration/rim model, or notch-preserving regularization)."""
import numpy as np
from scipy.optimize import minimize
from scipy.special import expit, ndtr


def _eval_v(case, w):
    c = case["local"] + (case["remote"] - case["local"]) * w
    return case["base"][None, ...] + np.einsum("hjk,nak->hnaj", c, case["x"])


def calibrate(case):
    n_eyes, a_sec, r_len, _ = case["image"].shape
    r = np.arange(r_len, dtype=np.float64) + 0.5
    labels = case["labels"]
    obs = labels != -1
    l_cnt = float(obs.sum())
    m_cnt = float(n_eyes * a_sec * 2)

    v1 = _eval_v(case, np.ones((2, 2, 13), dtype=np.float64))
    z1 = (v1[..., None] - r) / 1.25
    pseudo = ((0.78 * expit(z1[0]) + 0.22 * expit(z1[1])) > 0.5).astype(np.float64)
    y = np.where(obs, labels.astype(np.float64), pseudo)
    weights = np.where(obs, 1.0 / l_cnt, 0.055 / m_cnt)
    delta = case["remote"] - case["local"]
    x, base = case["x"], case["base"]

    def obj_and_grad(g_flat):
        g = g_flat.reshape(2, 2, 13)
        c = case["local"] + delta * g
        v = base[None, ...] + np.einsum("hjk,nak->hnaj", c, x)
        z = (v[..., None] - r) / 1.25
        val = (
            0.5 * np.sum(weights[None, ...] * (np.logaddexp(0.0, z) - y[None, ...] * z))
            + 0.012 * np.sum((g - 0.60) ** 2)
            + 0.02 * np.mean((v[0] - v[1]) ** 2)
        )
        df_dv = np.sum(0.5 * weights[None, ...] * (expit(z) - y[None, ...]), axis=-1) / 1.25
        diff = v[0] - v[1]
        df_dv[0] += (0.04 / m_cnt) * diff
        df_dv[1] -= (0.04 / m_cnt) * diff
        grad = np.einsum("hnaj,nak->hjk", df_dv, x) * delta + 0.024 * (g - 0.60)
        return float(val), grad.ravel()

    res = minimize(
        obj_and_grad,
        np.full(52, 0.60, dtype=np.float64),
        method="L-BFGS-B",
        jac=True,
        bounds=[(0.0, 1.0)] * 52,
        options={"ftol": 1e-15, "gtol": 1e-12, "maxiter": 400},
    )
    return np.clip(res.x.reshape(2, 2, 13), 0.0, 1.0).astype(np.float64)


def _compute_bounds(labels, r_len):
    n_eyes, a_sec, _, _ = labels.shape
    r = np.arange(r_len, dtype=np.float64) + 0.5
    lo = np.full((n_eyes, a_sec, 2), 1.0, dtype=np.float64)
    hi = np.full((n_eyes, a_sec, 2), r_len - 1.0, dtype=np.float64)
    in_mask = labels == 1
    out_mask = labels == 0
    if np.any(in_mask):
        lo = np.maximum(lo, np.max(np.where(in_mask, r[None, None, None, :] + 0.05 + 1e-6, -1e9), axis=-1))
    if np.any(out_mask):
        hi = np.minimum(hi, np.min(np.where(out_mask, r[None, None, None, :] - 0.05 - 1e-6, 1e9), axis=-1))
    lo[..., 0] = np.maximum(lo[..., 0], lo[..., 1] + 2.0)
    hi[..., 1] = np.minimum(hi[..., 1], hi[..., 0] - 2.0)
    return np.minimum(lo, hi), hi


def _project_eye(p_eye, lo_eye, hi_eye):
    p0 = np.clip(p_eye[:, 0], lo_eye[:, 0], hi_eye[:, 0])
    p1 = np.clip(p_eye[:, 1], lo_eye[:, 1], hi_eye[:, 1])
    viol = p0 < p1 + 2.0
    if np.any(viol):
        x1_lo = np.maximum(lo_eye[viol, 1], lo_eye[viol, 0] - 2.0)
        x1_hi = np.minimum(hi_eye[viol, 1], hi_eye[viol, 0] - 2.0)
        x1 = np.clip(0.5 * (p_eye[viol, 0] - 2.0 + p_eye[viol, 1]), x1_lo, x1_hi)
        p1[viol] = x1
        p0[viol] = x1 + 2.0
    return np.stack([p0, p1], axis=-1)


def _fit_per_ray_erf_linear(u_eye, t_init, sigma, r, lo_col, hi_col):
    """Per-ray independent erf + linear background (g*Phi((T-r)/sigma) + b0 + b1*r) without crescent or angular coupling."""
    a_sec, r_len = u_eye.shape
    rn = r / float(r_len) - 0.5
    ones = np.ones((a_sec, r_len), dtype=np.float64)
    rn1 = np.broadcast_to(rn[None, :], (a_sec, r_len))
    t = np.clip(t_init.copy(), lo_col, hi_col)

    for _ in range(10):
        z = (t[:, None] - r[None, :]) / sigma
        phi = ndtr(z)
        dphi = np.exp(-0.5 * z * z) / (np.sqrt(2.0 * np.pi) * sigma)
        X = np.stack([phi, ones, rn1], axis=-1)
        XtX = np.einsum("ark,arl->akl", X, X)
        XtX[:, np.arange(3), np.arange(3)] += 1e-6
        Xtu = np.einsum("ark,ar->ak", X, u_eye)
        beta = np.linalg.solve(XtX, Xtu[..., None])[..., 0]
        beta[:, 0] = np.maximum(beta[:, 0], 0.15)
        res = np.einsum("ark,ak->ar", X, beta) - u_eye
        J = beta[:, 0:1] * dphi
        g = np.sum(J * res, axis=1)
        h = np.sum(J * J, axis=1) + 0.02
        step = np.clip(-g / h, -1.5, 1.5)
        t = np.clip(t + step, lo_col, hi_col)
    return t


def _circular_smooth(y, lam):
    a_sec = len(y)
    d2 = np.zeros((a_sec, a_sec), dtype=np.float64)
    idx = np.arange(a_sec)
    d2[idx, (idx - 1) % a_sec] = 1.0
    d2[idx, idx] = -2.0
    d2[idx, (idx + 1) % a_sec] = 1.0
    mat = np.eye(a_sec) + lam * (d2.T @ d2)
    return np.linalg.solve(mat, y)


def refine(case, gates):
    v = _eval_v(case, gates)
    v0 = 0.78 * v[0] + 0.22 * v[1]
    n_eyes, a_sec, r_len, _ = case["image"].shape
    r = np.arange(r_len, dtype=np.float64) + 0.5
    sigma = case["sigma"]
    minv = np.linalg.inv(case["mixing"])
    unmixed = np.einsum("ij,narj->nari", minv, case["image"])
    lo, hi = _compute_bounds(case["labels"], r_len)

    p_out = np.empty_like(v0)
    for n in range(n_eyes):
        # Independent two-stage pipeline: per-ray erf+linear fit, then independent circular Tikhonov smoothing
        t0_raw = _fit_per_ray_erf_linear(unmixed[n, :, :, 0], v0[n, :, 0], sigma[0], r, lo[n, :, 0], hi[n, :, 0])
        t1_raw = _fit_per_ray_erf_linear(unmixed[n, :, :, 1], v0[n, :, 1], sigma[1], r, lo[n, :, 1], hi[n, :, 1])
        # Independent circular smoothing (stronger on cup because higher blur/noise) + mild independent shrinkage
        t0_sm = _circular_smooth(t0_raw, lam=8.0)
        t1_sm = _circular_smooth(t1_raw, lam=14.0)
        p_out[n] = _project_eye(np.stack([t0_sm, t1_sm], axis=-1), lo[n], hi[n])
    return (p_out - v0).astype(np.float64)
