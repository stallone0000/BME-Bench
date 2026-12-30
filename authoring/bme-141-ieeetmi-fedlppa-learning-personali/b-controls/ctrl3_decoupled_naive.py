"""Control 3: decoupled naive solver (exact calibrate + unmix + radial gradient peak + boxcar smooth)."""
import numpy as np
from scipy.ndimage import gaussian_filter1d
from scipy.optimize import minimize
from scipy.special import expit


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


def refine(case, gates):
    v = _eval_v(case, gates)
    v0 = 0.78 * v[0] + 0.22 * v[1]
    n_eyes, a_sec, r_len, _ = case["image"].shape
    r = np.arange(r_len, dtype=np.float64) + 0.5
    minv = np.linalg.inv(case["mixing"])
    unmixed = np.einsum("ij,narj->nari", minv, case["image"])
    lo, hi = _compute_bounds(case["labels"], r_len)

    p_out = np.empty_like(v0)
    for n in range(n_eyes):
        p = np.empty((a_sec, 2), dtype=np.float64)
        for j in range(2):
            u = gaussian_filter1d(unmixed[n, :, :, j], sigma=1.2, axis=1, mode="nearest")
            # Negative radial gradient peak within +-5 px of v0
            neg_grad = -(u[:, 2:] - u[:, :-2]) * 0.5
            r_mid = r[1:-1]
            est = np.empty(a_sec, dtype=np.float64)
            for a in range(a_sec):
                win = np.abs(r_mid - v0[n, a, j]) <= 5.5
                if not np.any(win):
                    est[a] = v0[n, a, j]
                    continue
                scores = np.where(win, neg_grad[a], -1e9)
                k = int(np.argmax(scores))
                # Parabolic subpixel interpolation
                if 0 < k < len(r_mid) - 1:
                    y0, y1, y2 = neg_grad[a, k - 1], neg_grad[a, k], neg_grad[a, k + 1]
                    denom = (y0 - 2.0 * y1 + y2)
                    off = 0.5 * (y0 - y2) / denom if abs(denom) > 1e-12 else 0.0
                    est[a] = r_mid[k] + np.clip(off, -0.5, 0.5)
                else:
                    est[a] = r_mid[k]
            p[:, j] = gaussian_filter1d(est, sigma=2.0, mode="wrap")
        p_out[n] = _project_eye(p, lo[n], hi[n])
    return (p_out - v0).astype(np.float64)
