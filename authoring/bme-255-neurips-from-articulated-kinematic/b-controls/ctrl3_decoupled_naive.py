# Control 3: decoupled-naive (lag search + constant bias subtraction + mild Savitzky-Golay filter; ignores drift, jumps, jaw swaps, single-cam displacement)
from scipy.signal import savgol_filter


def _clip_bounds(x):
    y = np.asarray(x, dtype=np.float64).copy()
    y[:, 0] = np.clip(y[:, 0], -40.0, 40.0)
    y[:, 1] = np.clip(y[:, 1], -40.0, 40.0)
    y[:, 2] = np.clip(y[:, 2], 50.0, 125.0)
    rn = np.linalg.norm(y[:, 3:6], axis=1, keepdims=True)
    y[:, 3:6] = np.where(rn > 2.5, y[:, 3:6] * (2.5 / np.maximum(rn, 1e-12)), y[:, 3:6])
    y[:, 6] = np.clip(y[:, 6], -1.2, 1.2)
    y[:, 7] = np.clip(y[:, 7], 0.0, 0.8)
    y[:, 8] = np.clip(y[:, 8], 0.0, 0.8)
    return y


def _stereo_jac(q, f, baseline):
    T = q.shape[0]
    uv0 = stereo(q, f, baseline)
    J = np.empty((T, 2, 9, 2, 9), dtype=np.float64)
    eps = np.array([1e-4, 1e-4, 1e-4, 1e-5, 1e-5, 1e-5, 1e-5, 1e-5, 1e-5])
    for k in range(9):
        qp = q.copy()
        qp[:, k] += eps[k]
        J[..., k] = (stereo(qp, f, baseline) - uv0) / eps[k]
    return uv0, J


def reconstruct(pixels, enc, f, baseline, sigma):
    T = pixels.shape[0]
    # 1. Estimate integer lag L in [-3, 3]
    best_L, best_cost = 0, np.inf
    scale = max(2.5 * sigma, 1.5)
    for L in range(-3, 4):
        e = _clip_bounds(enc[3 + L : 3 + L + T])
        uv_e = stereo(e, f, baseline)
        duv_obs = pixels[1:] - pixels[:-1]
        duv_enc = uv_e[1:] - uv_e[:-1]
        valid = np.isfinite(duv_obs).all(axis=-1)
        if np.any(valid):
            err2 = np.sum((duv_obs[valid] - duv_enc[valid]) ** 2, axis=-1)
            cost = float(np.mean(np.log1p(err2 / (scale * scale))))
            if cost < best_cost:
                best_cost, best_L = cost, L

    e_raw = enc[3 + best_L : 3 + best_L + T].astype(np.float64, copy=True)
    valid_px = np.isfinite(pixels).all(axis=-1)
    # 2. Constant clip bias fit (Huber IRLS)
    b0 = np.zeros(9, dtype=np.float64)
    if np.any(valid_px):
        for _ in range(5):
            cand = e_raw - b0[None, :]
            cand[:, 2] = np.clip(cand[:, 2], 30.0, 180.0)
            uv, Juv = _stereo_jac(cand, f, baseline)
            res = uv - pixels
            z = np.where(valid_px, np.linalg.norm(res, axis=-1), 0.0) / max(sigma, 0.1)
            w = np.where(valid_px, np.minimum(1.0, 2.0 / np.maximum(z, 1e-9)), 0.0)
            Jm = -Juv[valid_px].reshape(-1, 9)
            rm = res[valid_px].reshape(-1)
            wm = np.repeat(w[valid_px], 2)
            JW = Jm * wm[:, None]
            b0 += np.clip(np.linalg.solve(Jm.T @ JW + 1e-4 * np.eye(9), -(JW.T @ rm)), -5.0, 5.0)
    q = e_raw - b0[None, :]
    if T >= 7:
        q = savgol_filter(q, 7, 3, axis=0)
    return _clip_bounds(q)
