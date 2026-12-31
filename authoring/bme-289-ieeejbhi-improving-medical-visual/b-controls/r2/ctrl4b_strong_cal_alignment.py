"""Control 4b: Strong calibrated classical baseline (full parallax+mount calibration -> passes Covariance,
paired encoder uses classical detrend + FFT shift + 2-program KMeans + LS (g,b) + single-Gaussian fit).
"""
# APPEND_TO_ALIGNMENT
import math
import numpy as np
from scipy.ndimage import gaussian_filter, maximum_filter
from scipy.optimize import linear_sum_assignment

_Y, _X = np.mgrid[:64, :64].astype(np.float64)
_CAL_CACHE = {}

def _design(f):
    x, y, w, h, t, a = f.T
    xg, yg, z = (x - 31.5) / 18.0, (y - 31.5) / 20.0, (a - 0.09) / 0.03
    side = np.sign(xg)
    ecc = (w - h) / (w + h)
    u, v = ecc * np.cos(2.0 * t), ecc * np.sin(2.0 * t)
    return np.column_stack([
        np.ones(len(f)), xg, yg, side, xg * yg, xg * xg, yg * yg,
        z, xg * z, yg * z, side * yg, side * xg * xg, u, v, side * u, side * v, side * z,
    ])

def _regress(A, d, penalty=0.05):
    reg = np.eye(A.shape[1]) * penalty
    reg[0, 0] = 0.01
    return np.linalg.solve(A.T @ A + reg, A.T @ d)

def _fit_calibration(cal_images, cal_reports):
    key = (cal_images.shape, float(cal_images[0, 0, 0]), float(cal_images.sum()), float(cal_reports.sum()))
    if key in _CAL_CACHE:
        return _CAL_CACHE[key]
    f = cal_reports.reshape(-1, 6).astype(np.float64)
    A = _design(f)
    smooth = gaussian_filter(cal_images.astype(np.float64), (0, 0.75, 0.75))
    peaks = (smooth == maximum_filter(smooth, (1, 5, 5))) & (smooth > 0.018)
    mu = f[:, :2].copy()
    for _ in range(4):
        loc = np.full_like(mu, np.nan)
        for i, mask in enumerate(peaks):
            py, px = np.where(mask)
            if len(px) < 4:
                continue
            centers = np.column_stack([px, py])
            idx = slice(4 * i, 4 * i + 4)
            cost = ((mu[idx, None] - centers) ** 2).sum(2)
            cost += 18.0 * (np.log(smooth[i, py, px] / f[idx, 5, None]) + 0.12) ** 2
            l, r = linear_sum_assignment(cost)
            loc[4 * i + l] = centers[r]
        ok = np.isfinite(loc[:, 0])
        coef = _regress(A[ok], (loc - f[:, :2])[ok], penalty=0.08)
        mu = f[:, :2] + A @ coef
    # Refine local centroid & peak around mu
    ref_xy = mu.copy()
    ref_a = f[:, 5].copy()
    for idx_all in range(len(f)):
        si = idx_all // 4
        cx0, cy0 = int(round(mu[idx_all, 0])), int(round(mu[idx_all, 1]))
        y0, y1 = max(0, cy0 - 3), min(64, cy0 + 4)
        x0, x1 = max(0, cx0 - 3), min(64, cx0 + 4)
        patch = np.maximum(cal_images[si, y0:y1, x0:x1].astype(np.float64), 0.0)
        wsum = patch.sum()
        if wsum > 1e-6:
            ref_xy[idx_all, 0] = (_X[y0:y1, x0:x1] * patch).sum() / wsum
            ref_xy[idx_all, 1] = (_Y[y0:y1, x0:x1] * patch).sum() / wsum
            ref_a[idx_all] = max(0.02, float(patch.max()))
    coef_xy = _regress(A, ref_xy - f[:, :2], penalty=0.08)
    coef_a = _regress(A, np.log(ref_a / f[:, 5]), penalty=0.5)
    model = (coef_xy, coef_a)
    _CAL_CACHE[key] = model
    return model

def _predict_cal(reports, model):
    coef_xy, coef_a = model
    f = reports.reshape(-1, 6).astype(np.float64).copy()
    A = _design(f)
    f[:, :2] = np.clip(f[:, :2] + A @ coef_xy, 2.0, 61.0)
    f[:, 5] = f[:, 5] * np.exp(np.clip(A @ coef_a, -0.35, 0.35))
    return f.reshape(reports.shape)

def forecast(cal_images, cal_reports, reports):
    model = _fit_calibration(cal_images, cal_reports)
    pred = _predict_cal(reports, model)
    n = len(reports)
    out = np.zeros((n, 64, 64), dtype=np.float32)
    for i in range(n):
        img = np.zeros((64, 64), dtype=np.float64)
        for cx, cy, s1, s2, th, a in pred[i]:
            dx = _X - cx
            dy = _Y - cy
            c, s = math.cos(th), math.sin(th)
            r = dx * c + dy * s
            t = -dx * s + dy * c
            img += a * np.exp(-0.5 * ((r / max(s1, 0.4)) ** 2 + (t / max(s2, 0.4)) ** 2))
        out[i] = np.clip(img, 0.0, 0.8).astype(np.float32)
    return out
