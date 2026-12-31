"""Control 4: Strong-competent classical baseline (calibration + KMeans 2-program + least-squares,
no exact joint dual-pulse deconvolution / no robust clutter / no peak-parallax+elongation mount model).
"""
# APPEND_TO_ALIGNMENT
import math
import numpy as np
from scipy.optimize import least_squares

_Y, _X = np.mgrid[:64, :64].astype(np.float64)
_CAL_CACHE = {}

def _cal_key(cal_images, cal_reports):
    return (
        cal_images.shape,
        float(cal_images[0, 0, 0]),
        float(cal_images[-1, -1, -1]),
        float(cal_images.sum()),
        float(cal_reports.sum()),
    )

def _extract_component(img, x0, y0, s10, s20, th0, a0, win=10):
    # Find local maximum near nominal position within radius 7
    iy0 = max(2, min(61, int(round(y0))))
    ix0 = max(2, min(61, int(round(x0))))
    y_lo, y_hi = max(0, iy0 - 7), min(64, iy0 + 8)
    x_lo, x_hi = max(0, ix0 - 7), min(64, ix0 + 8)
    patch = img[y_lo:y_hi, x_lo:x_hi]
    py, px = np.unravel_index(np.argmax(patch), patch.shape)
    cx_init = float(x_lo + px)
    cy_init = float(y_lo + py)
    a_init = max(0.02, float(patch[py, px]))

    wy0, wy1 = max(0, int(round(cy_init)) - win), min(64, int(round(cy_init)) + win + 1)
    wx0, wx1 = max(0, int(round(cx_init)) - win), min(64, int(round(cx_init)) + win + 1)
    xx = _X[wy0:wy1, wx0:wx1]
    yy = _Y[wy0:wy1, wx0:wx1]
    zz = img[wy0:wy1, wx0:wx1]

    def res(p):
        cx, cy, ls1, ls2, th, la = p
        s1, s2, a = math.exp(ls1), math.exp(ls2), math.exp(la)
        dx = xx - cx
        dy = yy - cy
        c, s = math.cos(th), math.sin(th)
        r = dx * c + dy * s
        t = -dx * s + dy * c
        return (a * np.exp(-0.5 * ((r / s1) ** 2 + (t / s2) ** 2)) - zz).ravel()

    p0 = [cx_init, cy_init, math.log(max(0.7, s10)), math.log(max(0.5, s20)), th0, math.log(max(0.02, a_init))]
    lo = [cx_init - 4.0, cy_init - 4.0, math.log(0.6), math.log(0.45), th0 - 0.6, math.log(0.015)]
    hi = [cx_init + 4.0, cy_init + 4.0, math.log(8.0), math.log(6.0), th0 + 0.6, math.log(0.30)]
    sol = least_squares(res, p0, bounds=(lo, hi), max_nfev=35)
    cx, cy, ls1, ls2, th, la = sol.x
    return cx, cy, math.exp(ls1), math.exp(ls2), th, math.exp(la)

def _fit_calibration(cal_images, cal_reports):
    key = _cal_key(cal_images, cal_reports)
    if key in _CAL_CACHE:
        return _CAL_CACHE[key]
    n = len(cal_images)
    feats = {0: [], 1: []}
    targets = {0: [], 1: []}
    # Fit on 48 calibration images for fast classical model
    for i in range(0, n, 2):
        img = cal_images[i].astype(np.float64)
        # First pass fit each row independently on original image (strong classical heuristic)
        for j in range(4):
            x, y, s1, s2, th, a = cal_reports[i, j].astype(np.float64)
            cx, cy, fs1, fs2, fth, fa = _extract_component(img, x, y, s1, s2, th, a, win=8)
            lung = 0 if x < 32.0 else 1
            xc = 19.0 if lung == 0 else 45.0
            u = (x - xc) / 14.0
            v = (y - 32.0) / 18.0
            # Standard per-lung quadratic spatial warp (no peak-parallax, no elongation-orientation bias)
            feats[lung].append([1.0, u, v, u * u, u * v, v * v])
            dth = ((fth - th + 0.5 * math.pi) % math.pi) - 0.5 * math.pi
            targets[lung].append([cx - x, cy - y, math.log(fs1 / s1), math.log(fs2 / s2), dth, math.log(fa / a)])

    weights = {}
    for l in (0, 1):
        X = np.array(feats[l], dtype=np.float64)
        Y = np.array(targets[l], dtype=np.float64)
        reg = 1e-2 * np.eye(X.shape[1])
        reg[0, 0] = 0.0
        weights[l] = np.linalg.solve(X.T @ X + reg, X.T @ Y)
    _CAL_CACHE[key] = weights
    return weights

def _predict_cal(reports, weights):
    rep = reports.astype(np.float64)
    out = np.zeros_like(rep)
    for i in range(len(rep)):
        for j in range(4):
            x, y, s1, s2, th, a = rep[i, j]
            lung = 0 if x < 32.0 else 1
            xc = 19.0 if lung == 0 else 45.0
            u = (x - xc) / 14.0
            v = (y - 32.0) / 18.0
            fv = np.array([1.0, u, v, u * u, u * v, v * v])
            pred = fv @ weights[lung]
            out[i, j] = [
                x + pred[0],
                y + pred[1],
                s1 * math.exp(np.clip(pred[2], -0.35, 0.35)),
                s2 * math.exp(np.clip(pred[3], -0.35, 0.35)),
                th + np.clip(pred[4], -0.4, 0.4),
                a * math.exp(np.clip(pred[5], -0.35, 0.35)),
            ]
    return out

def forecast(cal_images, cal_reports, reports):
    w = _fit_calibration(cal_images, cal_reports)
    pred = _predict_cal(reports, w)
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
