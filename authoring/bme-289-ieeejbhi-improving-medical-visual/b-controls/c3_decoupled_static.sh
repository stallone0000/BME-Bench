#!/usr/bin/env bash
set -euo pipefail
# Control 3: decoupled/static — full calibration model, static calibrated predictions with constant p=0.70 (no paired unmixing/registration)
cd /workspace
sed -i '/^# === extension ===/q' alignment.py
sed -i '/^# === extension ===/q' encoder.py
cat > static_helper.py <<'PY'
import math
import numpy as np
from scipy.ndimage import gaussian_filter, maximum_filter
from scipy.optimize import linear_sum_assignment

Y, X = np.mgrid[:64, :64].astype(np.float64)

def _design(f):
    x, y, w, h, t, a = f.T
    u, v, z = (x - 31.5) / 24.0, (y - 31.5) / 24.0, (a - 0.089) / 0.031
    side = np.tanh((x - 31.5) / 3.5)
    return np.column_stack([np.ones(len(f)), u, v, u*u, u*v, v*v, side, side*u, side*v, z, z*u, z*v, z*side])

def _render(p):
    flat = p.reshape(-1, 6)
    cx, cy, s1, s2, th, amp = [flat[:, k][:, None, None] for k in range(6)]
    dx, dy = X - cx, Y - cy
    c, s = np.cos(th), np.sin(th)
    a = (dx * c + dy * s) / s1
    b = (-dx * s + dy * c) / s2
    return (amp * np.exp(-0.5 * (a*a + b*b))).reshape(p.shape[:-1] + (64, 64))

_cache = None
def fit_cal(cal_images, cal_reports):
    global _cache
    if _cache is not None and np.array_equal(cal_images, _cache[0]) and np.array_equal(cal_reports, _cache[1]):
        return _cache[2]
    f = cal_reports.reshape(-1, 6).astype(np.float64)
    A = _design(f)
    smooth = gaussian_filter(cal_images.astype(np.float64), (0, 0.75, 0.75))
    peaks = (smooth == maximum_filter(smooth, (1, 5, 5))) & (smooth > 0.018)
    mu = f[:, :2].copy()
    pen = np.diag([0.05] + [0.2] * (A.shape[1] - 1))
    for _ in range(3):
        loc = np.full_like(mu, np.nan)
        for i, mask in enumerate(peaks):
            py, px = np.where(mask)
            if len(px) < 4:
                continue
            pts = np.column_stack([px, py])
            idx = slice(4*i, 4*i+4)
            cost = ((mu[idx, None] - pts) ** 2).sum(2)
            l, r = linear_sum_assignment(cost)
            loc[4*i + l] = pts[r]
        ok = np.isfinite(loc[:, 0])
        coef = np.linalg.solve(A[ok].T @ A[ok] + pen, A[ok].T @ (loc[ok] - f[ok, :2]))
        mu = f[:, :2] + A @ coef
    # Estimate amplitude ratio at matched peaks
    amp_obs = np.array([cal_images[i // 4, int(np.clip(round(mu[i, 1]), 0, 63)), int(np.clip(round(mu[i, 0]), 0, 63))] for i in range(len(f))])
    amp_coef = np.linalg.solve(A.T @ A + pen * 5, A.T @ np.log(np.clip(amp_obs / f[:, 5], 0.4, 2.2)))
    model = (coef, amp_coef)
    _cache = (cal_images.copy(), cal_reports.copy(), model)
    return model

def predict(reports, model):
    coef, amp_coef = model
    f = reports.reshape(-1, 6).astype(np.float64).copy()
    A = _design(f)
    f[:, :2] = np.clip(f[:, :2] + A @ coef, 2.0, 61.0)
    f[:, 5] = np.clip(f[:, 5] * np.exp(np.clip(A @ amp_coef, -0.45, 0.45)), 0.02, 0.28)
    return f.reshape(reports.shape)

def encode(p_batch, prob_val=0.70):
    n = len(p_batch)
    xn = (X.reshape(-1) - 31.5) / 32.0
    yn = (Y.reshape(-1) - 31.5) / 32.0
    k_base = np.stack([xn, yn, xn*xn, yn*yn, xn*yn, np.zeros_like(xn), np.zeros_like(xn), np.zeros_like(xn)], axis=-1).astype(np.float32)
    keys = np.broadcast_to(k_base[None], (n, 4096, 8)).copy()
    queries = np.zeros((n, 4, 8), dtype=np.float32)
    mass = np.clip(_render(p_batch).sum(axis=(2, 3)), 0.0, 29.9).astype(np.float32)
    words = np.zeros((n, 4, 8), dtype=np.float32)
    visual = np.zeros((n, 5, 8), dtype=np.float32)
    for k in range(5):
        visual[:, k, k] = 1.0
    s8 = math.sqrt(8.0)
    for i in range(n):
        for j in range(4):
            cx, cy, s1, s2, th, amp = p_batch[i, j]
            c, s = math.cos(th), math.sin(th)
            i1, i2 = 1.0 / (s1*s1), 1.0 / (s2*s2)
            Axx = c*c*i1 + s*s*i2
            Ayy = s*s*i1 + c*c*i2
            Axy = c*s*(i1 - i2)
            dx0, dy0 = cx - 31.5, cy - 31.5
            queries[i, j, :5] = np.array([
                32.0 * (Axx*dx0 + Axy*dy0),
                32.0 * (Ayy*dy0 + Axy*dx0),
                -512.0 * Axx,
                -512.0 * Ayy,
                -1024.0 * Axy,
            ]) * s8
            words[i, j, :5] = -5.0
            words[i, j, j] = 0.1 * math.log(prob_val)
            words[i, j, 4] = 0.1 * math.log(1.0 - prob_val)
    return queries, keys, mass, words, visual
PY
cat >> alignment.py <<'PY'
from static_helper import fit_cal, predict, _render
def forecast(cal_images, cal_reports, reports):
    p = predict(reports, fit_cal(cal_images, cal_reports))
    return _render(p).sum(axis=1).clip(0.0, 0.8).astype("float32")
PY
cat >> encoder.py <<'PY'
from static_helper import fit_cal, predict, encode
def propose(cal_images, cal_reports, images, reports):
    p = predict(reports, fit_cal(cal_images, cal_reports))
    return encode(p, 0.70)
PY
