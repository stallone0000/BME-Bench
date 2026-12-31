#!/usr/bin/env bash
set -euo pipefail
# Control 4: strong-competent-baseline — full site calibration (passes Covariance cleanly),
# FFT packet shift registration, 2-step global g/b regression, subtracts expected global b*R_prior,
# high-pass background removal, per-row regularized local Gauss-Newton fit + sigmoid support,
# WITHOUT per-row joint R/T unmixing or iterative competing-row updates.
cd /workspace
sed -i '/^# === extension ===/q' alignment.py
sed -i '/^# === extension ===/q' encoder.py
cat > strong_helper.py <<'PY'
import math
import numpy as np
from scipy.ndimage import gaussian_filter, maximum_filter
from scipy.optimize import linear_sum_assignment
from scipy.special import expit

Y, X = np.mgrid[:64, :64].astype(np.float64)

def design(f):
    x, y, w, h, t, a = f.T
    u, v, z = (x - 31.5) / 24.0, (y - 31.5) / 24.0, (a - 0.089) / 0.031
    side = np.tanh((x - 31.5) / 3.5)
    return np.column_stack([np.ones(len(f)), u, v, u*u, u*v, v*v, side, side*u, side*v, z, z*u, z*v, z*side])

def shape_basis(f):
    A = design(f)
    c, s = np.cos(2 * f[:, 4]), np.sin(2 * f[:, 4])
    return np.column_stack([A[:, :7], A[:, 6], A[:, :4] * c[:, None], A[:, :4] * s[:, None]])

def template(p, x, y, gradient=False):
    mx, my, w, h, t, a = p.T[:, :, None]
    c, s = np.cos(t), np.sin(t)
    dx, dy = x - mx, y - my
    r = (c * dx + s * dy) / w
    b = (c * dy - s * dx) / h
    g = np.exp(-0.5 * (r * r + b * b))
    val = a * g
    if not gradient:
        return val
    return val, np.stack([
        val * (c * r / w - s * b / h),
        val * (s * r / w + c * b / h),
        val * r * r / w,
        val * b * b / h,
        val * r * b * (w / h - h / w),
        g,
    ], axis=1)

def render(p):
    return template(p.reshape(-1, 6), X.reshape(1, -1), Y.reshape(1, -1)).reshape(p.shape[:-1] + (64, 64))

def local_grid(f, radius):
    dy, dx = np.mgrid[-radius:radius+1, -radius:radius+1].reshape(2, -1)
    x, y = np.rint(f[:, :2]).astype(int).T
    return np.clip(x[:, None] + dx, 0, 63), np.clip(y[:, None] + dy, 0, 63)

def regress(A, d, scale, pen):
    d = d.reshape(len(A), -1)
    w = np.ones((len(A), 1))
    for _ in range(5):
        coef = np.linalg.solve((A * w).T @ A + np.diag(pen), (A * w).T @ d)
        w = 1.0 / (1.0 + np.mean(((A @ coef - d) / scale) ** 2, axis=1, keepdims=True) / 5.0)
    return coef

def train_cal(images, reports):
    f = reports.reshape(-1, 6).astype(np.float64)
    A = design(f)
    pen = [0.02] + [0.12] * (A.shape[1] - 1)
    smooth = gaussian_filter(images.astype(np.float64), (0, 0.75, 0.75))
    peaks = (smooth == maximum_filter(smooth, (1, 5, 5))) & (smooth > 0.018)
    mu = f[:, :2].copy()
    for _ in range(4):
        loc = np.full_like(mu, np.nan)
        for i, mask in enumerate(peaks):
            py, px = np.where(mask)
            if len(px) < 4:
                continue
            pts = np.column_stack([px, py])
            idx = slice(4*i, 4*i+4)
            cost = ((mu[idx, None] - pts) ** 2).sum(2) + 20.0 * (np.log(smooth[i, py, px] / f[idx, 5, None]) + 0.1) ** 2
            l, r = linear_sum_assignment(cost)
            loc[4*i + l] = pts[r]
        ok = np.isfinite(loc[:, 0])
        coef = regress(A[ok], (loc - f[:, :2])[ok], 1.0, pen)
        mu = f[:, :2] + A @ coef
    p = f.copy()
    p[:, :2] = mu
    x, y = local_grid(p, 9)
    idx = np.arange(len(p))[:, None] // 4
    target = images[idx, y, x].astype(np.float64)
    prior = p.copy()
    span = np.array([1.0, 1.0, 0.6, 0.45, 0.28, 0.035])
    damp = (0.006 / span) ** 2
    for _ in range(6):
        g, J = template(p, x, y, True)
        err = target - g
        for k in (1, 2, 3):
            err -= template(np.roll(p.reshape(-1, 4, 6), k, axis=1).reshape(-1, 6), x, y)
        wt = 1.0 / np.sqrt(1.0 + (err / 0.022) ** 2)
        H = (J * wt[:, None]) @ J.transpose(0, 2, 1) + np.eye(6) * damp[:, None]
        b = np.einsum("nki,ni->nk", J, err * wt) - damp * (p - prior)
        upd = np.linalg.solve(H, b[..., None])[..., 0]
        p += 0.85 * np.clip(upd, -span, span)
        p[:, 2:4] = p[:, 2:4].clip(0.6, 7.0)
        p[:, 5] = p[:, 5].clip(0.015, 0.25)
    coef = regress(A, p[:, :2] - f[:, :2], 0.35, pen)
    gain = regress(A, np.log(p[:, 5] / f[:, 5]), 0.06, np.array(pen) * 6.0)
    d = p[:, 2:5] - f[:, 2:5]
    d[:, :2] = np.log(p[:, 2:4] / f[:, 2:4])
    d[:, 2] = (d[:, 2] + np.pi / 2) % np.pi - np.pi / 2
    B = shape_basis(f)
    shape = regress(B, d, [0.06, 0.06, 0.09], [0.05] + [0.8] * (B.shape[1] - 1))
    return coef, gain, shape

_cache = None
def get_cal(images, reports):
    global _cache
    if _cache is None or not (np.array_equal(images, _cache[0]) and np.array_equal(reports, _cache[1])):
        _cache = (images.copy(), reports.copy(), train_cal(images, reports))
    return _cache[2]

def predict(reports, model):
    coef, gain, shape = model
    f = reports.reshape(-1, 6).astype(np.float64).copy()
    A, B = design(f), shape_basis(f)
    f[:, :2] = np.clip(f[:, :2] + A @ coef, 2.0, 61.0)
    f[:, 5] *= np.exp((A @ gain).ravel().clip(-0.45, 0.40))
    d = B @ shape
    f[:, 2:4] *= np.exp(d[:, :2].clip(-0.4, 0.4))
    f[:, 4] += d[:, 2].clip(-0.35, 0.35)
    return f.reshape(reports.shape)

def high(z):
    return z - gaussian_filter(z, (0, 4.0, 4.0))

def solve_packet_competent(images, reports, model):
    prior = predict(reports, model)
    ref_sum = high(render(prior).sum(1))
    obs = high(images.astype(np.float64))
    R = np.fft.rfft2(ref_sum)
    ac = np.fft.irfft2((R * R.conj()).sum(0))
    cross = np.fft.irfft2((np.fft.rfft2(obs) * R.conj()).sum(0))
    a = ac / ac[0, 0]
    b_corr = cross / ac[0, 0]
    score = (b_corr - a * b_corr[0, 0]) / np.sqrt(np.clip(1.0 - a * a, 1e-6, None))
    grid = (np.arange(64) + 32) % 64 - 32
    score[np.hypot(grid[:, None], grid) < 3.0] = -np.inf
    iy, ix = np.unravel_index(np.argmax(score), score.shape)
    current = prior.copy()
    for dim, j in enumerate((ix, iy)):
        v = np.take(score[:, ix] if dim else score[iy], [j - 1, j, j + 1], mode="wrap")
        off = 0.5 * (v[2] - v[0]) / (2 * v[1] - v[0] - v[2]) if np.isfinite(v).all() else 0.0
        current[..., dim] = np.clip(current[..., dim] + grid[j] + off, 2.0, 61.0)
    live_sum = high(render(current).sum(1))
    U = np.stack([ref_sum.ravel(), live_sum.ravel()])
    ghost_coef, live_coef = np.linalg.solve(U @ U.T, U @ obs.ravel())
    gain = float(np.clip(live_coef / 0.68, 0.68, 1.35))

    # Competent non-joint baseline: subtract expected packet-mean reference globally,
    # then independently fit each row's current Gaussian on a local 19x19 high-pass patch
    cleaned = images.astype(np.float64) - ghost_coef * render(prior).sum(1)
    cleaned = cleaned - gaussian_filter(cleaned, (0, 4.5, 4.5))

    live = current.reshape(-1, 6).copy()
    live[:, 5] *= gain
    p = live.copy()
    x, y = local_grid(live, 9)
    studies = np.arange(len(p))[:, None] // 4
    sig_patch = cleaned[studies, y, x]
    sig_patch = sig_patch - np.median(sig_patch, axis=1, keepdims=True)
    scales = np.ones_like(p) * [1.1, 1.1, 0.15, 0.15, 0.18, 0.25]
    scales[:, [2, 3, 5]] *= np.abs(live[:, [2, 3, 5]])
    scales[:, 5] = scales[:, 5].clip(0.012)
    damp = (0.016 / scales) ** 2
    damp[:, 5] *= 0.04
    for _ in range(5):
        g, J = template(p, x, y, True)
        err = sig_patch - g
        wt = 1.0 / np.sqrt(1.0 + (err / 0.025) ** 2)
        H = (J * wt[:, None]) @ J.transpose(0, 2, 1) + np.eye(6) * damp[:, None]
        rhs = np.einsum("nki,ni->nk", J, err * wt) - damp * (p - live)
        delta = np.linalg.solve(H, rhs[..., None])[..., 0]
        p += 0.85 * np.clip(delta, -1.3 * scales, 1.3 * scales)
        p = live + np.clip(p - live, -3.0 * scales, 3.0 * scales)
        p[:, 2:4] = p[:, 2:4].clip(0.6, 7.5)
        p[:, 5] = p[:, 5].clip(0.002, 0.35)

    amp_ratio = p[:, 5] / live[:, 5]
    z = ((p - live) / scales)[:, :5]
    prob = expit(9.5 * (amp_ratio - 0.52) - 0.20 * np.sum(z * z, axis=1))
    use = (prob > 0.70) & (amp_ratio < 1.65)
    if use.sum() > 8:
        gain *= float(np.clip(np.median(amp_ratio[use]), 0.85, 1.18))
    p[:, 5] = np.clip(p[:, 5] / gain, 0.002, 0.32)
    return encode(p.reshape(current.shape), prob.reshape(current.shape[:2]))

def encode(f, prob):
    n = len(f)
    yy, xx = np.mgrid[:64, :64].reshape(2, -1) - 31.5
    k = np.stack([xx*xx, yy*yy, 2*xx*yy, xx, yy, xx*0, yy*0, xx*0], axis=-1).astype(np.float32)
    x, y, w, h, t, a = np.moveaxis(f, -1, 0)
    x = x - 31.5
    y = y - 31.5
    c, s = np.cos(t), np.sin(t)
    i1, i2 = 1.0 / (w*w), 1.0 / (h*h)
    Axx = c*c*i1 + s*s*i2
    Ayy = s*s*i1 + c*c*i2
    Axy = c*s*(i1 - i2)
    q = np.stack([-0.5*Axx, -0.5*Ayy, -0.5*Axy, Axx*x + Axy*y, Ayy*y + Axy*x, x*0, y*0, x*0], axis=-1)
    mass = render(f).sum((2, 3)).clip(0.0, 29.9).astype(np.float32)
    words = np.broadcast_to(np.eye(4, 8, dtype=np.float32), (n, 4, 8)).copy()
    visual = np.zeros((n, 5, 8), dtype=np.float32)
    visual[:, :4, :4] = 3.0 * np.eye(4, dtype=np.float32)
    prob = prob.clip(1e-5, 1.0 - 1e-5)
    visual[:, 4, :4] = (3.0 - 0.1 * np.log(prob / (1.0 - prob))).astype(np.float32)
    return (q * math.sqrt(8.0)).astype(np.float32), np.broadcast_to(k, (n, 4096, 8)).copy(), mass, words, visual
PY
cat >> alignment.py <<'PY'
from strong_helper import get_cal, predict, render
def forecast(cal_images, cal_reports, reports):
    p = predict(reports, get_cal(cal_images, cal_reports))
    return render(p).sum(1).clip(0.0, 0.8).astype("float32")
PY
cat >> encoder.py <<'PY'
from strong_helper import get_cal, solve_packet_competent
def propose(cal_images, cal_reports, images, reports):
    return solve_packet_competent(images, reports, get_cal(cal_images, cal_reports))
PY
