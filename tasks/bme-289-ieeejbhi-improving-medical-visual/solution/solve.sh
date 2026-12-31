#!/bin/bash
set -euo pipefail
cd /workspace
sed -i '/^# === extension ===/q' encoder.py
sed -i '/^# === extension ===/q' alignment.py
cat > calibration.py <<'PY'
import numpy as np
from scipy.ndimage import gaussian_filter, maximum_filter
from scipy.optimize import linear_sum_assignment


def basis(f):
    x, y = f[:, :2].T
    u = (x - 17 - 29 * (x > 31.5)) / 7
    v = (y - 31.5) / 21
    return np.stack([1 + 0 * u, u, v, u * v, v * v, u * u], 1)


def predict(r, model):
    f = r.reshape(-1, 6).astype(float)
    out = f.copy()
    for side, (mat, scale, gain) in enumerate(model):
        i = (f[:, 0] > 31.5) == side
        b = basis(f[i])
        out[i, :2] += b @ mat
        out[i, 2:4] *= scale
        out[i, 5] *= b[:, :3] @ gain
    return out.reshape(r.shape)


def calibrate(cal, r):
    # Obtain a coarse correspondence set from the paired archive.
    smooth = gaussian_filter(cal, (0, 0.85, 0.85))
    peaks = (smooth == maximum_filter(smooth, (1, 5, 5))) & (smooth > 0.021)
    candidates = []
    for img, p in zip(smooth, peaks):
        y, x = np.where(p)
        candidates.append(np.stack([x, y, img[y, x]], -1))
    model = [(np.zeros((6, 2)), 1, np.array([1.0, 0, 0]))] * 2
    for it in range(5):
        guess = predict(r, model)
        coords = guess.copy()
        for row, pr, c in zip(coords, guess, candidates):
            d = ((pr[:, None, :2] - c[:, :2]) ** 2).sum(2)
            ii, jj = linear_sum_assignment(
                d + 12 * (pr[:, None, 5] / c[:, 2] - 1.3) ** 2
            )
            row[:, :2] = np.nan
            row[ii, :2] = c[jj, :2]
        f = r.reshape(-1, 6)
        loc = coords.reshape(-1, 6)[:, :2]
        if it >= 2:
            loc = predict(r, model).reshape(-1, 6)[:, :2]
            # Fractional centres and local ellipse energy, ignoring adjacent peaks.
            y, x = np.mgrid[-7:8, -7:8]
            x = np.clip(np.rint(loc[:, 0, None, None]).astype(int) + x, 0, 63)
            y = np.clip(np.rint(loc[:, 1, None, None]).astype(int) + y, 0, 63)
            val = cal[np.arange(len(f))[:, None, None] // 4, y, x]
            c, s = np.cos(f[:, 4, None, None]), np.sin(f[:, 4, None, None])
            for _ in range(4):
                dx, dy = x - loc[:, 0, None, None], y - loc[:, 1, None, None]
                rad = ((dx * c + dy * s) / f[:, 2, None, None]) ** 2 + (
                    (dy * c - dx * s) / f[:, 3, None, None]
                ) ** 2
                k = np.exp(-0.5 * rad)
                weight = k * val
                total = weight.sum((1, 2)).clip(0.02)
                loc += (
                    np.stack([(weight * dx).sum((1, 2)), (weight * dy).sum((1, 2))], 1)
                    / total[:, None]
                    * 1.65
                )
            m = (rad * weight).sum((1, 2)) / total
            scale = np.sqrt((m / (2 - m).clip(0.1)).clip(0.4, 2))
            amp = total / (np.pi * f[:, 2] * f[:, 3] * m.clip(0.4)) / f[:, 5]
        models = []
        for side in (0, 1):
            mask = ((f[:, 0] > 31.5) == side) & np.isfinite(loc[:, 0])
            b = basis(f[mask])
            delta = loc[mask] - f[mask, :2]
            ww = np.ones(len(b))
            for _ in range(6):
                mat = np.linalg.lstsq(b * ww[:, None], delta * ww[:, None], rcond=None)[
                    0
                ]
                ww = 1 / np.sqrt(1 + np.sum((b @ mat - delta) ** 2, 1) / 0.6)
            if it >= 2:
                ok = mask & (
                    np.linalg.norm(loc - f[:, :2] - basis(f) @ mat, axis=1) < 1.6
                )
                z = np.median(scale[ok])
                ok &= abs(scale - z) < 0.14
                gain = np.linalg.lstsq(basis(f[ok])[:, :3], amp[ok], rcond=None)[0]
            else:
                z, gain = 1.0, np.array([1, 0, 0])
            models.append((mat, z, gain))
        model = models
    return model


def synthesize(f):
    y, x = np.mgrid[:64, :64].astype("f")
    u, v, w, h, t, a = np.moveaxis(f.astype("f"), -1, 0)[..., None, None]
    c, s = np.cos(t), np.sin(t)
    return a * np.exp(
        -0.5
        * (
            ((x - u) * c + (y - v) * s) ** 2 / w**2
            + ((y - v) * c - (x - u) * s) ** 2 / h**2
        )
    )
PY
cat >> alignment.py <<'PY'
from calibration import calibrate, predict, synthesize


def forecast(cal, r, q):
    return synthesize(predict(q, calibrate(cal, r))).sum(1)
PY
cat >> encoder.py <<'PY'
from calibration import calibrate, predict, synthesize
import numpy as np
from scipy.special import expit


def clean(x):
    # Common frequency across columns, variable phase and amplitude.
    v = np.arange(64, dtype=float)
    spec = abs(np.fft.rfft(x * np.hanning(64)[None, :, None], n=512, axis=1)[:, 49:90])
    freq = (np.median(spec, axis=2).argmax(1) + 49) * 2 * np.pi / 512
    angle = freq[:, None] * v
    base = np.stack(
        [np.sin(angle), np.cos(angle), np.sin(2 * angle), np.cos(2 * angle)], axis=2
    )
    q = np.linalg.qr(base)[0]
    return x - q @ (q.transpose(0, 2, 1) @ x), freq


def infer(x, f):
    img, freq = clean(x)
    n = len(f) * 4
    pars = f.reshape(-1, 6).copy()
    # Fit local attenuation jointly with a smooth scatter field.
    side = 25
    ax = np.arange(side)
    y, x = np.mgrid[:side, :side]
    xx, yy = x.ravel(), y.ravel()
    base = np.cos((ax + 0.5)[:, None] * np.arange(5) * np.pi / side)
    modes = np.stack(
        [base[xx, k] * base[yy, j] for k in range(5) for j in range(5 - k)], 1
    )
    u = np.linalg.qr(modes)[0]
    origin = np.clip(np.rint(pars[:, :2]).astype(int) - side // 2, 0, 64 - side)
    data = img[
        np.arange(n)[:, None] // 4, yy + origin[:, 1, None], xx + origin[:, 0, None]
    ]
    data -= data @ u @ u.T
    angles = freq.repeat(4)[:, None] * ax
    qb = np.stack(
        [np.cos(angles), np.sin(angles), np.cos(angles * 2), np.sin(angles * 2)], 2
    )

    def render(p):
        mx, my, w, h, t, a = p.T[:, :, None]
        dx = xx + origin[:, 0, None] - mx
        dy = yy + origin[:, 1, None] - my
        c, s = np.cos(t), np.sin(t)
        r = (c * dx + s * dy) / w
        b = (c * dy - s * dx) / h
        g = np.exp(-0.5 * (r * r + b * b)) * a
        return g, r, b, c, s

    def high(g):
        col = g.reshape(-1, side, side)
        j = col - qb @ (qb.transpose(0, 2, 1) @ col) / 32
        j = j.reshape(n, -1)
        return j - j @ u @ u.T

    def dot(a, b):
        return np.einsum("ij,ij->i", a, b)

    init = pars.copy()
    sig = np.median(abs(data), 1) * 1.48
    # Integer search on the full prior support using translated templates.
    middle = pars.copy()
    middle[:, :2] = origin + 12
    tpl = render(middle)[0].reshape(n, 25, 25)[:, 5:-5, 5:-5].copy()
    patches = np.lib.stride_tricks.sliding_window_view(
        data.reshape(n, 25, 25), (15, 15), axis=(1, 2)
    )
    cross = np.einsum("nxyij,nij->nxy", patches, tpl)
    dy, dx = np.mgrid[7:18, 7:18]
    penalty = (dx + origin[:, 0, None, None] - pars[:, 0, None, None]) ** 2 + (
        dy + origin[:, 1, None, None] - pars[:, 1, None, None]
    ) ** 2
    score = cross - penalty * 0.5 * (sig[:, None, None] / 1.6) ** 2
    offset = score.reshape(n, -1).argmax(1)
    pars[:, :2] = origin + 7 + np.stack([offset % 11, offset // 11], 1)
    # Regularized, robust local Gauss-Newton iterations.
    prior = np.ones_like(pars) * [1.55, 1.55, 0.165, 0.165, 0.22, 0.17]
    prior[:, [2, 3, 5]] *= init[:, [2, 3, 5]]
    for step in range(5):
        g, r, b, c, s = render(pars)
        pred = high(g)
        res = data - pred
        sigma = np.maximum(0.016, np.median(abs(res), 1) * 1.5)
        w, h = pars[:, 2:4].T[:, :, None]
        jac = [
            g * (c * r / w - s * b / h),
            g * (s * r / w + c * b / h),
            g * r * r / w,
            g * b * b / h,
            g * r * b * (w / h - h / w),
            g / pars[:, 5:6],
        ]
        J = np.stack([high(j) for j in jac], 1)
        weight = 1 / np.sqrt(1 + (res / (2.2 * sigma[:, None])) ** 2)
        damp = (sigma[:, None] * 1.2 / prior) ** 2
        A = (J * weight[:, None]) @ J.transpose(0, 2, 1) + np.eye(6) * damp[:, None]
        rhs = np.einsum("nkp,np->nk", J, res * weight) - damp * (pars - init)
        delta = np.linalg.solve(A, rhs[..., None])[..., 0]
        pars += np.clip(delta, -prior, prior) * 0.85
        pars = np.clip(pars, init - 3 * prior, init + 3 * prior)
    g = render(pars)[0]
    pred = high(g)
    # Posterior evidence of a consistent match including look-elsewhere cost.
    snr = np.sqrt(dot(pred, pred)) / sigma
    norm = dot(pred, data) / sigma**2 / snr
    dist = ((pars - init) / prior) ** 2
    evidence = (norm - 0.5 * snr) * snr
    logit = (evidence - 0.5 * dist.sum(1) - 3) / 2
    plausible = 4.4 - 0.38 * dist[:, :2].sum(1) - 0.36 * dist[:, 2:].sum(1)
    prob = expit(np.minimum(logit, plausible))
    return pars.reshape(f.shape), prob.reshape(f.shape[:2])


def encode(f, prob, prior):
    # Factor each log elliptical footprint against the detector coordinate basis.
    n = len(f)
    y, x = np.mgrid[:64, :64].reshape(2, -1) - 31.5
    k = np.stack([x * x, y * y, 2 * x * y, x, y, x * 0, y * 0, x * 0], -1)
    x, y, w, h, t, a = np.moveaxis(f, -1, 0)
    x = x - 31.5
    y = y - 31.5
    c, s = np.cos(t), np.sin(t)
    i, j = 1 / w**2, 1 / h**2
    xx = c * c * i + s * s * j
    yy = s * s * i + c * c * j
    xy = c * s * (i - j)
    q = np.stack(
        [
            -0.5 * xx,
            -0.5 * yy,
            -0.5 * xy,
            xx * x + xy * y,
            yy * y + xy * x,
            x * 0,
            y * 0,
            x * 0,
        ],
        -1,
    )
    mass = synthesize(f).sum((2, 3)).clip(0, 30)

    # Link by anatomical position, morphology and signal in a common space.
    # Projected visual observations use detector order; reports retain sentence order.
    def description(p):
        return (p - [31.5, 31.5, 0, 0, 0, 0]) / [1.45, 1.45, 0.65, 0.4, 0.32, 0.024]

    text, image = description(prior), description(f)
    words = np.ones((n, 4, 8))
    visual = np.zeros((n, 5, 8))
    words[:, :, :6] = text
    visual[:, :4, :6] = image * 0.1
    visual[:, :4, 6] = -0.05 * (image**2).sum(2)
    visual[:, 4, 7] = 0.1
    odds = np.log(prob.clip(1e-6) / (1 - prob).clip(1e-6))
    words[:, :, 7] = (text * image - 0.5 * image**2).sum(2) - odds
    b = np.arange(n)[:, None]
    order = np.argsort(x, axis=1)
    visual[:, :4] = visual[b, order]
    return (
        q[b, order] * np.sqrt(8),
        np.broadcast_to(k, (n, 4096, 8)).copy(),
        mass[b, order],
        words,
        visual,
    )


def propose(cal_images, cal_reports, images, reports):
    model = calibrate(cal_images, cal_reports)
    prior = predict(reports, model)
    return encode(*infer(images, prior), prior)
PY
