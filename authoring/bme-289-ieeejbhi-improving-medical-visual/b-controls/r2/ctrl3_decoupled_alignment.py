"""Control 3: decoupled/static naive baseline (extension only, valid prefixes)."""
# APPEND_TO_ALIGNMENT
import numpy as np

_Y, _X = np.mgrid[:64, :64].astype(np.float64)

def _render_naive(reports, shift=(0.0, 0.0)):
    n = len(reports)
    out = np.zeros((n, 64, 64), dtype=np.float32)
    for i in range(n):
        img = np.zeros((64, 64), dtype=np.float64)
        for cx, cy, s1, s2, th, a in reports[i]:
            dx = _X - (cx + shift[0])
            dy = _Y - (cy + shift[1])
            c, s = np.cos(th), np.sin(th)
            r = dx * c + dy * s
            t = -dx * s + dy * c
            img += a * np.exp(-0.5 * ((r / max(s1, 0.5)) ** 2 + (t / max(s2, 0.5)) ** 2))
        out[i] = np.clip(img, 0.0, 0.8).astype(np.float32)
    return out

def forecast(cal_images, cal_reports, reports):
    # Static global mean shift estimated from centroid difference
    w = np.maximum(cal_images, 0.0)
    wsum = w.sum(axis=(1, 2)) + 1e-8
    ix = (w * _X[None]).sum(axis=(1, 2)) / wsum
    iy = (w * _Y[None]).sum(axis=(1, 2)) / wsum
    rx = cal_reports[:, :, 0].mean(axis=1)
    ry = cal_reports[:, :, 1].mean(axis=1)
    sx = float(np.median(ix - rx))
    sy = float(np.median(iy - ry))
    return _render_naive(reports, (sx, sy))
