#!/usr/bin/env bash
# Control 3: decoupled/static naive solution (keeps prefixes intact, ignores site registration & image grounding)
set -euo pipefail
python3 - <<'PY'
align_ext = '''
import numpy as np

_YG, _XG = np.mgrid[0:64, 0:64].astype(np.float64)

def forecast(cal_images, cal_reports, reports):
    rep = np.asarray(reports, dtype=np.float64)
    x0 = rep[..., 0, None, None]
    y0 = rep[..., 1, None, None]
    s1 = np.clip(rep[..., 2, None, None], 0.8, 8.0)
    s2 = np.clip(rep[..., 3, None, None], 0.6, 8.0)
    th = rep[..., 4, None, None]
    pk = np.clip(rep[..., 5, None, None], 0.0, 0.3)
    dx = _XG[None, None] - x0
    dy = _YG[None, None] - y0
    c, s = np.cos(th), np.sin(th)
    u = dx * c + dy * s
    v = -dx * s + dy * c
    comp = pk * np.exp(-0.5 * ((u / s1) ** 2 + (v / s2) ** 2))
    return np.clip(comp.sum(axis=1), 0.0, 0.8).astype(np.float32)
'''

enc_ext = '''
import math
import numpy as np

_YG, _XG = np.mgrid[0:64, 0:64].astype(np.float64)

def propose(cal_images, cal_reports, images, reports):
    rep = np.asarray(reports, dtype=np.float64)
    B = len(images)
    xn = (_XG.ravel() - 31.5) / 32.0
    yn = (_YG.ravel() - 31.5) / 32.0
    sc = math.sqrt(8.0)
    base_k = np.stack([xn, yn, xn*xn, yn*yn, xn*yn, np.zeros_like(xn), np.zeros_like(xn), np.zeros_like(xn)], -1)
    keys = np.broadcast_to((base_k * sc)[None].astype(np.float32), (B, 4096, 8)).copy()
    queries = np.zeros((B, 4, 8), dtype=np.float32)
    x0, y0 = rep[..., 0], rep[..., 1]
    s1 = np.clip(rep[..., 2], 0.8, 8.0)
    s2 = np.clip(rep[..., 3], 0.6, 8.0)
    th, pk = rep[..., 4], np.clip(rep[..., 5], 0.0, 0.3)
    c, s = np.cos(th), np.sin(th)
    i1, i2 = 1.0 / (s1 * s1), 1.0 / (s2 * s2)
    A = c*c*i1 + s*s*i2
    Bc = c*s*(i1 - i2)
    C = s*s*i1 + c*c*i2
    dx0, dy0 = x0 - 31.5, y0 - 31.5
    queries[..., 0] = (A * dx0 + Bc * dy0) * 32.0
    queries[..., 1] = (Bc * dx0 + C * dy0) * 32.0
    queries[..., 2] = -512.0 * A
    queries[..., 3] = -512.0 * C
    queries[..., 4] = -1024.0 * Bc
    dx = _XG[None, None] - x0[..., None, None]
    dy = _YG[None, None] - y0[..., None, None]
    u = dx * c[..., None, None] + dy * s[..., None, None]
    v = -dx * s[..., None, None] + dy * c[..., None, None]
    comp = pk[..., None, None] * np.exp(-0.5 * ((u / s1[..., None, None])**2 + (v / s2[..., None, None])**2))
    mass = np.clip(comp.sum(axis=(2, 3)), 0.0, 29.9).astype(np.float32)
    p = np.full((B, 4), 0.75, dtype=np.float64)
    words = np.zeros((B, 4, 8), dtype=np.float32)
    visual = np.zeros((B, 5, 8), dtype=np.float32)
    for j in range(4):
        words[:, j, j] = 1.0
        visual[:, :4, j] = -2.0
        visual[:, j, j] = 2.0
        visual[:, 4, j] = 2.0 + 0.1 * np.log((1.0 - p[:, j]) / p[:, j])
    return queries, keys, mass, words, visual
'''

for fname, ext in [("/workspace/alignment.py", align_ext), ("/workspace/encoder.py", enc_ext)]:
    raw = open(fname, "r").read()
    marker = "# === extension ==="
    prefix = raw[:raw.index(marker) + len(marker)]
    with open(fname, "w") as fh:
        fh.write(prefix + "\n" + ext.lstrip())
PY
