#!/usr/bin/env bash
# Control 5: even stronger bilateral baseline
# - Per-lung affine spatial warp + spatial attenuation gradient from calibration
# - 2D quadratic background subtraction + independent per-finding matched-filter localization
# - Lacks joint multi-component decomposition, device/rib suppression, and elliptical shape optimization
set -euo pipefail
cat > /workspace/bilat_common.py <<'PY'
import math
import numpy as np
from scipy.ndimage import gaussian_filter

YG, XG = np.mgrid[0:64, 0:64].astype(np.float64)


def render_components(params, clip_pk=True):
    x0 = params[..., 0, None, None]
    y0 = params[..., 1, None, None]
    s1 = np.clip(params[..., 2, None, None], 0.6, 8.0)
    s2 = np.clip(params[..., 3, None, None], 0.5, 8.0)
    th = params[..., 4, None, None]
    pk = np.clip(params[..., 5, None, None], 0.0, 0.34) if clip_pk else params[..., 5, None, None]
    dx = XG[None, None] - x0
    dy = YG[None, None] - y0
    c, s = np.cos(th), np.sin(th)
    u = dx * c + dy * s
    v = -dx * s + dy * c
    return pk * np.exp(-0.5 * ((u / s1) ** 2 + (v / s2) ** 2))


def fit_bilateral_site(cal_images, cal_reports):
    cal_img = np.asarray(cal_images, dtype=np.float64)
    cal_rep = np.asarray(cal_reports, dtype=np.float64)
    # Fit separate affine warp + linear gain per lung using local peaks
    models = {}
    for side in [0, 1]:
        src, dst_xy, dst_g = [], [], []
        for i in range(len(cal_img)):
            sm = gaussian_filter(cal_img[i], 1.2)
            for j in range(4):
                x0, y0, s1, s2, th, pk = cal_rep[i, j]
                if (x0 < 31.5) != (side == 0):
                    continue
                xlo, xhi = max(0, int(x0 - 9)), min(64, int(x0 + 10))
                ylo, yhi = max(0, int(y0 - 9)), min(64, int(y0 + 10))
                patch = sm[ylo:yhi, xlo:xhi]
                py, px = np.unravel_index(np.argmax(patch), patch.shape)
                dx, dy = xlo + px, ylo + py
                cx0, cx1 = max(0, dx - 2), min(64, dx + 3)
                cy0, cy1 = max(0, dy - 2), min(64, dy + 3)
                w = np.maximum(cal_img[i, cy0:cy1, cx0:cx1], 0.0)
                if w.sum() > 1e-4:
                    yy, xx = np.mgrid[cy0:cy1, cx0:cx1]
                    rx = float((w * xx).sum() / w.sum())
                    ry = float((w * yy).sum() / w.sum())
                    src.append([1.0, (x0 - 31.5) / 24.0, (y0 - 31.5) / 24.0])
                    dst_xy.append([rx, ry])
                    dst_g.append(float(np.clip(cal_img[i, dy, dx] / max(pk, 1e-4), 0.4, 2.0)))
        A = np.array(src)
        c_xy = np.linalg.lstsq(A, np.array(dst_xy), rcond=None)[0]
        c_g = np.linalg.lstsq(A, np.array(dst_g), rcond=None)[0]
        models[side] = (c_xy, c_g)
    return models


def apply_bilateral_site(reports, models):
    rep = np.asarray(reports, dtype=np.float64)
    out = rep.copy()
    for side in [0, 1]:
        c_xy, c_g = models[side]
        m = (rep[..., 0] < 31.5) if side == 0 else (rep[..., 0] >= 31.5)
        if not np.any(m):
            continue
        x = rep[..., 0][m]
        y = rep[..., 1][m]
        feat = np.column_stack([np.ones_like(x), (x - 31.5) / 24.0, (y - 31.5) / 24.0])
        xy_new = feat @ c_xy
        g_new = np.clip(feat @ c_g, 0.55, 1.55)
        out[..., 0][m] = np.clip(xy_new[:, 0], 4.0, 59.0)
        out[..., 1][m] = np.clip(xy_new[:, 1], 4.0, 59.0)
        out[..., 5][m] = np.clip(rep[..., 5][m] * g_new, 0.01, 0.30)
    return out
PY

python3 - <<'PY'
align_ext = '''
import numpy as np
from bilat_common import fit_bilateral_site, apply_bilateral_site, render_components

def forecast(cal_images, cal_reports, reports):
    models = fit_bilateral_site(cal_images, cal_reports)
    mapped = apply_bilateral_site(reports, models)
    proxy = render_components(mapped).sum(axis=1)
    return np.clip(proxy, 0.0, 0.8).astype(np.float32)
'''

enc_ext = '''
import math
import numpy as np
from scipy.ndimage import gaussian_filter
from bilat_common import fit_bilateral_site, apply_bilateral_site, render_components, XG, YG

_NX = (XG - 31.5) / 31.5
_NY = (YG - 31.5) / 31.5
_QUAD = np.stack([np.ones_like(_NX), _NX, _NY, _NX*_NX, _NY*_NY, _NX*_NY], axis=-1).reshape(4096, 6)

def propose(cal_images, cal_reports, images, reports):
    models = fit_bilateral_site(cal_images, cal_reports)
    pt_map = apply_bilateral_site(reports, models)
    pt_img = np.asarray(images, dtype=np.float64)
    B = len(pt_img)

    pred_p = pt_map.copy()
    probs = np.zeros((B, 4), dtype=np.float64)
    for i in range(B):
        y_vec = pt_img[i].ravel()
        bc = np.linalg.lstsq(_QUAD, y_vec, rcond=None)[0]
        clean = pt_img[i] - (_QUAD @ bc).reshape(64, 64)
        noise_std = float(np.median(np.abs(clean - np.median(clean))) * 1.4826 + 1e-4)
        sm = gaussian_filter(clean, 1.0)
        for j in range(4):
            x0, y0, s1, s2, th, pk = pt_map[i, j]
            xlo, xhi = max(0, int(round(x0)) - 4), min(64, int(round(x0)) + 5)
            ylo, yhi = max(0, int(round(y0)) - 4), min(64, int(round(y0)) + 5)
            patch = sm[ylo:yhi, xlo:xhi]
            py, px = np.unravel_index(np.argmax(patch), patch.shape)
            rx, ry = float(xlo + px), float(ylo + py)
            tmpl = render_components(np.array([[[rx, ry, s1, s2, th, 1.0]]]), clip_pk=False)[0, 0]
            tnorm2 = float(np.sum(tmpl * tmpl)) + 1e-8
            amp = float(np.sum(clean * tmpl) / tnorm2)
            pred_p[i, j, 0] = rx
            pred_p[i, j, 1] = ry
            pred_p[i, j, 5] = float(np.clip(max(amp, 0.01), 0.01, 0.30))
            snr = amp * math.sqrt(tnorm2) / noise_std
            ratio = amp / max(pk, 1e-4)
            shift = math.hypot(rx - x0, ry - y0)
            z = 0.40 * (snr - 5.0) + 4.0 * (ratio - 0.58) - 0.35 * shift
            probs[i, j] = 1.0 / (1.0 + math.exp(-float(np.clip(z, -20.0, 20.0))))

    xn = (XG.ravel() - 31.5) / 32.0
    yn = (YG.ravel() - 31.5) / 32.0
    sc = math.sqrt(8.0)
    base_k = np.stack([xn, yn, xn*xn, yn*yn, xn*yn, np.zeros_like(xn), np.zeros_like(xn), np.zeros_like(xn)], -1)
    keys = np.broadcast_to((base_k * sc)[None].astype(np.float32), (B, 4096, 8)).copy()
    queries = np.zeros((B, 4, 8), dtype=np.float32)

    x0, y0 = pred_p[..., 0], pred_p[..., 1]
    s1, s2 = np.clip(pred_p[..., 2], 0.6, 8.0), np.clip(pred_p[..., 3], 0.5, 8.0)
    th = pred_p[..., 4]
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

    comp = render_components(pred_p)
    mass = np.clip(comp.sum(axis=(2, 3)), 0.0, 29.9).astype(np.float32)

    p_clip = np.clip(probs, 1e-4, 1.0 - 1e-4)
    words = np.zeros((B, 4, 8), dtype=np.float32)
    visual = np.zeros((B, 5, 8), dtype=np.float32)
    for j in range(4):
        words[:, j, j] = 1.0
        visual[:, :4, j] = -2.0
        visual[:, j, j] = 2.0
        visual[:, 4, j] = 2.0 + 0.1 * np.log((1.0 - p_clip[:, j]) / p_clip[:, j])
    return queries, keys, mass, words, visual
'''

for fname, ext in [("/workspace/alignment.py", align_ext), ("/workspace/encoder.py", enc_ext)]:
    raw = open(fname, "r").read()
    marker = "# === extension ==="
    prefix = raw[:raw.index(marker) + len(marker)]
    with open(fname, "w") as fh:
        fh.write(prefix + "\n" + ext.lstrip())
PY
