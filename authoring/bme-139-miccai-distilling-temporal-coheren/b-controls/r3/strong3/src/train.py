import numpy as np
import torch
from scipy.ndimage import gaussian_filter, gaussian_filter1d
from scipy.special import expit
from .utils.util import warp_image_with_flow, warp_feature_with_flow


def _pull(stack, flow):
    """Pull frame k onto frame k+1 with the supplied tensor sampler."""
    t = torch.from_numpy(np.ascontiguousarray(stack, dtype=np.float32))
    return warp_image_with_flow(t, torch.from_numpy(np.ascontiguousarray(flow, dtype=np.float32))).numpy()


def _inverse(flow):
    """Fixed-point inverse: displacement indexed on frame k sampling frame k+1."""
    inv = -flow.copy()
    for _ in range(6):
        inv = -_pull(flow, inv)
    return inv


def _sector_observations(images, z, feats, lo, hi, nsec=24, step=0.25):
    """Level-set profiles per frame and angular sector; innermost strong echo per profile.

    Returns observed logit level of the capsule echo and the mean feature vector on
    that level set, one row per (frame, sector).
    """
    T, H, W = images.shape
    y, x = np.indices((H, W), dtype=np.float64)
    sm = gaussian_filter(images.astype(np.float64), (0, 0.7, 0.7))
    zs = gaussian_filter(z, (0, 1.0, 1.0))
    edges = np.arange(lo, hi + step, step)
    centers = 0.5 * (edges[1:] + edges[:-1])
    obs, rows, wts = [], [], []
    for t in range(T):
        inside = zs[t] > 0
        if inside.sum() < 20:
            continue
        cy, cx = y[inside].mean(), x[inside].mean()
        ang = np.arctan2(y - cy, x - cx)
        sec = ((ang + np.pi) / (2 * np.pi) * nsec).astype(int) % nsec
        lev = np.digitize(zs[t], edges) - 1
        ok = (lev >= 0) & (lev < len(centers))
        for s in range(nsec):
            m = ok & (sec == s)
            if m.sum() < 30:
                continue
            cnt = np.bincount(lev[m], minlength=len(centers)).astype(float)
            tot = np.bincount(lev[m], sm[t][m], minlength=len(centers))
            if (cnt == 0).mean() > 0.2:
                continue
            good = cnt > 0
            raw = np.interp(centers, centers[good], tot[good] / cnt[good])
            prof = gaussian_filter1d(raw, 1.0)[::-1]  # inside -> outside
            lv = centers[::-1]
            rng = np.ptp(prof) + 1e-9
            peak = np.zeros(len(prof), bool)
            peak[1:-1] = (prof[1:-1] >= prof[:-2]) & (prof[1:-1] >= prof[2:])
            strong = peak & (prof - prof.min() > 0.5 * rng)
            i = int(np.argmax(strong)) if strong.any() else int(np.argmax(prof))
            i = min(max(i, 1), len(prof) - 2)
            p0, p1, p2 = prof[i - 1:i + 2]
            den = p0 - 2 * p1 + p2
            off = np.clip(0.5 * (p0 - p2) / den, -1, 1) if abs(den) > 1e-12 else 0.0
            d = lv[i] + off * (lv[1] - lv[0])
            band = m & (np.abs(zs[t] - d) < 0.6)
            if band.sum() < 5:
                continue
            obs.append(d)
            rows.append(feats[t][:, band].mean(1))
            wts.append((p1 - np.median(prof)) / rng)
    return np.array(obs), np.array(rows), np.clip(np.array(wts), 0.05, None)


def _fit(images, z, feats, lo, hi):
    d, A, base = _sector_observations(images, z, feats, lo, hi)
    w = np.zeros(feats.shape[1])
    for _ in range(10):
        r = d - A @ w
        s = 1.4826 * np.median(np.abs(r - np.median(r))) + 0.05
        rw = base / (1 + (r / (2 * s)) ** 2)
        AT = A.T * rw
        w = np.linalg.solve(AT @ A + 0.3 * np.eye(A.shape[1]), AT @ d)
    return w


def repair(images, teacher, restored, features, flow):
    """Return corrected soft supervision for the calibration sequence."""
    images = np.asarray(images, dtype=np.float64)
    feats = np.asarray(features, dtype=np.float64)
    z0 = 0.5 * (np.asarray(teacher, np.float64) + np.asarray(restored, np.float64))
    w = _fit(images, z0, feats, -6.0, 6.0)
    corr = z0 - np.einsum('tchw,c->thw', feats, w)
    for lo, hi in ((-3.0, 3.0), (-2.0, 2.0)):
        w = w + _fit(images, corr, feats, lo, hi)
        corr = z0 - np.einsum('tchw,c->thw', feats, w)
    corr32 = corr.astype(np.float32)
    flow = np.asarray(flow, np.float32)
    inv = _inverse(flow)
    T = len(corr32)
    a = 0.45
    fwd = corr32.copy()
    for k in range(T - 1):
        fwd[k + 1] = a * corr32[k + 1] + (1 - a) * _pull(fwd[k][None, None], flow[k:k + 1])[0, 0]
    bwd = corr32.copy()
    for k in reversed(range(T - 1)):
        bwd[k] = a * corr32[k] + (1 - a) * _pull(bwd[k + 1][None, None], inv[k:k + 1])[0, 0]
    smooth = (fwd + bwd - a * corr32) / (2 - a)
    return expit(smooth).astype(np.float32)
