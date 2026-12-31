# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright (C) 2026 the upstream authors.
# Modified 2026-12-31 for in-memory field banks and inverse calibration.
import numpy as np
from scipy.ndimage import gaussian_filter1d

def _taper(s_um, frac=0.2):
    """Cosine taper to 0 over the outer `frac` of the fiber at each end. Driving
    the extracellular field (and its gradient) to zero at the sealed terminals
    removes the virtual-electrode 'end excitation' that otherwise produces
    spuriously low thresholds for long pulses. The contact sits mid-fiber, so the
    central activation region is untouched."""
    s = np.asarray(s_um, float); s = s - s.min(); L = s.max()
    if L <= 0:
        return np.ones_like(s)
    a = max(frac * L, 1e-9); w = np.ones_like(s)
    lo = s < a; hi = s > (L - a)
    w[lo] = 0.5 * (1 - np.cos(np.pi * s[lo] / a))
    w[hi] = 0.5 * (1 - np.cos(np.pi * (L - s[hi]) / a))
    return w


def load_af(paths_flat, path_lengths, Ve_mat):
    """Four banks packed in the column dimension. Coordinates in mm."""
    Ve = np.asarray(Ve_mat, float)
    flat = np.asarray(paths_flat, float)
    lens = np.asarray(path_lengths, int)
    off = np.concatenate([[0], np.cumsum(lens)]).astype(int)
    AF = np.zeros_like(Ve)
    starts = [0]
    keep = []
    for i in range(len(lens)):
        sl = slice(off[i], off[i + 1])
        p = flat[sl]
        s = np.concatenate([[0], np.cumsum(np.linalg.norm(np.diff(p, axis=0), axis=1))])
        ve = gaussian_filter1d(Ve[sl] * _taper(s * 1000)[:, None],
                               1.2, axis=0, mode="nearest")
        d1 = np.gradient(ve, s, axis=0)
        AF[sl] = np.gradient(d1, s, axis=0)
        valid = (s >= .2*s[-1]) & (s <= .8*s[-1])
        keep.append(valid)
        starts.append(starts[-1] + valid.sum())
    return AF[np.concatenate(keep)].reshape(-1, 4, 20), np.array(starts)


def peak_af(AF, starts, w):
    af = np.abs(AF @ w)
    return np.maximum.reduceat(af, starts, axis=0)


def drives(bank, offsets, mix, gain, patterns):
    result = []
    for m, g, w in zip(mix, gain, patterns):
        AF = np.einsum('b,nbc->nc', m, bank)
        result.append(peak_af(AF, offsets[:-1], g[:, None]*w.T))
    return np.maximum(result, 1e-6)


def calibrate(bank, offsets, study):
    """Estimate each epoch's bank fractions and contact coupling."""
    from inverse import ThresholdFit

    fit = ThresholdFit(study, bank=bank, offsets=offsets)
    state = fit.fit()
    return fit.mix, fit.gain, state
