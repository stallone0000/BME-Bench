"""Spatially regularized inverse of a multi-contrast partial-volume acquisition."""

import numpy as np
import torch
from scipy.ndimage import (
    binary_fill_holes,
    distance_transform_edt,
    gaussian_filter,
    label,
    maximum_filter,
    minimum_filter,
    uniform_filter,
)
from scipy.special import expit, softmax
from threadpoolctl import ThreadpoolController


def smooth(x, width):
    return gaussian_filter(x, (0, width, width, width), truncate=3)


def anatomical(d, std, sig, context, local):
    # Identify coherent abnormal signal irrespective of contrast polarity.
    # The support includes every sufficiently large component and enclosed
    # low-contrast gaps. Its shape is inferred independently in each exam.
    coarse = smooth(d, 0.85)
    edema = sig[2, :, None, None, None]
    uncertainty = np.hypot(0.34 * std, 0.008)
    saliency = np.sqrt(((coarse / uncertainty) ** 2).sum(0))
    strength = np.sqrt(((edema / uncertainty) ** 2).sum(0))
    # Account for a dim core and signal cancellation at fluid interfaces.
    fluid_suppressed = len(d) == 1 and sig[4, 0] < 0 < sig[2, 0]
    fraction = 0.24 if fluid_suppressed else 0.4
    activity = expit(1.8 * (saliency - np.maximum(2.6, fraction * strength)))
    cc, _ = label(uniform_filter(activity, 3) > 0.44)
    sizes = np.bincount(cc.ravel())
    sizes[0] = 0
    support = binary_fill_holes(sizes[cc] >= 24)
    if fluid_suppressed:
        support |= minimum_filter(maximum_filter(support, 5), 5, mode="constant")
    density = gaussian_filter(support.astype("f"), 1.25)
    # Tissue interfaces are ambiguous after partial volume. Core evidence
    # comes from departures from edema within the abnormal neighborhood.
    departure = np.sqrt((((coarse - edema) / uncertainty) ** 2).sum(0))
    seeds = expit(1.6 * (departure - 2.0)) * density**3
    nearby = gaussian_filter(seeds, 1.4)
    inner = density**2
    weights = np.stack(
        [
            (1 - density) ** 2 + 0.002,
            inner * (0.04 + nearby),
            density * (1.1 - nearby),
            inner * (0.06 + nearby),
            0.3 * density * (0.1 + nearby),
        ]
    )
    logp = np.log(0.0001 + weights)
    logp += 0.35 * np.log(0.03 + context) + 0.10 * np.log(0.03 + local)
    logp[0] += 1.4 * (1 - density) + 0.06
    if len(d) == 1 and sig[3, 0] > 0 > sig[2, 0]:
        # The bright enhancing contrast can cancel the dark surrounding
        # signal. Account for uncertainty in edema amplitude and be more
        # conservative for large diffuse abnormalities with long borders.
        bulk = coarse[0][(density > 0.7) & (coarse[0] < 0)]
        if bulk.size:
            dark = np.median(bulk) / sig[2, 0]
            adjustment = np.clip(2 * (dark - 1), -0.6, 0.4)
            adjustment += np.clip((support.sum() - 3000) / 3000, -0.45, 0.45)
            logp[0] += np.clip(adjustment, -0.32, 0.35) - 0.16
    # Low-contrast borders require more evidence in isolated islands.
    if len(d) == 1 and sig[2, 0] < 0:
        filling = gaussian_filter(support.astype("f"), 2.2, mode="constant")
        logp[0] += 4 * np.maximum(0.32 - filling, 0)
    # If edema and enhancement are poorly separated, use the adjacency
    # of strong nonenhancing signal as a cue to weak, patchy enhancement.
    # Compare against edema locally rather than assuming a lesion center.
    if len(d) == 1 and sig[2, 0] < sig[3, 0] < 0:
        nec = (coarse[0] < (sig[1, 0] + sig[2, 0]) * 0.5) & support
        proximity = np.exp(-0.085 * distance_transform_edt(~nec) ** 2).astype("f")
        contrast = (coarse[0] - edema[0]) / (sig[3, 0] - sig[2, 0])
        et = expit(6 * (contrast - 0.32))
        logp[3] += (1.8 * et + 2.25 * proximity - 0.8) * density
        logp[0] -= 2 * proximity * density
    # With a large edema signal, mixed border voxels can look like
    # enhancing or necrotic tissue. Prefer a simple edema to normal
    # interface unless there is support for another compartment.
    if fluid_suppressed:
        logp[[1, 3]] -= 5 * (1 - density)
        logp[0] += 1.8 * (1 - density)
        logp[3] += 0.4 * density
        logp[1] += 0.25 * density
    active = maximum_filter(support, 5)
    return logp, active


@ThreadpoolController().wrap(limits=1, user_api="blas")
def estimate(delta, sd, present, signature, psf, local, context):
    use = present.numpy()
    d = delta.numpy()[use]
    std = sd.numpy()[use]
    sig = signature.numpy()[:, use]
    prior, active = anatomical(d, std, sig, context.numpy(), local.numpy())
    # Restrict the inverse to tissue in or close to the detected abnormality.
    if not active.any():
        active[:] = True
    roi = (slice(None),) + tuple(slice(a.min(), a.max() + 1) for a in np.where(active))
    y, u, prior = d[roi], std[roi], prior[roi]
    s = sig[:, :, None, None, None]
    w = 1 / (u**2 + 0.019**2)
    start = -0.5 * (((smooth(y, 0.5) - s) ** 2) * w).sum(1)
    prob = softmax(0.48 * start + prior, axis=0)
    # Minimize the expected data cost, including the diagonal variance
    # correction from the categorical tissue uncertainty at each voxel.
    import ctypes as ct

    solver = ct.CDLL("/workspace/sweep.so").sweep
    solver.argtypes = [ct.c_int] * 5 + [ct.c_void_p] * 7
    solver.restype = None

    def pad(v):
        return np.ascontiguousarray(
            np.pad(v, ((0, 0), (3, 3), (3, 3), (3, 3)), mode="edge"), dtype="f"
        )

    def predict(p):
        return (sig.T @ p.reshape(5, -1)).reshape(y.shape)

    impulse = np.zeros((17,) * 3, dtype="f")
    impulse[8, 8, 8] = 1
    kernel = gaussian_filter(gaussian_filter(impulse, psf), psf)[
        5:12, 5:12, 5:12
    ].copy()
    usable = active[roi[1:]]
    prob[:, ~usable] = 0
    prob[0, ~usable] = 1
    field = pad(smooth(y - smooth(predict(prob), psf), psf))
    padded = pad(prob)
    indices = np.flatnonzero(np.pad(usable, 3)).astype(np.int32)
    prec = 1 / (np.mean(u * u, axis=(1, 2, 3)) + 0.012**2)
    buffers = [
        indices,
        padded,
        pad(prior * 0.8),
        sig.copy(),
        prec.copy(),
        field,
        kernel,
    ]
    assert all(a.flags.c_contiguous and a.itemsize == 4 for a in buffers)
    solver(*padded.shape[1:], len(y), len(indices), *[a.ctypes.data for a in buffers])
    prob = padded[:, 3:-3, 3:-3, 3:-3]
    norm = np.linalg.norm(sig, 2) ** 2
    shape = prob.shape
    # Fit blurred tissue fractions to reliable observed residuals.
    hard = softmax(np.log(0.0001 + prob) * 2.1, axis=0)
    q = smooth(0.75 * prob + 0.25 * hard, psf)
    f = q.copy()
    step = 1 / (norm * w.max(0) + 240)
    for _ in range(3):
        r = w * (y - predict(f))
        f += step * ((sig @ r.reshape(len(y), -1)).reshape(shape) + 240 * (q - f))
        shift = (np.sort(f, axis=0)[::-1].cumsum(0) - 1) / np.arange(1, 6, dtype="f")[
            :, None, None, None
        ]
        f = np.maximum(f - shift.max(0), 0)

    def fill(v):
        p = torch.zeros_like(local)
        p[0] = 1.0
        p[roi] = torch.from_numpy(v).float().clamp(0, 1)
        return p

    # In low-contrast acquisitions the cost of extending a lesion into
    # normal tissue is high. Apply an asymmetric decision cost to the
    # sharp readout only, preserving partial volume in synthesis.
    if len(d) == 1 and sig[2, 0] < 0:
        prob[0] *= 2.25 if sig[3, 0] < 0 else 1.32
        prob /= prob.sum(0)
    return fill(f), fill(prob)
