"""Diagnostic calculation and cardinality-constrained panel selection."""

import ctypes
from pathlib import Path

import numpy as np


def _load_kernels():
    from numpy.ctypeslib import ndpointer

    kernel = ctypes.CDLL(str(Path(__file__).with_name("_depth_audit.so")))
    integer = ctypes.c_int
    f64 = ndpointer(dtype=np.float64, flags="C_CONTIGUOUS")
    i32 = ndpointer(dtype=np.int32, flags="C_CONTIGUOUS")
    kernel.audit_distances.argtypes = [
        ctypes.c_void_p, integer, integer, integer, i32, i32,
    ]
    kernel.audit_distances.restype = None
    kernel.audit_select.argtypes = [
        f64, f64, integer, integer, integer, i32, integer, i32,
    ]
    kernel.audit_select.restype = None
    return kernel


def _diagnostics(gapped, confidence, h, kernel):
    n = (len(gapped) - 1) // h
    calls = np.ascontiguousarray(gapped, dtype="S1")
    distances = np.empty((2, n, h), dtype=np.int32)
    lengths = np.empty((n, h), dtype=np.int32)
    kernel.audit_distances(
        calls.ctypes.data, n, h, calls.shape[1], distances, lengths,
    )
    error, change = distances

    q = 1 - confidence[:-1].reshape(n, h, -1)
    u = np.log1p(q.sum(axis=2))
    v = np.log1p((q * q).sum(axis=2))
    scale = np.maximum(u.std(axis=0), 0.05)
    weight = 1 / (1 + np.exp((u - u.mean(axis=0)) / scale))

    z = np.empty((n, 4, h, 2))
    z[:, 0, :, 0] = weight * np.log1p(error)
    z[:, 0, :, 1] = weight * (error == 0)
    z[:, 1, :, 0] = weight * np.arcsinh(lengths)
    z[:, 1, :, 1] = weight * np.log1p(np.abs(lengths))
    z[:, 2, :, 0] = weight * np.log1p(change)
    z[:, 2, :, 1] = weight * (change == 0)
    z[:, 3, :, 0] = u
    z[:, 3, :, 1] = v
    return z


def _round_fractional(points, fractional, k, rng):
    fixed = np.flatnonzero(fractional >= 1 - 1e-8)
    choices = np.flatnonzero((fractional > 1e-8) & (fractional < 1 - 1e-8))
    needed = k - len(fixed)
    if needed < 0 or needed > len(choices):
        return [np.argsort(-fractional, kind="stable")[:k]]
    if needed in (0, len(choices)):
        return [np.r_[fixed, choices[:needed]]]

    selected = list(fixed)
    residual = points[fixed].sum(axis=0)
    available = choices.copy()
    while len(selected) < k:
        trial = points[available] + residual
        best = np.argmin(np.einsum("ij,ij->i", trial, trial))
        residual = trial[best]
        selected.append(available[best])
        available = np.delete(available, best)

    # Perturb the fractional priorities to obtain additional integer starts.
    # Keep each start at the required cardinality throughout the search.
    p = fractional[choices]
    priority = np.log(p) - np.log1p(-p)
    draws = priority + rng.gumbel(size=(128, len(choices)))
    indexes = np.argpartition(-draws, needed - 1, axis=1)[:, :needed]
    sums = points[fixed].sum(axis=0) + points[choices[indexes]].sum(axis=1)
    errors = np.einsum("ij,ij->i", sums, sums)
    starts = [selected]
    seen = {tuple(sorted(selected))}
    for row in np.argsort(errors, kind="stable"):
        candidate = np.r_[fixed, choices[indexes[row]]]
        key = tuple(sorted(candidate))
        if key not in seen:
            seen.add(key)
            starts.append(candidate)
            if len(starts) == 3:
                break
    return starts


def _select(z, k, kernel):
    import math

    n, _, h, _ = z.shape
    if np.all(z == z[0]):
        return np.arange(k, dtype=np.int32)

    # A subset and its complement have opposite centered sums.
    size = min(k, n - k)
    targets = np.array([0.01155, 0.01195, 0.01315, 0.01105])
    scale = np.maximum(z.std(axis=0), 0.15)
    points = (z - z.mean(axis=0)) / scale
    points /= targets[:, None, None] * (k * np.sqrt(2 * h))
    points = np.ascontiguousarray(points.reshape(n, -1))
    projected = points
    seeds = np.empty((0, size), dtype=np.int32)
    if math.comb(n, size) > 3_000_000:
        from scipy import linalg, optimize
        from threadpoolctl import threadpool_limits

        # Orthogonal coordinates give inexpensive lower bounds for swap search.
        # Linear programs provide diverse starts near the population moments.
        with threadpool_limits(limits=2, user_api="blas"):
            u, s, _ = linalg.svd(points, full_matrices=False)
        projected = np.zeros_like(points)
        projected[:, :len(s)] = u * s
        rank = np.count_nonzero(s > s[0] * 1e-9)
        rng = np.random.default_rng(1729)
        starts = []
        for dims in (rank, min(rank, 24), min(rank, 12), rank,
                     min(rank, 32), min(rank, 18)):
            a = np.vstack((np.ones(n), u[:, :dims].T))
            b = a.sum(axis=1) * (size / n)
            fit = optimize.linprog(
                rng.standard_normal(n), A_eq=a, b_eq=b,
                bounds=(0, 1), method="highs-ds",
            )
            if fit.success:
                starts.extend(_round_fractional(points, fit.x, size, rng))
        seeds = np.asarray(starts, dtype=np.int32).reshape(-1, size)

    result = np.empty(size, dtype=np.int32)
    kernel.audit_select(
        points, projected, n, size, points.shape[1], seeds, len(seeds), result,
    )
    if size != k:
        keep = np.ones(n, dtype=bool)
        keep[result] = False
        return np.flatnonzero(keep)
    return result


def compress(gapped, confidence, depths, k):
    kernel = _load_kernels()
    z = _diagnostics(gapped, confidence, len(depths), kernel)
    return z, _select(z, k, kernel)
