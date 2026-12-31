# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright (C) 2026 the upstream authors.
# Modified 2026-12-31 for in-memory branch scoring and inverse calibration.
from __future__ import annotations

from typing import Iterable

import numpy as np

def branch_ids_present(branch_idx: np.ndarray) -> list[int]:
    """Sorted unique branch ids actually present in this sweep's
    fiber set. The Compare panel uses this to populate the target-
    branch picker so the user can only pick branches that exist
    in the loaded result(s)."""
    arr = np.asarray(branch_idx, dtype=np.int64)
    if arr.size == 0:
        return []
    return sorted({int(b) for b in np.unique(arr)})


def compute_branch_recruitment(
    activated: np.ndarray,         # (n_fibers, n_amps) bool
    branch_idx: np.ndarray,        # (n_fibers,) int
    branch_ids: Iterable[int] | None = None,
) -> dict[int, np.ndarray]:
    """Per-branch fraction-activated curves. Returns a dict
    {branch_id: (n_amps,) float in [0, 1]}.

    When `branch_ids` is None, every unique branch in
    `branch_idx` gets its own curve. Pass an explicit subset to
    pin the iteration order or to skip branches with no fibers.

    Recruitment-mode sweep results only. `activated` is the
    `SweepResult.activated` array; values must be boolean.
    """
    act = np.asarray(activated, dtype=np.bool_)
    bidx = np.asarray(branch_idx, dtype=np.int64)
    if act.ndim != 2:
        raise ValueError(
            f"activated must be 2D (n_fibers, n_amps), "
            f"got shape {act.shape}"
        )
    if act.shape[0] != bidx.shape[0]:
        raise ValueError(
            f"activated n_fibers ({act.shape[0]}) does not match "
            f"branch_idx length ({bidx.shape[0]})"
        )
    ids = (
        list(branch_ids) if branch_ids is not None
        else branch_ids_present(bidx)
    )
    out: dict[int, np.ndarray] = {}
    for b in ids:
        mask = bidx == int(b)
        if not mask.any():
            out[int(b)] = np.zeros(act.shape[1], dtype=np.float64)
            continue
        out[int(b)] = (
            act[mask].mean(axis=0).astype(np.float64)
        )
    return out


def _coalesce_offtarget_recruitment(
    per_branch: dict[int, np.ndarray],
    target_branch: int,
    offtarget_branches: Iterable[int] | None,
    bidx: np.ndarray | None = None,
    activated: np.ndarray | None = None,
) -> np.ndarray:
    """Compute the off-target recruitment curve as the fraction
    activated across the UNION of off-target branches' fibers
    (not the mean of per-branch fractions — that's wrong when
    branches differ in fiber count).

    When `bidx` + `activated` are provided, compute from the raw
    arrays (correct weighting). Otherwise fall back to averaging
    the per-branch fractions (approximation, used when only the
    pre-aggregated dict is available).
    """
    if target_branch not in per_branch:
        # Target absent → no meaningful SI; return zeros.
        if not per_branch:
            return np.zeros(0, dtype=np.float64)
        return np.zeros_like(
            next(iter(per_branch.values())),
        )
    if offtarget_branches is None:
        off_ids = [
            b for b in per_branch if b != target_branch
        ]
    else:
        off_ids = [
            int(b) for b in offtarget_branches
            if int(b) in per_branch and int(b) != target_branch
        ]
    if not off_ids:
        return np.zeros_like(per_branch[target_branch])
    if bidx is not None and activated is not None:
        act = np.asarray(activated, dtype=np.bool_)
        bi = np.asarray(bidx, dtype=np.int64)
        mask = np.isin(bi, off_ids)
        if not mask.any():
            return np.zeros_like(per_branch[target_branch])
        return act[mask].mean(axis=0).astype(np.float64)
    # Fallback: per-branch-fraction mean (unweighted).
    stacks = np.stack([per_branch[b] for b in off_ids], axis=0)
    return stacks.mean(axis=0).astype(np.float64)


def compute_veraart_si(
    activated: np.ndarray,         # (n_fibers, n_amps) bool
    branch_idx: np.ndarray,        # (n_fibers,) int
    target_branch: int,
    offtarget_branches: Iterable[int] | None = None,
) -> np.ndarray:
    """Veraart selectivity index per amplitude:
        SI = (R_target − R_offtarget) / (R_target + R_offtarget)

    Returns a (n_amps,) array in [−1, +1]. When the denominator
    is zero at some amplitude (no fibers from either group
    activated yet) the SI at that amplitude is 0 — neutral, not
    NaN, so it plots cleanly against amplitude. Higher = better
    target selectivity.
    """
    per_branch = compute_branch_recruitment(
        activated, branch_idx,
        branch_ids=branch_ids_present(branch_idx),
    )
    if target_branch not in per_branch:
        n_amps = (
            int(per_branch[next(iter(per_branch))].shape[0])
            if per_branch else 0
        )
        return np.zeros(n_amps, dtype=np.float64)
    R_t = per_branch[int(target_branch)]
    R_o = _coalesce_offtarget_recruitment(
        per_branch, int(target_branch), offtarget_branches,
        bidx=branch_idx, activated=activated,
    )
    denom = R_t + R_o
    si = np.zeros_like(R_t)
    nz = denom > 0
    si[nz] = (R_t[nz] - R_o[nz]) / denom[nz]
    return si


def thresholds(peak, width, rho, tau):
    return rho[None, :, None] * (1 + tau[None, :, None]/width[:, None, :]) / peak


def summarize(th, branch, amplitudes):
    activated = (th[..., None] <= amplitudes).transpose(1,0,2,3).reshape(len(branch), -1)
    curves = compute_branch_recruitment(activated, branch)
    return activated, np.stack([curves[0], curves[1]]), compute_veraart_si(activated, branch, 1)


def excitability(peak, study, state):
    """Estimate shared rheobases and chronaxies with the calibrated drives."""
    from inverse import ThresholdFit

    fit = ThresholdFit(study, peak=peak)
    rho, tau = fit.fit(initial=state)
    observed = fit.valid.any(axis=(0, 1))
    if observed.any() and not observed.all():
        log_diameter = np.log(study["diameter"])
        center = log_diameter[observed].mean()
        distance = log_diameter - center
        spread = distance[observed] @ distance[observed]
        for values, bounds in ((rho, (0.5, 180)), (tau, (15, 1200))):
            log_values = np.log(values[observed])
            slope = distance[observed] @ log_values / (spread + 0.1)
            estimate = np.exp(log_values.mean() + slope * distance[~observed])
            values[~observed] = np.clip(estimate, *bounds)
    return rho, tau
