"""Deterministic Level-1 (per-beamlet) and Level-2 (composed IMPT plan) metrics."""

from __future__ import annotations

import math
from typing import Dict, Iterable, List, Optional, Sequence

import numpy as np
import SimpleITK as sitk

__all__ = [
    "masked_beam_mae",
    "compute_idd_curve",
    "idd_curve_distance",
    "beam_direction",
    "coherent_bias_moments",
    "total_variation_3d",
    "aggregate_plan",
    "aggregate_cohort",
    "evaluate_impt_plan",
]


def masked_beam_mae(pred_beam: np.ndarray, gt_beam: np.ndarray) -> float:
    """Masked MAE for one beamlet as a fraction of ground-truth peak dose.

    Evaluated on all voxels where ``gt_beam >= 0.1 * max(gt_beam)``.
    Returns ``nan`` for an empty ground-truth beam.
    """
    beam_max = float(np.max(gt_beam))
    if beam_max <= 0.0:
        return float("nan")

    mask = gt_beam >= 0.1 * beam_max
    if not mask.any():
        return float("nan")

    return float(np.mean(np.abs(pred_beam[mask] - gt_beam[mask])) / beam_max)


def compute_idd_curve(
    dose_3d: np.ndarray, direction: np.ndarray, spacing: Sequence[float]
) -> np.ndarray:
    """Integrated depth-dose curve along transverse unit vector ``direction``.

    ``spacing`` is ordered ``(x, y, z)`` while ``dose_3d`` is ordered ``(z, y, x)``.
    """
    if abs(float(direction[2])) > 1e-9:
        raise ValueError("beam leaves the transverse plane; z cannot be summed")

    plane = dose_3d.sum(axis=0, dtype=np.float64)
    ny, nx = plane.shape
    sx, sy = float(spacing[0]), float(spacing[1])
    plane_centre = ((nx - 1) * sx / 2.0, (ny - 1) * sy / 2.0)

    step = max(sx, sy)
    n = int(math.ceil(math.hypot(nx * sx, ny * sy) / step)) + 1
    out_origin = (-(n - 1) * step / 2.0,) * 2

    source = sitk.GetImageFromArray(plane)
    source.SetSpacing((sx, sy))

    to_beam = sitk.Euler2DTransform()
    to_beam.SetCenter((0.0, 0.0))
    to_beam.SetAngle(math.atan2(float(direction[1]), float(direction[0])))
    to_beam.SetTranslation(plane_centre)
    aligned = sitk.Resample(
        source,
        (n, n),
        to_beam,
        sitk.sitkLinear,
        out_origin,
        (step, step),
        (1.0, 0.0, 0.0, 1.0),
        0.0,
        sitk.sitkFloat64,
    )
    return sitk.GetArrayFromImage(aligned).sum(axis=0)


def idd_curve_distance(
    pred_beam: np.ndarray,
    gt_beam: np.ndarray,
    direction: np.ndarray,
    spacing: Sequence[float],
) -> float:
    """Normalised RMS distance between predicted and ground-truth IDD curves."""
    idd_pred = compute_idd_curve(pred_beam, direction, spacing)
    idd_gt = compute_idd_curve(gt_beam, direction, spacing)

    idd_max = float(np.max(idd_gt))
    if idd_max <= 0.0:
        return float("nan")

    return float(np.sqrt(np.mean((idd_pred / idd_max - idd_gt / idd_max) ** 2)))


def beam_direction(
    ray_source: Sequence[float], ray_target: Sequence[float]
) -> np.ndarray:
    """Unit propagation vector from ``ray_source`` to ``ray_target``."""
    v = np.asarray(ray_target, dtype=np.float64) - np.asarray(ray_source, dtype=np.float64)
    return v / np.linalg.norm(v)


def coherent_bias_moments(
    pred_beam: np.ndarray,
    gt_beam: np.ndarray,
    orders: tuple[int, ...] = (1, 2, 3),
) -> float:
    """Euclidean norm of signed dose-weighted residual moments ``m_k = sum(r * t^k) / sum(t^k)``.

    Both ``pred_beam`` and ``gt_beam`` are normalized by ``max(gt_beam)`` so the
    statistic is dimensionless and directly quantifies coherent plan-composition bias.
    """
    gt = np.asarray(gt_beam, dtype=np.float64)
    pred = np.asarray(pred_beam, dtype=np.float64)
    peak = float(np.max(gt))
    if peak <= 0.0:
        return float("nan")
    rel = gt / peak
    res = (pred - gt) / peak
    acc = 0.0
    for k in orders:
        w = rel ** k
        denom = float(np.sum(w))
        if denom > 0.0:
            mk = float(np.sum(res * w)) / denom
            acc += mk * mk
    return float(math.sqrt(acc))


def total_variation_3d(arr: np.ndarray) -> float:
    """Anisotropic 3D L1 total variation over a beamlet cuboid."""
    a = np.asarray(arr, dtype=np.float64)
    return float(
        np.abs(a[1:, :, :] - a[:-1, :, :]).sum()
        + np.abs(a[:, 1:, :] - a[:, :-1, :]).sum()
        + np.abs(a[:, :, 1:] - a[:, :, :-1]).sum()
    )


def aggregate_plan(
    maes: Iterable[float], idd_dists: Iterable[float]
) -> Dict[str, float]:
    """Per-plan aggregation via ``nanmean`` / ``nanstd``."""
    maes_l = list(maes)
    idd_l = list(idd_dists)
    return {
        "beam_mae_mean": float(np.nanmean(maes_l)),
        "beam_mae_std": float(np.nanstd(maes_l)),
        "idd_distance_mean": float(np.nanmean(idd_l)),
        "idd_distance_std": float(np.nanstd(idd_l)),
        "num_beams": len(maes_l),
    }


def aggregate_cohort(
    case_results: List[Dict],
) -> Dict[str, Optional[Dict[str, float]]]:
    """Unweighted cohort mean over plans of each plan's beam mean."""
    out: Dict[str, Optional[Dict[str, float]]] = {}
    for metric, name in (("beam_mae_mean", "beam_mae"), ("idd_distance_mean", "idd_distance")):
        values = [
            r[metric]
            for r in case_results
            if metric in r
            and r[metric] is not None
            and not (isinstance(r[metric], float) and np.isnan(r[metric]))
        ]
        out[name] = (
            {
                "mean": float(np.mean(values)),
                "std": float(np.std(values)),
                "min": float(np.min(values)),
                "max": float(np.max(values)),
                "n_cases": len(values),
            }
            if values
            else None
        )
    return out


def evaluate_impt_plan(
    weights: np.ndarray,
    scenario_doses: list[np.ndarray],
    structures: dict,
    body_mask: np.ndarray,
    beamlets: list[dict],
    clinical_spec: dict,
) -> dict:
    """Evaluate a composed IMPT plan across all robustness scenarios.

    Quantiles use standard linear interpolation (``np.quantile(..., method="linear")``):
    - ``D98`` = 2nd percentile (``q = 0.02``) of PTV dose
    - ``D2``  = 98th percentile (``q = 0.98``) of PTV dose
    - ``D1``  = 99th percentile (``q = 0.99``) of serial OAR dose
    """
    w = np.asarray(weights, dtype=np.float64)
    if w.shape != (len(beamlets),):
        raise ValueError(f"Expected weights shape {(len(beamlets),)}, got {w.shape}")
    if not np.all(np.isfinite(w)):
        raise ValueError("Non-finite spot weights detected")

    d_rx = float(clinical_spec["d_rx_gy"])
    w_min = float(clinical_spec["w_min_mu"])
    w_max = float(clinical_spec["w_max_mu"])
    l_max = int(clinical_spec["max_active_layers"])

    ptv = np.asarray(structures["ptv"], dtype=bool)
    body = np.asarray(body_mask, dtype=bool)
    serial_oars = structures.get("serial_oars", [])
    parallel_oars = structures.get("parallel_oars", [])

    wc_d98_ratio = float("inf")
    wc_v95 = float("inf")
    wc_hi = 0.0
    wc_serial_d1_ratio = 0.0
    wc_parallel_v_ratio = 0.0
    wc_parallel_dmean_ratio = 0.0

    for d_vol in scenario_doses:
        d = np.asarray(d_vol, dtype=np.float64)
        dp = d[ptv]
        d98 = float(np.quantile(dp, 0.02, method="linear"))
        d2 = float(np.quantile(dp, 0.98, method="linear"))
        v95 = float(np.mean(dp >= 0.95 * d_rx))
        wc_d98_ratio = min(wc_d98_ratio, d98 / d_rx)
        wc_v95 = min(wc_v95, v95)
        wc_hi = max(wc_hi, (d2 - d98) / d_rx)

        for oar in serial_oars:
            ds = d[np.asarray(oar["mask"], dtype=bool)]
            d1 = float(np.quantile(ds, 0.99, method="linear"))
            wc_serial_d1_ratio = max(wc_serial_d1_ratio, d1 / float(oar["d1_max_gy"]))

        for oar in parallel_oars:
            dv = d[np.asarray(oar["mask"], dtype=bool)]
            v_frac = float(np.mean(dv >= float(oar["v_thr_gy"])))
            dmean = float(np.mean(dv))
            wc_parallel_v_ratio = max(wc_parallel_v_ratio, v_frac / float(oar["v_max_frac"]))
            wc_parallel_dmean_ratio = max(
                wc_parallel_dmean_ratio, dmean / float(oar["dmean_max_gy"])
            )

    # Nominal Paddick Conformity Index at 95% of prescription dose
    d_nom = np.asarray(scenario_doses[0], dtype=np.float64)
    tv = float(np.sum(ptv))
    tv_piv = float(np.sum(d_nom[ptv] >= 0.95 * d_rx))
    piv = float(np.sum(d_nom[body] >= 0.95 * d_rx))
    paddick_ci = (tv_piv * tv_piv) / max(tv * piv, 1e-12)

    active_mask = w > 0.0
    neg_violations = int(np.sum(w < 0.0))
    mu_floor_violations = int(np.sum(active_mask & (w < w_min - 1e-6)))
    mu_cap_violations = int(np.sum(w > w_max + 1e-6))

    active_beams = len({int(bl["beam_idx"]) for bl, a in zip(beamlets, active_mask) if a})
    active_layers = len({int(bl["layer_id"]) for bl, a in zip(beamlets, active_mask) if a})
    active_spots = int(np.sum(active_mask))
    total_mu = float(np.sum(w[active_mask]))

    delivery_time_sec = (
        float(clinical_spec["t_beam_sec"]) * active_beams
        + float(clinical_spec["t_layer_sec"]) * active_layers
        + float(clinical_spec["t_spot_sec"]) * active_spots
        + float(clinical_spec["t_mu_sec"]) * total_mu
    )
    cand_beams = len({int(bl["beam_idx"]) for bl in beamlets})
    t_ref_sec = (
        float(clinical_spec["t_beam_sec"]) * max(cand_beams, 1)
        + float(clinical_spec["t_layer_sec"]) * max(l_max, 1)
        + float(clinical_spec["t_spot_sec"]) * max(len(beamlets), 1)
    )
    delivery_time_ratio = delivery_time_sec / max(t_ref_sec, 1e-9)

    oar_dvh_score = (
        0.45 * wc_serial_d1_ratio
        + 0.40 * wc_parallel_v_ratio
        + 0.15 * wc_parallel_dmean_ratio
    )

    return {
        "wc_ptv_d98_ratio": float(wc_d98_ratio),
        "wc_ptv_v95": float(wc_v95),
        "wc_ptv_hi": float(wc_hi),
        "wc_serial_d1_ratio": float(wc_serial_d1_ratio),
        "wc_parallel_v_ratio": float(wc_parallel_v_ratio),
        "wc_parallel_dmean_ratio": float(wc_parallel_dmean_ratio),
        "oar_dvh_score": float(oar_dvh_score),
        "paddick_ci": float(paddick_ci),
        "delivery_time_sec": float(delivery_time_sec),
        "delivery_time_ratio": float(delivery_time_ratio),
        "active_beams": int(active_beams),
        "active_layers": int(active_layers),
        "layer_cap_violation": int(active_layers > l_max),
        "active_spots": int(active_spots),
        "total_mu": float(total_mu),
        "mu_floor_violations": int(mu_floor_violations + neg_violations + mu_cap_violations),
    }
