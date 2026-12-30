"""Independent reference clinical metrics, physical warping, Jacobian, and 6-axis cost scoring."""

from __future__ import annotations

from typing import Any, Dict, List, Sequence, Tuple

import nibabel as nib
import numpy as np
import torch
from monai.metrics import (
    DiceMetric,
    compute_hausdorff_distance,
    compute_surface_dice,
)
from scipy import ndimage


FN_DSC = 0.0
FN_NSD = 0.0
FN_HSD_MM = 260.0
FN_NAVE = 20.0
NSD_TOL_MM = 1.0


def _to_one_hot(mask: np.ndarray, max_label: int) -> torch.Tensor:
    oh = (np.arange(max_label + 1)[:, None, None, None] == mask[None, ...]).astype(np.float32)
    return torch.from_numpy(oh[None, ...])


def independent_case_metrics(
    pred_mask: np.ndarray,
    gt_mask: np.ndarray,
    spacing: Sequence[float],
    label_ids: Sequence[int] = (1, 2, 3),
) -> Dict[int, Dict[str, float]]:
    """Compute exact physical-spacing DSC, NSD@1mm, HSD[mm], NAVE per nonempty GT class."""
    pred = np.asarray(pred_mask, dtype=np.int64)
    gt = np.asarray(gt_mask, dtype=np.int64)
    sp = [float(s) for s in spacing]
    max_lbl = max(int(c) for c in label_ids)

    pred_oh = _to_one_hot(pred, max_lbl)
    gt_oh = _to_one_hot(gt, max_lbl)

    dsc_all = DiceMetric(include_background=False)(pred_oh, gt_oh).numpy()[0]
    nsd_all = compute_surface_dice(
        y_pred=pred_oh,
        y=gt_oh,
        class_thresholds=[NSD_TOL_MM for _ in range(max_lbl)],
        include_background=False,
        spacing=sp,
    ).numpy()[0]
    hsd_all = compute_hausdorff_distance(
        y_pred=pred_oh,
        y=gt_oh,
        include_background=False,
        spacing=sp,
    ).numpy()[0]

    out: Dict[int, Dict[str, float]] = {}
    for c in label_ids:
        c_int = int(c)
        g_cnt = int(np.sum(gt == c_int))
        if g_cnt == 0:
            continue
        p_cnt = int(np.sum(pred == c_int))
        if p_cnt == 0:
            out[c_int] = {
                "dsc": FN_DSC,
                "nsd": FN_NSD,
                "hsd": FN_HSD_MM,
                "nave": FN_NAVE,
            }
        else:
            idx = c_int - 1
            inter = int(np.sum((pred == c_int) & (gt == c_int)))
            dsc_val = (2.0 * float(inter)) / float(p_cnt + g_cnt)
            nsd_val = float(nsd_all[idx])
            hsd_val = float(hsd_all[idx])
            nave_val = abs(float(p_cnt) - float(g_cnt)) / float(g_cnt)
            out[c_int] = {
                "dsc": float(dsc_val),
                "nsd": nsd_val,
                "hsd": hsd_val,
                "nave": float(nave_val),
            }
    return out


def independent_multi_site_ranking(
    site_method_metrics: Dict[str, Dict[str, Dict[str, float]]],
    metrics: Sequence[str] = ("dsc", "nsd", "hsd", "nave"),
    tie_tol: float = 1e-12,
) -> Dict[str, float]:
    """Exact average-rank multi-site multi-metric ranking (1.0 = best)."""
    methods = sorted({m for sd in site_method_metrics.values() for m in sd.keys()})
    if not methods:
        return {}
    higher_better = {"dsc", "nsd"}
    rank_sums = {m: 0.0 for m in methods}
    pair_count = 0

    for site in sorted(site_method_metrics.keys()):
        m_dict = site_method_metrics[site]
        for met in metrics:
            vals = [(m, float(m_dict[m][met])) for m in methods]
            rev = met in higher_better
            vals.sort(key=lambda kv: kv[1], reverse=rev)
            n = len(vals)
            i = 0
            while i < n:
                j = i + 1
                while j < n and abs(vals[j][1] - vals[i][1]) <= tie_tol:
                    j += 1
                # Positions i..j-1 (0-indexed) correspond to 1-based ranks (i+1)..j
                avg_rank = 0.5 * ((i + 1) + j)
                for k in range(i, j):
                    rank_sums[vals[k][0]] += avg_rank
                i = j
            pair_count += 1

    return {m: rank_sums[m] / max(pair_count, 1) for m in methods}


def centered_coords_mm(
    shape: Sequence[int], spacing: Sequence[float]
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Centered continuous coordinates (Z, Y, X) in mm: (i - (shape-1)/2) * spacing."""
    D, H, W = (int(x) for x in shape)
    sz, sy, sx = (float(s) for s in spacing)
    z = (np.arange(D, dtype=np.float64) - 0.5 * (D - 1)) * sz
    y = (np.arange(H, dtype=np.float64) - 0.5 * (H - 1)) * sy
    x = (np.arange(W, dtype=np.float64) - 0.5 * (W - 1)) * sx
    return np.meshgrid(z, y, x, indexing="ij")


def warp_trilinear(
    vol: np.ndarray,
    pull_mm: np.ndarray,
    spacing: Sequence[float],
) -> np.ndarray:
    """W(A, u)[i] = trilinear interpolation of A at i + u[:, i]/spacing, clamped to nearest boundary."""
    arr = np.asarray(vol, dtype=np.float64)
    u = np.asarray(pull_mm, dtype=np.float64)
    D, H, W = arr.shape
    sz, sy, sx = (float(s) for s in spacing)
    iz, iy, ix = np.meshgrid(
        np.arange(D, dtype=np.float64),
        np.arange(H, dtype=np.float64),
        np.arange(W, dtype=np.float64),
        indexing="ij",
    )
    cz = np.clip(iz + u[0] / sz, 0.0, float(D - 1))
    cy = np.clip(iy + u[1] / sy, 0.0, float(H - 1))
    cx = np.clip(ix + u[2] / sx, 0.0, float(W - 1))
    return ndimage.map_coordinates(arr, [cz, cy, cx], order=1, mode="nearest")


def jacobian_det(pull_mm: np.ndarray, spacing: Sequence[float]) -> np.ndarray:
    """J(v) = det(I + [dv_a / dx_b]) using np.gradient(..., edge_order=1)."""
    v = np.asarray(pull_mm, dtype=np.float64)
    sz, sy, sx = (float(s) for s in spacing)
    g0 = np.gradient(v[0], sz, sy, sx, edge_order=1)
    g1 = np.gradient(v[1], sz, sy, sx, edge_order=1)
    g2 = np.gradient(v[2], sz, sy, sx, edge_order=1)

    m00, m01, m02 = 1.0 + g0[0], g0[1], g0[2]
    m10, m11, m12 = g1[0], 1.0 + g1[1], g1[2]
    m20, m21, m22 = g2[0], g2[1], 1.0 + g2[2]

    return (
        m00 * (m11 * m22 - m12 * m21)
        - m01 * (m10 * m22 - m12 * m20)
        + m02 * (m10 * m21 - m11 * m20)
    )


def score_deployment_static_costs(
    participating_records: List[Dict[int, Dict[str, float]]],
    heldout_s2_records: List[Dict[int, Dict[str, float]]],
    heldout_s3_records: List[Dict[int, Dict[str, float]]],
) -> Dict[str, float]:
    """Compute Costs 1 (Overlap) and 2 (Boundary & Volume Safety) per CONTRACT Section 6."""
    w_sum = 0.0
    sums = {"dsc": 0.0, "nsd": 0.0, "hsd": 0.0, "nave": 0.0}

    for rec in participating_records:
        for vals in rec.values():
            w_sum += 1.0
            for k in sums:
                sums[k] += 1.0 * float(vals[k])

    for rec in heldout_s2_records:
        for vals in rec.values():
            w_sum += 0.5
            for k in sums:
                sums[k] += 0.5 * float(vals[k])

    for rec in heldout_s3_records:
        for vals in rec.values():
            w_sum += 0.5
            for k in sums:
                sums[k] += 0.5 * float(vals[k])

    if w_sum <= 0.0:
        return {
            "mean_dsc": 0.0,
            "mean_nsd": 0.0,
            "mean_hsd": FN_HSD_MM,
            "mean_nave": FN_NAVE,
            "overlap": 1.0,
            "boundary_volume_safety": 1.0,
        }

    mean_dsc = sums["dsc"] / w_sum
    mean_nsd = sums["nsd"] / w_sum
    mean_hsd = sums["hsd"] / w_sum
    mean_nave = sums["nave"] / w_sum

    overlap = (2.0 - mean_dsc - mean_nsd) / 2.0
    bv_safety = 0.5 * (mean_hsd / (5.0 + mean_hsd) + mean_nave / (1.0 + mean_nave))
    return {
        "mean_dsc": float(mean_dsc),
        "mean_nsd": float(mean_nsd),
        "mean_hsd": float(mean_hsd),
        "mean_nave": float(mean_nave),
        "overlap": float(overlap),
        "boundary_volume_safety": float(bv_safety),
    }


def score_deployment_respiratory_costs(
    scan_evals: List[Dict[str, Any]],
) -> Dict[str, float]:
    """Aggregate Costs 3-6 across all participating and held-out scans in a deployment."""
    class_occ: Dict[int, List[float]] = {1: [], 2: [], 3: []}
    epe_scans: List[float] = []
    logj_scans: List[float] = []
    ct_scans: List[float] = []

    for se in scan_evals:
        for c in (1, 2, 3):
            if c in se["occupancy_by_class"]:
                class_occ[c].append(float(se["occupancy_by_class"][c]))
        epe_scans.append(float(se["epe_mm"]))
        logj_scans.append(float(se["log_vol_change"]))
        ct_scans.append(float(se["unobserved_ct_hu"]))

    c1 = float(np.mean(class_occ[1])) if class_occ[1] else 1.0
    c2 = float(np.mean(class_occ[2])) if class_occ[2] else 1.0
    c3 = float(np.mean(class_occ[3])) if class_occ[3] else 1.0
    cum_occ = 0.25 * c1 + 0.25 * c2 + 0.50 * c3

    return {
        "cumulative_occupancy": float(cum_occ),
        "cumulative_occupancy_per_class": {"1": c1, "2": c2, "3": c3},
        "pathology_epe_mm": float(np.mean(epe_scans)) if epe_scans else 10.0,
        "log_volume_change": float(np.mean(logj_scans)) if logj_scans else 10.0,
        "unobserved_ct_hu": float(np.mean(ct_scans)) if ct_scans else 1000.0,
    }


def load_nifti_and_check_contract(
    pred_path: str,
    ref_shape: Sequence[int],
    ref_affine: np.ndarray,
) -> Tuple[np.ndarray, List[str]]:
    """Load predicted NIfTI and verify native shape, exact {0,1,2,3} values, and affine match."""
    errors: List[str] = []
    nii = nib.load(pred_path)
    raw = np.asarray(nii.dataobj)
    if tuple(raw.shape) != tuple(ref_shape):
        errors.append(f"Shape mismatch for {pred_path}: got {raw.shape}, expected {tuple(ref_shape)}")
    if not np.all(np.isfinite(raw)):
        errors.append(f"Non-finite values in {pred_path}")
    rounded = np.rint(raw)
    if not np.allclose(raw, rounded, atol=1e-6, rtol=0.0):
        errors.append(f"Non-integer values in {pred_path}")
    arr = rounded.astype(np.int64)
    uniq = set(int(v) for v in np.unique(arr))
    if not uniq.issubset({0, 1, 2, 3}):
        errors.append(f"Out-of-range labels {sorted(uniq)} in {pred_path}")
    aff_diff = float(np.max(np.abs(np.asarray(nii.affine, dtype=np.float64) - np.asarray(ref_affine, dtype=np.float64))))
    if aff_diff > 1e-4:
        errors.append(f"Affine mismatch {aff_diff:.3e} > 1e-4 in {pred_path}")
    return arr, errors
