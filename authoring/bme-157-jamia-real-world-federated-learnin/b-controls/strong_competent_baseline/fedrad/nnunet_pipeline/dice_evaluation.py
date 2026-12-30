"""Fixed clinical 3D radiological segmentation evaluation and exact multi-site ranking."""

from __future__ import annotations

from typing import Any, Dict, List, Optional, Sequence

import nibabel as nib
import numpy as np
import torch
from monai.metrics import (
    DiceMetric,
    compute_average_surface_distance,
    compute_hausdorff_distance,
    compute_surface_dice,
)

FN_PENALTY_DSC = 0.0
FN_PENALTY_NSD = 0.0
FN_PENALTY_HSD_MM = 260.0
FN_PENALTY_NAVE = 20.0
NSD_TOLERANCE_MM = 1.0


def compute_normalized_average_volume_error(y_pred: torch.Tensor, y: torch.Tensor, include_background: bool = False) -> torch.Tensor:
    if include_background:
        vox_pred = torch.sum(y_pred != 0, dim=(0, 2, 3, 4)).float()
        vox_gt = torch.sum(y != 0, dim=(0, 2, 3, 4)).float()
    else:
        vox_pred = torch.sum(y_pred[:, 1:] != 0, dim=(0, 2, 3, 4)).float()
        vox_gt = torch.sum(y[:, 1:] != 0, dim=(0, 2, 3, 4)).float()
    return torch.abs(vox_pred - vox_gt) / torch.clamp(vox_gt, min=1.0)


def compute_metric(
    metric_key: str,
    y_pred: torch.Tensor,
    y: torch.Tensor,
    include_background: bool = False,
    voxel_spacings: Optional[Sequence[float]] = None,
) -> np.ndarray:
    sp = [float(f) for f in voxel_spacings] if voxel_spacings is not None else None
    if metric_key == "mean_dice":
        return DiceMetric(include_background=include_background)(y_pred, y).numpy()[0]
    elif metric_key == "average_surface_distance":
        return compute_average_surface_distance(y_pred=y_pred, y=y, include_background=include_background, spacing=sp).numpy()[0]
    elif metric_key == "hausdorff_distance":
        return compute_hausdorff_distance(y_pred=y_pred, y=y, include_background=include_background, spacing=sp).numpy()[0]
    elif metric_key == "surface_dice":
        return compute_surface_dice(
            y_pred=y_pred,
            y=y,
            class_thresholds=[NSD_TOLERANCE_MM for _ in range(y.shape[1] - 1)],
            include_background=include_background,
            spacing=sp,
        ).numpy()[0]
    elif metric_key == "nave":
        return compute_normalized_average_volume_error(y_pred=y_pred, y=y, include_background=include_background).numpy()
    raise ValueError(f"Unsupported metric_key: {metric_key}")


def evaluate_case_arrays(
    pred_mask: np.ndarray,
    gt_mask: np.ndarray,
    spacing: Sequence[float],
    label_ids: Sequence[int] = (1, 2, 3),
) -> Dict[int, Dict[str, float]]:
    pred = np.asarray(pred_mask, dtype=np.int64)
    gt = np.asarray(gt_mask, dtype=np.int64)
    sp = [float(s) for s in spacing]
    out: Dict[int, Dict[str, float]] = {}
    for c in label_ids:
        g = gt == c
        g_sum = int(g.sum())
        if g_sum == 0:
            continue
        p = pred == c
        p_sum = int(p.sum())
        if p_sum == 0:
            out[int(c)] = {"dsc": FN_PENALTY_DSC, "nsd": FN_PENALTY_NSD, "hsd": FN_PENALTY_HSD_MM, "nave": FN_PENALTY_NAVE}
            continue
        inter = int(np.logical_and(p, g).sum())
        dsc = 2.0 * float(inter) / float(p_sum + g_sum)
        nave = abs(float(p_sum) - float(g_sum)) / float(g_sum)
        p_t = torch.from_numpy(np.stack([1.0 - p.astype(np.float32), p.astype(np.float32)], axis=0)[None])
        g_t = torch.from_numpy(np.stack([1.0 - g.astype(np.float32), g.astype(np.float32)], axis=0)[None])
        nsd = float(compute_metric("surface_dice", p_t, g_t, include_background=False, voxel_spacings=sp)[0])
        hsd = float(compute_metric("hausdorff_distance", p_t, g_t, include_background=False, voxel_spacings=sp)[0])
        out[int(c)] = {
            "dsc": float(dsc),
            "nsd": float(nsd) if np.isfinite(nsd) else 0.0,
            "hsd": float(hsd) if np.isfinite(hsd) else FN_PENALTY_HSD_MM,
            "nave": float(nave),
        }
    return out


def evaluate_cohort_predictions(
    pred_paths: Dict[str, str],
    gt_paths: Dict[str, str],
    label_ids: Sequence[int] = (1, 2, 3),
) -> Dict[str, Any]:
    per_case: Dict[str, Dict[int, Dict[str, float]]] = {}
    all_records: List[Dict[str, float]] = []
    by_class: Dict[int, List[Dict[str, float]]] = {int(c): [] for c in label_ids}
    for cid in sorted(gt_paths.keys()):
        gt_nii = nib.load(gt_paths[cid])
        pred_nii = nib.load(pred_paths[cid])
        gt_arr = np.rint(gt_nii.get_fdata()).astype(np.int64)
        pred_arr = np.rint(pred_nii.get_fdata()).astype(np.int64)
        spacing = tuple(float(z) for z in gt_nii.header.get_zooms()[:3])
        case_res = evaluate_case_arrays(pred_arr, gt_arr, spacing, label_ids=label_ids)
        per_case[cid] = case_res
        for c, vals in case_res.items():
            all_records.append(vals)
            by_class[int(c)].append(vals)

    def _agg(recs: List[Dict[str, float]]) -> Dict[str, float]:
        if not recs:
            return {"dsc": 0.0, "nsd": 0.0, "hsd": FN_PENALTY_HSD_MM, "nave": FN_PENALTY_NAVE, "count": 0}
        return {
            "dsc": float(np.mean([r["dsc"] for r in recs])),
            "nsd": float(np.mean([r["nsd"] for r in recs])),
            "hsd": float(np.mean([r["hsd"] for r in recs])),
            "nave": float(np.mean([r["nave"] for r in recs])),
            "count": len(recs),
        }

    return {
        "per_case": per_case,
        "per_class": {str(c): _agg(recs) for c, recs in by_class.items()},
        "overall": _agg(all_records),
    }


def compute_multi_site_ranking(
    site_method_metrics: Dict[str, Dict[str, Dict[str, float]]],
    metrics: Sequence[str] = ("dsc", "nsd", "hsd", "nave"),
) -> Dict[str, float]:
    higher = {"dsc": True, "nsd": True, "hsd": False, "nave": False}
    methods = sorted({m for s_dict in site_method_metrics.values() for m in s_dict.keys()})
    sums = {m: 0.0 for m in methods}
    counts = {m: 0 for m in methods}
    for _, mdict in site_method_metrics.items():
        present = [m for m in methods if m in mdict]
        for mk in metrics:
            desc = higher[mk]
            vals = [(m, float(mdict[m][mk])) for m in present]
            vals.sort(key=lambda kv: (-kv[1] if desc else kv[1], kv[0]))
            i = 0
            n = len(vals)
            while i < n:
                j = i + 1
                while j < n and abs(vals[j][1] - vals[i][1]) <= 1e-12:
                    j += 1
                avg_r = 0.5 * ((i + 1) + j)
                for k in range(i, j):
                    sums[vals[k][0]] += avg_r
                    counts[vals[k][0]] += 1
                i = j
    return {m: (sums[m] / counts[m] if counts[m] > 0 else float(len(methods))) for m in methods}
