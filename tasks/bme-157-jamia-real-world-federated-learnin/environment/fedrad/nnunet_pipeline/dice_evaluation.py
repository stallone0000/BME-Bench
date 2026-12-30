"""Clinical 3D radiological segmentation evaluation (DSC, NSD @ 1mm, HSD [mm], NAVE) and multi-site ranking."""

from __future__ import annotations

from typing import Any, Dict, List, Optional, Sequence, Tuple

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


def compute_normalized_average_volume_error(
    y_pred: torch.Tensor,
    y: torch.Tensor,
    include_background: bool = False,
) -> torch.Tensor:
    """Compute normalized average volume error |V_pred - V_gt| / V_gt per class."""
    if include_background:
        vox_pred = torch.sum(y_pred != 0, dim=(0, 2, 3, 4)).float()
        vox_gt = torch.sum(y != 0, dim=(0, 2, 3, 4)).float()
    else:
        vox_pred = torch.sum(y_pred[:, 1:] != 0, dim=(0, 2, 3, 4)).float()
        vox_gt = torch.sum(y[:, 1:] != 0, dim=(0, 2, 3, 4)).float()
    return torch.abs(vox_pred - vox_gt) / vox_gt


def compute_metric(
    metric_key: str,
    y_pred: torch.Tensor,
    y: torch.Tensor,
    include_background: bool = False,
    voxel_spacings: Optional[Sequence[float]] = None,
) -> np.ndarray:
    """Compute a 3D segmentation metric between one-hot tensors y_pred and y of shape (1, C, D, H, W)."""
    if metric_key == "mean_dice":
        return DiceMetric(include_background=include_background)(y_pred, y).numpy()[0]
    elif metric_key == "average_surface_distance":
        return compute_average_surface_distance(
            y_pred=y_pred, y=y, include_background=include_background
        ).numpy()[0]
    elif metric_key == "hausdorff_distance":
        # Starter preserves upstream defect: omits physical voxel spacing!
        return compute_hausdorff_distance(
            y_pred=y_pred, y=y, include_background=include_background
        ).numpy()[0]
    elif metric_key == "surface_dice":
        sp = [float(f) for f in voxel_spacings] if voxel_spacings is not None else None
        return compute_surface_dice(
            y_pred=y_pred,
            y=y,
            class_thresholds=[NSD_TOLERANCE_MM for _ in range(y.shape[1] - 1)],
            include_background=include_background,
            spacing=sp,
        ).numpy()[0]
    elif metric_key == "nave":
        return compute_normalized_average_volume_error(
            y_pred=y_pred, y=y, include_background=include_background
        ).numpy()
    else:
        raise ValueError(f"Unsupported metric_key: {metric_key}")


def _to_one_hot(mask: np.ndarray, max_label: int) -> torch.Tensor:
    oh = (np.arange(max_label + 1)[:, None, None, None] == mask[None, ...]).astype(np.float32)
    return torch.from_numpy(oh[None, ...])


def evaluate_case_arrays(
    pred_mask: np.ndarray,
    gt_mask: np.ndarray,
    spacing: Sequence[float],
    label_ids: Sequence[int] = (1, 2, 3),
) -> Dict[int, Dict[str, float]]:
    """Evaluate a single 3D predicted mask vs ground-truth mask across foreground classes."""
    max_lbl = max(label_ids)
    pred_t = _to_one_hot(np.asarray(pred_mask, dtype=np.int64), max_lbl)
    gt_t = _to_one_hot(np.asarray(gt_mask, dtype=np.int64), max_lbl)
    sp = [float(s) for s in spacing]

    dsc = compute_metric("mean_dice", pred_t, gt_t, include_background=False)
    nsd = compute_metric("surface_dice", pred_t, gt_t, include_background=False, voxel_spacings=sp)
    hsd = compute_metric("hausdorff_distance", pred_t, gt_t, include_background=False, voxel_spacings=sp)
    nave = compute_metric("nave", pred_t, gt_t, include_background=False)

    out: Dict[int, Dict[str, float]] = {}
    for c in label_ids:
        idx = c - 1
        out[int(c)] = {
            "dsc": float(dsc[idx]),
            "nsd": float(nsd[idx]),
            "hsd": float(hsd[idx]),
            "nave": float(nave[idx]),
        }
    return out


def evaluate_cohort_predictions(
    pred_paths: Dict[str, str],
    gt_paths: Dict[str, str],
    label_ids: Sequence[int] = (1, 2, 3),
) -> Dict[str, Any]:
    """Evaluate all paired 3D NIfTI predictions against ground truth and aggregate per-class and overall means."""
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
            "dsc": float(np.nanmean([r["dsc"] for r in recs])),
            "nsd": float(np.nanmean([r["nsd"] for r in recs])),
            "hsd": float(np.nanmean([r["hsd"] for r in recs])),
            "nave": float(np.nanmean([r["nave"] for r in recs])),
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
    """Compute average multi-site, multi-metric rank r across compared methods.

    site_method_metrics: {site_name: {method_name: {"dsc": ..., "nsd": ..., "hsd": ..., "nave": ...}}}
    Starter stub: returns uniform rank 1.0 (must implement exact average-rank across sites x metrics!).
    """
    methods = sorted({m for s_dict in site_method_metrics.values() for m in s_dict.keys()})
    return {m: 1.0 for m in methods}
