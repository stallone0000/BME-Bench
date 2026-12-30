"""Independent clinical 3D MONAI metric evaluator and exact pooled fingerprint oracle.

Never trusts candidate-reported metrics; independently reads predicted .nii.gz masks from disk
and recomputes DSC, NSD @ 1mm (physical mm), HSD (physical mm), NAVE, FN penalties, empty-GT
disregard, multi-site average ranks, and exact centralized pooled foreground statistics.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, List, Sequence, Tuple

import nibabel as nib
import numpy as np
import torch
from monai.metrics import compute_hausdorff_distance, compute_surface_dice


FN_PENALTY_DSC = 0.0
FN_PENALTY_NSD = 0.0
FN_PENALTY_HSD_MM = 260.0
FN_PENALTY_NAVE = 20.0
NSD_TOL_MM = 1.0


def _one_hot(mask: np.ndarray, c: int) -> torch.Tensor:
    # Single-class binary mask as (1, 1, D, H, W)
    m = (mask == c).astype(np.float32)
    return torch.from_numpy(m[None, None, ...])


def eval_case_independent(
    pred_mask: np.ndarray,
    gt_mask: np.ndarray,
    spacing: Sequence[float],
    label_ids: Sequence[int] = (1, 2, 3),
) -> Dict[int, Dict[str, float]]:
    """Exact CONTRACT.md Section 4.4 per-class 3D clinical metric calculation."""
    pred = np.asarray(pred_mask, dtype=np.int64)
    gt = np.asarray(gt_mask, dtype=np.int64)
    if pred.shape != gt.shape:
        raise ValueError(f"Predicted mask shape {pred.shape} != GT shape {gt.shape}")
    sp = [float(s) for s in spacing]

    out: Dict[int, Dict[str, float]] = {}
    for c in label_ids:
        g_bin = gt == c
        g_sum = int(g_bin.sum())
        if g_sum == 0:
            # Empty GT: disregard class c (exclude FP/TN from all averages)
            continue
        p_bin = pred == c
        p_sum = int(p_bin.sum())
        if p_sum == 0:
            out[int(c)] = {
                "dsc": FN_PENALTY_DSC,
                "nsd": FN_PENALTY_NSD,
                "hsd": FN_PENALTY_HSD_MM,
                "nave": FN_PENALTY_NAVE,
            }
            continue

        inter = int(np.logical_and(p_bin, g_bin).sum())
        dsc = 2.0 * float(inter) / float(p_sum + g_sum)
        nave = abs(float(p_sum) - float(g_sum)) / float(g_sum)

        # Build 2-channel one-hot (bg + class c) to invoke MONAI with include_background=False
        p_oh = torch.cat([1.0 - _one_hot(pred, c), _one_hot(pred, c)], dim=1)
        g_oh = torch.cat([1.0 - _one_hot(gt, c), _one_hot(gt, c)], dim=1)

        nsd_val = float(
            compute_surface_dice(
                y_pred=p_oh,
                y=g_oh,
                class_thresholds=[NSD_TOL_MM],
                include_background=False,
                spacing=sp,
            ).numpy()[0, 0]
        )
        hsd_val = float(
            compute_hausdorff_distance(
                y_pred=p_oh,
                y=g_oh,
                include_background=False,
                spacing=sp,
            ).numpy()[0, 0]
        )
        if not np.isfinite(nsd_val):
            nsd_val = 0.0
        if not np.isfinite(hsd_val):
            hsd_val = FN_PENALTY_HSD_MM

        out[int(c)] = {
            "dsc": float(dsc),
            "nsd": float(nsd_val),
            "hsd": float(hsd_val),
            "nave": float(nave),
        }
    return out


def aggregate_records(recs: List[Dict[str, float]]) -> Dict[str, float]:
    if not recs:
        return {"dsc": 0.0, "nsd": 0.0, "hsd": FN_PENALTY_HSD_MM, "nave": FN_PENALTY_NAVE, "count": 0}
    return {
        "dsc": float(np.mean([r["dsc"] for r in recs])),
        "nsd": float(np.mean([r["nsd"] for r in recs])),
        "hsd": float(np.mean([r["hsd"] for r in recs])),
        "nave": float(np.mean([r["nave"] for r in recs])),
        "count": len(recs),
    }


def evaluate_predicted_site_dir(
    pred_site_dir: Path,
    gt_labels_dir: Path,
    label_ids: Sequence[int] = (1, 2, 3),
) -> Tuple[List[Dict[str, float]], Dict[int, List[Dict[str, float]]], List[str]]:
    """Independently load all predicted NIfTIs for a site and evaluate against GT labelsTs."""
    records: List[Dict[str, float]] = []
    by_class: Dict[int, List[Dict[str, float]]] = {int(c): [] for c in label_ids}
    errors: List[str] = []

    gt_files = sorted(gt_labels_dir.glob("*.nii.gz"))
    if not gt_files:
        errors.append(f"No GT files in {gt_labels_dir}")
        return records, by_class, errors

    for gt_path in gt_files:
        cid = gt_path.name.replace(".nii.gz", "")
        pred_path = pred_site_dir / f"{cid}.nii.gz"
        if not pred_path.exists():
            errors.append(f"Missing prediction NIfTI: {pred_path}")
            continue
        try:
            gt_nii = nib.load(str(gt_path))
            pred_nii = nib.load(str(pred_path))
            gt_arr = np.rint(gt_nii.get_fdata()).astype(np.int64)
            pred_arr = np.rint(pred_nii.get_fdata()).astype(np.int64)
            sp = tuple(float(z) for z in gt_nii.header.get_zooms()[:3])
            # Check valid label set {0, 1, 2, 3}
            uniq = set(np.unique(pred_arr).tolist())
            if not uniq.issubset({0, 1, 2, 3}):
                errors.append(f"Invalid predicted labels {sorted(uniq)} in {pred_path}")
            case_res = eval_case_independent(pred_arr, gt_arr, sp, label_ids=label_ids)
            for c, vals in case_res.items():
                records.append(vals)
                by_class[int(c)].append(vals)
        except Exception as exc:
            errors.append(f"Eval error for {pred_path}: {exc}")

    return records, by_class, errors


def compute_independent_ranks(
    site_method_metrics: Dict[str, Dict[str, Dict[str, float]]],
    metrics: Sequence[str] = ("dsc", "nsd", "hsd", "nave"),
) -> Dict[str, float]:
    """Exact CONTRACT.md Section 4.4 average-rank calculation across N_sites x N_metrics."""
    higher_better = {"dsc": True, "nsd": True, "hsd": False, "nave": False}
    methods = sorted({m for d in site_method_metrics.values() for m in d.keys()})
    sums = {m: 0.0 for m in methods}
    counts = {m: 0 for m in methods}

    for site, mdict in site_method_metrics.items():
        present = [m for m in methods if m in mdict]
        if not present:
            continue
        for mk in metrics:
            desc = higher_better[mk]
            vals = [(m, float(mdict[m][mk])) for m in present]
            vals.sort(key=lambda kv: (-kv[1] if desc else kv[1], kv[0]))
            i = 0
            n = len(vals)
            while i < n:
                j = i + 1
                while j < n and abs(vals[j][1] - vals[i][1]) <= 1e-12:
                    j += 1
                avg_rank = 0.5 * ((i + 1) + j)
                for k in range(i, j):
                    mname = vals[k][0]
                    sums[mname] += avg_rank
                    counts[mname] += 1
                i = j

    return {m: (sums[m] / counts[m] if counts[m] > 0 else float(len(methods))) for m in methods}


def compute_exact_pooled_fingerprint_gt(clean_site_dirs: Sequence[Path]) -> Dict[str, Any]:
    """Compute exact centralized pooled foreground (obs > 0) statistics and median spacing."""
    all_fg = []
    spacings = []
    for cdir in clean_site_dirs:
        img_dir = Path(cdir) / "imagesTr"
        lbl_dir = Path(cdir) / "labelsTr"
        for ip in sorted(img_dir.glob("*_0000.nii.gz")):
            cid = ip.name.replace("_0000.nii.gz", "")
            lp = lbl_dir / f"{cid}.nii.gz"
            if not lp.exists():
                continue
            ii = nib.load(str(ip))
            li = nib.load(str(lp))
            hu = np.asarray(ii.get_fdata(), dtype=np.float64)
            obs = np.rint(li.get_fdata()).astype(np.int64)
            spacings.append([float(z) for z in ii.header.get_zooms()[:3]])
            fg = hu[obs > 0]
            if fg.size > 0:
                all_fg.append(fg)

    v = np.concatenate(all_fg).astype(np.float64)
    p005, med, p995 = np.percentile(v, [0.5, 50.0, 99.5])
    sp_arr = np.asarray(spacings, dtype=np.float64)
    return {
        "mean": float(np.mean(v)),
        "sd": float(np.std(v)),
        "mn": float(np.min(v)),
        "mx": float(np.max(v)),
        "percentile_00_5": float(p005),
        "median": float(med),
        "percentile_99_5": float(p995),
        "target_spacing": [float(np.median(sp_arr[:, ax])) for ax in range(3)],
        "n_voxels": int(v.size),
        "n_cases": len(spacings),
    }
