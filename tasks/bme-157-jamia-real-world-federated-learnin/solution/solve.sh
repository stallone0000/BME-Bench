#!/usr/bin/env bash
set -euo pipefail

# Reference Oracle Solution for BME-157 Real-World Federated 3D Radiology Segmentation
# Modifies ONLY solver-editable modules inside /workspace/fedrad/ (leaves local_backend.py untouched!).

cat <<'EOF' > /workspace/fedrad/nnunet_pipeline/seg_check.py
"""3D NIfTI segmentation metadata validation, label harmonization, and overlap checking."""

from __future__ import annotations

import json
import shutil
from glob import glob
from os.path import basename, dirname, exists, join
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import nibabel as nib
import numpy as np


CANONICAL_LABELS: Dict[str, int] = {
    "Clear Label": 0,
    "Cons": 1,
    "GGO": 2,
    "PE": 3,
}


def get_seg_info(input_nifti: str) -> Optional[Dict[str, str]]:
    """Extract {label_name: str(label_int)} configuration from sidecar metadata JSON."""
    seg_nifti_id = basename(input_nifti).replace(".nii.gz", "")
    model_id = seg_nifti_id.split("--")[-1]
    json_files_found = sorted(glob(join(dirname(input_nifti), "*.json"), recursive=False))
    json_files_found = [x for x in json_files_found if "model_combinations" not in x]
    if len(json_files_found) == 0:
        return None

    exact_sidecar = input_nifti.replace(".nii.gz", ".json")
    if exists(exact_sidecar):
        meta_info_json_path = exact_sidecar
    elif any("-meta.json" in x for x in json_files_found):
        cands = [x for x in json_files_found if "-meta.json" in x]
        if len(cands) > 1:
            cands = [x for x in cands if f"--{model_id.lower()}-meta.json" in x.lower()] or cands
        meta_info_json_path = cands[0]
    else:
        filtered = [x for x in json_files_found if seg_nifti_id in x]
        meta_info_json_path = filtered[0] if filtered else json_files_found[0]

    try:
        with open(meta_info_json_path, "r", encoding="utf-8") as f:
            meta_info = json.load(f)
    except Exception:
        return None

    existing_configuration: Dict[str, str] = {}
    if "segmentAttributes" in meta_info:
        for entries in meta_info["segmentAttributes"]:
            for part in entries:
                if "labelID" in part:
                    label_int = int(part["labelID"])
                    label_name = part.get("SegmentLabel") or part.get("TrackingIdentifier")
                    if label_name is not None:
                        existing_configuration[str(label_name)] = str(label_int)
    elif "seg_info" in meta_info:
        for label_entry in meta_info["seg_info"]:
            existing_configuration[str(label_entry["label_name"])] = str(int(label_entry["label_int"]))
    return existing_configuration or None


def create_metadata_json(new_labels_dict: Dict[str, int]) -> Dict[str, Any]:
    labels_copy = dict(new_labels_dict)
    if "Clear Label" not in labels_copy:
        labels_copy["Clear Label"] = 0
    metadata_dict: Dict[str, Any] = {"segmentAttributes": []}
    for label_key, int_encoding in sorted(labels_copy.items(), key=lambda kv: int(kv[1])):
        metadata_dict["segmentAttributes"].append(
            [
                {
                    "SegmentLabel": str(label_key),
                    "TrackingIdentifier": str(label_key),
                    "labelID": int(int_encoding),
                }
            ]
        )
    return metadata_dict


def check_transformations(
    current_config: Dict[str, str],
    global_labels_info: Dict[str, int],
    delete_non_target_labels: bool = True,
) -> Dict[int, Dict[str, Any]]:
    """Compute required integer label transformations to align current_config to global_labels_info."""
    transformations: Dict[int, Dict[str, Any]] = {}
    for label_key, int_encoding_raw in current_config.items():
        int_encoding = int(int_encoding_raw)
        if label_key not in global_labels_info:
            if delete_non_target_labels:
                transformations[int_encoding] = {"kind": "delete", "label_name": label_key}
        else:
            should_int_encoding = int(global_labels_info[label_key])
            if int_encoding != should_int_encoding:
                transformations[int_encoding] = {
                    "kind": "change",
                    "label_name": label_key,
                    "new_encoding": should_int_encoding,
                }
    return transformations


def check_overlap(
    gt_map: np.ndarray,
    new_map: np.ndarray,
    max_overlap_percentage: float = 0.001,
) -> Tuple[bool, float]:
    """Check binary voxel overlap percentage between existing merged mask and candidate mask."""
    gt_bin = (gt_map != 0).astype(np.int32)
    new_bin = (new_map != 0).astype(np.int32)
    agg = gt_bin + new_bin
    if agg.size > 0 and int(agg.max()) > 1:
        overlap_count = int((agg > 1).sum())
        overlap_pct = 100.0 * float(overlap_count) / float(max(gt_map.size, 1))
        return (overlap_pct > max_overlap_percentage), overlap_pct
    return False, 0.0


def _atomic_remap_mask(
    arr: np.ndarray,
    current_config: Dict[str, str],
    global_labels_info: Dict[str, int],
    delete_non_target_labels: bool = True,
) -> np.ndarray:
    """Simultaneous collision-free remapping from source encodings to canonical encodings."""
    out = np.zeros_like(arr, dtype=np.int64)
    for label_name, raw_id_str in current_config.items():
        src_id = int(raw_id_str)
        if src_id == 0:
            continue
        if label_name in global_labels_info:
            dst_id = int(global_labels_info[label_name])
            if dst_id != 0:
                out[arr == src_id] = dst_id
        elif not delete_non_target_labels:
            out[arr == src_id] = src_id
    return out


def validate_and_harmonize_site(
    raw_site_dir: str,
    clean_site_dir: str,
    target_labels: Optional[Dict[str, int]] = None,
    max_overlap_percentage: float = 0.001,
    delete_non_target_labels: bool = True,
) -> Dict[str, Any]:
    """Validate raw site CT/mask series, quarantine invalid scans, and write harmonized dataset."""
    global_labels_info = dict(target_labels or CANONICAL_LABELS)
    raw_path = Path(raw_site_dir)
    clean_path = Path(clean_site_dir)
    img_out = clean_path / "imagesTr"
    lbl_out = clean_path / "labelsTr"
    img_out.mkdir(parents=True, exist_ok=True)
    lbl_out.mkdir(parents=True, exist_ok=True)

    accepted_cases: List[str] = []
    quarantined_cases: Dict[str, str] = {}

    for case_dir in sorted(p for p in raw_path.iterdir() if p.is_dir()):
        cid = case_dir.name
        ct_files = sorted((case_dir / "ct").glob("*.nii.gz")) if (case_dir / "ct").exists() else []
        seg_files = sorted((case_dir / "seg").glob("*.nii.gz")) if (case_dir / "seg").exists() else []
        if len(ct_files) != 1 or len(seg_files) == 0:
            quarantined_cases[cid] = "missing_ct_or_seg"
            continue

        try:
            base_img = nib.load(str(ct_files[0]))
            base_data = np.asarray(base_img.get_fdata(), dtype=np.float32)
        except Exception:
            quarantined_cases[cid] = "corrupt_ct_nifti"
            continue

        if base_data.ndim != 3 or not np.all(np.isfinite(base_data)):
            quarantined_cases[cid] = "invalid_ct_data"
            continue

        base_shape = base_data.shape
        merged_mask = np.zeros(base_shape, dtype=np.int64)
        case_ok = True
        fail_reason = ""

        for seg_file in seg_files:
            cfg = get_seg_info(str(seg_file))
            if cfg is None:
                case_ok = False
                fail_reason = "missing_metadata"
                break
            try:
                seg_nii = nib.load(str(seg_file))
                arr = np.rint(seg_nii.get_fdata()).astype(np.int64)
            except Exception:
                case_ok = False
                fail_reason = "corrupt_seg_nifti"
                break

            if arr.ndim != 3 or arr.shape != base_shape:
                case_ok = False
                fail_reason = "shape_mismatch"
                break

            remapped = _atomic_remap_mask(
                arr,
                cfg,
                global_labels_info,
                delete_non_target_labels=delete_non_target_labels,
            )
            has_ov, _ = check_overlap(merged_mask, remapped, max_overlap_percentage=max_overlap_percentage)
            if has_ov:
                case_ok = False
                fail_reason = "overlap_exceeded"
                break
            merged_mask = np.where(remapped != 0, remapped, merged_mask)

        if not case_ok:
            quarantined_cases[cid] = fail_reason
            continue
        if int((merged_mask > 0).sum()) == 0:
            quarantined_cases[cid] = "empty_mask"
            continue

        shutil.copy2(str(ct_files[0]), str(img_out / f"{cid}_0000.nii.gz"))
        out_nii = nib.Nifti1Image(merged_mask.astype(np.int16), base_img.affine, base_img.header)
        out_nii.to_filename(str(lbl_out / f"{cid}.nii.gz"))
        with open(lbl_out / f"{cid}.json", "w", encoding="utf-8") as f:
            json.dump(create_metadata_json(global_labels_info), f, indent=2)
        accepted_cases.append(cid)

    with open(clean_path / "global_seg_info.json", "w", encoding="utf-8") as f:
        json.dump(global_labels_info, f, indent=2, sort_keys=True)

    ds_labels = {"background": 0}
    for k, v in sorted(global_labels_info.items(), key=lambda kv: int(kv[1])):
        if int(v) != 0:
            ds_labels[k] = int(v)
    dataset_json = {
        "channel_names": {"0": "CT"},
        "labels": ds_labels,
        "file_ending": ".nii.gz",
        "numTraining": len(accepted_cases),
    }
    with open(clean_path / "dataset.json", "w", encoding="utf-8") as f:
        json.dump(dataset_json, f, indent=2, sort_keys=True)

    return {
        "accepted_cases": accepted_cases,
        "quarantined_cases": quarantined_cases,
        "global_seg_info": global_labels_info,
    }
EOF

cat <<'EOF' > /workspace/fedrad/nnunet_pipeline/dice_evaluation.py
"""Clinical 3D radiological segmentation evaluation (DSC, NSD @ 1mm, HSD [mm], NAVE) and multi-site ranking."""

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


def compute_normalized_average_volume_error(
    y_pred: torch.Tensor,
    y: torch.Tensor,
    include_background: bool = False,
) -> torch.Tensor:
    if include_background:
        vox_pred = torch.sum(y_pred != 0, dim=(0, 2, 3, 4)).float()
        vox_gt = torch.sum(y != 0, dim=(0, 2, 3, 4)).float()
    else:
        vox_pred = torch.sum(y_pred[:, 1:] != 0, dim=(0, 2, 3, 4)).float()
        vox_gt = torch.sum(y[:, 1:] != 0, dim=(0, 2, 3, 4)).float()
    return torch.abs(vox_pred - vox_gt) / torch.clamp(vox_gt, min=1e-12)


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
        return compute_average_surface_distance(
            y_pred=y_pred, y=y, include_background=include_background, spacing=sp
        ).numpy()[0]
    elif metric_key == "hausdorff_distance":
        return compute_hausdorff_distance(
            y_pred=y_pred, y=y, include_background=include_background, spacing=sp
        ).numpy()[0]
    elif metric_key == "surface_dice":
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


def evaluate_case_arrays(
    pred_mask: np.ndarray,
    gt_mask: np.ndarray,
    spacing: Sequence[float],
    label_ids: Sequence[int] = (1, 2, 3),
) -> Dict[int, Dict[str, float]]:
    """Evaluate a single 3D predicted mask vs ground-truth mask with exact clinical FP/FN rules."""
    pred = np.asarray(pred_mask, dtype=np.int64)
    gt = np.asarray(gt_mask, dtype=np.int64)
    sp = [float(s) for s in spacing]
    out: Dict[int, Dict[str, float]] = {}

    for c in label_ids:
        p_m = (pred == int(c))
        g_m = (gt == int(c))
        p_sum = int(p_m.sum())
        g_sum = int(g_m.sum())
        if g_sum == 0:
            # Disregard False Positive / True Negative cases where pathology is absent in GT
            continue
        if p_sum == 0:
            # Clinical False Negative penalties
            out[int(c)] = {
                "dsc": FN_PENALTY_DSC,
                "nsd": FN_PENALTY_NSD,
                "hsd": FN_PENALTY_HSD_MM,
                "nave": FN_PENALTY_NAVE,
            }
            continue

        inter = float(np.logical_and(p_m, g_m).sum())
        dsc = 2.0 * inter / float(p_sum + g_sum)
        nave = abs(p_sum - g_sum) / float(g_sum)
        p_t = torch.from_numpy(np.stack([~p_m, p_m], axis=0).astype(np.float32))[None]
        g_t = torch.from_numpy(np.stack([~g_m, g_m], axis=0).astype(np.float32))[None]
        nsd = float(
            compute_surface_dice(
                p_t, g_t, class_thresholds=[NSD_TOLERANCE_MM], include_background=False, spacing=sp
            ).item()
        )
        hsd = float(compute_hausdorff_distance(p_t, g_t, include_background=False, spacing=sp).item())
        if not np.isfinite(nsd):
            nsd = FN_PENALTY_NSD
        if not np.isfinite(hsd):
            hsd = FN_PENALTY_HSD_MM
        out[int(c)] = {"dsc": float(dsc), "nsd": float(nsd), "hsd": float(hsd), "nave": float(nave)}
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
    """Compute exact multi-site, multi-metric average rank r across compared methods (1.0 = best)."""
    methods = sorted({m for s_dict in site_method_metrics.values() for m in s_dict.keys()})
    if not methods or not site_method_metrics:
        return {}
    higher_is_better = {"dsc": True, "nsd": True, "hsd": False, "nave": False}
    rank_sums = {m: 0.0 for m in methods}
    n_pairs = 0
    for sname in sorted(site_method_metrics.keys()):
        mdict = site_method_metrics[sname]
        for metric in metrics:
            scores = {m: float(mdict[m][metric]) for m in methods}
            ordered = sorted(methods, key=scores.get, reverse=higher_is_better[metric])
            start = 0
            while start < len(ordered):
                # Compare with the group's best score to avoid chaining near-ties.
                best = scores[ordered[start]]
                end = start + 1
                while end < len(ordered) and abs(scores[ordered[end]] - best) <= 1e-12:
                    end += 1
                mean_rank = (start + 1 + end) / 2
                for method in ordered[start:end]:
                    rank_sums[method] += mean_rank
                start = end
            n_pairs += 1
    return {m: float(rank_sums[m] / max(n_pairs, 1)) for m in methods}
EOF

cat <<'EOF' > /workspace/fedrad/runtime/ct_features.py
"""3D CT physical-space resampling, anatomical HU calibration, and multi-scale radiological feature extraction."""

from __future__ import annotations

from typing import Any, Dict, Sequence, Tuple

import numpy as np
from scipy import ndimage


def get_target_spacing_from_fingerprint(global_fp: Dict[str, Any]) -> Tuple[float, float, float]:
    """Compute synchronized target physical voxel spacing (sz, sy, sx) in mm from global fingerprint."""
    if "target_spacing" in global_fp and len(global_fp["target_spacing"]) == 3:
        return tuple(float(v) for v in global_fp["target_spacing"])
    spacings = global_fp.get("spacings", [])
    if not spacings:
        return (1.5, 1.25, 1.25)
    arr = np.asarray(spacings, dtype=np.float64)
    return tuple(float(np.median(arr[:, ax])) for ax in range(3))


def calibrate_scan_hu_anatomical(hu: np.ndarray) -> np.ndarray:
    """Per-scan physical CT landmark calibration aligning extrathoracic air (-1000 HU) and
    chest-wall soft-tissue mode (+52 HU), plus linear beam-hardening ramp correction.
    """
    vol = np.asarray(hu, dtype=np.float32)
    flat = vol.ravel()
    q_air = float(np.percentile(flat, 8.0))
    air_vox = flat[flat <= q_air + 40.0]
    air_anchor = float(np.median(air_vox)) if air_vox.size > 50 else q_air

    p55, p92 = np.percentile(flat, [55.0, 92.0])
    st_vox = flat[(flat >= p55) & (flat <= p92)]
    if st_vox.size > 50:
        hist, edges = np.histogram(st_vox, bins=48)
        best = int(np.argmax(hist))
        st_anchor = 0.5 * float(edges[best] + edges[best + 1])
    else:
        st_anchor = float(np.median(st_vox)) if st_vox.size > 0 else 52.0

    denom = max(st_anchor - air_anchor, 400.0)
    scale = 1052.0 / denom
    hu_cal = (vol - air_anchor) * scale - 1000.0

    body_st = (hu_cal > -40.0) & (hu_cal < 140.0)
    if int(body_st.sum()) > 200:
        D, H, W = vol.shape
        yy = np.broadcast_to(np.linspace(-1.0, 1.0, H, dtype=np.float32)[None, :, None], vol.shape)
        xx = np.broadcast_to(np.linspace(-1.0, 1.0, W, dtype=np.float32)[None, None, :], vol.shape)
        A = np.stack([np.ones(int(body_st.sum()), dtype=np.float32), yy[body_st], xx[body_st]], axis=1)
        b = hu_cal[body_st] - 52.0
        coef, *_ = np.linalg.lstsq(A, b, rcond=None)
        ramp = (float(coef[1]) * yy + float(coef[2]) * xx).astype(np.float32)
        hu_cal = hu_cal - np.clip(ramp, -80.0, 80.0)

    return np.clip(hu_cal, -1100.0, 1200.0).astype(np.float32)


def extract_ct_features(
    hu: np.ndarray,
    spacing: Sequence[float],
    global_fp: Dict[str, Any],
) -> Tuple[np.ndarray, Tuple[int, int, int]]:
    """Extract native physical CT features and bilateral context."""
    hu_cal = calibrate_scan_hu_anatomical(hu)
    orig_shape = tuple(int(x) for x in hu_cal.shape)

    # Preserve native partial volumes. Filter bandwidth is defined in mm.
    vol = hu_cal
    eff_sp = list(spacing)

    ch0 = global_fp.get("calibrated_foreground_intensity_per_channel", {}).get("0") or global_fp.get(
        "foreground_intensity_properties_per_channel", {}
    ).get("0", {})
    mean = float(ch0.get("mean", -300.0))
    sd = max(float(ch0.get("sd", ch0.get("std", 150.0))), 1.0)
    p005 = float(ch0.get("percentile_00_5", -800.0))
    p995 = float(ch0.get("percentile_99_5", 100.0))

    v_norm = (np.clip(vol, p005, p995) - mean) / sd
    v_phys = (np.clip(vol, -1000.0, 200.0) + 400.0) / 600.0

    sig1 = [1.4 / s for s in eff_sp]
    sig2 = [3.0 / s for s in eff_sp]
    sig3 = [5.0 / s for s in eff_sp]
    g1 = ndimage.gaussian_filter(v_phys, sigma=sig1)
    g2 = ndimage.gaussian_filter(v_phys, sigma=sig2)
    g3 = ndimage.gaussian_filter(v_phys, sigma=sig3)
    sq1 = ndimage.gaussian_filter(v_phys ** 2, sigma=sig1)
    sq2 = ndimage.gaussian_filter(v_phys ** 2, sigma=sig2)
    std1 = np.sqrt(np.maximum(sq1 - g1 ** 2, 0.0))
    std2 = np.sqrt(np.maximum(sq2 - g2 ** 2, 0.0))
    grad1 = ndimage.gaussian_gradient_magnitude(v_phys, sigma=sig1)
    grad2 = ndimage.gaussian_gradient_magnitude(v_phys, sigma=sig2)
    log2 = ndimage.gaussian_laplace(v_phys, sigma=sig2)

    D, H, W = vol.shape
    zz = np.broadcast_to(np.linspace(-1.0, 1.0, D, dtype=np.float32)[:, None, None], (D, H, W))
    yy = np.broadcast_to(np.linspace(-1.0, 1.0, H, dtype=np.float32)[None, :, None], (D, H, W))
    xx = np.broadcast_to(np.linspace(-1.0, 1.0, W, dtype=np.float32)[None, None, :], (D, H, W))

    # Thoracic-cage & aerated-lung physical anatomy cues (captures posterior pleural gutter for PE!)
    body_est = ndimage.binary_fill_holes(vol > -850.0)
    skin_edt_mm = ndimage.distance_transform_edt(body_est, sampling=eff_sp).astype(np.float32)
    bone_est = vol > 220.0
    if bone_est.any():
        bone_edt_mm = ndimage.distance_transform_edt(~bone_est, sampling=eff_sp).astype(np.float32)
    else:
        bone_edt_mm = np.full((D, H, W), 12.0, dtype=np.float32)

    aerated = (vol < -240.0) & (vol > -930.0) & body_est
    aerated_smooth = ndimage.gaussian_filter(aerated.astype(np.float32), sigma=[2.5 / s for s in eff_sp])
    if aerated.any():
        dist_to_aer_mm = ndimage.distance_transform_edt(~aerated, sampling=eff_sp).astype(np.float32)
    else:
        dist_to_aer_mm = np.full((D, H, W), 15.0, dtype=np.float32)

    in_thorax = (skin_edt_mm >= 3.0) & (~bone_est)
    dep_pleura = (
        in_thorax.astype(np.float32)
        * np.clip((yy - 0.05) / 0.65, 0.0, 1.0)
        * np.clip((np.abs(xx) - 0.08) / 0.35, 0.0, 1.0)
        * np.exp(-((dist_to_aer_mm) / 6.0) ** 2)
    )

    w_ggo = np.exp(-((vol + 425.0) / 140.0) ** 2)
    w_solid = np.exp(-((vol - 12.0) / 85.0) ** 2)
    w_lung = np.exp(-((vol + 785.0) / 110.0) ** 2)

    # Fit a symmetric pleural envelope to aerated voxels. Each hemithorax
    # can supply evidence where fluid or opacity obscures the other.
    z, y, x = (grid * (.5 * (n - 1) * step)
               for grid, n, step in zip((zz, yy, np.abs(xx)), vol.shape, eff_sp))
    visible = (vol < -300) & (skin_edt_mm > 1.5) & (x > 1)
    if visible.sum() > 50:
        # Scale the quadratic terms by the measured extents. Fit the outer
        # surface by placing more weight on points beyond the current fit.
        lateral = np.mean(np.quantile(x[visible], [.01, .99]))
        coords = np.column_stack([z[visible], y[visible], x[visible] - lateral])
        scale = np.quantile(np.abs(coords), .99, axis=0) + .4 * np.asarray(eff_sp)
        design = (coords / scale)**2
        coef = np.ones(3)
        for _ in range(6):
            weight = np.where(design @ coef > 1, 1., .002)
            lhs = design.T * weight
            coef = np.linalg.solve(lhs @ design + np.eye(3), lhs.sum(axis=1) + 1)
        az, ay, ax = np.clip(coef, .6, 1.5) / scale**2
        radial = az*z**2 + ay*y**2 + ax*(x-lateral)**2
        lung_support = np.clip(.7 + .68 * (1 - radial), 0, 1)
    else:
        lung_support = np.clip(1.25 - .8*zz**2 - 1.6*yy**2 - 4*(np.abs(xx)-.35)**2,0,1)
    posterior = np.clip((yy-.015)*7,0,1)
    deficit = np.clip((vol+230)/165,0,1)*np.clip((155-vol)/85,0,1)
    support = np.clip((lung_support-.68)*4,0,1)
    core = posterior*support
    fluid = np.zeros_like(vol)
    for side in (xx<0,xx>=0):
        region = core*side
        fraction = (region*deficit).sum()/(region.sum()+1e-6)
        fluid[side] = np.clip((fraction-.13)/.54,0,1)
    pocket = core*deficit*fluid
    aerated_mirror = aerated_smooth[:,:,::-1]
    feats = np.stack(
        [
            v_norm,
            v_phys,
            g1,
            g2,
            g3,
            std1,
            std2,
            grad1,
            grad2,
            log2,
            aerated_smooth,
            skin_edt_mm / 10.0,
            np.minimum(bone_edt_mm, 15.0) / 15.0,
            np.minimum(dist_to_aer_mm, 15.0) / 15.0,
            dep_pleura,
            w_ggo,
            w_solid,
            w_lung,
            zz,
            yy,
            np.abs(xx),
            lung_support,
            pocket,
            aerated_mirror,
            fluid*posterior,
        ],
        axis=0,
    ).astype(np.float32)
    return feats, orig_shape


def resample_label_to_shape(label: np.ndarray, target_shape: Sequence[int]) -> np.ndarray:
    lbl = np.asarray(label, dtype=np.int64)
    tgt = tuple(int(x) for x in target_shape)
    if lbl.shape == tgt:
        return lbl
    zf = [t / s for t, s in zip(tgt, lbl.shape)]
    return ndimage.zoom(lbl, zoom=zf, order=0).astype(np.int64)


def resample_probs_to_shape(probs: np.ndarray, target_shape: Sequence[int]) -> np.ndarray:
    tgt = tuple(int(x) for x in target_shape)
    if probs.shape[1:] == tgt:
        out = np.clip(probs.astype(np.float32), 1e-6, 1.0)
        out /= out.sum(axis=0, keepdims=True)
        return out
    zf = [t / s for t, s in zip(tgt, probs.shape[1:])]
    out = np.stack([ndimage.zoom(probs[c], zoom=zf, order=1) for c in range(probs.shape[0])], axis=0)
    out = np.clip(out.astype(np.float32), 1e-6, 1.0)
    out /= out.sum(axis=0, keepdims=True)
    return out
EOF

cat <<'EOF' > /workspace/fedrad/kaapana_federated/KaapanaFederatedTraining.py
"""Core federated training orchestration base class (resilient offline local-backend edition)."""

import collections
import functools
import json
import os
import random
import shutil
import tarfile
import time
import uuid
from abc import ABC, abstractmethod

import numpy as np
import torch

from fedrad.runtime.local_backend import (
    AuthenticatedTarCipher,
    DeleteObject,
    LocalFederationBackend,
)


def timeit(func):
    @functools.wraps(func)
    def wrapper(self, *args, **kwargs):
        ts = time.time()
        x = func(self, *args, **kwargs)
        te = time.time()
        self.json_writer.append_data_dict(
            {
                "name": func.__name__,
                "execution_time": te - ts,
                "timestamp": time.time(),
                "args": [str(a) for a in args],
                "kwargs": {k: str(v) for k, v in kwargs.items()},
            }
        )
        return x

    return wrapper


class JsonWriter(object):
    @staticmethod
    def _write_json(filename, data):
        with open(filename, "w", encoding="utf-8") as json_file:
            json.dump(data, json_file)

    @staticmethod
    def _load_json(filename):
        try:
            with open(filename, "r", encoding="utf-8") as json_file:
                workflow_data = json.load(json_file)
        except FileNotFoundError:
            workflow_data = []
        return workflow_data

    def __init__(self, log_dir) -> None:
        self.filename = os.path.join(log_dir, "fl_stats.json")
        os.makedirs(os.path.dirname(self.filename), exist_ok=True)

    def append_data_dict(self, data_dict):
        workflow_data = JsonWriter._load_json(self.filename)
        workflow_data.append(data_dict)
        JsonWriter._write_json(self.filename, workflow_data)


def minio_rmtree(minioClient, bucket_name, object_name):
    delete_object_list = [
        DeleteObject(x.object_name)
        for x in minioClient.list_objects(bucket_name, object_name, recursive=True)
    ]
    errors = minioClient.remove_objects(bucket_name, delete_object_list)
    for error in errors:
        raise NameError("Error occurred when deleting object", error)


class KaapanaFederatedTrainingBase(ABC):
    @staticmethod
    def fernet_encryptfile(filepath, key):
        AuthenticatedTarCipher.encrypt_file(filepath, key)

    @staticmethod
    def fernet_decryptfile(filepath, key):
        AuthenticatedTarCipher.decrypt_file(filepath, key)

    @staticmethod
    def apply_untar_action(src_filename, dst_dir):
        with tarfile.open(src_filename, "r:gz" if src_filename.endswith("gz") else "r") as tar:
            tar.extractall(dst_dir)

    @staticmethod
    def apply_tar_action(dst_filename, src_dir):
        with tarfile.open(dst_filename, "w:gz" if dst_filename.endswith("gz") else "w") as tar:
            tar.add(src_dir, arcname=os.path.basename(src_dir))

    def get_conf(self, workflow_dir=None):
        conf_path = os.path.join(workflow_dir, "conf", "conf.json")
        with open(conf_path, "r", encoding="utf-8") as f:
            conf_data = json.load(f)
        if "external_schema_federated_form" not in conf_data:
            conf_data["external_schema_federated_form"] = {}
        federated_folder = conf_data["external_schema_federated_form"].pop(
            "federated_folder",
            conf_data["external_schema_federated_form"]["remote_dag_id"],
        )
        federated_dir = conf_data["external_schema_federated_form"].get("federated_dir", self.federated_dir)
        if not federated_dir.startswith(federated_folder + "/"):
            conf_data["external_schema_federated_form"]["federated_dir"] = os.path.join(federated_folder, federated_dir)
        return conf_data

    def __init__(self, workflow_dir=None, backend: LocalFederationBackend = None):
        self.run_in_parallel = False
        self.federated_dir = os.getenv("RUN_ID", str(uuid.uuid4()))
        self.workflow_dir = workflow_dir or os.getenv("WORKFLOW_DIR")
        assert self.workflow_dir is not None, "workflow_dir must be set"

        self.backend = backend or LocalFederationBackend.get_registered(self.workflow_dir)
        conf_data = self.get_conf(self.workflow_dir)

        self.remote_conf_data = {}
        self.local_conf_data = {}
        self.tmp_federated_site_info = {}
        for k, v in conf_data.items():
            if k.startswith("external_schema_"):
                self.remote_conf_data[k.replace("external_schema_", "")] = v
            elif k == "tmp_federated_site_info":
                self.tmp_federated_site_info = v
            elif k in ["client_job_id", "x_auth_token"]:
                pass
            elif k == "project_form":
                self.remote_conf_data["project_form"] = v
            else:
                self.local_conf_data[k] = v

        self.fl_working_dir = os.path.join(
            self.workflow_dir,
            os.getenv("OPERATOR_OUT_DIR", "federated-operator"),
        )
        os.makedirs(self.fl_working_dir, exist_ok=True)
        self.json_writer = JsonWriter(log_dir=self.fl_working_dir)
        self.client_network = self.backend.get_local_instance()

        instance_names = list(self.remote_conf_data.get("instance_names", []))
        if "federated_form" in self.remote_conf_data and "federated_round" in self.remote_conf_data["federated_form"]:
            self.federated_round_start = int(self.remote_conf_data["federated_form"]["federated_round"]) + 1
        else:
            self.federated_round_start = 0

        self.remote_sites = self.backend.get_remote_instances(instance_names)
        self.minioSession = self.backend.minio_session
        self.active_sites_current_round = [s["instance_name"] for s in self.remote_sites]
        self._last_round_metadata = {}
        self._last_global_weights = None

        self.aggregation_strategy = "fedavg"
        if "aggregation_strategy" in self.remote_conf_data.get("federated_form", {}):
            agg_cfg = self.remote_conf_data["federated_form"]["aggregation_strategy"]
            self.aggregation_strategy = agg_cfg["agg_strategy_method"]
            if self.aggregation_strategy == "feddc":
                self.agg_rate = int(agg_cfg["feddc_aggregation_rate"])
                self.dc_rate = int(agg_cfg["feddc_daisychaining_rate"])

    @timeit
    def distribute_jobs(self, federated_round):
        self.remote_conf_data["federated_form"]["federated_round"] = federated_round

        for site_info in self.remote_sites:
            sname = site_info["instance_name"]
            prev_info = self.tmp_federated_site_info.get(sname, {})
            self.remote_conf_data["federated_form"]["before_previous_dag_run"] = prev_info.get(
                "before_previous_dag_run"
            )
            self.remote_conf_data["federated_form"]["from_previous_dag_run"] = prev_info.get("from_previous_dag_run")

            response = self.backend.submit_workflow_job(
                dag_id=self.remote_conf_data["federated_form"]["remote_dag_id"],
                conf_data=self.remote_conf_data,
                username=self.local_conf_data["workflow_form"].get("username", "federated"),
                instance_names=[sname],
                workflow_id=self.local_conf_data["workflow_form"].get("workflow_id", "wf-0"),
            )
            self.tmp_federated_site_info[sname] = {
                "job_id": response[0]["id"],
                "fernet_key": site_info["fernet_key"],
                "from_previous_dag_run": prev_info.get("from_previous_dag_run"),
                "before_previous_dag_run": prev_info.get("before_previous_dag_run"),
            }

    @timeit
    def wait_for_jobs(self, federated_round):
        active = []
        for instance_name, tmp_site_info in self.tmp_federated_site_info.items():
            job = self.backend.get_job(tmp_site_info["job_id"])
            status = job["status"]
            if status == "finished":
                active.append(instance_name)
                tmp_site_info["before_previous_dag_run"] = job["conf_data"]["federated_form"]["from_previous_dag_run"]
                tmp_site_info["from_previous_dag_run"] = job["run_id"]
                tmp_site_info["active"] = True
            elif status == "failed":
                raise ValueError(
                    "A client job failed, interrupting; use recovery_conf to continue training."
                )
            else:
                # Offline/straggling dropout site: continue if quorum is met
                tmp_site_info["active"] = False

        min_quorum = min(2, len(self.remote_sites))
        if len(active) < min_quorum:
            raise ValueError(f"Insufficient quorum in round {federated_round}: {len(active)} < {min_quorum}")
        self.active_sites_current_round = active

    @timeit
    def download_minio_objects_to_workflow_dir(self, federated_round, tmp_central_site_info):
        project_bucket = self.remote_conf_data["project_form"]["s3_bucket"]
        current_federated_round_dir = os.path.join(
            self.remote_conf_data["federated_form"]["federated_dir"],
            str(federated_round),
        )
        next_federated_round_dir = os.path.join(
            self.remote_conf_data["federated_form"]["federated_dir"],
            str(federated_round + 1),
        )

        # Keep recent rounds in store to support straggler lag and recovery restarts
        prune_round = federated_round - 4
        prune_dir = (
            os.path.join(self.remote_conf_data["federated_form"]["federated_dir"], str(prune_round))
            if prune_round >= 0
            else None
        )

        for instance_name, tmp_site_info in tmp_central_site_info.items():
            tmp_site_info["file_paths"] = []
            tmp_site_info["next_object_names"] = []

            if not tmp_site_info.get("active", True):
                continue

            minio_client = self.minioSession.get_client()
            objects = minio_client.list_objects(
                project_bucket,
                os.path.join(current_federated_round_dir, instance_name),
                recursive=True,
            )
            for obj in objects:
                if (
                    obj.is_dir
                    or not obj.object_name.endswith(".tar")
                    or os.path.basename(obj.object_name).replace(".tar", "")
                    not in self.remote_conf_data["federated_form"]["federated_operators"]
                    or "from_server" in obj.object_name
                ):
                    continue
                file_path = os.path.join(
                    self.fl_working_dir,
                    os.path.relpath(
                        obj.object_name,
                        self.remote_conf_data["federated_form"]["federated_dir"],
                    ),
                ).replace("/from_client", "")
                file_dir = os.path.dirname(file_path)
                os.makedirs(file_dir, exist_ok=True)
                minio_client.fget_object(project_bucket, obj.object_name, file_path)
                KaapanaFederatedTrainingBase.fernet_decryptfile(file_path, tmp_site_info["fernet_key"])
                KaapanaFederatedTrainingBase.apply_untar_action(file_path, file_dir)
                tmp_site_info["file_paths"].append(file_path)
                tmp_site_info["next_object_names"].append(
                    obj.object_name.replace(current_federated_round_dir, next_federated_round_dir)
                )

            if prune_dir is not None:
                minio_rmtree(minio_client, project_bucket, os.path.join(prune_dir, instance_name))

    @abstractmethod
    @timeit
    def update_data(self, federated_round, tmp_central_site_info):
        pass

    def load_model_weights(self, current_federated_round_dir=None):
        """Load active site checkpoints and metadata (staleness, base_round)."""
        site_model_weights_dict = collections.OrderedDict()
        self._last_round_metadata = {}
        for fname in sorted(current_federated_round_dir.rglob("checkpoint_final.pth")):
            checkpoint = torch.load(fname, map_location=torch.device("cpu"), weights_only=False)
            modified_fname = str(fname).replace(str(current_federated_round_dir), "")
            site_name = modified_fname.split("/")[1]
            site_model_weights_dict[site_name] = {
                k: v.detach().cpu().clone() for k, v in checkpoint["network_weights"].items()
            }
            self._last_round_metadata[site_name] = {
                "base_round": int(checkpoint.get("base_round", -1)),
                "submitted_round": int(checkpoint.get("submitted_round", -1)),
                "staleness": int(checkpoint.get("staleness", 0)),
            }
        return site_model_weights_dict

    def fed_avg(self, site_model_weights_dict=None, site_weights=None):
        """Clone-safe, dropout-resilient weighted federated averaging."""
        active_names = list(site_model_weights_dict.keys())
        assert len(active_names) > 0, "No active site weights to aggregate"

        if site_weights is None:
            num_samples_per_client = {}
            dataset_limit = self.remote_conf_data.get("data_form", {}).get("dataset_limit", None)
            dataset_name = self.remote_conf_data["data_form"]["dataset_name"]
            site_lookup = {s["instance_name"]: s for s in self.remote_sites}
            for sname in active_names:
                sinfo = site_lookup.get(sname, {})
                allowed_datasets = sinfo.get("allowed_datasets", [])
                identifiers = next(
                    (dataset["identifiers"] for dataset in allowed_datasets if dataset["name"] == dataset_name),
                    [],
                )
                n_id = max(len(identifiers), 1)
                num_samples_per_client[sname] = n_id if dataset_limit is None else min(n_id, dataset_limit)
            weights = {s: float(num_samples_per_client[s]) for s in active_names}
        else:
            weights = {s: float(site_weights.get(s, 1.0)) for s in active_names}

        total_w = sum(weights.values())
        if total_w <= 0.0:
            weights = {s: 1.0 for s in active_names}
            total_w = float(len(active_names))

        ref_w = site_model_weights_dict[active_names[0]]
        averaged = collections.OrderedDict()
        for k in ref_w.keys():
            acc = None
            for sname in active_names:
                t = site_model_weights_dict[sname][k].detach().cpu().float() * (weights[sname] / total_w)
                acc = t if acc is None else (acc + t)
            averaged[k] = acc.to(ref_w[k].dtype)

        return_model_weights_dict = collections.OrderedDict()
        for site in active_names:
            return_model_weights_dict[site] = {k: v.clone() for k, v in averaged.items()}
        return return_model_weights_dict

    def fed_dc(self, site_model_weights_dict=None, federated_round=None):
        """Federated daisy-chaining (guaranteed derangement permutation) with periodic aggregation."""
        did_any = False
        return_model_weights_dict = None
        if (federated_round % self.dc_rate) == (self.dc_rate - 1):
            site_keys = list(site_model_weights_dict.keys())
            if len(site_keys) >= 2:
                rng = random.Random(10007 + int(federated_round) * 31)
                order = list(site_keys)
                rng.shuffle(order)
                # Cyclic shift along shuffled ring guarantees strict derangement (dst != src for every site!)
                return_model_weights_dict = collections.OrderedDict()
                n = len(order)
                for idx, dst_site in enumerate(order):
                    src_site = order[(idx + 1) % n]
                    return_model_weights_dict[dst_site] = {
                        k: v.detach().cpu().clone() for k, v in site_model_weights_dict[src_site].items()
                    }
            else:
                return_model_weights_dict = collections.OrderedDict(
                    (s, {k: v.detach().cpu().clone() for k, v in w.items()})
                    for s, w in site_model_weights_dict.items()
                )
            did_any = True

        if (federated_round % self.agg_rate) == (self.agg_rate - 1):
            return_model_weights_dict = self.fed_avg(site_model_weights_dict)
            did_any = True

        if not did_any:
            raise ValueError("Error while FedDC: Neither Daisy Chaining nor Aggregation was computed!")
        return return_model_weights_dict

    def _save_model_weights(self, fname=None, model_weights=None):
        checkpoint = torch.load(str(fname), map_location=torch.device("cpu"), weights_only=False)
        os.remove(fname)
        checkpoint["network_weights"] = {k: v.detach().cpu().clone() for k, v in model_weights.items()}
        torch.save(checkpoint, str(fname))

    def save_model_weights(self, current_federated_round_dir=None, processed_site_model_weights_dict=None):
        last_fname = None
        for fname in sorted(current_federated_round_dir.rglob("checkpoint_final.pth")):
            modified_fname = str(fname).replace(str(current_federated_round_dir), "")
            site_name = modified_fname.split("/")[1]
            if site_name in processed_site_model_weights_dict:
                self._save_model_weights(str(fname), processed_site_model_weights_dict[site_name])
                last_fname = str(fname)
        return last_fname

    @timeit
    def upload_workflow_dir_to_minio_object(self, federated_round, tmp_central_site_info):
        minio_client = self.minioSession.get_client()
        bucket = self.remote_conf_data["project_form"]["s3_bucket"]

        # Pass 1: Tar, encrypt, and upload ALL active sites first!
        donor_encrypted_tar = None
        donor_next_obj = None
        donor_name = None
        for instance_name, tmp_site_info in tmp_central_site_info.items():
            if not tmp_site_info.get("file_paths"):
                continue
            for file_path, next_object_name in zip(tmp_site_info["file_paths"], tmp_site_info["next_object_names"]):
                file_path = file_path.replace("/from_client", "").replace("/from_server", "")
                file_dir = file_path.replace(".tar", "")
                KaapanaFederatedTrainingBase.apply_tar_action(file_path, file_dir)
                KaapanaFederatedTrainingBase.fernet_encryptfile(file_path, self.client_network["fernet_key"])
                next_object_name = next_object_name.replace("from_client", "from_server")
                minio_client.fput_object(
                    bucket,
                    next_object_name,
                    file_path,
                    audit_key=self.client_network["fernet_key"],
                    expect_encrypted=(self.client_network["fernet_key"] != "deactivated"),
                )
                if next_object_name.endswith("nnunet-training.tar"):
                    donor_encrypted_tar = file_path
                    donor_next_obj = next_object_name
                    donor_name = instance_name

        # Pass 2: Broadcast the already-encrypted donor checkpoint tar to any site that was offline this round!
        if donor_encrypted_tar is not None and donor_next_obj is not None and federated_round >= -1:
            for instance_name, tmp_site_info in tmp_central_site_info.items():
                if tmp_site_info.get("file_paths"):
                    continue
                alt_next = donor_next_obj.replace(f"/{donor_name}/", f"/{instance_name}/")
                minio_client.fput_object(
                    bucket,
                    alt_next,
                    donor_encrypted_tar,
                    audit_key=self.client_network["fernet_key"],
                    expect_encrypted=(self.client_network["fernet_key"] != "deactivated"),
                )

    @timeit
    def on_wait_for_jobs_end(self, federated_round):
        pass

    @timeit
    def central_steps(self, federated_round, tmp_central_site_info):
        self.download_minio_objects_to_workflow_dir(
            federated_round=federated_round, tmp_central_site_info=tmp_central_site_info
        )
        self.update_data(federated_round=federated_round, tmp_central_site_info=tmp_central_site_info)
        self.upload_workflow_dir_to_minio_object(
            federated_round=federated_round, tmp_central_site_info=tmp_central_site_info
        )

    @timeit
    def train_step(self, federated_round):
        if self.run_in_parallel is False:
            self.distribute_jobs(federated_round=federated_round)

        self.wait_for_jobs(federated_round=federated_round)
        tmp_central_site_info = {
            instance_name: dict(tmp_site_info)
            for instance_name, tmp_site_info in self.tmp_federated_site_info.items()
        }
        self.on_wait_for_jobs_end(federated_round=federated_round)
        self.create_recovery_conf(federated_round=federated_round)
        if (
            self.run_in_parallel is True
            and (federated_round + 1) < self.remote_conf_data["federated_form"]["federated_total_rounds"]
        ):
            self.distribute_jobs(federated_round=federated_round + 1)

        self.central_steps(federated_round=federated_round, tmp_central_site_info=tmp_central_site_info)

    def create_recovery_conf(self, federated_round):
        self.tmp_federated_site_info = {
            instance_name: {
                k: tmp_site_info.get(k) for k in ["from_previous_dag_run", "before_previous_dag_run"]
            }
            for instance_name, tmp_site_info in self.tmp_federated_site_info.items()
        }
        recovery_conf = {
            "remote": False,
            "dag_id": os.getenv("DAG_ID", "nnunet-federated"),
            "instance_names": [instance_name for instance_name in self.tmp_federated_site_info],
            "workflow_form": {
                **self.local_conf_data,
                **{f"external_schema_{k}": v for k, v in self.remote_conf_data.items()},
                "tmp_federated_site_info": self.tmp_federated_site_info,
            },
        }
        recovery_path = os.path.join(self.fl_working_dir, str(federated_round), "recovery_conf.json")
        os.makedirs(os.path.dirname(recovery_path), exist_ok=True)
        with open(recovery_path, "w", encoding="utf-8") as jsonData:
            json.dump(recovery_conf, jsonData, indent=2, sort_keys=True, ensure_ascii=True)

        minio_recovery_path = os.path.join(
            self.remote_conf_data["federated_form"]["federated_dir"],
            str(federated_round),
            "recovery_conf.json",
        )
        minio_client = self.minioSession.get_client()
        minio_client.fput_object(
            self.remote_conf_data["project_form"]["s3_bucket"],
            minio_recovery_path,
            recovery_path,
        )

    @timeit
    def train(self):
        for federated_round in range(
            self.federated_round_start,
            self.remote_conf_data["federated_form"]["federated_total_rounds"],
        ):
            self.train_step(federated_round=federated_round)
            if federated_round > 0:
                previous_fl_working_round_dir = os.path.join(self.fl_working_dir, str(federated_round - 1))
                if os.path.isdir(previous_fl_working_round_dir):
                    shutil.rmtree(previous_fl_working_round_dir)

    def clean_up_minio(self):
        minio_client = self.minioSession.get_client()
        minio_rmtree(
            minio_client,
            self.remote_conf_data["project_form"]["s3_bucket"],
            self.remote_conf_data["federated_form"]["federated_dir"],
        )
EOF

cat <<'EOF' > /workspace/fedrad/nnunet_federated/run_nnunet_federated.py
"""Federated 3D segmentation training workflow (privacy-preserving fingerprinting + class-aware robust FL)."""

import collections
import json
import math
import os
import shutil
from collections import OrderedDict
from pathlib import Path
from typing import Any, Dict, List

import numpy as np
import torch
from scipy import ndimage

from fedrad.kaapana_federated.KaapanaFederatedTraining import (
    KaapanaFederatedTrainingBase,
    timeit,
)
from fedrad.runtime.ct_features import calibrate_scan_hu_anatomical


HIST_BINS = 192
HIST_RANGE = (-1500.0, 900.0)


def _summarize_foreground(vals: np.ndarray) -> Dict[str, Any]:
    if vals.size == 0:
        return {
            "n_vox": 0,
            "mean": -300.0,
            "std": 150.0,
            "median": -300.0,
            "min": -800.0,
            "max": 100.0,
            "percentile_00_5": -700.0,
            "percentile_99_5": 80.0,
            "hist_counts": [0] * HIST_BINS,
            "hist_range": list(HIST_RANGE),
        }
    v = vals.astype(np.float64)
    p005, med, p995 = np.percentile(v, [0.5, 50.0, 99.5])
    counts, _ = np.histogram(np.clip(v, *HIST_RANGE), bins=HIST_BINS, range=HIST_RANGE)
    return {
        "n_vox": int(v.size),
        "mean": float(np.mean(v)),
        "std": float(np.std(v)),
        "median": float(med),
        "min": float(np.min(v)),
        "max": float(np.max(v)),
        "percentile_00_5": float(p005),
        "percentile_99_5": float(p995),
        "hist_counts": [int(c) for c in counts.tolist()],
        "hist_range": list(HIST_RANGE),
    }


def _quantile_from_histogram(counts: np.ndarray, hist_range, q: float, vmin: float, vmax: float) -> float:
    total = float(counts.sum())
    if total <= 0.0:
        return 0.5 * (vmin + vmax)
    # Interpolate the two order statistics even when their bins are
    # separated by an empty interval between tissue populations.
    pos = q * (total - 1)
    ranks = [math.floor(pos), math.ceil(pos)]
    bins = np.searchsorted(np.cumsum(counts), ranks, side="right")
    width = (hist_range[1] - hist_range[0]) / len(counts)
    lo, hi = np.clip(hist_range[0] + (bins + 0.5) * width, vmin, vmax)
    return float(lo + (hi - lo) * (pos - ranks[0]))


def extract_site_fingerprint(
    cases: List[Dict[str, Any]],
    site_name: str = "site",
    mode: str = "estimate",
) -> Dict[str, Any]:
    """Extract compact privacy-preserving fingerprint + per-class morphological/CCA quality summary."""
    shapes_after_crop = []
    spacings = []
    raw_fg_list = []
    cal_fg_list = []

    per_class_cc: Dict[int, List[float]] = {1: [], 2: [], 3: []}
    per_class_vox: Dict[int, int] = {1: 0, 2: 0, 3: 0}
    per_class_cases: Dict[int, int] = {1: 0, 2: 0, 3: 0}
    per_class_hu: Dict[int, List[float]] = {1: [], 2: [], 3: []}

    for case in cases:
        hu_raw = np.asarray(case["hu"], dtype=np.float32)
        hu_cal = calibrate_scan_hu_anatomical(hu_raw)
        obs = np.asarray(case["obs"], dtype=np.int64)
        sp = [float(s) for s in case["spacing"]]
        vox_vol = float(np.prod(sp))
        shapes_after_crop.append([int(x) for x in hu_raw.shape])
        spacings.append(sp)

        fg_m = obs > 0
        if fg_m.any():
            raw_fg_list.append(hu_raw[fg_m])
            cal_fg_list.append(hu_cal[fg_m])

        for c in (1, 2, 3):
            m = (obs == c)
            nv = int(m.sum())
            if nv > 0:
                per_class_vox[c] += nv
                per_class_cases[c] += 1
                _, n_cc = ndimage.label(m)
                vol_cm3 = max(nv * vox_vol / 1000.0, 0.05)
                per_class_cc[c].append(float(n_cc) / vol_cm3)
                per_class_hu[c].append(float(np.mean(hu_cal[m])))

    raw_fg = np.concatenate(raw_fg_list) if raw_fg_list else np.array([], dtype=np.float32)
    cal_fg = np.concatenate(cal_fg_list) if cal_fg_list else np.array([], dtype=np.float32)

    class_audit = {}
    for c in (1, 2, 3):
        class_audit[str(c)] = {
            "vox": int(per_class_vox[c]),
            "cases": int(per_class_cases[c]),
            "cc_density": round(float(np.median(per_class_cc[c])), 4) if per_class_cc[c] else 0.0,
            "mean_hu": round(float(np.median(per_class_hu[c])), 2) if per_class_hu[c] else None,
        }

    return {
        "site_name": site_name,
        "spacings": spacings,
        "shapes_after_crop": shapes_after_crop,
        "foreground_intensity_properties_per_channel": {"0": _summarize_foreground(raw_fg)},
        "calibrated_foreground_intensity_per_channel": {"0": _summarize_foreground(cal_fg)},
        "site_class_audit": class_audit,
        "median_relative_size_after_cropping": 1.0,
    }


def _compute_cross_site_class_reliability(all_audits: Dict[str, Dict[str, Any]]):
    sites = sorted(all_audits.keys())
    consensus_hu: Dict[int, float] = {}
    consensus_cc: Dict[int, float] = {}
    defaults_hu = {1: -20.0, 2: -435.0, 3: -10.0}

    for c in (1, 2, 3):
        cs = str(c)
        ccs = [
            float(all_audits[s][cs]["cc_density"])
            for s in sites
            if int(all_audits[s][cs]["vox"]) >= 20
        ]
        # Clean CCA baseline from lower quartile (resilient even when 50% of sites are fragmented auto!)
        consensus_cc[c] = float(np.percentile(ccs, 25.0)) if ccs else 4.0

        # Estimate consensus HU strictly over low-fragmentation sites so fragmented lung-air speckles
        # never drag the consensus HU away from clean manual annotations!
        clean_hus = [
            float(all_audits[s][cs]["mean_hu"])
            for s in sites
            if all_audits[s][cs]["mean_hu"] is not None
            and int(all_audits[s][cs]["vox"]) >= 20
            and float(all_audits[s][cs]["cc_density"]) <= max(consensus_cc[c] * 2.5, 12.0)
        ]
        if not clean_hus:
            clean_hus = [
                float(all_audits[s][cs]["mean_hu"])
                for s in sites
                if all_audits[s][cs]["mean_hu"] is not None and int(all_audits[s][cs]["vox"]) >= 20
            ]
        consensus_hu[c] = float(np.median(clean_hus)) if clean_hus else defaults_hu[c]

    class_weights: Dict[str, Dict[str, float]] = {s: {} for s in sites}
    class_quality: Dict[str, Dict[str, float]] = {s: {} for s in sites}
    for s in sites:
        for c in (1, 2, 3):
            cs = str(c)
            info = all_audits[s][cs]
            vox = int(info["vox"])
            if vox < 15 or info["mean_hu"] is None:
                class_quality[s][cs] = 0.0
                class_weights[s][cs] = 0.0
                continue
            cc_ratio = float(info["cc_density"]) / max(consensus_cc[c], 2.0)
            q_cc = math.exp(-0.55 * max(0.0, cc_ratio - 2.0))
            hu_diff = abs(float(info["mean_hu"]) - consensus_hu[c])
            q_hu = math.exp(-((max(0.0, hu_diff - 75.0) / 95.0) ** 2))
            q = float(q_cc * q_hu)
            class_quality[s][cs] = round(q, 5)
            sup = math.sqrt(min(vox, 4000) / 150.0)
            class_weights[s][cs] = round(float(q * sup) if q >= 0.20 else 0.0, 5)
    return class_weights, class_quality


class nnUNetFederatedTraining(KaapanaFederatedTrainingBase):
    @staticmethod
    def collect_intensity_properties(v_per_mod):
        num_modalities = len(v_per_mod)
        results = OrderedDict()
        for mod_id in range(num_modalities):
            results[mod_id] = OrderedDict()
            w = []
            for iv in v_per_mod[str(mod_id)]:
                w += iv
            percentiles = np.array((0.5, 50.0, 99.5))
            percentile_00_5, median, percentile_99_5 = np.percentile(w, percentiles)
            results[mod_id]["median"] = float(median)
            results[mod_id]["mean"] = float(np.mean(w))
            results[mod_id]["sd"] = float(np.std(w))
            results[mod_id]["mn"] = float(np.min(w))
            results[mod_id]["mx"] = float(np.max(w))
            results[mod_id]["percentile_99_5"] = float(percentile_99_5)
            results[mod_id]["percentile_00_5"] = float(percentile_00_5)
        return results

    def estimate_global_intensity_properties(self, intensities_per_mod):
        """Exact two-pass parallel pooled mean/sd + histogram-merged pooled quantile estimation."""
        results = {}
        for mod_id, all_intensities in intensities_per_mod.items():
            total_samples = 0.0
            total_sum = 0.0
            glob_min = float("inf")
            glob_max = float("-inf")
            merged_hist = None
            hist_range = HIST_RANGE

            for stats in all_intensities:
                n = float(stats.get("n_vox", stats.get("n", 0)))
                if n <= 0.0:
                    continue
                total_sum += float(stats["mean"]) * n
                total_samples += n
                glob_min = min(glob_min, float(stats["min"]))
                glob_max = max(glob_max, float(stats["max"]))
                if "hist_counts" in stats and stats["hist_counts"]:
                    hc = np.asarray(stats["hist_counts"], dtype=np.float64)
                    merged_hist = hc if merged_hist is None else (merged_hist + hc)
                    hist_range = stats.get("hist_range", HIST_RANGE)

            if total_samples <= 0.0:
                results[int(mod_id)] = {
                    "mn": -800.0,
                    "mx": 100.0,
                    "mean": -300.0,
                    "sd": 150.0,
                    "median": -300.0,
                    "percentile_00_5": -700.0,
                    "percentile_99_5": 80.0,
                }
                continue

            glob_mean = total_sum / total_samples

            # Exact parallel variance formula (second pass using final glob_mean!)
            total_var_num = 0.0
            w_med = 0.0
            w_p005 = 0.0
            w_p995 = 0.0
            for stats in all_intensities:
                n = float(stats.get("n_vox", stats.get("n", 0)))
                if n <= 0.0:
                    continue
                mean_i = float(stats["mean"])
                std_i = float(stats["std"])
                total_var_num += n * (std_i**2 + (mean_i - glob_mean) ** 2)
                w_med += float(stats["median"]) * n
                w_p005 += float(stats["percentile_00_5"]) * n
                w_p995 += float(stats["percentile_99_5"]) * n

            glob_std = math.sqrt(max(total_var_num / total_samples, 0.0))

            if merged_hist is not None and float(merged_hist.sum()) > 0.0:
                glob_p005 = _quantile_from_histogram(merged_hist, hist_range, 0.005, glob_min, glob_max)
                glob_median = _quantile_from_histogram(merged_hist, hist_range, 0.50, glob_min, glob_max)
                glob_p995 = _quantile_from_histogram(merged_hist, hist_range, 0.995, glob_min, glob_max)
            else:
                glob_p005 = w_p005 / total_samples
                glob_median = w_med / total_samples
                glob_p995 = w_p995 / total_samples

            results[int(mod_id)] = {
                "mn": float(glob_min),
                "mx": float(glob_max),
                "mean": float(glob_mean),
                "sd": float(glob_std),
                "median": float(glob_median),
                "percentile_00_5": float(glob_p005),
                "percentile_99_5": float(glob_p995),
            }
        return results

    def __init__(self, workflow_dir=None, backend=None):
        super().__init__(workflow_dir=workflow_dir, backend=backend)

        in_recovery = (
            "federated_round" in self.remote_conf_data["federated_form"]
            and int(self.remote_conf_data["federated_form"]["federated_round"]) > -1
        )

        if in_recovery:
            # Recovery conf already carries finalized federated_total_rounds & epochs_per_round!
            if "epochs_per_round" not in self.remote_conf_data["workflow_form"]:
                train_rounds = max(int(self.remote_conf_data["federated_form"]["federated_total_rounds"]) - 1, 1)
                self.remote_conf_data["workflow_form"]["epochs_per_round"] = max(
                    1, int(self.remote_conf_data["workflow_form"]["train_max_epochs"]) // train_rounds
                )
            self.remote_conf_data["workflow_form"]["prep_increment_step"] = ""
            self.remote_conf_data["workflow_form"]["train_continue"] = True
            if "nnunet-preprocess" in self.remote_conf_data["federated_form"].get("federated_operators", []):
                self.remote_conf_data["federated_form"]["federated_operators"].remove("nnunet-preprocess")
        else:
            train_rounds = int(self.remote_conf_data["federated_form"]["federated_total_rounds"])
            if int(self.remote_conf_data["workflow_form"]["train_max_epochs"]) % train_rounds != 0:
                raise ValueError("train_max_epochs has to be multiple of federated_total_rounds")
            self.remote_conf_data["workflow_form"]["epochs_per_round"] = int(
                int(self.remote_conf_data["workflow_form"]["train_max_epochs"]) // train_rounds
            )
            self.remote_conf_data["workflow_form"]["prep_increment_step"] = "to_dataset_properties"
            # Add final download-only synchronization round
            self.remote_conf_data["federated_form"]["federated_total_rounds"] = train_rounds + 1

        self.remote_conf_data["workflow_form"]["fed_global_fingerprint"] = self.remote_conf_data["federated_form"][
            "global_fingerprint"
        ]
        self.remote_conf_data["workflow_form"]["fed_num_clients"] = len(self.remote_conf_data["instance_names"])
        self._global_class_weights: Dict[str, Dict[str, float]] = {}
        self._global_class_quality: Dict[str, Dict[str, float]] = {}
        self._load_persisted_reliability()

    def _load_persisted_reliability(self):
        # Supports recovery runs seamlessly by loading global_dataset_fingerprint.json from MinIO or disk
        candidates = [
            Path(self.fl_working_dir) / "global_dataset_fingerprint.json",
            Path(self.workflow_dir).parent / "federated-operator" / "global_dataset_fingerprint.json",
        ]
        for c in candidates:
            if c.exists():
                with open(c, "r", encoding="utf-8") as f:
                    fp = json.load(f)
                self._global_class_weights = fp.get("site_class_weights", {})
                self._global_class_quality = fp.get("site_class_quality", {})
                return

    def _class_aware_aggregate(self, site_model_weights_dict, federated_round):
        active_sites = list(site_model_weights_dict.keys())
        if not self._global_class_weights:
            self._load_persisted_reliability()

        # Staleness attenuation per site based on round lag
        stale_decay = {}
        for s in active_sites:
            lag = int(self._last_round_metadata.get(s, {}).get("staleness", 0))
            stale_decay[s] = 1.0 / (1.0 + 0.85 * float(lag))

        # Shared encoder weights: trust ONLY clean Cons+GGO quality (do not let noisy-GGO/swapped sites pollute shared trunk!)
        shared_w = {}
        for s in active_sites:
            cw = self._global_class_weights.get(s, {"1": 1.0, "2": 1.0, "3": 1.0})
            cq = self._global_class_quality.get(s, {"1": 1.0, "2": 1.0, "3": 1.0})
            # Penalize shared contribution if major pathology annotations are corrupted
            major_clean = float(cw.get("1", 0.0)) + float(cw.get("2", 0.0))
            penalty = 1.0 if (float(cq.get("1", 1.0)) >= 0.35 and float(cq.get("2", 1.0)) >= 0.35) else 0.05
            shared_w[s] = max(0.02, major_clean * penalty) * stale_decay[s]
        tot_sh = sum(shared_w.values())

        ref_w = site_model_weights_dict[active_sites[0]]
        agg = collections.OrderedDict()
        prev_global = self._last_global_weights or ref_w

        # Re-gauge every client's per-class linear heads to canonical background=0 log-odds gauge:
        # w_c_rel = w_c - w_0 (eliminates cross-site softmax shift gauge drift when aggregating rare PE!)
        gauged = {}
        for s in active_sites:
            sd = {k: v.detach().cpu().float().clone() for k, v in site_model_weights_dict[s].items()}
            for prefix in ("class_heads", "direct_heads"):
                for suffix in ("weight", "bias"):
                    k0 = f"{prefix}.0.{suffix}"
                    if k0 in sd:
                        w0 = sd[k0].clone()
                        for c in (1, 2, 3):
                            kc = f"{prefix}.{c}.{suffix}"
                            if kc in sd:
                                sd[kc] = sd[kc] - w0
                        sd[k0] = torch.zeros_like(w0)
            gauged[s] = sd

        for k in ref_w.keys():
            if k.startswith("class_heads.0.") or k.startswith("direct_heads.0."):
                agg[k] = torch.zeros_like(ref_w[k])
                continue

            matched_c = None
            for c in (1, 2, 3):
                if k.startswith(f"class_heads.{c}.") or k.startswith(f"direct_heads.{c}."):
                    matched_c = c
                    break

            if matched_c is not None:
                cs = str(matched_c)
                ws = {
                    s: float(self._global_class_weights.get(s, {}).get(cs, 1.0)) * stale_decay[s]
                    for s in active_sites
                }
                tw = sum(ws.values())
                if tw > 1e-6:
                    acc = sum(gauged[s][k] * (ws[s] / tw) for s in active_sites)
                    agg[k] = acc.to(ref_w[k].dtype)
                else:
                    agg[k] = prev_global[k].detach().cpu().clone()
            elif k.startswith("spatial_refine."):
                out_t = prev_global[k].detach().cpu().float().clone()
                out_t[0] = sum(gauged[s][k][0] * (shared_w[s] / tot_sh) for s in active_sites)
                for c in (1, 2, 3):
                    cs = str(c)
                    ws = {
                        s: float(self._global_class_weights.get(s, {}).get(cs, 1.0)) * stale_decay[s]
                        for s in active_sites
                    }
                    tw = sum(ws.values())
                    if tw > 1e-6:
                        out_t[c] = sum(gauged[s][k][c] * (ws[s] / tw) for s in active_sites)
                agg[k] = out_t.to(ref_w[k].dtype)
            else:
                acc = sum(gauged[s][k] * (shared_w[s] / tot_sh) for s in active_sites)
                agg[k] = acc.to(ref_w[k].dtype)

        self._last_global_weights = {k: v.clone() for k, v in agg.items()}
        out = collections.OrderedDict()
        for s in active_sites:
            out[s] = {k: v.clone() for k, v in agg.items()}
        return out

    @timeit
    def update_data(self, federated_round, tmp_central_site_info):
        if federated_round == -2:
            preprocessing_path = Path(os.path.join(self.fl_working_dir, str(federated_round)))
            clients_raw_props: Dict[str, List[Dict[str, Any]]] = {}
            clients_cal_props: Dict[str, List[Dict[str, Any]]] = {}
            all_site_audits: Dict[str, Dict[str, Any]] = {}
            dataset_fingerprints_files = []
            concat_dataset_fingerprints = None

            for idx, fname in enumerate(sorted(preprocessing_path.rglob("dataset_fingerprint.json"))):
                if "nnUNet_preprocessed" not in str(fname):
                    continue
                dataset_fingerprints_files.append(fname)
                with open(fname, "rb") as f:
                    fp = json.load(f)

                sname = fp.get("site_name") or str(fname).replace(str(preprocessing_path), "").split("/")[1]
                if "site_class_audit" in fp:
                    all_site_audits[sname] = fp["site_class_audit"]

                if concat_dataset_fingerprints is None:
                    concat_dataset_fingerprints = {
                        "spacings": list(fp.get("spacings", [])),
                        "shapes_after_crop": list(fp.get("shapes_after_crop", [])),
                        "foreground_intensity_properties_per_channel": {},
                        "calibrated_foreground_intensity_per_channel": {},
                        "median_relative_size_after_cropping": fp.get("median_relative_size_after_cropping", 1.0),
                    }
                else:
                    concat_dataset_fingerprints["spacings"].extend(fp.get("spacings", []))
                    concat_dataset_fingerprints["shapes_after_crop"].extend(fp.get("shapes_after_crop", []))

                # Correctly append THIS client's intensity stats (fixing client-0 overwrite bug!)
                for mod_id, stats in fp.get("foreground_intensity_properties_per_channel", {}).items():
                    entry = dict(stats)
                    entry.setdefault("n", len(fp.get("spacings", [])))
                    clients_raw_props.setdefault(mod_id, []).append(entry)

                for mod_id, stats in fp.get("calibrated_foreground_intensity_per_channel", {}).items():
                    entry = dict(stats)
                    entry.setdefault("n", len(fp.get("spacings", [])))
                    clients_cal_props.setdefault(mod_id, []).append(entry)

            datasets = []
            for fname in sorted(preprocessing_path.rglob("dataset.json")):
                with open(fname, "rb") as f:
                    datasets.append(json.load(f))
            if datasets:
                ref_channels = datasets[0]["channel_names"]
                ref_labels = datasets[0]["labels"]
                for ds in datasets[1:]:
                    assert ref_channels == ds["channel_names"]
                    assert ref_labels == ds["labels"]

            # Compute exact pooled global intensity properties (raw + anatomically calibrated)
            raw_global = self.estimate_global_intensity_properties(clients_raw_props)
            for mod_id in clients_raw_props:
                concat_dataset_fingerprints["foreground_intensity_properties_per_channel"][str(mod_id)] = raw_global[
                    int(mod_id)
                ]
            if clients_cal_props:
                cal_global = self.estimate_global_intensity_properties(clients_cal_props)
                for mod_id in clients_cal_props:
                    concat_dataset_fingerprints["calibrated_foreground_intensity_per_channel"][str(mod_id)] = cal_global[
                        int(mod_id)
                    ]

            # Synchronized physical target spacing (median per axis across all scans)
            sp_arr = np.asarray(concat_dataset_fingerprints["spacings"], dtype=np.float64)
            concat_dataset_fingerprints["target_spacing"] = [
                round(float(np.median(sp_arr[:, ax])), 4) for ax in range(3)
            ]

            # Cross-site per-class quality & reliability profiling
            if all_site_audits:
                cw, cq = _compute_cross_site_class_reliability(all_site_audits)
                concat_dataset_fingerprints["site_class_weights"] = cw
                concat_dataset_fingerprints["site_class_quality"] = cq
                concat_dataset_fingerprints["site_class_audits"] = all_site_audits
                self._global_class_weights = cw
                self._global_class_quality = cq

            for fname in dataset_fingerprints_files:
                with open(fname, "w", encoding="utf-8") as f:
                    json.dump(concat_dataset_fingerprints, f, indent=2, sort_keys=True)

            with open(os.path.join(self.fl_working_dir, "global_dataset_fingerprint.json"), "w", encoding="utf-8") as f:
                json.dump(concat_dataset_fingerprints, f, indent=2, sort_keys=True)

            for instance_name, tmp_site_info in tmp_central_site_info.items():
                if not tmp_site_info["file_paths"]:
                    continue
                nnunet_training_file_path = tmp_site_info["file_paths"][0].replace(
                    "nnunet-preprocess", "nnunet-training"
                )
                nnunet_training_dir = nnunet_training_file_path.replace(".tar", "")
                Path(nnunet_training_dir).mkdir(exist_ok=True)
                tmp_site_info["file_paths"].append(nnunet_training_file_path)
                nnunet_training_next_object_name = tmp_site_info["next_object_names"][0].replace(
                    "nnunet-preprocess", "nnunet-training"
                )
                tmp_site_info["next_object_names"].append(nnunet_training_next_object_name)
        else:
            current_federated_round_dir = Path(os.path.join(self.fl_working_dir, str(federated_round)))
            site_model_weights_dict = self.load_model_weights(current_federated_round_dir)
            if federated_round == -1:
                # Synchronized identical model initialization across all sites
                processed_site_model_weights_dict = self.fed_avg(
                    site_model_weights_dict,
                    site_weights={s: 1.0 for s in site_model_weights_dict},
                )
                first_k = next(iter(processed_site_model_weights_dict.keys()))
                self._last_global_weights = {
                    k: v.clone() for k, v in processed_site_model_weights_dict[first_k].items()
                }
            elif self.aggregation_strategy == "fedavg":
                processed_site_model_weights_dict = self._class_aware_aggregate(
                    site_model_weights_dict, federated_round
                )
            elif self.aggregation_strategy == "feddc":
                if (federated_round % self.agg_rate) == (self.agg_rate - 1):
                    processed_site_model_weights_dict = self._class_aware_aggregate(
                        site_model_weights_dict, federated_round
                    )
                else:
                    processed_site_model_weights_dict = self.fed_dc(site_model_weights_dict, federated_round)
            else:
                raise ValueError("Aggregation strategy must be 'fedavg' or 'feddc'.")

            fname = self.save_model_weights(current_federated_round_dir, processed_site_model_weights_dict)

            if self.remote_conf_data["federated_form"]["federated_total_rounds"] == federated_round + 1:
                first_site = next(iter(processed_site_model_weights_dict.keys()))
                src = current_federated_round_dir / first_site / "nnunet-training"
                dst = os.path.join(self.workflow_dir, "nnunet-training")
                if os.path.exists(dst):
                    shutil.rmtree(dst)
                shutil.copytree(src=src, dst=dst)
                ds_src = os.path.join(os.path.dirname(fname), "dataset.json")
                if os.path.exists(ds_src):
                    shutil.copyfile(src=ds_src, dst=os.path.join(dst, "dataset.json"))

    @timeit
    def on_wait_for_jobs_end(self, federated_round):
        if federated_round == -2:
            if "nnunet-training" in self.remote_conf_data["federated_form"]["skip_operators"]:
                self.remote_conf_data["federated_form"]["skip_operators"].remove("nnunet-training")
            self.remote_conf_data["federated_form"]["skip_operators"] = self.remote_conf_data["federated_form"][
                "skip_operators"
            ] + ["get-input-data", "seg-check"]
            self.remote_conf_data["workflow_form"]["prep_increment_step"] = "from_dataset_properties"
        elif federated_round == -1:
            if "nnunet-preprocess" in self.remote_conf_data["federated_form"]["federated_operators"]:
                self.remote_conf_data["federated_form"]["federated_operators"].remove("nnunet-preprocess")
            self.remote_conf_data["workflow_form"]["prep_increment_step"] = ""
        else:
            self.remote_conf_data["workflow_form"]["train_continue"] = True
            self.run_in_parallel = False
EOF

cat <<'EOF' > /workspace/fedrad/runtime/seg_model.py
"""Deterministic 3D volumetric segmentation network and partial-label/noise-robust local/FL trainer."""

from __future__ import annotations

from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from fedrad.runtime.ct_features import (
    extract_ct_features,
    resample_label_to_shape,
    resample_probs_to_shape,
)


NUM_CLASSES = 4  # 0: background, 1: Cons, 2: GGO, 3: PE


class FedRad3DSegNet(nn.Module):
    """Lightweight deterministic 3D volumetric segmentation network with canonical background=0
    log-odds gauge, decoupled per-class heads, and 3D neighborhood mean-field spatial refinement.
    """

    def __init__(self, c_in: int = 21, hidden: int = 16, n_classes: int = NUM_CLASSES):
        super().__init__()
        self.c_in = int(c_in)
        self.hidden = int(hidden)
        self.n_classes = int(n_classes)
        self.shared_proj = nn.Linear(self.c_in, self.hidden)
        self.shared_norm = nn.LayerNorm(self.hidden)
        self.class_heads = nn.ModuleList([nn.Linear(self.hidden, 1) for _ in range(self.n_classes)])
        self.direct_heads = nn.ModuleList([nn.Linear(self.c_in, 1) for _ in range(self.n_classes)])
        self.spatial_refine = nn.Linear(self.n_classes, self.n_classes)

        # Canonical log-odds gauge: background head fixed at 0 so per-class heads represent
        # exact gauge-invariant log(P(c)/P(bg)) across non-IID & partial-label hospital sites.
        with torch.no_grad():
            for mod in (self.class_heads[0], self.direct_heads[0]):
                mod.weight.zero_()
                mod.bias.zero_()
            for c in range(1, self.n_classes):
                self.direct_heads[c].bias.fill_(-2.0)
            # Include a dependent-fluid logit even when only one institution
            # has positive labels. It is updated locally like every other head.
            if c_in >= 25:
                self.direct_heads[3].weight[0,22] = 4.
                self.direct_heads[3].weight[0,24] = 1.
                self.direct_heads[2].weight[0,15] = 2.
                self.direct_heads[1].weight[0,16] = 1.
                self.direct_heads[1].weight[0,21] = 1.
            self.spatial_refine.weight.copy_(0.25 * torch.eye(self.n_classes))
            self.spatial_refine.bias.zero_()
        for mod in (self.class_heads[0], self.direct_heads[0]):
            for param in mod.parameters():
                param.requires_grad_(False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, C, D, H, W = x.shape
        xf = x.permute(0, 2, 3, 4, 1).reshape(-1, C)
        h = F.silu(self.shared_norm(self.shared_proj(xf)))
        z0 = torch.zeros((xf.shape[0], 1), dtype=xf.dtype, device=xf.device)
        fg = [self.class_heads[c](h) + self.direct_heads[c](xf) for c in range(1, self.n_classes)]
        raw_f = torch.cat([z0] + fg, dim=-1)
        raw = raw_f.reshape(B, D, H, W, self.n_classes).permute(0, 4, 1, 2, 3).contiguous()
        nbr = F.avg_pool3d(raw, kernel_size=3, stride=1, padding=1)
        nbr_f = nbr.permute(0, 2, 3, 4, 1).reshape(-1, self.n_classes)
        ref = self.spatial_refine(nbr_f).reshape(B, D, H, W, self.n_classes).permute(0, 4, 1, 2, 3).contiguous()
        out = raw + 0.30 * ref
        return out - out[:, 0:1]


def build_model_from_meta(meta: Optional[Dict[str, Any]] = None) -> FedRad3DSegNet:
    meta = meta or {}
    return FedRad3DSegNet(
        c_in=int(meta.get("c_in", 21)),
        hidden=int(meta.get("hidden", 16)),
        n_classes=int(meta.get("n_classes", NUM_CLASSES)),
    )


def prepare_site_cases(
    cases: List[Dict[str, Any]],
    global_fp: Dict[str, Any],
    site_name: str = "site",
) -> List[Dict[str, Any]]:
    prepared = []
    for case in cases:
        feats, orig_shape = extract_ct_features(case["hu"], case["spacing"], global_fp)
        obs_r = resample_label_to_shape(case["obs"], feats.shape[1:]) if "obs" in case else None
        # Limit training batches to the thoracic ROI. Inference is full FOV.
        crop = tuple(slice(int(n*.15),n-int(n*.15)) for n in orig_shape)
        feats = feats[(slice(None),)+crop]
        if obs_r is not None:
            obs_r = obs_r[crop]
        prepared.append(
            {
                "case_id": case["case_id"],
                "features": feats,
                "obs": obs_r,
                "orig_shape": orig_shape,
                "spacing": tuple(float(s) for s in case["spacing"]),
            }
        )
    return prepared


def init_site_model(
    global_fp: Dict[str, Any],
    site_name: str = "site",
    seed: int = 42,
) -> Dict[str, Any]:
    torch.manual_seed(int(seed))
    dummy = np.full((12, 16, 16), -750.0, dtype=np.float32)
    f_dummy, _ = extract_ct_features(dummy, (1.5, 1.25, 1.25), global_fp)
    c_in = int(f_dummy.shape[0])
    net = FedRad3DSegNet(c_in=c_in, hidden=16, n_classes=NUM_CLASSES)
    meta = {"c_in": c_in, "hidden": 16, "n_classes": NUM_CLASSES}
    # Partially compensate for classes that some institutions never annotate.
    # Preserve the correction in the model for zero-shot checkpoint replay.
    audits = global_fp.get("site_class_audits", {})
    if audits:
        counts = [sum(a[str(c)]["cases"] > 0 for a in audits.values()) for c in (1, 2, 3)]
        meta["coverage_bias"] = [0.] + [.5 * np.log(len(audits) / n).item() if n else 0. for n in counts]
    return {
        "network_weights": {k: v.detach().cpu().clone() for k, v in net.state_dict().items()},
        "model_meta": meta,
        "site_name": site_name,
    }


def _class_balanced_partial_loss(
    logits: torch.Tensor,
    target: torch.Tensor,
    active_classes: set,
    corrupted_classes: set,
) -> torch.Tensor:
    """Decoupled class-balanced partial-label loss (one-vs-rest calibrated BCE + Soft Dice + clean CE)."""
    losses = []
    for c in (1, 2, 3):
        if c not in active_classes:
            continue
        t_c = (target == c).float()
        n_pos = float(t_c.sum())
        if n_pos < 1.0:
            continue
        if c == 3 or not corrupted_classes:
            valid = torch.ones_like(t_c)
        else:
            valid = torch.ones_like(t_c)
            for cc in corrupted_classes:
                valid = valid * (target != cc).float()
        n_neg = float(((1.0 - t_c) * valid).sum())
        if c == 3 and corrupted_classes:
            # Beat max(bg, Cons, GGO) using detached global Cons/GGO logits as hard negative competition
            other_idx = [j for j in range(NUM_CLASSES) if j != c]
        else:
            other_idx = [0] + [j for j in (1, 2, 3) if j != c and j in active_classes]
        margin = logits[:, c] - torch.logsumexp(logits[:, other_idx].detach(), dim=1)
        # Volume-calibrated positive weighting prevents BOTH PE FN collapse and over-segmentation
        scale_w = 1.05 if (corrupted_classes and c == 3) else 0.85
        pos_w = torch.tensor(float(np.clip(scale_w * np.sqrt(max(n_neg, 1.0) / n_pos), 2.0, 11.0)), dtype=torch.float32)
        bce_map = F.binary_cross_entropy_with_logits(margin, t_c, pos_weight=pos_w, reduction="none")
        bce = (bce_map * valid).sum() / torch.clamp(valid.sum(), min=1.0)
        p_c = torch.sigmoid(margin) * valid
        inter = (p_c * t_c).sum()
        dice = 1.0 - (2.0 * inter + 1.0) / (p_c.sum() + t_c.sum() + 1.0)
        losses.append(0.40 * bce + 0.60 * dice)

    if not corrupted_classes and len(active_classes) >= 2:
        masked = logits.clone()
        for c in (1, 2, 3):
            if c not in active_classes:
                masked[:, c] = -1e4
        cw = torch.tensor([0.30, 1.5, 1.5, 2.8], dtype=torch.float32)
        ce = F.cross_entropy(masked, target, weight=cw)
        if losses:
            return 0.40 * ce + 0.60 * torch.stack(losses).mean()
        return ce
    return torch.stack(losses).mean() if losses else (logits * 0.0).sum()


def _train_on_prepared(
    net: FedRad3DSegNet,
    prepared_cases: List[Dict[str, Any]],
    epochs: int = 5,
    lr: float = 5.5e-2,
    global_ref: Optional[Dict[str, torch.Tensor]] = None,
    site_class_quality: Optional[Dict[str, float]] = None,
) -> float:
    if not prepared_cases:
        return 0.0
    shapes = {item["features"].shape[1:] for item in prepared_cases}
    can_batch = (len(shapes) == 1)
    if can_batch:
        x_batch = torch.from_numpy(np.stack([item["features"] for item in prepared_cases], axis=0))
        y_batch = torch.from_numpy(np.stack([item["obs"] for item in prepared_cases], axis=0))
        vox_counts = {c: int((y_batch == c).sum()) for c in (1, 2, 3)}
    else:
        vox_counts = {c: sum(int((item["obs"] == c).sum()) for item in prepared_cases) for c in (1, 2, 3)}

    active = {0}
    corrupted = set()
    for c in (1, 2, 3):
        q = 1.0 if site_class_quality is None else float(site_class_quality.get(str(c), 1.0))
        if vox_counts[c] >= 12:
            if q >= 0.25:
                active.add(c)
            else:
                corrupted.add(c)

    if len(active) <= 1:
        return 0.0

    # Freeze shared encoder on sites with corrupted Cons/GGO so clean PE head stays aligned with federation
    freeze_shared = (global_ref is not None) and bool(corrupted & {1, 2})
    for name, param in net.named_parameters():
        if name.startswith("class_heads.0.") or name.startswith("direct_heads.0."):
            param.requires_grad_(False)
        elif freeze_shared and name.startswith("shared_"):
            param.requires_grad_(False)
        else:
            param.requires_grad_(True)

    opt = torch.optim.AdamW([p for p in net.parameters() if p.requires_grad], lr=lr, weight_decay=1e-4)
    net.train()
    last_loss = 0.0
    n_steps = max(int(epochs), 6) if global_ref is not None else max(int(epochs), 14)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=n_steps, eta_min=lr * 0.25)
    for _ in range(n_steps):
        opt.zero_grad()
        if can_batch:
            loss = _class_balanced_partial_loss(net(x_batch), y_batch, active, corrupted)
        else:
            acc = 0.0
            for item in prepared_cases:
                x = torch.from_numpy(item["features"][None])
                y = torch.from_numpy(item["obs"][None])
                acc = acc + _class_balanced_partial_loss(net(x), y, active, corrupted)
            loss = acc / float(len(prepared_cases))
        if global_ref is not None:
            prox = 0.0
            for name, param in net.named_parameters():
                if param.requires_grad:
                    prox = prox + ((param - global_ref[name]) ** 2).sum()
            loss = loss + 0.005 * prox
        loss.backward()
        opt.step()
        sched.step()
        last_loss = float(loss.detach().item())
    return last_loss


def local_train_round(
    checkpoint: Dict[str, Any],
    prepared_cases: List[Dict[str, Any]],
    global_fp: Dict[str, Any],
    site_name: str,
    federated_round: int,
    epochs_per_round: int = 4,
    seed: int = 42,
) -> Tuple[Dict[str, Any], Dict[str, Any]]:
    torch.manual_seed(int(seed))
    meta = checkpoint.get("model_meta") or {
        "c_in": int(prepared_cases[0]["features"].shape[0]),
        "hidden": 16,
        "n_classes": NUM_CLASSES,
    }
    net = build_model_from_meta(meta)
    global_ref = {k: v.detach().cpu().clone() for k, v in checkpoint["network_weights"].items()}
    net.load_state_dict(global_ref)
    site_qual = global_fp.get("site_class_quality", {}).get(site_name)
    # Smooth round-wise LR decay eliminates late-round overshoot & cross-seed variance
    round_lr = max(0.015, 0.060 * (0.76 ** max(int(federated_round), 0)))
    loss_val = _train_on_prepared(
        net,
        prepared_cases,
        epochs=epochs_per_round,
        lr=round_lr,
        global_ref=global_ref,
        site_class_quality=site_qual,
    )
    out_ckpt = {
        "network_weights": {k: v.detach().cpu().clone() for k, v in net.state_dict().items()},
        "model_meta": meta,
        "site_name": site_name,
    }
    metrics = {"loss/train": loss_val, "epoch": int(federated_round), "fold": 0}
    return out_ckpt, metrics


def train_local_model(
    cases: List[Dict[str, Any]],
    global_fp: Dict[str, Any],
    site_name: str,
    total_epochs: int = 14,
    seed: int = 42,
) -> Dict[str, Any]:
    torch.manual_seed(int(seed))
    prepared = prepare_site_cases(cases, global_fp, site_name=site_name)
    ckpt = init_site_model(global_fp, site_name=site_name, seed=seed)
    net = build_model_from_meta(ckpt["model_meta"])
    net.load_state_dict(ckpt["network_weights"])
    site_qual = global_fp.get("site_class_quality", {}).get(site_name)
    _train_on_prepared(net, prepared, epochs=total_epochs, lr=5.5e-2, global_ref=None, site_class_quality=site_qual)
    ckpt["network_weights"] = {k: v.detach().cpu().clone() for k, v in net.state_dict().items()}
    return ckpt


def predict_from_features(
    checkpoint: Dict[str, Any],
    feats: np.ndarray,
    orig_shape: Sequence[int],
) -> np.ndarray:
    meta = checkpoint.get("model_meta") or {"c_in": int(feats.shape[0]), "hidden": 16, "n_classes": NUM_CLASSES}
    net = build_model_from_meta(meta)
    net.load_state_dict(checkpoint["network_weights"])
    net.eval()
    with torch.no_grad():
        x = torch.from_numpy(feats[None])
        logits = net(x)[0]
        if "coverage_bias" in meta:
            logits = logits + logits.new_tensor(meta["coverage_bias"])[:, None, None, None]
        probs = F.softmax(logits, dim=0).cpu().numpy()
    return resample_probs_to_shape(probs, orig_shape)


def predict_volume_probs(
    checkpoint: Dict[str, Any],
    hu: np.ndarray,
    spacing: Sequence[float],
    global_fp: Dict[str, Any],
) -> np.ndarray:
    feats, orig_shape = extract_ct_features(hu, spacing, global_fp)
    return predict_from_features(checkpoint, feats, orig_shape)
EOF

cat <<'EOF' > /workspace/fedrad/nnunet_pipeline/ensemble.py
"""Multi-model probability ensembling, calibrated per-class specialization, and physical-volume 3D decoding."""

from __future__ import annotations

import itertools
import json
import os
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
from scipy import ndimage

from fedrad.runtime.ct_features import extract_ct_features
from fedrad.runtime.seg_model import predict_from_features, predict_volume_probs


def check_seg_info(inference_dir: str, global_seg_info: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    seg_info_file = os.path.join(inference_dir, "seg_info.json")
    assert os.path.exists(seg_info_file), f"Missing seg_info.json in {inference_dir}"
    with open(seg_info_file, "r", encoding="utf-8") as f:
        new_seg_infos = json.load(f)
    assert "seg_info" in new_seg_infos

    new_dict = {}
    for entry in new_seg_infos["seg_info"]:
        new_dict[str(entry["label_name"])] = int(entry["label_int"])

    for existing in global_seg_info:
        if new_dict == existing["seg_info"]:
            existing["inference_dirs"].append(inference_dir)
            return global_seg_info

    global_seg_info.append(
        {
            "seg_file_path": seg_info_file,
            "inference_dirs": [inference_dir],
            "seg_info": new_dict,
        }
    )
    return global_seg_info


def ensemble_probability_maps(
    prob_maps: Sequence[np.ndarray],
    weights: Optional[Sequence[float]] = None,
) -> np.ndarray:
    assert len(prob_maps) > 0, "prob_maps must be non-empty"
    if weights is None:
        w = np.full(len(prob_maps), 1.0 / len(prob_maps), dtype=np.float32)
    else:
        w = np.asarray(weights, dtype=np.float32)
        s = float(w.sum())
        w = w / s if s > 0 else np.full(len(prob_maps), 1.0 / len(prob_maps), dtype=np.float32)
    out = np.zeros_like(prob_maps[0], dtype=np.float32)
    for wi, pm in zip(w, prob_maps):
        out += float(wi) * np.asarray(pm, dtype=np.float32)
    out = np.clip(out, 1e-6, 1.0)
    out /= out.sum(axis=0, keepdims=True)
    return out


def ensemble_model_combinations(
    inference_dirs: Sequence[str],
    output_dir: str,
    pred_min_combination: Optional[int] = None,
) -> Dict[str, Any]:
    """Enumerate valid model combinations and average ONLY each combination's member probability maps."""
    global_seg_info: List[Dict[str, Any]] = []
    for d in sorted(inference_dirs):
        if os.path.isdir(d):
            check_seg_info(d, global_seg_info)
    assert len(global_seg_info) > 0
    if len(global_seg_info) > 1:
        global_seg_info = sorted(global_seg_info, key=lambda k: len(k["inference_dirs"]), reverse=True)
    ensemble_dirs = global_seg_info[0]["inference_dirs"]
    assert len(ensemble_dirs) >= 2, "Need at least 2 compatible model directories"

    min_comb = pred_min_combination if pred_min_combination is not None else len(ensemble_dirs)
    min_comb = max(2, int(min_comb))
    model_combinations: List[List[str]] = []
    for L in range(min_comb, len(ensemble_dirs) + 1):
        for subset in itertools.combinations(ensemble_dirs, L):
            model_combinations.append(list(subset))

    out_path = Path(output_dir)
    out_path.mkdir(parents=True, exist_ok=True)
    case_names = sorted(p.name for p in Path(ensemble_dirs[0]).glob("*.npz"))

    for comb_idx, model_combination in enumerate(model_combinations):
        for cname in case_names:
            probs = [np.load(os.path.join(d, cname))["probabilities"] for d in model_combination]
            merged = ensemble_probability_maps(probs)
            stem = cname.replace(".npz", "")
            np.savez_compressed(str(out_path / f"{stem}_combination_{comb_idx}.npz"), probabilities=merged)

    with open(out_path / "model_combinations.json", "w", encoding="utf-8") as f:
        json.dump(model_combinations, f, indent=2)
    return {"model_combinations": model_combinations, "cases": case_names}


def decode_segmentation_mask(probs: np.ndarray, spacing: Sequence[float]) -> np.ndarray:
    """Physical-volume (mm^3) & peak-confidence 3D connected-component decoding.

    Suppresses isolated low-confidence speckle FPs that explode HSD while preserving
    genuine small PE/lesion components across thin-slice and thick-slice scanners.
    """
    vox_vol = float(np.prod([float(s) for s in spacing]))
    pred = np.argmax(probs, axis=0).astype(np.int64)
    cleaned = np.zeros_like(pred)

    min_vol_mm3 = {1: 22.0, 2: 26.0, 3: 16.0}
    min_peak_p = {1: 0.50, 2: 0.46, 3: 0.40}

    for c in (1, 2, 3):
        m = (pred == c)
        if not m.any():
            continue
        lbl, n_cc = ndimage.label(m)
        kept = 0
        best_comp = None
        best_score = -1.0
        for idx in range(1, n_cc + 1):
            comp = (lbl == idx)
            vol_mm3 = float(comp.sum()) * vox_vol
            peak_p = float(probs[c][comp].max())
            mean_p = float(probs[c][comp].mean())
            score = vol_mm3 * mean_p
            if score > best_score:
                best_score = score
                best_comp = (comp, vol_mm3, peak_p)
            if vol_mm3 >= min_vol_mm3[c] and peak_p >= min_peak_p[c]:
                cleaned[comp] = c
                kept += 1
        if kept == 0 and best_comp is not None:
            comp, vol_mm3, peak_p = best_comp
            if vol_mm3 >= 0.45 * min_vol_mm3[c] and peak_p >= 0.60:
                cleaned[comp] = c
    return cleaned


def _compute_site_class_betas(site_context: Dict[str, Any]) -> Dict[int, float]:
    """Compute cached per-class specialization blend weights beta_c in [0, 0.65] for local model."""
    if "_cached_spec_betas" in site_context:
        return site_context["_cached_spec_betas"]

    train_cases = site_context.get("train_cases", [])
    global_fp = site_context.get("global_fp", {})
    sname = site_context.get("site_name", "")
    local_ckpt = site_context.get("local_ckpt")
    fl_ckpt = site_context.get("fl_ckpt")

    n_tr = len(train_cases)
    if n_tr < 3 or local_ckpt is None or fl_ckpt is None:
        betas = {0: 0.0, 1: 0.0, 2: 0.0, 3: 0.0}
        site_context["_cached_spec_betas"] = betas
        return betas

    site_qual = global_fp.get("site_class_quality", {}).get(sname, {})
    site_audit = global_fp.get("site_class_audits", {}).get(sname, {})

    # Precompute features once per training case, then predict both local & FL
    cached_feats = [extract_ct_features(c["hu"], c["spacing"], global_fp) for c in train_cases]
    p_locs = [predict_from_features(local_ckpt, f, osh) for f, osh in cached_feats]
    p_fls = [predict_from_features(fl_ckpt, f, osh) for f, osh in cached_feats]

    betas: Dict[int, float] = {0: 0.12}
    for c in (1, 2, 3):
        cs = str(c)
        vox_c = sum(int((case["obs"] == c).sum()) for case in train_cases)
        cases_c = sum(1 for case in train_cases if int((case["obs"] == c).sum()) >= 12)
        q_c = float(site_qual.get(cs, 1.0)) if site_qual else 1.0
        cc_d = float(site_audit.get(cs, {}).get("cc_density", 1.0)) if site_audit else 1.0

        # Protect weak / scarce / fragmented / rare-PE classes from bad local model drag!
        if cases_c < 3 or vox_c < 140 or q_c < 0.45 or cc_d > 18.0:
            betas[c] = 0.0
            continue

        shrink = min(1.0, (cases_c - 2) / 5.0) * min(1.0, n_tr / 8.0)
        d_loc, d_fl = [], []
        for case, pl, pf in zip(train_cases, p_locs, p_fls):
            t = (case["obs"] == c).astype(np.float32)
            if float(t.sum()) < 12.0:
                continue
            d_loc.append(float(2.0 * (pl[c] * t).sum() / (pl[c].sum() + t.sum() + 1.0)))
            d_fl.append(float(2.0 * (pf[c] * t).sum() / (pf[c].sum() + t.sum() + 1.0)))
        adv = float(np.mean(d_loc) - np.mean(d_fl)) if d_loc else -0.5
        # Correct for in-sample local overfitting optimism (~0.04) before blending heavily
        beta = float(np.clip(0.10 + 1.85 * max(0.0, adv - 0.04), 0.0, 0.58)) * shrink
        betas[c] = beta

    site_context["_cached_spec_betas"] = betas
    return betas


def specialize_predictions(
    fl_probs: np.ndarray,
    local_probs: np.ndarray,
    site_context: Optional[Dict[str, Any]] = None,
    spacing: Sequence[float] = (1.5, 1.25, 1.25),
) -> Tuple[np.ndarray, np.ndarray]:
    """Per-class reliability-calibrated specialization blending collaborative FL and local probabilities."""
    if site_context is None:
        betas = {0: 0.2, 1: 0.2, 2: 0.2, 3: 0.2}
    else:
        betas = _compute_site_class_betas(site_context)

    out = np.zeros_like(fl_probs, dtype=np.float32)
    for c in range(fl_probs.shape[0]):
        b = float(betas.get(c, 0.0))
        out[c] = (1.0 - b) * fl_probs[c] + b * local_probs[c]
    out = np.clip(out, 1e-6, 1.0)
    out /= out.sum(axis=0, keepdims=True)
    mask = decode_segmentation_mask(out, spacing=spacing)
    return out, mask
EOF


cat > /workspace/fedrad/runtime/respiratory.py <<'PY'
"""Causal registration of sparse low-dose navigators to the full breath hold."""
import numpy as np
from scipy.ndimage import map_coordinates


def basis(points):
    # Low order strain, smooth bilateral sliding, and local basal expansion.
    z, y, x = points.T/12.
    lat = np.tanh(x*3.3)
    basal = np.exp(-2.6*((np.abs(x)-.42)**2 + (y-.18)**2 + (z-.18)**2))
    return np.stack((np.ones_like(z),z,y,x,lat,lat*y,lat*z,y*z,basal,
                     x*y,x*z,lat*basal,1-lat*lat),1)


def track_phase(reference, mask, spacing, measured, pairs, state):
    sp = np.asarray(spacing)
    centre = (np.array(reference.shape)-1)*.5
    src, dst = pairs[:,:3].astype(float), pairs[:,3:].astype(float)
    A = basis(src)
    prior = np.frombuffer(state, '<f8').reshape(-1,3) if state else np.zeros((A.shape[1],3))
    rhs = dst + basis(dst)@prior - src
    lam = np.array([.03,.45,.50,.9,.65,.84,1.,1.2,.9,6,6,6,4.])
    reg = np.diag(lam)
    # Propagate the previous map through interval correspondences. Suppress
    # false matches as vector observations, before linearising the CT residual.
    w = np.ones(len(A))
    for i in range(6):
        L = A.T*w
        beta = np.linalg.solve(L@A+reg,L@rhs)
        w = 1/(1+np.sum((A@beta-rhs)**2,axis=1)/(.55 if i==0 else .30))

    seen = np.argwhere(np.isfinite(measured))
    if len(seen):
        samples = measured[tuple(seen.T)].astype(float)
        points = (seen-centre)*sp
        B = basis(points)
        shade = np.column_stack((np.ones(len(B)), points/12))
        # Joint robust photometric alignment with independent exposure fit.
        # Eliminate gain, zero and spatial shading as nuisance variables.
        gain = 1.
        filt = np.ones(len(B))
        photo_prior = np.diag([400**2,.5,3.,3.,3.])
        I = np.eye(3)
        for iteration in range(7):
            q = (seen+(B@beta)/sp).T
            def sample(coords):
                return map_coordinates(reference,coords,order=1,mode='nearest',output=float)
            y = sample(q)
            P = np.column_stack([y,shade])
            fit = np.linalg.solve((P.T*filt)@P+photo_prior,
                                  P.T@(filt*(samples-y)))
            gain = 1+fit[0]
            residual = samples-y-P@fit
            scale = 160 if iteration<2 else 100
            filt = 1/(1+(residual/scale)**2)
            h = .12 if iteration<2 else .025
            grad = np.stack([(sample(q+d[:,None]*h)-sample(q-d[:,None]*h))
                             for d in I],1)*gain/(2*h*sp)
            J = (B[:,:,None]*grad[:,None,:]).reshape(len(B),-1)
            Jw = J.T*(filt*(.25/44)**2)
            w = 1/(1+np.sum((A@beta-rhs)**2,axis=1)/.29)
            L = A.T*w
            H = Jw@J+np.kron(L@A+reg,I)
            step = Jw@residual+(L@(rhs-A@beta)-reg@beta).ravel()
            beta += np.linalg.solve(H,step).reshape(-1,3)

    grid = np.indices(reference.shape).reshape(3,-1).T
    pull = (basis((grid-centre)*sp)@beta).T.reshape(3,*reference.shape)
    # Safeguard the orientation and field of view on extrapolated outer voxels.
    deriv = np.stack([np.gradient(v,*sp) for v in pull])
    while np.abs(pull).max()>8 or np.linalg.det(np.moveaxis(deriv,(0,1),(-2,-1))+np.eye(3)).min()<=.04:
        pull *= .9
        deriv *= .9
        beta *= .9
    return pull.astype('f'), beta.astype('<f8').tobytes()
PY
