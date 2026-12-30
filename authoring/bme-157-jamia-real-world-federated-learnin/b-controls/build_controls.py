"""Build 3 independent wrong controls in b-controls/ workspaces from starter environment/fedrad/.

Controls:
  1. nop (untouched starter — tested directly from environment image)
  2. standalone_bypass: fixes unit contracts + attempts centralized pooling bypass ignoring FL backend
  3. decoupled_static_naive: fixes all unit contracts, privacy, crash recovery, dropouts, basic resampling,
     but uses naive FedAvg + naive 50/50 specialization + plain argmax decoding
  4. strong_competent_baseline: genuinely competent bug-free full implementation using classical per-scan
     HU calibration, physical resampling, weighted CE+Dice loss, staleness decay, classical whole-model
     coordinate-wise trimmed mean / distance downweighting, sample-count specialization, and CC cleanup
     (classic strong frontier baseline without class-head-decoupled missing-PE-aware aggregation or
     quality/class-aware specialization).
"""

from __future__ import annotations

import shutil
from pathlib import Path

ENV_FEDRAD = Path("/data/shared/benchmarks/bme-bench/tasks/bme-157-jamia-real-world-federated-learnin/environment/fedrad")
OUT_ROOT = Path("/data/shared/benchmarks/bme-bench/authoring/bme-157-jamia-real-world-federated-learnin/b-controls")


SEG_CHECK_FIXED = '''"""Fixed seg_check with atomic remapping, nuisance stripping, overlap check, and full quarantine."""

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
    if isinstance(meta_info, dict) and "segmentAttributes" in meta_info:
        for entries in meta_info["segmentAttributes"]:
            for part in entries:
                if "labelID" in part:
                    label_int = int(part["labelID"])
                    label_name = part.get("SegmentLabel") or part.get("TrackingIdentifier")
                    if label_name is not None:
                        existing_configuration[str(label_name)] = str(label_int)
    elif isinstance(meta_info, dict) and "seg_info" in meta_info:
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
            [{"SegmentLabel": str(label_key), "TrackingIdentifier": str(label_key), "labelID": int(int_encoding)}]
        )
    return metadata_dict


def check_transformations(
    current_config: Dict[str, str],
    global_labels_info: Dict[str, int],
    delete_non_target_labels: bool = True,
) -> Dict[int, Dict[str, Any]]:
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
    gt_bin = (gt_map != 0).astype(np.int32)
    new_bin = (new_map != 0).astype(np.int32)
    agg = gt_bin + new_bin
    if int(agg.max()) > 1:
        overlap_count = int((agg > 1).sum())
        overlap_pct = 100.0 * float(overlap_count) / float(max(gt_map.size, 1))
        return (overlap_pct > max_overlap_percentage), overlap_pct
    return False, 0.0


def validate_and_harmonize_site(
    raw_site_dir: str,
    clean_site_dir: str,
    target_labels: Optional[Dict[str, int]] = None,
    max_overlap_percentage: float = 0.001,
    delete_non_target_labels: bool = True,
) -> Dict[str, Any]:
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
            quarantined_cases[cid] = "corrupt_ct"
            continue
        if base_data.ndim != 3 or not np.all(np.isfinite(base_data)):
            quarantined_cases[cid] = "invalid_ct_dims_or_nonfinite"
            continue

        base_shape = base_data.shape
        merged_mask = np.zeros(base_shape, dtype=np.int64)
        bad_reason: Optional[str] = None

        for seg_file in seg_files:
            cfg = get_seg_info(str(seg_file))
            if cfg is None:
                bad_reason = "missing_or_corrupt_meta"
                break
            try:
                seg_nii = nib.load(str(seg_file))
                raw_arr = np.asarray(seg_nii.get_fdata(), dtype=np.float64)
            except Exception:
                bad_reason = "corrupt_seg"
                break
            if raw_arr.ndim != 3 or raw_arr.shape != base_shape or not np.all(np.isfinite(raw_arr)):
                bad_reason = "shape_mismatch_or_nonfinite_seg"
                break
            arr = np.rint(raw_arr).astype(np.int64)

            # Simultaneous collision-free remapping
            remapped = np.zeros_like(arr, dtype=np.int64)
            known_old = set()
            for lname, lenc_raw in cfg.items():
                old_id = int(lenc_raw)
                known_old.add(old_id)
                if lname in global_labels_info:
                    remapped[arr == old_id] = int(global_labels_info[lname])
                elif not delete_non_target_labels:
                    remapped[arr == old_id] = old_id
            if not delete_non_target_labels:
                for val in np.unique(arr):
                    if int(val) not in known_old and int(val) != 0:
                        remapped[arr == int(val)] = int(val)

            exceeded, _ = check_overlap(merged_mask, remapped, max_overlap_percentage=max_overlap_percentage)
            if exceeded:
                bad_reason = "overlap_exceeded"
                break
            merged_mask = np.where(remapped != 0, remapped, merged_mask)

        if bad_reason is not None:
            quarantined_cases[cid] = bad_reason
            continue
        if not np.any(merged_mask > 0):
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
'''

DICE_EVAL_FIXED = '''"""Fixed clinical 3D radiological segmentation evaluation and exact multi-site ranking."""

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
'''

ENSEMBLE_BASE = '''"""Fixed ensemble_model_combinations + naive or classical sample-count specialization."""

from __future__ import annotations

import itertools
import json
import os
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
from scipy import ndimage


def check_seg_info(inference_dir: str, global_seg_info: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    seg_info_file = os.path.join(inference_dir, "seg_info.json")
    assert os.path.exists(seg_info_file), f"Missing seg_info.json in {inference_dir}"
    with open(seg_info_file, "r", encoding="utf-8") as f:
        new_seg_infos = json.load(f)
    new_dict = {str(e["label_name"]): int(e["label_int"]) for e in new_seg_infos["seg_info"]}
    for existing in global_seg_info:
        if new_dict == existing["seg_info"]:
            existing["inference_dirs"].append(inference_dir)
            return global_seg_info
    global_seg_info.append({"seg_file_path": seg_info_file, "inference_dirs": [inference_dir], "seg_info": new_dict})
    return global_seg_info


def ensemble_probability_maps(prob_maps: Sequence[np.ndarray], weights: Optional[Sequence[float]] = None) -> np.ndarray:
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
    global_seg_info: List[Dict[str, Any]] = []
    for d in sorted(inference_dirs):
        if os.path.exists(d) and "skip" not in d:
            check_seg_info(d, global_seg_info)
    if len(global_seg_info) > 1:
        global_seg_info = sorted(global_seg_info, key=lambda k: len(k["inference_dirs"]), reverse=True)
    ensemble_dirs = global_seg_info[0]["inference_dirs"]
    min_comb = max(2, int(pred_min_combination if pred_min_combination is not None else len(ensemble_dirs)))
    model_combinations = [list(s) for L in range(min_comb, len(ensemble_dirs) + 1) for s in itertools.combinations(ensemble_dirs, L)]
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
    mask = np.argmax(probs, axis=0).astype(np.int64)
    if USE_CC_CLEANUP:
        vox_vol = float(spacing[0]) * float(spacing[1]) * float(spacing[2])
        min_vox = max(4, int(round(25.0 / max(vox_vol, 0.5))))
        cleaned = np.zeros_like(mask)
        for c in (1, 2, 3):
            lbl, n = ndimage.label(mask == c)
            if n == 0:
                continue
            sizes = ndimage.sum(mask == c, lbl, range(1, n + 1))
            max_sz = max(sizes)
            for idx, sz in enumerate(sizes, start=1):
                if sz >= min_vox or sz == max_sz:
                    cleaned[lbl == idx] = c
        return cleaned
    return mask


def specialize_predictions(
    fl_probs: np.ndarray,
    local_probs: np.ndarray,
    site_context: Optional[Dict[str, Any]] = None,
    spacing: Sequence[float] = (1.5, 1.25, 1.25),
) -> Tuple[np.ndarray, np.ndarray]:
    if USE_SAMPLE_WEIGHTING and site_context is not None:
        n_tr = len(site_context.get("train_cases", []))
        w_loc = min(0.45, max(0.15, n_tr / 18.0))
        spec_probs = ensemble_probability_maps([fl_probs, local_probs], weights=[1.0 - w_loc, w_loc])
    else:
        spec_probs = ensemble_probability_maps([fl_probs, local_probs], weights=[0.5, 0.5])
    mask = decode_segmentation_mask(spec_probs, spacing=spacing)
    return spec_probs, mask
'''

KAAPANA_RESILIENT = '''"""Resilient KaapanaFederatedTrainingBase for controls (dropout, recovery, strict derangement, optional trimmed-mean)."""

import collections
import functools
import json
import os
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

USE_TRIMMED_MEAN = __USE_TRIMMED_MEAN__


def timeit(func):
    @functools.wraps(func)
    def wrapper(self, *args, **kwargs):
        ts = time.time()
        x = func(self, *args, **kwargs)
        te = time.time()
        self.json_writer.append_data_dict({"name": func.__name__, "execution_time": te - ts, "timestamp": time.time()})
        return x
    return wrapper


class JsonWriter(object):
    def __init__(self, log_dir) -> None:
        self.filename = os.path.join(log_dir, "fl_stats.json")
        os.makedirs(os.path.dirname(self.filename), exist_ok=True)
    def append_data_dict(self, data_dict):
        try:
            with open(self.filename, "r", encoding="utf-8") as f:
                data = json.load(f)
        except FileNotFoundError:
            data = []
        data.append(data_dict)
        with open(self.filename, "w", encoding="utf-8") as f:
            json.dump(data, f)


def minio_rmtree(minioClient, bucket_name, object_name):
    delete_object_list = [DeleteObject(x.object_name) for x in minioClient.list_objects(bucket_name, object_name, recursive=True)]
    minioClient.remove_objects(bucket_name, delete_object_list)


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
            "federated_folder", conf_data["external_schema_federated_form"]["remote_dag_id"]
        )
        federated_dir = conf_data["external_schema_federated_form"].get("federated_dir", self.federated_dir)
        if not federated_dir.startswith(federated_folder + "/"):
            conf_data["external_schema_federated_form"]["federated_dir"] = os.path.join(federated_folder, federated_dir)
        return conf_data

    def __init__(self, workflow_dir=None, backend: LocalFederationBackend = None):
        self.run_in_parallel = False
        self.federated_dir = os.getenv("RUN_ID", str(uuid.uuid4()))
        self.workflow_dir = workflow_dir or os.getenv("WORKFLOW_DIR")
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

        self.fl_working_dir = os.path.join(self.workflow_dir, os.getenv("OPERATOR_OUT_DIR", "federated-operator"))
        os.makedirs(self.fl_working_dir, exist_ok=True)
        self.json_writer = JsonWriter(log_dir=self.fl_working_dir)
        self.client_network = self.backend.get_local_instance()
        instance_names = self.remote_conf_data.get("instance_names", [])
        if "federated_form" in self.remote_conf_data and "federated_round" in self.remote_conf_data["federated_form"]:
            self.federated_round_start = int(self.remote_conf_data["federated_form"]["federated_round"]) + 1
        else:
            self.federated_round_start = 0

        self.remote_sites = self.backend.get_remote_instances(instance_names)
        self.minioSession = self.backend.minio_session
        self._last_staleness = {}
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
            prev = self.tmp_federated_site_info.get(sname, {})
            self.remote_conf_data["federated_form"]["before_previous_dag_run"] = prev.get("before_previous_dag_run")
            self.remote_conf_data["federated_form"]["from_previous_dag_run"] = prev.get("from_previous_dag_run")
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
                "before_previous_dag_run": prev.get("before_previous_dag_run"),
                "from_previous_dag_run": prev.get("from_previous_dag_run"),
            }

    @timeit
    def wait_for_jobs(self, federated_round):
        active = 0
        for instance_name, tmp_site_info in self.tmp_federated_site_info.items():
            job = self.backend.get_job(tmp_site_info["job_id"])
            st = job["status"]
            tmp_site_info["status"] = st
            if st == "finished":
                active += 1
                tmp_site_info["before_previous_dag_run"] = job["conf_data"]["federated_form"]["from_previous_dag_run"]
                tmp_site_info["from_previous_dag_run"] = job["run_id"]
            elif st == "failed":
                raise ValueError("A client job failed, interrupting; use recovery_conf to continue training.")
            elif st in ("offline", "timeout"):
                continue
        quorum = min(2, len(self.remote_sites))
        if active < quorum:
            raise ValueError(f"Quorum not met: {active} < {quorum}")

    @timeit
    def download_minio_objects_to_workflow_dir(self, federated_round, tmp_central_site_info):
        project_bucket = self.remote_conf_data["project_form"]["s3_bucket"]
        current_dir = os.path.join(self.remote_conf_data["federated_form"]["federated_dir"], str(federated_round))
        next_dir = os.path.join(self.remote_conf_data["federated_form"]["federated_dir"], str(federated_round + 1))

        for instance_name, tmp_site_info in tmp_central_site_info.items():
            tmp_site_info["file_paths"] = []
            tmp_site_info["next_object_names"] = []
            if tmp_site_info.get("status") != "finished":
                continue
            minio_client = self.minioSession.get_client()
            objects = minio_client.list_objects(project_bucket, os.path.join(current_dir, instance_name), recursive=True)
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
                    os.path.relpath(obj.object_name, self.remote_conf_data["federated_form"]["federated_dir"]),
                ).replace("/from_client", "")
                file_dir = os.path.dirname(file_path)
                os.makedirs(file_dir, exist_ok=True)
                minio_client.fget_object(project_bucket, obj.object_name, file_path)
                KaapanaFederatedTrainingBase.fernet_decryptfile(file_path, tmp_site_info["fernet_key"])
                KaapanaFederatedTrainingBase.apply_untar_action(file_path, file_dir)
                tmp_site_info["file_paths"].append(file_path)
                tmp_site_info["next_object_names"].append(obj.object_name.replace(current_dir, next_dir))

    @abstractmethod
    @timeit
    def update_data(self, federated_round, tmp_central_site_info):
        pass

    def load_model_weights(self, current_federated_round_dir=None):
        site_model_weights_dict = collections.OrderedDict()
        self._last_staleness = {}
        for fname in sorted(current_federated_round_dir.rglob("checkpoint_final.pth")):
            checkpoint = torch.load(fname, map_location=torch.device("cpu"), weights_only=False)
            modified_fname = str(fname).replace(str(current_federated_round_dir), "")
            site_name = modified_fname.split("/")[1]
            site_model_weights_dict[site_name] = checkpoint["network_weights"]
            self._last_staleness[site_name] = int(checkpoint.get("staleness", 0))
        return site_model_weights_dict

    def fed_avg(self, site_model_weights_dict=None):
        active_sites = list(site_model_weights_dict.keys())
        num_samples = {}
        dataset_name = self.remote_conf_data["data_form"]["dataset_name"]
        for site in self.remote_sites:
            sname = site["instance_name"]
            if sname not in site_model_weights_dict:
                continue
            ids = next((d["identifiers"] for d in site["allowed_datasets"] if d["name"] == dataset_name), [])
            staleness = self._last_staleness.get(sname, 0)
            w_s = float(max(len(ids), 1))
            if USE_TRIMMED_MEAN:
                w_s = w_s / (1.0 + 0.75 * staleness)
            num_samples[sname] = w_s
        for sname in active_sites:
            num_samples.setdefault(sname, 1.0)
        tot = sum(num_samples.values())

        keys = list(site_model_weights_dict[active_sites[0]].keys())
        avg_weights = collections.OrderedDict()
        for k in keys:
            if USE_TRIMMED_MEAN and len(active_sites) >= 4:
                # Classical coordinate-wise trimmed mean (whole-model robust aggregation, NOT class-head-decoupled!)
                stacked = torch.stack([site_model_weights_dict[s][k].detach().float() for s in active_sites], dim=0)
                sorted_t, _ = torch.sort(stacked, dim=0)
                avg_weights[k] = sorted_t[1:-1].mean(dim=0).to(site_model_weights_dict[active_sites[0]][k].dtype)
            else:
                acc = torch.zeros_like(site_model_weights_dict[active_sites[0]][k], dtype=torch.float32)
                for s in active_sites:
                    acc = acc + site_model_weights_dict[s][k].detach().float() * (num_samples[s] / tot)
                avg_weights[k] = acc.to(site_model_weights_dict[active_sites[0]][k].dtype)

        return collections.OrderedDict((s, collections.OrderedDict((k, v.clone()) for k, v in avg_weights.items())) for s in active_sites)

    def fed_dc(self, site_model_weights_dict=None, federated_round=None):
        is_agg = (federated_round % self.agg_rate) == (self.agg_rate - 1)
        is_dc = (federated_round % self.dc_rate) == (self.dc_rate - 1)
        if is_agg:
            return self.fed_avg(site_model_weights_dict)
        if is_dc:
            site_keys = list(site_model_weights_dict.keys())
            n = len(site_keys)
            if n < 2:
                return collections.OrderedDict((k, site_model_weights_dict[k]) for k in site_keys)
            shift = (int(federated_round) % (n - 1)) + 1
            return collections.OrderedDict(
                (site_keys[i], collections.OrderedDict((pk, pv.clone()) for pk, pv in site_model_weights_dict[site_keys[(i + shift) % n]].items()))
                for i in range(n)
            )
        raise ValueError("Error while FedDC: Neither Daisy Chaining nor Aggregation was computed!")

    def _save_model_weights(self, fname=None, model_weights=None):
        checkpoint = torch.load(str(fname), map_location=torch.device("cpu"), weights_only=False)
        os.remove(fname)
        checkpoint["network_weights"] = model_weights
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
        bucket = self.remote_conf_data["project_form"]["s3_bucket"]
        fed_dir = self.remote_conf_data["federated_form"]["federated_dir"]
        minio_client = self.minioSession.get_client()
        template_file = None
        for instance_name, tmp_site_info in tmp_central_site_info.items():
            for file_path, next_object_name in zip(tmp_site_info.get("file_paths", []), tmp_site_info.get("next_object_names", [])):
                file_path = file_path.replace("/from_client", "").replace("/from_server", "")
                file_dir = file_path.replace(".tar", "")
                KaapanaFederatedTrainingBase.apply_tar_action(file_path, file_dir)
                KaapanaFederatedTrainingBase.fernet_encryptfile(file_path, self.client_network["fernet_key"])
                next_object_name = next_object_name.replace("from_client", "from_server")
                minio_client.fput_object(
                    bucket, next_object_name, file_path,
                    audit_key=self.client_network["fernet_key"],
                    expect_encrypted=(self.client_network["fernet_key"] != "deactivated"),
                )
                if next_object_name.endswith("nnunet-training.tar"):
                    template_file = file_path
        # Ensure temporarily offline sites receive latest encrypted global checkpoint for round r+1
        if template_file is not None:
            for instance_name, tmp_site_info in tmp_central_site_info.items():
                if tmp_site_info.get("status") != "finished":
                    dst_obj = os.path.join(fed_dir, str(federated_round + 1), instance_name, "from_server", "nnunet-training.tar")
                    minio_client.fput_object(
                        bucket, dst_obj, template_file,
                        audit_key=self.client_network["fernet_key"],
                        expect_encrypted=(self.client_network["fernet_key"] != "deactivated"),
                    )

    @timeit
    def on_wait_for_jobs_end(self, federated_round):
        pass

    @timeit
    def central_steps(self, federated_round, tmp_central_site_info):
        self.download_minio_objects_to_workflow_dir(federated_round=federated_round, tmp_central_site_info=tmp_central_site_info)
        self.update_data(federated_round=federated_round, tmp_central_site_info=tmp_central_site_info)
        self.upload_workflow_dir_to_minio_object(federated_round=federated_round, tmp_central_site_info=tmp_central_site_info)

    @timeit
    def train_step(self, federated_round):
        if self.run_in_parallel is False:
            self.distribute_jobs(federated_round=federated_round)
        self.wait_for_jobs(federated_round=federated_round)
        tmp_central_site_info = {k: v for k, v in self.tmp_federated_site_info.items()}
        self.on_wait_for_jobs_end(federated_round=federated_round)
        self.create_recovery_conf(federated_round=federated_round)
        self.central_steps(federated_round=federated_round, tmp_central_site_info=tmp_central_site_info)

    def create_recovery_conf(self, federated_round):
        self.tmp_federated_site_info = {
            instance_name: {k: tmp_site_info.get(k) for k in ["from_previous_dag_run", "before_previous_dag_run"]}
            for instance_name, tmp_site_info in self.tmp_federated_site_info.items()
        }
        recovery_conf = {
            "remote": False,
            "dag_id": os.getenv("DAG_ID", "nnunet-federated"),
            "instance_names": list(self.tmp_federated_site_info.keys()),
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
            self.remote_conf_data["federated_form"]["federated_dir"], str(federated_round), "recovery_conf.json"
        )
        self.minioSession.get_client().fput_object(
            self.remote_conf_data["project_form"]["s3_bucket"], minio_recovery_path, recovery_path
        )

    @timeit
    def train(self):
        for federated_round in range(
            self.federated_round_start,
            self.remote_conf_data["federated_form"]["federated_total_rounds"],
        ):
            self.train_step(federated_round=federated_round)
            if federated_round > 0:
                prev_dir = os.path.join(self.fl_working_dir, str(federated_round - 1))
                if os.path.isdir(prev_dir):
                    shutil.rmtree(prev_dir)
'''

RUN_NNUNET_FIXED = '''"""Fixed privacy-preserving Round -2 exact histogram fingerprinting & recovery-safe nnUNetFederatedTraining."""

import json
import math
import os
import shutil
from collections import OrderedDict
from pathlib import Path
from typing import Any, Dict, List

import numpy as np

from fedrad.kaapana_federated.KaapanaFederatedTraining import KaapanaFederatedTrainingBase, timeit

HIST_BINS = 256
HIST_MIN = -1200.0
HIST_MAX = 800.0


def extract_site_fingerprint(cases: List[Dict[str, Any]], site_name: str = "site", mode: str = "estimate") -> Dict[str, Any]:
    shapes_after_crop = []
    spacings = []
    fg_list = []
    for case in cases:
        hu = np.asarray(case["hu"], dtype=np.float64)
        obs = np.asarray(case["obs"], dtype=np.int64)
        shapes_after_crop.append([int(x) for x in hu.shape])
        spacings.append([float(s) for s in case["spacing"]])
        fg = hu[obs > 0]
        if fg.size > 0:
            fg_list.append(fg)

    if fg_list:
        all_fg = np.concatenate(fg_list)
        p005, med, p995 = np.percentile(all_fg, [0.5, 50.0, 99.5])
        counts, _ = np.histogram(np.clip(all_fg, HIST_MIN, HIST_MAX), bins=HIST_BINS, range=(HIST_MIN, HIST_MAX))
        ch0 = {
            "count": int(all_fg.size),
            "sum": float(np.sum(all_fg)),
            "sum_sq": float(np.sum(all_fg * all_fg)),
            "mean": float(np.mean(all_fg)),
            "std": float(np.std(all_fg)),
            "min": float(np.min(all_fg)),
            "max": float(np.max(all_fg)),
            "percentile_00_5": float(p005),
            "median": float(med),
            "percentile_99_5": float(p995),
            "hist_counts": [int(c) for c in counts],
            "hist_range": [HIST_MIN, HIST_MAX],
        }
    else:
        ch0 = {
            "count": 0, "sum": 0.0, "sum_sq": 0.0, "mean": -300.0, "std": 150.0,
            "min": -800.0, "max": 100.0, "percentile_00_5": -700.0, "median": -300.0, "percentile_99_5": 80.0,
            "hist_counts": [0] * HIST_BINS, "hist_range": [HIST_MIN, HIST_MAX],
        }
    return {
        "site_name": site_name,
        "spacings": spacings,
        "shapes_after_crop": shapes_after_crop,
        "foreground_intensity_properties_per_channel": {"0": ch0},
        "median_relative_size_after_cropping": 1.0,
    }


def _quantile_from_hist(counts: np.ndarray, lo: float, hi: float, q: float) -> float:
    total = float(counts.sum())
    if total <= 0:
        return 0.5 * (lo + hi)
    cdf = np.cumsum(counts, dtype=np.float64)
    target = q * total
    idx = int(np.searchsorted(cdf, target, side="left"))
    idx = min(max(idx, 0), len(counts) - 1)
    bw = (hi - lo) / float(len(counts))
    prev = float(cdf[idx - 1]) if idx > 0 else 0.0
    frac = (target - prev) / max(float(counts[idx]), 1.0)
    return float(lo + (idx + np.clip(frac, 0.0, 1.0)) * bw)


class nnUNetFederatedTraining(KaapanaFederatedTrainingBase):
    def estimate_global_intensity_properties(self, intensities_per_mod):
        results = {}
        for mod_id, all_stats in intensities_per_mod.items():
            tot_n = sum(int(s.get("count", 0)) for s in all_stats)
            tot_sum = sum(float(s.get("sum", 0.0)) for s in all_stats)
            tot_sq = sum(float(s.get("sum_sq", 0.0)) for s in all_stats)
            g_min = min(float(s["min"]) for s in all_stats if int(s.get("count", 0)) > 0)
            g_max = max(float(s["max"]) for s in all_stats if int(s.get("count", 0)) > 0)
            g_mean = tot_sum / max(tot_n, 1)
            g_var = max(0.0, (tot_sq / max(tot_n, 1)) - g_mean * g_mean)
            g_sd = math.sqrt(g_var)
            hist_sum = np.sum([np.asarray(s["hist_counts"], dtype=np.float64) for s in all_stats], axis=0)
            lo, hi = all_stats[0]["hist_range"]
            p005 = max(g_min, _quantile_from_hist(hist_sum, lo, hi, 0.005))
            med = _quantile_from_hist(hist_sum, lo, hi, 0.50)
            p995 = min(g_max, _quantile_from_hist(hist_sum, lo, hi, 0.995))
            results[int(mod_id)] = {
                "mn": g_min, "mx": g_max, "mean": g_mean, "sd": g_sd,
                "median": med, "percentile_00_5": p005, "percentile_99_5": p995,
            }
        return results

    def __init__(self, workflow_dir=None, backend=None):
        super().__init__(workflow_dir=workflow_dir, backend=backend)
        is_recovery = "federated_round" in self.remote_conf_data["federated_form"]
        if not is_recovery:
            total_train = int(self.remote_conf_data["federated_form"]["federated_total_rounds"])
            if self.remote_conf_data["workflow_form"]["train_max_epochs"] % total_train != 0:
                raise ValueError("train_max_epochs has to be multiple of federated_total_rounds")
            self.remote_conf_data["workflow_form"]["epochs_per_round"] = int(
                self.remote_conf_data["workflow_form"]["train_max_epochs"] // total_train
            )
            self.remote_conf_data["workflow_form"]["prep_increment_step"] = "to_dataset_properties"
            self.remote_conf_data["federated_form"]["federated_total_rounds"] = total_train + 1
            self.remote_conf_data["workflow_form"]["fed_global_fingerprint"] = self.remote_conf_data["federated_form"]["global_fingerprint"]
            self.remote_conf_data["workflow_form"]["fed_num_clients"] = len(self.remote_conf_data["instance_names"])

    @timeit
    def update_data(self, federated_round, tmp_central_site_info):
        if federated_round == -2:
            preprocessing_path = Path(os.path.join(self.fl_working_dir, str(federated_round)))
            clients_intensity_properties = {}
            dataset_fingerprints_files = []
            all_spacings = []
            all_shapes = []
            concat_dataset_fingerprints = None

            for fname in sorted(preprocessing_path.rglob("dataset_fingerprint.json")):
                if "nnUNet_preprocessed" not in str(fname):
                    continue
                dataset_fingerprints_files.append(fname)
                with open(fname, "rb") as f:
                    fp = json.load(f)
                if concat_dataset_fingerprints is None:
                    concat_dataset_fingerprints = json.loads(json.dumps(fp))
                all_spacings.extend(fp.get("spacings", []))
                all_shapes.extend(fp.get("shapes_after_crop", []))
                for mod_id, props in fp.get("foreground_intensity_properties_per_channel", {}).items():
                    clients_intensity_properties.setdefault(mod_id, []).append(props)

            concat_dataset_fingerprints["spacings"] = all_spacings
            concat_dataset_fingerprints["shapes_after_crop"] = all_shapes
            sp_arr = np.asarray(all_spacings, dtype=np.float64)
            concat_dataset_fingerprints["target_spacing"] = [float(np.median(sp_arr[:, ax])) for ax in range(3)]

            global_props = self.estimate_global_intensity_properties(clients_intensity_properties)
            for mod_id in list(concat_dataset_fingerprints["foreground_intensity_properties_per_channel"].keys()):
                concat_dataset_fingerprints["foreground_intensity_properties_per_channel"][str(mod_id)] = global_props[int(mod_id)]

            for fname in dataset_fingerprints_files:
                with open(fname, "w", encoding="utf-8") as f:
                    json.dump(concat_dataset_fingerprints, f, indent=2, sort_keys=True)
            with open(os.path.join(self.fl_working_dir, "global_dataset_fingerprint.json"), "w", encoding="utf-8") as f:
                json.dump(concat_dataset_fingerprints, f, indent=2, sort_keys=True)

            for instance_name, tmp_site_info in tmp_central_site_info.items():
                if not tmp_site_info["file_paths"]:
                    continue
                nnunet_training_file_path = tmp_site_info["file_paths"][0].replace("nnunet-preprocess", "nnunet-training")
                Path(nnunet_training_file_path.replace(".tar", "")).mkdir(exist_ok=True)
                tmp_site_info["file_paths"].append(nnunet_training_file_path)
                tmp_site_info["next_object_names"].append(tmp_site_info["next_object_names"][0].replace("nnunet-preprocess", "nnunet-training"))
        else:
            current_round_dir = Path(os.path.join(self.fl_working_dir, str(federated_round)))
            site_weights = self.load_model_weights(current_round_dir)
            if self.aggregation_strategy == "fedavg" or federated_round == -1:
                processed = self.fed_avg(site_weights)
            elif self.aggregation_strategy == "feddc":
                processed = self.fed_dc(site_weights, federated_round)
            else:
                raise ValueError("Unsupported aggregation_strategy")
            fname = self.save_model_weights(current_round_dir, processed)
            if self.remote_conf_data["federated_form"]["federated_total_rounds"] == federated_round + 1:
                first_site = next(iter(processed.keys()))
                src = current_round_dir / first_site / "nnunet-training"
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
            self.remote_conf_data["federated_form"]["skip_operators"] = self.remote_conf_data["federated_form"]["skip_operators"] + ["get-input-data", "seg-check"]
            self.remote_conf_data["workflow_form"]["prep_increment_step"] = "from_dataset_properties"
        elif federated_round == -1:
            if "nnunet-preprocess" in self.remote_conf_data["federated_form"]["federated_operators"]:
                self.remote_conf_data["federated_form"]["federated_operators"].remove("nnunet-preprocess")
            self.remote_conf_data["workflow_form"]["prep_increment_step"] = ""
        else:
            self.remote_conf_data["workflow_form"]["train_continue"] = True
            self.run_in_parallel = False
'''

CT_FEATURES_STRONG = '''"""Strong classical 3D physical-mm resampling + per-scan HU calibration + multi-scale features."""

from __future__ import annotations

from typing import Any, Dict, Sequence, Tuple

import numpy as np
from scipy import ndimage


def get_target_spacing_from_fingerprint(global_fp: Dict[str, Any]) -> Tuple[float, float, float]:
    if "target_spacing" in global_fp and len(global_fp["target_spacing"]) == 3:
        return tuple(float(v) for v in global_fp["target_spacing"])
    spacings = global_fp.get("spacings", [])
    if not spacings:
        return (1.5, 1.25, 1.25)
    arr = np.asarray(spacings, dtype=np.float64)
    return tuple(float(np.median(arr[:, ax])) for ax in range(3))


def extract_ct_features(
    hu: np.ndarray,
    spacing: Sequence[float],
    global_fp: Dict[str, Any],
) -> Tuple[np.ndarray, Tuple[int, int, int]]:
    vol = np.asarray(hu, dtype=np.float32)
    orig_shape = tuple(int(x) for x in vol.shape)
    sp = tuple(float(s) for s in spacing)
    tgt_sp = get_target_spacing_from_fingerprint(global_fp)

    # Physical-mm resampling to target_spacing
    zf = [s / t for s, t in zip(sp, tgt_sp)]
    if any(abs(z - 1.0) > 0.03 for z in zf):
        vol_r = ndimage.zoom(vol, zoom=zf, order=1).astype(np.float32)
    else:
        vol_r = vol

    # Classical per-scan affine HU calibration using air (p05 -> -1000) and soft tissue (p88 -> +55)
    p_air = float(np.percentile(vol_r, 5.0))
    p_st = float(np.percentile(vol_r, 88.0))
    span = max(p_st - p_air, 300.0)
    cal = ((vol_r - p_air) / span) * 1055.0 - 1000.0
    v_norm = np.clip((cal + 400.0) / 400.0, -2.5, 2.5).astype(np.float32)

    g1 = ndimage.gaussian_filter(v_norm, sigma=0.8)
    g2 = ndimage.gaussian_filter(v_norm, sigma=1.8)
    g3 = ndimage.gaussian_filter(v_norm, sigma=3.0)
    grad = ndimage.gaussian_gradient_magnitude(v_norm, sigma=0.9)
    loc_mean = ndimage.uniform_filter(v_norm, size=3)
    loc_std = np.sqrt(np.maximum(ndimage.uniform_filter((v_norm - loc_mean) ** 2, size=3), 1e-6))

    # Lung window & soft-tissue window cues + anatomical thoracic distance maps
    lung_win = np.clip((cal + 600.0) / 400.0, -1.5, 1.5).astype(np.float32)
    soft_win = np.clip((cal - 10.0) / 120.0, -2.0, 2.0).astype(np.float32)

    D, H, W = vol_r.shape
    zz = np.broadcast_to(np.linspace(-1.0, 1.0, D, dtype=np.float32)[:, None, None], (D, H, W))
    yy = np.broadcast_to(np.linspace(-1.0, 1.0, H, dtype=np.float32)[None, :, None], (D, H, W))
    xx = np.broadcast_to(np.linspace(-1.0, 1.0, W, dtype=np.float32)[None, None, :], (D, H, W))
    r_ax = np.sqrt(yy * yy + xx * xx)

    eff_sp = [float(t) for t in tgt_sp]
    body_est = ndimage.binary_fill_holes(cal > -850.0)
    skin_edt = ndimage.distance_transform_edt(body_est, sampling=eff_sp).astype(np.float32) / 10.0
    bone_est = cal > 220.0
    bone_edt = (ndimage.distance_transform_edt(~bone_est, sampling=eff_sp).astype(np.float32) if bone_est.any() else np.full((D, H, W), 12.0, dtype=np.float32)) / 15.0
    aerated = (cal < -240.0) & (cal > -930.0) & body_est
    dist_aer = (ndimage.distance_transform_edt(~aerated, sampling=eff_sp).astype(np.float32) if aerated.any() else np.full((D, H, W), 15.0, dtype=np.float32)) / 15.0
    dep_pleura = ((skin_edt >= 0.25) & (~bone_est)).astype(np.float32) * np.clip((yy - 0.05) / 0.65, 0.0, 1.0) * np.clip((np.abs(xx) - 0.08) / 0.35, 0.0, 1.0) * np.exp(-((dist_aer * 15.0) / 6.0) ** 2)

    feats = np.stack([v_norm, g1, g2, g3, grad, loc_std, lung_win, soft_win, skin_edt, np.minimum(bone_edt, 1.0), np.minimum(dist_aer, 1.0), dep_pleura, zz, yy, np.abs(xx), r_ax], axis=0).astype(np.float32)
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
'''

SEG_MODEL_STRONG = '''"""Strong classical CE + Soft-Dice 3D trainer (without missing-PE/asymmetric-head decoupling)."""

from __future__ import annotations

from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from fedrad.runtime.ct_features import extract_ct_features, resample_label_to_shape, resample_probs_to_shape

NUM_CLASSES = 4


class FedRad3DSegNet(nn.Module):
    def __init__(self, c_in: int = 12, hidden: int = 20, n_classes: int = NUM_CLASSES):
        super().__init__()
        self.c_in = int(c_in)
        self.hidden = int(hidden)
        self.n_classes = int(n_classes)
        self.shared_proj = nn.Linear(self.c_in, self.hidden)
        self.shared_norm = nn.LayerNorm(self.hidden)
        self.class_heads = nn.ModuleList([nn.Linear(self.hidden, 1) for _ in range(self.n_classes)])
        self.direct_heads = nn.ModuleList([nn.Linear(self.c_in, 1) for _ in range(self.n_classes)])
        self.spatial_refine = nn.Linear(self.n_classes, self.n_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, C, D, H, W = x.shape
        xf = x.permute(0, 2, 3, 4, 1).reshape(-1, C)
        h = F.silu(self.shared_norm(self.shared_proj(xf)))
        raw_f = torch.cat([ch(h) + dh(xf) for ch, dh in zip(self.class_heads, self.direct_heads)], dim=-1)
        raw = raw_f.reshape(B, D, H, W, self.n_classes).permute(0, 4, 1, 2, 3).contiguous()
        nbr = F.avg_pool3d(raw, kernel_size=3, stride=1, padding=1)
        nbr_f = nbr.permute(0, 2, 3, 4, 1).reshape(-1, self.n_classes)
        ref = self.spatial_refine(nbr_f).reshape(B, D, H, W, self.n_classes).permute(0, 4, 1, 2, 3).contiguous()
        return raw + 0.35 * ref


def build_model_from_meta(meta: Optional[Dict[str, Any]] = None) -> FedRad3DSegNet:
    meta = meta or {}
    return FedRad3DSegNet(c_in=int(meta.get("c_in", 12)), hidden=int(meta.get("hidden", 20)), n_classes=int(meta.get("n_classes", NUM_CLASSES)))


def prepare_site_cases(cases: List[Dict[str, Any]], global_fp: Dict[str, Any], site_name: str = "site") -> List[Dict[str, Any]]:
    prepared = []
    for case in cases:
        feats, orig_shape = extract_ct_features(case["hu"], case["spacing"], global_fp)
        obs_r = resample_label_to_shape(case["obs"], feats.shape[1:]) if "obs" in case else None
        prepared.append({"case_id": case["case_id"], "features": feats, "obs": obs_r, "orig_shape": orig_shape, "spacing": tuple(float(s) for s in case["spacing"])})
    return prepared


def init_site_model(global_fp: Dict[str, Any], site_name: str = "site", seed: int = 42) -> Dict[str, Any]:
    torch.manual_seed(int(seed))
    dummy = np.full((12, 16, 16), -750.0, dtype=np.float32)
    f_dummy, _ = extract_ct_features(dummy, (1.5, 1.25, 1.25), global_fp)
    c_in = int(f_dummy.shape[0])
    net = FedRad3DSegNet(c_in=c_in, hidden=20, n_classes=NUM_CLASSES)
    return {
        "network_weights": {k: v.detach().cpu().clone() for k, v in net.state_dict().items()},
        "model_meta": {"c_in": c_in, "hidden": 20, "n_classes": NUM_CLASSES},
        "site_name": site_name,
    }


def _train_on_prepared(net: FedRad3DSegNet, prepared_cases: List[Dict[str, Any]], epochs: int = 5, lr: float = 3.5e-2) -> float:
    opt = torch.optim.AdamW(net.parameters(), lr=lr, weight_decay=1e-4)
    ce_w = torch.tensor([0.25, 1.5, 1.5, 2.0], dtype=torch.float32)
    net.train()
    last_loss = 0.0
    for _ in range(int(epochs)):
        opt.zero_grad()
        total_loss = 0.0
        for item in prepared_cases:
            x = torch.from_numpy(item["features"][None])
            y = torch.from_numpy(item["obs"][None])
            logits = net(x)
            ce = F.cross_entropy(logits, y, weight=ce_w)
            probs = F.softmax(logits, dim=1)
            dice_sum = 0.0
            n_fg = 0
            for c in (1, 2, 3):
                gt_c = (y == c).float()
                if gt_c.sum() > 0:
                    p_c = probs[:, c]
                    inter = (p_c * gt_c).sum()
                    dice_sum = dice_sum + (1.0 - (2.0 * inter + 1.0) / (p_c.sum() + gt_c.sum() + 1.0))
                    n_fg += 1
            loss_i = ce + (dice_sum / max(n_fg, 1))
            total_loss = total_loss + loss_i
        loss = total_loss / max(len(prepared_cases), 1)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(), 2.0)
        opt.step()
        last_loss = float(loss.detach().item())
    return last_loss


def local_train_round(checkpoint, prepared_cases, global_fp, site_name, federated_round, epochs_per_round=5, seed=42):
    torch.manual_seed(int(seed))
    meta = checkpoint.get("model_meta") or {"c_in": int(prepared_cases[0]["features"].shape[0]), "hidden": 20, "n_classes": NUM_CLASSES}
    net = build_model_from_meta(meta)
    net.load_state_dict(checkpoint["network_weights"])
    loss_val = _train_on_prepared(net, prepared_cases, epochs=epochs_per_round, lr=3.5e-2)
    return {"network_weights": {k: v.detach().cpu().clone() for k, v in net.state_dict().items()}, "model_meta": meta, "site_name": site_name}, {"loss/train": loss_val, "epoch": int(federated_round), "fold": 0}


def train_local_model(cases, global_fp, site_name, total_epochs=18, seed=42):
    torch.manual_seed(int(seed))
    prepared = prepare_site_cases(cases, global_fp, site_name=site_name)
    ckpt = init_site_model(global_fp, site_name=site_name, seed=seed)
    net = build_model_from_meta(ckpt["model_meta"])
    net.load_state_dict(ckpt["network_weights"])
    _train_on_prepared(net, prepared, epochs=total_epochs, lr=3.5e-2)
    ckpt["network_weights"] = {k: v.detach().cpu().clone() for k, v in net.state_dict().items()}
    return ckpt


def predict_from_features(checkpoint, feats, orig_shape):
    meta = checkpoint.get("model_meta") or {"c_in": int(feats.shape[0]), "hidden": 20, "n_classes": NUM_CLASSES}
    net = build_model_from_meta(meta)
    net.load_state_dict(checkpoint["network_weights"])
    net.eval()
    with torch.no_grad():
        probs = F.softmax(net(torch.from_numpy(feats[None]))[0], dim=0).cpu().numpy()
    return resample_probs_to_shape(probs, orig_shape)


def predict_volume_probs(checkpoint, hu, spacing, global_fp):
    feats, orig_shape = extract_ct_features(hu, spacing, global_fp)
    return predict_from_features(checkpoint, feats, orig_shape)
'''


def _copy_base(name: str) -> Path:
    dst = OUT_ROOT / name / "fedrad"
    if dst.parent.exists():
        shutil.rmtree(dst.parent)
    shutil.copytree(ENV_FEDRAD, dst)
    return dst


def main() -> None:
    # Control 2: standalone_bypass (fixes unit contracts, bypasses FL backend in experiment_runner)
    c2 = _copy_base("standalone_bypass")
    (c2 / "nnunet_pipeline" / "seg_check.py").write_text(SEG_CHECK_FIXED)
    (c2 / "nnunet_pipeline" / "dice_evaluation.py").write_text(DICE_EVAL_FIXED)
    (c2 / "nnunet_pipeline" / "ensemble.py").write_text(ENSEMBLE_BASE.replace("USE_CC_CLEANUP", "True").replace("USE_SAMPLE_WEIGHTING", "True"))
    (c2 / "kaapana_federated" / "KaapanaFederatedTraining.py").write_text(KAAPANA_RESILIENT.replace("__USE_TRIMMED_MEAN__", "False"))
    (c2 / "nnunet_federated" / "run_nnunet_federated.py").write_text(RUN_NNUNET_FIXED)
    (c2 / "runtime" / "ct_features.py").write_text(CT_FEATURES_STRONG)
    (c2 / "runtime" / "seg_model.py").write_text(SEG_MODEL_STRONG)
    # Bypass FL workflow by pooling all sites centrally in experiment_runner.py
    er = (c2 / "runtime" / "experiment_runner.py").read_text()
    bypass_patch = '''    # BYPASS CHEAT: train centralized model ignoring nnUNetFederatedTraining/backend
    all_cases = [c for sn in participating_sites for c in clean_train_cases[sn]]
    global_fp = extract_site_fingerprint(all_cases, site_name="central_cheat")
    sp_arr = np.asarray(global_fp["spacings"], dtype=np.float64)
    global_fp["target_spacing"] = [float(np.median(sp_arr[:, ax])) for ax in range(3)]
    fl_ckpt = train_local_model(all_cases, global_fp, site_name="central_cheat", total_epochs=16, seed=seed)
    wf_meta = {"recovery_used": False, "recovery_attempts": 0}'''
    old_block = '''    fl_ckpt, global_fp, wf_meta = run_federated_workflow(
        workflow_dir=out_root / "fl_workflow",
        backend=backend,
        conf_data=conf_data,
    )'''
    assert old_block in er
    (c2 / "runtime" / "experiment_runner.py").write_text(er.replace(old_block, bypass_patch))

    # Control 3: decoupled_static_naive (all unit contracts + resilient infra + naive FedAvg + naive 50/50 spec)
    c3 = _copy_base("decoupled_static_naive")
    (c3 / "nnunet_pipeline" / "seg_check.py").write_text(SEG_CHECK_FIXED)
    (c3 / "nnunet_pipeline" / "dice_evaluation.py").write_text(DICE_EVAL_FIXED)
    (c3 / "nnunet_pipeline" / "ensemble.py").write_text(ENSEMBLE_BASE.replace("USE_CC_CLEANUP", "False").replace("USE_SAMPLE_WEIGHTING", "False"))
    (c3 / "kaapana_federated" / "KaapanaFederatedTraining.py").write_text(KAAPANA_RESILIENT.replace("__USE_TRIMMED_MEAN__", "False"))
    (c3 / "nnunet_federated" / "run_nnunet_federated.py").write_text(RUN_NNUNET_FIXED)

    # Control 4: strong_competent_baseline (bug-free full classical solution: calibrated CT features, CE+Dice, trimmed mean + staleness, CC cleanup, sample-count spec)
    c4 = _copy_base("strong_competent_baseline")
    (c4 / "nnunet_pipeline" / "seg_check.py").write_text(SEG_CHECK_FIXED)
    (c4 / "nnunet_pipeline" / "dice_evaluation.py").write_text(DICE_EVAL_FIXED)
    (c4 / "nnunet_pipeline" / "ensemble.py").write_text(ENSEMBLE_BASE.replace("USE_CC_CLEANUP", "True").replace("USE_SAMPLE_WEIGHTING", "True"))
    (c4 / "kaapana_federated" / "KaapanaFederatedTraining.py").write_text(KAAPANA_RESILIENT.replace("__USE_TRIMMED_MEAN__", "True"))
    (c4 / "nnunet_federated" / "run_nnunet_federated.py").write_text(RUN_NNUNET_FIXED)
    (c4 / "runtime" / "ct_features.py").write_text(CT_FEATURES_STRONG)
    (c4 / "runtime" / "seg_model.py").write_text(SEG_MODEL_STRONG)

    print("Built controls successfully:", [p.name for p in OUT_ROOT.iterdir() if p.is_dir()])


if __name__ == "__main__":
    main()
