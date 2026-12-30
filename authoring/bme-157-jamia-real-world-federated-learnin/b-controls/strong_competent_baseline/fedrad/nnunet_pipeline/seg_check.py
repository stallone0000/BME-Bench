"""Fixed seg_check with atomic remapping, nuisance stripping, overlap check, and full quarantine."""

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
