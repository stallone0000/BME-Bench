"""Fixed ensemble_model_combinations + naive or classical sample-count specialization."""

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
    if False:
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
    if False and site_context is not None:
        n_tr = len(site_context.get("train_cases", []))
        w_loc = min(0.45, max(0.15, n_tr / 18.0))
        spec_probs = ensemble_probability_maps([fl_probs, local_probs], weights=[1.0 - w_loc, w_loc])
    else:
        spec_probs = ensemble_probability_maps([fl_probs, local_probs], weights=[0.5, 0.5])
    mask = decode_segmentation_mask(spec_probs, spacing=spacing)
    return spec_probs, mask
