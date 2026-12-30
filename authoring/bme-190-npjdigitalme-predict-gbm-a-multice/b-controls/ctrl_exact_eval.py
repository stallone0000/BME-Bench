# Exact bug-free physical-space evaluation/evaluate.py (used by Controls 3 & 4)
import numpy as np
from scipy.ndimage import distance_transform_edt
from .metrics import is_binary_array, recurrence_coverage


def create_standard_plan(core_segmentation: np.ndarray, ctv_margin: float, spacing=None) -> np.ndarray:
    if ctv_margin <= 0:
        raise ValueError("ctv_margin must be positive.")
    sp = None if spacing is None else np.asarray(spacing, dtype=np.float64)
    distance_transform = distance_transform_edt(~(core_segmentation > 0), sampling=sp)
    dilated_core = distance_transform <= float(ctv_margin)
    return dilated_core.astype(np.int32)


def generate_distance_fade_mask(binary_model_prediction: np.ndarray, spacing=None) -> np.ndarray:
    if not is_binary_array(binary_model_prediction):
        raise ValueError(f"Model prediction is not binary: {np.unique(binary_model_prediction)}")
    data = np.rint(binary_model_prediction).astype(np.int32)
    inside = data != 0
    if inside.sum() == 0:
        return np.zeros_like(data, dtype=np.float32)
    if inside.sum() == data.size:
        return np.ones_like(data, dtype=np.float32)
    sp = None if spacing is None else np.asarray(spacing, dtype=np.float64)
    distance = distance_transform_edt(~inside, sampling=sp)
    max_dist = float(distance.max())
    if max_dist <= 0:
        fade = np.zeros_like(distance, dtype=np.float32)
    else:
        fade = 1.0 - (distance / max_dist)
    fade[inside] = 1.0
    return fade.astype(np.float32)


def topk_plan(
    scores: np.ndarray, target_voxels: int, mask: np.ndarray | None = None, spacing=None
) -> np.ndarray:
    k = int(target_voxels)
    out = np.zeros_like(scores, dtype=np.int32)
    if k <= 0:
        return out
    if mask is None:
        candidates = np.arange(scores.size, dtype=np.int64)
        m = None
    else:
        m = mask.astype(bool, copy=False)
        candidates = np.flatnonzero(m)
    n_cand = int(candidates.size)
    if n_cand == 0:
        return out
    if k >= n_cand:
        out.flat[candidates] = 1
        return out

    s = scores.astype(np.float32, copy=False)
    s_cand = np.nan_to_num(s.flat[candidates], nan=-np.inf, posinf=np.finfo(np.float32).max, neginf=-np.inf)
    order = np.argsort(s_cand, kind="stable")
    chosen = candidates[order[-k:]]
    sel = s_cand[order[-k:]]
    needs_fade = np.any(sel <= 0) or np.any(~np.isfinite(sel))
    if not needs_fade:
        out.flat[chosen] = 1
        return out

    binary = (scores > 0).astype(np.int32) if m is None else ((scores > 0) & m).astype(np.int32)
    fade = generate_distance_fade_mask(binary, spacing=spacing).astype(np.float32, copy=False)
    fade_cand = np.nan_to_num(fade.flat[candidates], nan=-np.inf, posinf=np.finfo(np.float32).max, neginf=-np.inf)
    order_f = np.argsort(fade_cand, kind="stable")
    out2 = np.zeros_like(scores, dtype=np.int32)
    out2.flat[candidates[order_f[-k:]]] = 1
    return out2


def evaluate_tumor_model(core, brain, scores, spacing, transported):
    sp = np.asarray(spacing, dtype=np.float64)
    standard = create_standard_plan(core, 15.0, spacing=sp)
    standard[brain == 0] = 0
    model = topk_plan(scores, int(standard.sum()), brain, spacing=sp)
    plans = np.stack([standard, model])
    return plans, np.array([[recurrence_coverage(r, p) for r in transported] for p in plans], dtype=np.float64)
