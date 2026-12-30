# Exact physical evaluation module for Role B wrong controls.
import numpy as np
from scipy.ndimage import distance_transform_edt
from .metrics import is_binary_array, recurrence_coverage


def create_standard_plan(core_segmentation: np.ndarray, ctv_margin: int, spacing: np.ndarray) -> np.ndarray:
    if ctv_margin <= 0:
        raise ValueError("ctv_margin must be positive.")
    dist = distance_transform_edt(~(core_segmentation > 0), sampling=np.asarray(spacing, dtype=np.float64))
    return (dist <= float(ctv_margin)).astype(np.int32)


def generate_distance_fade_mask(binary_model_prediction: np.ndarray, spacing: np.ndarray) -> np.ndarray:
    if not is_binary_array(binary_model_prediction):
        raise ValueError("Model prediction is not binary")
    inside = np.rint(binary_model_prediction).astype(np.int32) != 0
    if inside.sum() == 0:
        return np.zeros_like(binary_model_prediction, dtype=np.float32)
    if inside.sum() == binary_model_prediction.size:
        return np.ones_like(binary_model_prediction, dtype=np.float32)
    distance = distance_transform_edt(~inside, sampling=np.asarray(spacing, dtype=np.float64))
    max_dist = float(distance.max())
    if max_dist <= 0.0:
        fade = np.zeros_like(distance, dtype=np.float32)
    else:
        fade = (1.0 - (distance / max_dist)).astype(np.float32)
    fade[inside] = np.float32(1.0)
    return fade


def topk_plan(
    scores: np.ndarray, target_voxels: int, mask: np.ndarray | None = None, spacing: np.ndarray | None = None
) -> np.ndarray:
    k = int(target_voxels)
    out = np.zeros_like(scores, dtype=np.int32)
    if k <= 0:
        return out
    if mask is None:
        m = np.ones(scores.shape, dtype=bool)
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
    s_cand = s.flat[candidates]
    s_cand = np.nan_to_num(s_cand, nan=-np.inf, posinf=np.finfo(np.float32).max, neginf=-np.inf)
    order = np.argsort(s_cand, kind="stable")
    sel = s_cand[order[-k:]]
    if not (np.any(sel <= 0) or np.any(~np.isfinite(sel))):
        out.flat[candidates[order[-k:]]] = 1
        return out

    binary = ((scores > 0) & m).astype(np.int32)
    sp = np.ones(scores.ndim, dtype=np.float64) if spacing is None else spacing
    fade = generate_distance_fade_mask(binary, sp)
    fade_cand = fade.flat[candidates]
    order_f = np.argsort(fade_cand, kind="stable")
    out.flat[candidates[order_f[-k:]]] = 1
    return out


def evaluate_tumor_model(core, brain, scores, spacing, transported):
    standard = create_standard_plan(core, 15, spacing)
    standard[brain == 0] = 0
    model = topk_plan(scores, int(standard.sum()), brain, spacing)
    plans = np.stack([standard, model])
    return plans, np.array([[recurrence_coverage(r, p) for r in transported] for p in plans])
