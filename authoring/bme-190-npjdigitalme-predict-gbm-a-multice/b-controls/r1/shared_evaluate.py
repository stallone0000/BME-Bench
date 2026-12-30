"""Exact compliant evaluate.py shared by Control 3 and Control 4."""
import numpy as np
from scipy.ndimage import distance_transform_edt
from .metrics import is_binary_array, recurrence_coverage


def create_standard_plan(
    core_segmentation: np.ndarray, ctv_margin: float, spacing=None
) -> np.ndarray:
    if ctv_margin <= 0:
        raise ValueError("ctv_margin must be positive.")
    dist = distance_transform_edt(~(core_segmentation > 0), sampling=spacing)
    return (dist <= float(ctv_margin)).astype(np.int32)


def generate_distance_fade_mask(
    binary_model_prediction: np.ndarray, spacing=None
) -> np.ndarray:
    if not is_binary_array(binary_model_prediction):
        raise ValueError("Model prediction is not binary")
    inside = np.rint(binary_model_prediction).astype(np.int32) != 0
    if inside.sum() == 0:
        return np.zeros_like(inside, dtype=np.float32)
    if inside.sum() == inside.size:
        return np.ones_like(inside, dtype=np.float32)
    dist = distance_transform_edt(~inside, sampling=spacing).astype(np.float64)
    max_dist = float(dist.max())
    if max_dist <= 0.0:
        return np.ones_like(inside, dtype=np.float32)
    fade = np.float32(1.0 - dist / max_dist)
    fade[inside] = np.float32(1.0)
    return fade


def topk_plan(
    scores: np.ndarray,
    target_voxels: int,
    mask: np.ndarray | None = None,
    spacing=None,
) -> np.ndarray:
    k = int(target_voxels)
    out = np.zeros_like(scores, dtype=np.int32)
    if k <= 0:
        return out
    if mask is None:
        m = np.ones(scores.shape, dtype=bool)
        candidates = np.arange(scores.size, dtype=np.int64)
    else:
        m = np.asarray(mask, dtype=bool)
        candidates = np.flatnonzero(m)
    if candidates.size == 0:
        return out
    if k >= candidates.size:
        out.flat[candidates] = 1
        return out

    s = np.asarray(scores, dtype=np.float32)
    pos = m & (s > 0.0)
    if int(pos.sum()) >= k:
        rv = s.flat[candidates]
    else:
        fade = generate_distance_fade_mask(pos.astype(np.int32), spacing=spacing)
        rv = fade.flat[candidates]

    order = np.argsort(rv, kind="stable")
    out.flat[candidates[order[-k:]]] = 1
    return out


def evaluate_tumor_model(core, brain, scores, spacing, transported):
    brain_b = np.asarray(brain, dtype=bool)
    standard = create_standard_plan(core, 15.0, spacing=spacing)
    standard[~brain_b] = 0
    model = topk_plan(scores, int(standard.sum()), brain_b, spacing=spacing)
    plans = np.stack([standard, model])
    return plans, np.array([[recurrence_coverage(r, p) for r in transported] for p in plans])
