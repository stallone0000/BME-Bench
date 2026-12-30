# Modified for in-memory arrays. See LICENCE.
import numpy as np
from scipy.ndimage import distance_transform_edt
from .metrics import is_binary_array, recurrence_coverage


def create_standard_plan(core_segmentation, ctv_margin, spacing=None):
    """Include voxel centres at most ctv_margin mm from the core."""
    if ctv_margin <= 0:
        raise ValueError("ctv_margin must be positive.")
    distance_transform = distance_transform_edt(~(core_segmentation > 0), sampling=spacing)
    dilated_core = distance_transform <= ctv_margin
    return dilated_core.astype(np.int32)


def topk_plan(
    scores: np.ndarray, target_voxels: int, mask: np.ndarray | None = None, spacing=None
) -> np.ndarray:
    """Select the requested number of eligible voxels by score or physical distance."""
    k = int(target_voxels)
    out = np.zeros_like(scores, dtype=np.int32)
    if k <= 0:
        return out

    if mask is None:
        candidates = np.arange(scores.size, dtype=np.int64)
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
    s_cand = np.nan_to_num(
        s_cand, nan=-np.inf, posinf=np.finfo(np.float32).max, neginf=-np.inf
    )

    if np.count_nonzero(s_cand > 0) < k:
        positive = s > 0 if mask is None else (s > 0) & m
        fade = generate_distance_fade_mask(positive, spacing)
        s_cand = fade.flat[candidates]

    # Candidates are in ascending flat-index order, so taking the tail of a
    # stable sort gives priority to larger indices when scores tie.
    order = np.argsort(s_cand, kind="stable")
    out.flat[candidates[order[-k:]]] = 1
    return out


def generate_distance_fade_mask(binary_model_prediction: np.ndarray, spacing=None) -> np.ndarray:
    """Rank voxel centres by distance to the nearest positive voxel."""
    if not is_binary_array(binary_model_prediction):
        raise ValueError(
            f"Model prediction is not binary: {np.unique(binary_model_prediction)}"
        )

    data = np.rint(binary_model_prediction).astype(np.int32)
    inside = data != 0

    if inside.sum() == 0:
        return np.zeros_like(data, dtype=np.float32)

    if inside.sum() == data.size:
        return np.ones_like(data, dtype=np.float32)

    # Compute distance transform on background
    distance = distance_transform_edt(~inside, sampling=spacing)

    # Normalize distances to [0, 1] and invert (closer to mask = higher value)
    max_dist = float(distance.max())
    if max_dist <= 0:
        fade = np.zeros_like(distance, dtype=np.float32)
    else:
        fade = 1.0 - (distance / max_dist)

    fade[inside] = 1.0  # set inside to 1
    return fade.astype(np.float32)


def evaluate_tumor_model(core, brain, scores, spacing, transported):
    """Build both targets from baseline inputs and score transported recurrence."""
    standard = create_standard_plan(core, 15, spacing)
    standard[brain == 0] = 0
    model = topk_plan(scores, int(standard.sum()), brain, spacing)
    plans = np.stack([standard, model])
    return plans, np.array([[recurrence_coverage(r, p) for r in transported]
                            for p in plans])
