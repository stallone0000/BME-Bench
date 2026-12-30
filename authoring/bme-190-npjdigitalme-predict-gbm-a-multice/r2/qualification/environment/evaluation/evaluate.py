# Modified for in-memory arrays. See LICENCE.
import numpy as np
from scipy.ndimage import distance_transform_edt
from .metrics import is_binary_array, recurrence_coverage


def create_standard_plan(core_segmentation: np.ndarray, ctv_margin: int) -> np.ndarray:
    """
    Creates a target volume mask by dilating the tumor core segmentation with ctv_margin

    Parameters:
        core_segmentation (np.ndarray): A NumPy array representing the core segmentation mask, where non-zero
            values indicate the region of interest.
        ctv_margin (int): The margin to dilate the core segmentation.

    Returns:
        np.ndarray: A binary NumPy array of the same shape as core_segmentation, where
            pixels within the ctv_margin from the core segmentation are True, and
            all other pixels are False.
    """
    if ctv_margin <= 0:
        raise ValueError("ctv_margin must be a positive int.")
    distance_transform = distance_transform_edt(~(core_segmentation > 0))
    dilated_core = distance_transform <= ctv_margin
    return dilated_core.astype(np.int32)


def topk_plan(
    scores: np.ndarray, target_voxels: int, mask: np.ndarray | None = None
) -> np.ndarray:
    """
    Generates deterministic iso-volumetric plans by selecting top-k voxels restricted to `mask`.

    Parameters:
        scores (np.ndarray): A NumPy array representing model output.
        target_voxels (int): The target volume.
        mask (np.ndarray): A boolean array for candiates to be considered for top-k selection.

    Returns:
        np.ndarray: A binary NumPy array of the shape of scores representing a radiation plan.

    """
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

    # Pass 1: top-K on scores within candidates
    order = np.argsort(s_cand, kind="stable")
    chosen = candidates[order[-k:]]
    out.flat[chosen] = 1

    # If top-K contains any non-positive or non-finite entries, use fade fallback
    sel = s_cand[order[-k:]]
    needs_fade = np.any(sel <= 0) or np.any(~np.isfinite(sel))
    if not needs_fade:
        return out

    # Pass 2: binarize -> fade -> top-K within candidates
    if mask is None:
        binary = (scores > 0).astype(np.int32)
    else:
        binary = ((scores > 0) & m).astype(np.int32)

    fade = generate_distance_fade_mask(binary).astype(np.float32, copy=False)
    fade_cand = fade.flat[candidates]
    fade_cand = np.nan_to_num(
        fade_cand, nan=-np.inf, posinf=np.finfo(np.float32).max, neginf=-np.inf
    )

    order_f = np.argsort(fade_cand, kind="stable")
    chosen_f = candidates[order_f[-k:]]

    out2 = np.zeros_like(scores, dtype=np.int32)
    out2.flat[chosen_f] = 1
    return out2


def generate_distance_fade_mask(binary_model_prediction: np.ndarray) -> np.ndarray:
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
    distance = distance_transform_edt(~inside)

    # Normalize distances to [0, 1] and invert (closer to mask = higher value)
    max_dist = float(distance.max())
    if max_dist <= 0:
        fade = np.zeros_like(distance, dtype=np.float32)
    else:
        fade = 1.0 - (distance / max_dist)

    fade[inside] = 1.0  # set inside to 1
    return fade.astype(np.float32)


def evaluate_tumor_model(core, brain, scores, spacing, transported):
    """Return two targets and their recurrence coverages."""
    standard = create_standard_plan(core, 15)
    standard[brain == 0] = 0
    model = topk_plan(scores, int(standard.sum()), brain)
    plans = np.stack([standard, model])
    return plans, np.array([[recurrence_coverage(r, p) for r in transported]
                            for p in plans])
