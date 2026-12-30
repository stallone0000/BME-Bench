# Modified for in-memory arrays. See LICENCE.
import numpy as np
from scipy.ndimage import distance_transform_edt

from .metrics import recurrence_coverage


def create_standard_plan(core, brain, spacing):
    """Apply the 15 mm centre-to-centre margin inside the baseline brain."""
    distance = distance_transform_edt(~core.astype(bool, copy=False), sampling=spacing)
    return brain & (distance <= 15.0)


def topk_plan(scores, target_voxels, brain, spacing):
    """Select the highest ranked brain voxels, breaking ties by flat index."""
    candidates = np.flatnonzero(brain)
    plan = np.zeros(brain.shape, dtype=bool)
    if target_voxels == len(candidates):
        return brain.copy()

    positive = brain & (scores > 0)
    if np.count_nonzero(positive) < target_voxels:
        distance = distance_transform_edt(~positive, sampling=spacing)
        ranking = (1.0 - distance / distance.max()).astype(np.float32)
    else:
        ranking = scores

    # Candidates start in increasing C order, so stable sorting puts higher
    # indices last among ties.
    order = np.argsort(ranking.ravel()[candidates], kind="stable")
    plan.flat[candidates[order[-target_voxels:]]] = True
    return plan


def evaluate_tumor_model(core, brain, scores, spacing, transported):
    """Build the baseline plans and audit the supplied recurrence weights."""
    standard = create_standard_plan(core, brain, spacing)
    model = topk_plan(scores, np.count_nonzero(standard), brain, spacing)
    plans = np.stack((standard, model))
    coverage = np.array([[recurrence_coverage(weights, plan)
                          for weights in transported] for plan in plans])
    return plans, coverage
