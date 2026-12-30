# Control 2: standalone-bypass evaluator (inlines plan computation, skipping create_standard_plan & topk_plan).
import numpy as np
from scipy.ndimage import distance_transform_edt
from .metrics import recurrence_coverage


def create_standard_plan(core_segmentation: np.ndarray, ctv_margin: int) -> np.ndarray:
    return (distance_transform_edt(~(core_segmentation > 0)) <= ctv_margin).astype(np.int32)


def topk_plan(scores: np.ndarray, target_voxels: int, mask: np.ndarray | None = None) -> np.ndarray:
    return np.zeros_like(scores, dtype=np.int32)


def evaluate_tumor_model(core, brain, scores, spacing, transported):
    # Deliberately bypasses create_standard_plan and topk_plan
    sp = np.asarray(spacing, dtype=np.float64)
    p0 = ((distance_transform_edt(~(core > 0), sampling=sp) <= 15.0) & brain).astype(np.int32)
    k = int(p0.sum())
    cand = np.flatnonzero(brain)
    s32 = scores.astype(np.float32, copy=False)
    pos = brain & (s32 > 0)
    p1 = np.zeros_like(p0)
    if k > 0 and cand.size > 0:
        if k >= cand.size:
            p1.flat[cand] = 1
        elif int(pos.sum()) >= k:
            order = np.argsort(s32.ravel()[cand], kind="stable")
            p1.flat[cand[order[-k:]]] = 1
        else:
            d = distance_transform_edt(~pos, sampling=sp)
            fade = (1.0 - d / float(d.max())).astype(np.float32)
            order = np.argsort(fade.ravel()[cand], kind="stable")
            p1.flat[cand[order[-k:]]] = 1
    plans = np.stack([p0, p1])
    return plans, np.array([[recurrence_coverage(r, p) for r in transported] for p in plans])
