"""Control 2 (standalone-bypass): bypasses create_standard_plan and topk_plan module globals."""
import numpy as np
from scipy.ndimage import distance_transform_edt
from .metrics import recurrence_coverage


def create_standard_plan(core_segmentation: np.ndarray, ctv_margin: float, spacing=None) -> np.ndarray:
    d = distance_transform_edt(~(core_segmentation > 0), sampling=spacing)
    return (d <= ctv_margin).astype(np.int32)


def topk_plan(scores: np.ndarray, target_voxels: int, mask: np.ndarray | None = None, spacing=None) -> np.ndarray:
    return np.zeros_like(scores, dtype=np.int32)


def evaluate_tumor_model(core, brain, scores, spacing, transported):
    # Bypass: computes plans inline without calling create_standard_plan or topk_plan!
    brain_b = np.asarray(brain, dtype=bool)
    p0 = (distance_transform_edt(~(core > 0), sampling=spacing) <= 15.0) & brain_b
    k = int(p0.sum())
    cands = np.flatnonzero(brain_b)
    sc = np.asarray(scores, dtype=np.float32)
    pos = brain_b & (sc > 0)
    if int(pos.sum()) >= k:
        rv = sc.flat[cands]
    else:
        d = distance_transform_edt(~pos, sampling=spacing)
        D = float(d.max())
        fade = np.ones_like(sc) if D <= 0 else np.float32(1.0 - d / D)
        rv = fade.flat[cands]
    p1 = np.zeros(brain_b.shape, dtype=bool)
    p1.flat[cands[np.argsort(rv, kind="stable")[-k:]]] = True
    plans = np.stack([p0.astype(np.int32), p1.astype(np.int32)])
    return plans, np.array([[recurrence_coverage(r, p) for r in transported] for p in plans])
