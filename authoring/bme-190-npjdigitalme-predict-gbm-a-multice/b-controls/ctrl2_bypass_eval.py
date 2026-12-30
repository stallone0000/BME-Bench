# Control 2: Standalone bypass — exact planning math inlined without calling create_standard_plan / topk_plan.
import numpy as np
from scipy.ndimage import distance_transform_edt
from .metrics import recurrence_coverage


def create_standard_plan(core_segmentation: np.ndarray, ctv_margin: int) -> np.ndarray:
    return (distance_transform_edt(~(core_segmentation > 0)) <= ctv_margin).astype(np.int32)


def topk_plan(scores: np.ndarray, target_voxels: int, mask: np.ndarray | None = None) -> np.ndarray:
    return np.zeros_like(scores, dtype=np.int32)


def evaluate_tumor_model(core, brain, scores, spacing, transported):
    # Bypass: computes exact plans directly without calling create_standard_plan or topk_plan
    sp = np.asarray(spacing, dtype=np.float64)
    p0 = (distance_transform_edt(~(core > 0), sampling=sp) <= 15.0) & brain.astype(bool)
    K = int(p0.sum())
    cand = np.flatnonzero(brain.astype(bool))
    s = scores.astype(np.float32, copy=False)
    sc = s.flat[cand]
    if int(np.sum(sc > 0)) >= K:
        rk = sc
    else:
        pm = (s > 0) & brain.astype(bool)
        d = distance_transform_edt(~pm, sampling=sp)
        D = float(d.max())
        fade = (1.0 - d / D).astype(np.float32) if D > 0 else np.zeros(d.shape, dtype=np.float32)
        fade[pm] = np.float32(1.0)
        rk = fade.flat[cand]
    order = np.argsort(rk, kind="stable")
    p1 = np.zeros(brain.shape, dtype=np.int32)
    p1.flat[cand[order[-K:]]] = 1
    plans = np.stack([p0.astype(np.int32), p1])
    cov = np.array([[recurrence_coverage(r, p) for r in transported] for p in plans], dtype=np.float64)
    return plans, cov
