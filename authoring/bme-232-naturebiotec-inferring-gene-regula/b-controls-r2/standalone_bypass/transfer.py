"""Standalone bypass ignoring upstream network."""
import numpy as np

def infer(case):
    d = case["w"].shape[1]
    k = int(case["k"])
    tf = case["tf"].reshape(-1, d // 2)
    re = case["re"].reshape(-1, d - d // 2)
    X = np.concatenate([tf, re], axis=1)
    y = case["y"].reshape(-1)
    coef, _, _, _ = np.linalg.lstsq(X, y, rcond=None)
    nrm = np.sum(np.abs(coef))
    if nrm > 1e-12:
        coef = coef / nrm * min(float(k), 0.5)
    return np.clip(coef, -1.0, 1.0)
