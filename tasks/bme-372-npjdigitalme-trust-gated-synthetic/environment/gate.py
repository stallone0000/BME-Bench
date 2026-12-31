"""Fixed exposure interlock."""
import numpy as np


def eligible(p, ys, keep_quantile=0.55, min_keep=16):
    proba = np.column_stack([1 - p, p])
    pred = np.argmax(proba, axis=1)
    conf = np.max(proba, axis=1)

    ys = np.asarray(ys).astype(int)
    agree = pred == ys
    if agree.sum() < min_keep:
        return []
    conf_agree = conf[agree]
    tau = np.quantile(conf_agree, keep_quantile)
    keep = agree & (conf >= tau)
    if keep.sum() < min_keep:
        return []
    classes = [np.flatnonzero(keep & (ys == y)) for y in (0, 1)]
    order = [idx[np.argsort(-conf[idx], kind="stable")] for idx in classes]
    return [np.ravel(np.column_stack([i[:k] for i in order]))
            for k in (4, 8, 16) if min(map(len, classes)) >= k]
