# GPL-3.0. Adapted 2026-12-31. See environment/COPYING.
import numpy as np
def fc_matrix(ts):
    """ts: (T, R) ROI time series -> (R, R) functional-connectivity matrix."""
    return np.corrcoef(ts.T)


def fc_edges(fc):
    """Upper-triangle (excluding diagonal) edges of an FC matrix."""
    return fc[np.triu_indices(fc.shape[0], k=1)]

def f1_edges(fc_pred, fc_true, top_frac):
    """Edge-detection F1 at a top-fraction threshold (paper's F1-0.25 / F1-0.5).

    Each edge vector is binarized by keeping its own strongest ``top_frac`` edges
    (per-matrix percentile), then F1 is computed between the two binary masks.
    """
    ep, et = fc_edges(fc_pred), fc_edges(fc_true)
    bt = (et >= np.percentile(et, 100 * (1 - top_frac))).astype(int)
    bp = (ep >= np.percentile(ep, 100 * (1 - top_frac))).astype(int)
    tp = int(((bt == 1) & (bp == 1)).sum())
    fp = int(((bt == 0) & (bp == 1)).sum())
    fn = int(((bt == 1) & (bp == 0)).sum())
    prec = tp / (tp + fp) if (tp + fp) else 0.0
    rec = tp / (tp + fn) if (tp + fn) else 0.0
    return 2 * prec * rec / (prec + rec) if (prec + rec) else 0.0

def errors(pred, true):
    pred, true = pred.astype(float), true.astype(float)

    def loss(axis):
        a,b = [m-m.mean(axis,keepdims=True) for m in (pred,true)]
        norm = np.sqrt((a*a).sum(axis)*(b*b).sum(axis))
        return 1-((a*b).sum(axis)/norm).mean()

    p,t = fc_matrix(pred), fc_matrix(true)
    return np.array([np.sqrt(np.mean((pred-true)**2)),loss(0),loss(1),
                     np.sqrt(np.mean((fc_edges(p)-fc_edges(t))**2)),
                     np.sqrt(np.mean([(fc_edges(fc_matrix(a))-fc_edges(fc_matrix(b)))**2
                        for a,b in zip(np.split(pred,7),np.split(true,7))]))])
