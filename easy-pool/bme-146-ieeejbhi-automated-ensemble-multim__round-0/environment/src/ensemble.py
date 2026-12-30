# Modified for offline calibration and a limited review buffer.
import numpy as np


def search_weights(val_preds, labels):
    """Fit five probability weights to the disjoint adjudication panel."""
    def evaluate(weights):
        if sum(weights) == 0:
            return np.inf
        avg_preds = np.average(val_preds, weights=weights, axis=0)
        return -np.log(avg_preds[np.arange(len(labels)), labels]).mean()

    # Starter only
    return np.full(len(val_preds), 1.0 / len(val_preds))


def reduce_panel(probability, attribution, mass, k):
    """Return a sparse mass vector for this patient's paired variants."""
    idx = np.argsort(-mass, kind='stable')[:k]
    w = np.zeros_like(mass)
    w[idx] = mass[idx] / mass[idx].sum()
    return w
