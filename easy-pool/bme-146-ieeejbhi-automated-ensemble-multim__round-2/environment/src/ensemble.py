# Modified for offline calibration, causal triage shifts, and capped uncertainty review.
import numpy as np


def search_weights(val_preds, labels):
    """Fit five probability weights to the disjoint adjudication cohort."""
    def evaluate(weights):
        if sum(weights) == 0:
            return np.inf
        avg_preds = np.average(val_preds, weights=weights, axis=0)
        return -np.log(avg_preds[np.arange(len(labels)), labels]).mean()

    # Starter only
    return np.full(len(val_preds), 1.0 / len(val_preds), dtype=np.float64)


def reduce_panel(probability, attribution, mass, k, max_weight):
    """Return a sparse, bounded mass vector for this patient's paired variants."""
    n = len(mass)
    idx = np.argsort(-mass, kind="stable")[:k]
    w = np.zeros(n, dtype=np.float64)
    w[idx] = np.minimum(max_weight, 1.0 / len(idx))
    w /= w.sum()
    return w


class ClinicSession:
    """Stateful causal triage controller for a multi-day clinic shift."""

    def __init__(
        self,
        val_preds,
        val_labels,
        num_days,
        budget,
        daily_cap,
        alpha,
        feedback_lag,
    ):
        self.weights = search_weights(val_preds, val_labels)
        self.num_days = int(num_days)
        self.budget = int(budget)
        self.daily_cap = int(daily_cap)
        self.alpha = float(alpha)
        self.feedback_lag = int(feedback_lag)

    def observe_feedback(self, day, labels):
        """Receive delayed adjudicated diagnoses for an earlier clinic day."""
        pass

    def select_acquisitions(
        self, day, chart, chart_probs, remaining_budget, remaining_days
    ):
        """Select which patients on this day receive dermatoscopic imaging."""
        m = len(chart_probs)
        n_take = min(self.daily_cap, remaining_budget, max(0, remaining_budget // max(1, remaining_days)))
        acq = np.zeros(m, dtype=bool)
        if n_take > 0:
            acq[:n_take] = True
        return acq

    def predict_day(self, day, chart, chart_probs, acquired, member_probs):
        """Return causal ensemble weights, 6-class probabilities, and conformal triage sets."""
        prob = chart_probs.astype(np.float64, copy=True)
        idx = np.flatnonzero(acquired)
        if len(idx) > 0:
            prob[idx] = np.tensordot(self.weights, member_probs, axes=(0, 0))
        pred_set = np.zeros_like(prob, dtype=bool)
        pred_set[np.arange(len(prob)), np.argmax(prob, axis=1)] = True
        return self.weights.copy(), prob, pred_set
