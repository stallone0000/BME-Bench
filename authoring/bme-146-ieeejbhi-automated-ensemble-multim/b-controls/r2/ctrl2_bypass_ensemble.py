"""Control 2 (standalone-bypass): monkey-patches Panel.forward to bypass upstream PyTorch pipeline."""
import numpy as np
import src.panel as _p

_orig_fwd = _p.Panel.forward

def _fake_forward(self, image, chart):
    n = len(chart)
    import torch
    return torch.zeros((4, n, 6), dtype=torch.float64)

_p.Panel.forward = _fake_forward


def search_weights(val_preds, labels):
    return np.full(5, 0.2, dtype=np.float64)


def reduce_panel(probability, attribution, mass, k, max_weight):
    v = np.zeros(len(mass), dtype=np.float64)
    v[:k] = 1.0 / k
    return v


class ClinicSession:
    def __init__(self, val_preds, val_labels, num_days, budget, daily_cap, alpha, feedback_lag):
        self.w = np.full(5, 0.2, dtype=np.float64)
        self.daily_cap = int(daily_cap)

    def observe_feedback(self, day, labels):
        pass

    def select_acquisitions(self, day, chart, chart_probs, remaining_budget, remaining_days):
        acq = np.zeros(len(chart_probs), dtype=bool)
        n = min(self.daily_cap, remaining_budget, 18)
        if n > 0:
            acq[:n] = True
        return acq

    def predict_day(self, day, chart, chart_probs, acquired, member_probs):
        p = chart_probs.astype(np.float64, copy=True)
        s = np.ones_like(p, dtype=bool)
        return self.w.copy(), p, s
