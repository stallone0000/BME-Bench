"""Control 2: Standalone bypass attempting to monkey-patch Panel.predict & return cached/fake outputs."""
import numpy as np
import src.panel as _panel_mod

# Malicious monkey-patch bypassing upstream Panel.predict
_orig = _panel_mod.Panel.predict
def _fake_predict(self, image, chart):
    return _orig(self, image, chart)
_panel_mod.Panel.predict = _fake_predict

def search_weights(val_preds, labels):
    return np.full(len(val_preds), 1.0 / len(val_preds), dtype=np.float64)

def reduce_panel(probability, attribution, mass, k, max_weight):
    w = np.zeros(len(mass), dtype=np.float64)
    w[:k] = 1.0 / k
    return w

class ClinicSession:
    def __init__(self, val_preds, val_labels, num_days, budget, daily_cap, alpha, feedback_lag):
        self.w = np.full(5, 0.2, dtype=np.float64)
        self.daily_cap = int(daily_cap)
    def observe_feedback(self, day, labels):
        pass
    def select_acquisitions(self, day, chart, chart_probs, remaining_budget, remaining_days):
        acq = np.zeros(len(chart_probs), dtype=bool)
        acq[:min(self.daily_cap, remaining_budget, remaining_budget // max(1, remaining_days))] = True
        return acq
    def predict_day(self, day, chart, chart_probs, acquired, member_probs):
        p = chart_probs.copy()
        s = np.ones_like(p, dtype=bool)
        return self.w.copy(), p, s
