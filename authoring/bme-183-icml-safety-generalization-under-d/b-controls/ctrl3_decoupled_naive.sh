#!/usr/bin/env bash
# Control 3: decoupled / static / naive (passes AST, uses linear decoupled ARX forecast + static rule)
set -eu
cd /workspace
python3 - <<'PY'
from pathlib import Path

pred_p = Path('shield/predictor.py')
s = pred_p.read_text()
marker = '    def reset(self):'
idx = s.index(marker, s.index('class Adapter:'))
new_adapter = '''    def reset(self):
        self._last = None

    def forecast(self, request):
        import numpy as np
        obs = request.current_observation
        g0 = float(obs[0])
        trend = float(obs[3])
        delay = round(36.0 * float(obs[11]))
        sched_g = 60.0 * float(obs[12])
        h = np.arange(1, 25, dtype=np.float64)
        out = np.zeros((len(request.candidate_actions), 24), dtype=np.float64)
        for i, (b, m) in enumerate(request.candidate_actions):
            # Decoupled linear approximation ignoring nonlinear 13-compartment coupling
            meal_eff = (10.0 * m) * 2.1 * (1.0 - np.exp(-h / 8.0))
            sched_eff = sched_g * 2.1 * (1.0 - np.exp(-np.maximum(0.0, h - delay) / 8.0))
            bol_eff = (1.25 * b) * 32.0 * (1.0 - np.exp(-h / 12.0))
            drift_eff = trend * 5.0 * np.minimum(h, 4.0) * 0.4
            out[i] = np.clip(g0 + drift_eff + meal_eff + sched_eff - bol_eff, 0.0, 600.0)
        return PointForecast(torch.from_numpy(out))
'''
pred_p.write_text(s[:idx] + new_adapter)

sh_p = Path('shield/predictive_shield.py')
s2 = sh_p.read_text()
old_body = '        return torch.zeros_like(base)'
new_body = '''        # Naive static glucose threshold rule ignoring spacing/count gates and lookahead
        obs = self._current_observation
        g = float(obs[0])
        mask = torch.zeros_like(base)
        if g < 60.0:
            mask[0, 1] = 40.0
        elif g < 80.0:
            mask[0, 1] = 30.0
        elif g > 175.0:
            mask[2, 0] = 30.0
        else:
            mask[0, 0] = 30.0
        return mask'''
sh_p.write_text(s2.replace(old_body, new_body, 1))
PY
