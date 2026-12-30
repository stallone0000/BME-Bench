python3 - <<'PY'
from pathlib import Path
p=Path('WeightOptimisation/Optimisation.py')
s=p.read_text()
s=s.replace('''            return (final_error / self.goals[0] + .05 * motion / self.goals[1]
                    + .05 * distal_rms / self.goals[3] + .05 * peak)''','''            score = (final_error / self.goals[0] + .05 * motion / self.goals[1]
                     + .05 * distal_rms / self.goals[3] + .05 * peak)
            return False, score''')
s=s.replace('''        return (80. * max(0., mean_error - .9) + 30. * violation.sum()
                + 12. * np.maximum(relative - hard, 0.).sum()
                + 3. * np.maximum(relative - pooled, 0.).sum()
                + relative.max() + .16 * relative.sum())''','''        exceeds_limit = np.any(violation > 0.) or np.any(relative > hard)
        score = (80. * max(0., mean_error - .9) + 30. * violation.sum()
                 + 12. * np.maximum(relative - hard, 0.).sum()
                 + 3. * np.maximum(relative - pooled, 0.).sum()
                 + relative.max() + .16 * relative.sum())
        return exceeds_limit, score''')
s=s.replace('        best_score = np.inf\n        best_picks', '        best_score = (True, np.inf)\n        best_picks')
p.write_text(s)
PY
PYTHONDONTWRITEBYTECODE=1 python3 smoke.py
