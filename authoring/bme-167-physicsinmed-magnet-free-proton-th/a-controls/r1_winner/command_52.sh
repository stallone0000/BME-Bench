python3 - <<'PY'
from pathlib import Path
p=Path('WeightOptimisation/Optimisation.py')
s=p.read_text()
s=s.replace('A smooth penalty near the planning goal, with bounded slope far from it.','A quadratic cost with increasing pressure near the planning goal.')
s=s.replace('def _relaxed_cost(residual, cuts, lower, upper, penalty):','def _relaxed_cost(residual, cuts, lower, upper, penalty, priority):')
s=s.replace('        cost += term\n        derivative[a:b] = 2. * slope * residual[a:b]','        cost += priority[group] * term\n        derivative[a:b] = 2. * priority[group] * slope * residual[a:b]')
s=s.replace('def _slot_update(matrix, cuts, squares, lower, upper, penalty, end_cooling,','def _slot_update(matrix, cuts, squares, lower, upper, penalty, priority, end_cooling,')
s=s.replace('best_score += _group_cost(np.dot(part, part), h)[0]','best_score += priority[h] * _group_cost(np.dot(part, part), h)[0]')
s=s.replace('value += _group_cost(base[h] + w * (linear[h] + w * squares[col, h]), h)[0]','value += priority[h] * _group_cost(\n                    base[h] + w * (linear[h] + w * squares[col, h]), h)[0]')
s=s.replace('def _sweep(matrix, cuts, squares, lower, upper, penalty, end_cooling, heat_slots,','def _sweep(matrix, cuts, squares, lower, upper, penalty, priority, end_cooling, heat_slots,')
s=s.replace('end_cooling, heat_slots, heat_load, heat_start,\n                                picks','priority, end_cooling, heat_slots, heat_load, heat_start,\n                                picks')
s=s.replace('        self.penalty = np.zeros(len(self.reference))','        self.penalty = np.zeros(len(self.reference))\n        self.priority = np.ones(4)')
s=s.replace('self.upper, self.penalty)','self.upper, self.penalty, self.priority)')
s=s.replace('local_curvature[a:b] = slope','local_curvature[a:b] = self.priority[group] * slope')
s=s.replace('                               self.upper, self.penalty, self.end_cooling, self.heat_slots,','                               self.upper, self.penalty, self.priority,\n                               self.end_cooling, self.heat_slots,')
s=s.replace('                             self.upper, self.penalty, self.end_cooling, self.heat_slots,','                             self.upper, self.penalty, self.priority,\n                             self.end_cooling, self.heat_slots,')
s=s.replace('                    leaders = fitted.argmax(axis=1)','                    leaders = np.where(subset, fitted, -1.).argmax(axis=1)')
s=s.replace('        return (30. * violation.sum()','        mean_error = abs(target.mean() - 10.)\n        return (80. * max(0., mean_error - .9) + 30. * violation.sum()')
s=s.replace('            if trial in (1, 6, 11):\n                self._coverage_floor(best_picks, best_weights)','''            if trial in (1, 5, 9, 13, 18, 22):
                self._coverage_floor(best_picks, best_weights)
                residual = self._residual(best_picks, best_weights)
                current = np.array([
                    np.linalg.norm(residual[a:b]) for a, b in zip(self.cuts[:-1], self.cuts[1:])
                ])
                emphasis = 7. if trial in (5, 13, 22) else 3.
                self.priority[:] = 1. + np.clip(emphasis * (current - .975), 0., 2.5)
                self.penalty[self.heat_start:] = 3.8 if trial in (5, 13, 22) else 1.8''')
p.write_text(s)
PY
grep -nE '_sweep\(|_relaxed_cost\(|priority' WeightOptimisation/Optimisation.py
PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 python3 smoke.py
