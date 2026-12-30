python3 - <<'PY'
from pathlib import Path
p=Path('WeightOptimisation/Optimisation.py')
s=p.read_text()
a=s.index('\n\nclass _PulsePlanner:')
s=s[:a]+'''

@njit
def _peak_heat(live, ends, deposits):
    peak = 0.
    for path in live:
        heat = 0.
        previous = 0.
        for i, execute in enumerate(path):
            if execute:
                heat = heat * np.exp(-(ends[i] - previous) / 28000.) + deposits[i]
                previous = ends[i]
                peak = max(peak, heat)
    return peak
'''+s[a:]
s=s.replace('''        ends = (case['gates'][:, :, None] + case['delay'][:, None, :]
                + case['dwell'][:, None, None]).reshape(self.slots, self.options)
''','''        starts = case['gates'][:, :, None] + case['delay'][:, None, :]
        ends = (starts + case['dwell'][:, None, None]).reshape(self.slots, self.options)
        self.absolute_ends = (case['origin'][:, None, None] + starts
                              + case['dwell'][:, None, None]).ravel()
''')
a=s.index('    def _rank(')
b=s.index('    def _pair_step(',a)
s=s[:a]+'''    def _rank(self, picks, weights):
        selected = self.beams[:, picks]
        fluence = self.live * weights
        dose = np.einsum('si,siv->sv', fluence, selected)
        target, distal = dose[:, self.target], dose[:, self.distal]
        entrance = dose[:, self.case['lab'] == 2]
        peak = _peak_heat(self.live, self.absolute_ends[picks], weights * self.heat_load[picks])

        final_error = np.sqrt(np.mean((target - 10.)**2))
        motion = np.sqrt(np.mean((target - target.mean(axis=0))**2))
        distal_rms = np.sqrt(np.mean(distal**2))
        if not self.full_passes:
            return (final_error / self.goals[0] + .05 * motion / self.goals[1]
                    + .05 * distal_rms / self.goals[3] + .05 * peak)

        interim_error = 0.
        target_columns = selected[:, :, self.target]
        for stage in (0, 1):
            partial = np.einsum('si,siv->sv', fluence * (self.stages <= stage), target_columns)
            interim_error += np.mean((partial - 10. * (stage + 1) / 3.)**2)
        interim = np.sqrt(.5 * interim_error)
        d95 = np.sort(target, axis=1)[:, -1 - int(.95 * target.shape[1])]
        v95 = (target >= 9.5).mean(axis=1)
        violation = np.maximum(0., np.array([
            target.max() - 13.8, distal.max() - 10.4, entrance.max() - 12.9,
            7.5 - d95.min(), 4. * (.65 - v95.min()),
        ]))
        relative = np.array([final_error, motion, interim, distal_rms, peak])
        goal = np.r_[self.goals, 3.26]
        hard = np.r_[.570, .131, .550, 5.95, 3.41] / goal
        pooled = np.r_[.560, .125, .520, 5.78, 3.31] / goal
        relative /= goal
        mean_error = abs(target.mean() - 10.)
        return (80. * max(0., mean_error - .9) + 30. * violation.sum()
                + 12. * np.maximum(relative - hard, 0.).sum()
                + 3. * np.maximum(relative - pooled, 0.).sum()
                + relative.max() + .16 * relative.sum())

'''+s[b:]
s=s.replace('keep(picks, weights, residual)','keep(picks, weights)').replace('self._rank(picks, weights, residual)','self._rank(picks, weights)')
p.write_text(s)
PY
grep -n 'keep\|_rank' WeightOptimisation/Optimisation.py
PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 python3 smoke.py
