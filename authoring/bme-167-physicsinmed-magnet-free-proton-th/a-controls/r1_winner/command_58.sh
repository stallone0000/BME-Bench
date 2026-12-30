python3 - <<'PY'
from pathlib import Path
p=Path('WeightOptimisation/Optimisation.py')
s=p.read_text().replace('        trials = 14 if self.matrix.size > 15_000_000 else 25','''        if self.matrix.size > 40_000_000:
            trials, sweeps = 11, 16
        elif self.matrix.size > 15_000_000:
            trials, sweeps = 14, 20
        else:
            trials, sweeps = 25, 20''').replace('self._refine(picks, weights, 20, keep)', 'self._refine(picks, weights, sweeps, keep)')
s=s.replace('        self.goals = np.array([.550, .121, .507, 5.72])','''        # Normalize the four error blocks by goals inside the pooled limits.
        self.goals = np.array([.550, .121, .507, 5.72])''')
s=s.replace('        earliest = ends.min(axis=1)','''        # Cache heat at the earliest possible pulse end in each reservation.
        # Earlier deposits cool over the remaining interval for the selected
        # gate, while the deposit at this reservation is added at full load.
        earliest = ends.min(axis=1)''')
p.write_text(s)
PY
