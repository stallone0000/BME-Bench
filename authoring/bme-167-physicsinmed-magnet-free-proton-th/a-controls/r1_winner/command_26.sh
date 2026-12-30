python3 - <<'PY'
from pathlib import Path
p=Path('WeightOptimisation/Optimisation.py')
s=p.read_text()
s=s.replace('derivative = np.zeros(len(reference) - cuts[-1])','derivative = np.zeros(len(reference) - cuts[-1], dtype=residual.dtype)')
s=s.replace('self.matrix = np.ascontiguousarray(np.concatenate(pieces, axis=1))','self.matrix = np.concatenate(pieces, axis=1, dtype=np.float32)')
s=s.replace('self.reference = np.concatenate([*references, np.zeros(width + heat_matrix.shape[1])])','self.reference = np.concatenate([*references, np.zeros(width + heat_matrix.shape[1])],\n                                        dtype=np.float32)')
a=s.index('    def _relax(')
b=s.index('    def _rank(',a)
s=s[:a]+'''    def _relax(self, initial, allowed, iterations):
        # Pack remaining alternatives by reservation so late relaxation
        # rounds only multiply the columns that can still change.
        count = int(allowed.sum(axis=1).max())
        if allowed.all():
            matrix = self.matrix
            indices = None
            active = allowed
            x = initial.astype(np.float32).ravel()
        else:
            indices = np.zeros((self.slots, count), dtype=np.intp)
            active = np.zeros(indices.shape, dtype=bool)
            for i, row in enumerate(allowed):
                columns = np.flatnonzero(row)
                indices[i, :len(columns)] = columns
                active[i, :len(columns)] = True
            matrix = self.matrix[(self.first[:, None] + indices).ravel()]
            x = np.take_along_axis(initial, indices, axis=1).astype(np.float32)
            x[~active] = 0.
            x = x.ravel()

        y = x.copy()
        residual = y @ matrix - self.reference
        previous = residual.copy()
        momentum = 1.
        step = 1.
        for iteration in range(iterations):
            cost, dual = _relaxed_cost(residual, self.cuts, self.lower,
                                       self.upper, self.penalty)
            gradient = matrix @ dual
            step *= 1.08
            for _ in range(35):
                candidate = _project_pulses((y - np.float32(step) * gradient).reshape(active.shape),
                                             active).ravel()
                delta = candidate - y
                candidate_residual = residual + delta @ matrix
                candidate_cost, _ = _relaxed_cost(candidate_residual, self.cuts, self.lower,
                                                  self.upper, self.penalty)
                if candidate_cost <= cost + gradient @ delta + (delta @ delta) / (2. * step) + 3e-8:
                    break
                step *= .5
            next_momentum = (1. + np.sqrt(1. + 4. * momentum**2)) / 2.
            if (y - candidate) @ (candidate - x) > 0.:
                next_momentum = 1.
            extrapolation = np.float32((momentum - 1.) / next_momentum
                                       if next_momentum != 1. else 0.)
            y = candidate + extrapolation * (candidate - x)
            residual = candidate_residual + extrapolation * (candidate_residual - previous)
            if iteration % 25 == 24:
                residual = y @ matrix - self.reference
            previous = candidate_residual
            x, momentum = candidate, next_momentum

        if indices is None:
            return x.reshape(allowed.shape)
        result = np.zeros(allowed.shape, dtype=np.float32)
        rows, compact = np.nonzero(active)
        result[rows, indices[rows, compact]] = x.reshape(active.shape)[rows, compact]
        return result

    def _residual(self, picks, weights):
        return weights.astype(np.float32) @ self.matrix[picks] - self.reference

'''+s[b:]
s=s.replace("dose = residual[self.cuts[-1]:self.heat_start].reshape(self.scenarios, -1)","dose = np.einsum('si,siv->sv', self.live * weights, self.beams[:, picks])")
s=s.replace('    def _refine(self, picks, weights, sweeps, deadline, keep):\n        from time import monotonic\n\n','    def _refine(self, picks, weights, sweeps, keep):\n')
s=s.replace('        for iteration in range(sweeps):\n            if monotonic() >= deadline:\n                break\n','        for iteration in range(sweeps):\n            if iteration % 8 == 7:\n                residual = self._residual(picks, weights)\n')
s=s.replace('    def solve(self):\n        from time import monotonic\n\n        start = monotonic()\n        deadline = start + 49.\n        if not self.full_passes:\n            deadline = start + 18.\n','    def solve(self):\n')
s=s.replace('relaxed = self._relax(initial, allowed, 180, start + (15. if self.full_passes else 9.))','relaxed = self._relax(initial, allowed, 165 if self.full_passes else 90)')
s=s.replace('self._refine(self.first + preference[:, 0], weights, 36, deadline, keep)','self._refine(self.first + preference[:, 0], weights, 32, keep)')
s=s.replace('        for trial in range(22):\n            if monotonic() >= deadline:\n                break\n','        trials = 14 if self.matrix.size > 15_000_000 else 25\n        for trial in range(trials):\n')
s=s.replace('self._relax(relaxed * subset, subset, 75, deadline)','self._relax(relaxed * subset, subset, 90)')
s=s.replace('self._refine(picks, weights, 26, deadline, keep)','self._refine(picks, weights, 20, keep)')
p.write_text(s)
PY
PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 python3 smoke.py
