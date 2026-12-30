python3 - <<'PY'
from pathlib import Path
p=Path('WeightOptimisation/Optimisation.py')
s=p.read_text()
a=s.index('    def _refine(')
s=s[:a]+'''    def _pair_step(self, picks, weights):
        # At fixed alternatives the dose and the replayed heat are linear
        # in fluence. A pair can improve the plan even when neither weight
        # can move by one quantum on its own.
        residual = self._residual(picks, weights)
        directions = self.matrix[picks].copy() * np.float32(.125)
        cool = self.end_cooling[picks][self.heat_slots].astype(np.float32)
        loads = (weights * self.heat_load[picks])[self.heat_slots]
        residual[self.heat_start:] = (residual[self.heat_start:] - loads) * cool + loads
        directions[:, self.heat_start:] *= cool
        directions[self.heat_slots, self.heat_start_ordinal] = (
            .125 * self.heat_load[picks][self.heat_slots]
        )
        value, gradient = _relaxed_cost(residual, self.cuts, self.lower,
                                        self.upper, self.penalty)
        local_curvature = np.zeros_like(residual)
        for group, (a, b) in enumerate(zip(self.cuts[:-1], self.cuts[1:])):
            _, slope = _group_cost(residual[a:b] @ residual[a:b], group)
            local_curvature[a:b] = slope
        b = self.cuts[-1]
        constrained = ((residual[b:] > self.upper[b:]) |
                       (residual[b:] < self.lower[b:]))
        local_curvature[b:] = self.penalty[b:] * constrained
        scaled = directions * np.sqrt(local_curvature)
        cross = scaled @ scaled.T
        linear = directions @ gradient

        slots, sign_index = np.nonzero(np.column_stack((weights >= .125, weights <= 2.375)))
        signs = 2 * sign_index - 1
        individual = signs * linear[slots] + cross[slots, slots]
        estimate = (individual[:, None] + individual[None, :]
                    + 2 * signs[:, None] * signs[None, :] * cross[slots[:, None], slots])
        disallowed = (slots[:, None] >= slots[None, :])
        estimate[disallowed] = np.inf
        candidates = estimate.ravel()
        count = min(24, candidates.size)
        best = None
        for index in np.argpartition(candidates, count - 1)[:count]:
            if not np.isfinite(candidates[index]):
                continue
            j, k = divmod(index, len(slots))
            a, b = slots[j], slots[k]
            proposed = residual + signs[j] * directions[a] + signs[k] * directions[b]
            cost, _ = _relaxed_cost(proposed.astype(np.float32), self.cuts, self.lower,
                                    self.upper, self.penalty)
            if cost < value - 1e-7:
                value, best = cost, (a, b, signs[j], signs[k])
        if best is None:
            return False
        a, b, sign_a, sign_b = best
        weights[a] += .125 * sign_a
        weights[b] += .125 * sign_b
        return True

    def _coverage_floor(self, picks, weights):
        dose = np.einsum('si,siv->sv', self.live * weights, self.beams[:, picks])
        target_sites = np.flatnonzero(self.target)
        floors = self.lower[self.cuts[-1]:self.heat_start].reshape(dose.shape)
        floors[:, target_sites] = 7.60
        count = int(np.ceil(.68 * len(target_sites)))
        for scenario, values in enumerate(dose[:, target_sites]):
            if np.count_nonzero(values >= 9.5) < count:
                strongest = np.argsort(-values, kind='stable')[:count]
                floors[scenario, target_sites[strongest]] = 9.56

'''+s[a:]
s=s.replace('        self.heat_start = cuts[-1] + width\n','        self.heat_start = cuts[-1] + width\n        self.heat_start_ordinal = self.heat_start + np.arange(len(self.heat_slots))\n')
s=s.replace('        for trial in range(trials):\n','''        for trial in range(trials):
            if trial in (1, 6, 11):
                self._coverage_floor(best_picks, best_weights)
''')
s=s.replace('            if trial in (0, 3, 7):','''            if trial == 0 and self.options > 2:
                # Fix gate/range choices in batches, refitting fluence and
                # the remaining alternatives after each batch.
                fitted = relaxed.copy()
                subset = np.zeros_like(allowed)
                rows = np.arange(self.slots)
                subset[rows[:, None], preference[:, :4]] = True
                for remaining in (self.slots * 2 // 3, self.slots // 3, 0):
                    leaders = fitted.argmax(axis=1)
                    largest = fitted[rows, leaders]
                    total = fitted.sum(axis=1)
                    split = np.minimum(largest, total - largest)
                    order = np.argsort(-split, kind='stable')
                    fixed = order[remaining:]
                    subset[fixed] = False
                    subset[fixed, leaders[fixed]] = True
                    fitted = self._relax(fitted * subset, subset, 65)
                picks = self.first + fitted.argmax(axis=1)
                weights = (fitted.sum(axis=1) * 8.).round().clip(0, 20) / 8.
            elif trial in (3, 7):''')
s=s.replace('            self._refine(picks, weights, 20, keep)\n','''            self._refine(picks, weights, 20, keep)
            if trial in (0, 2, 4, 8, trials - 1):
                picks, weights = best_picks.copy(), best_weights.copy()
                for _ in range(4):
                    if not self._pair_step(picks, weights):
                        break
                    self._refine(picks, weights, 4, keep)
''')
p.write_text(s)
PY
sed -i 's/heat_start_ordinal/heat_columns/g' WeightOptimisation/Optimisation.py
PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 python3 smoke.py
