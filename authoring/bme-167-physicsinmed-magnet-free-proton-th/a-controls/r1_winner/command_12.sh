python3 - <<'PY'
from pathlib import Path
p = Path('WeightOptimisation/Optimisation.py')
b = p.read_bytes()
tail = b'        raise NotImplementedError\n'
assert b.endswith(tail)
p.write_bytes(b[:-len(tail)] + b'''        from threadpoolctl import threadpool_limits

        with threadpool_limits(limits=1, user_api="blas"):
            planner = _PulsePlanner(case, beams)
            return planner.solve()
''')
PY
cat >> WeightOptimisation/Optimisation.py <<'PY'


from numba import njit


@njit(fastmath=True)
def _group_cost(value, group):
    # A smooth penalty near the planning goal, with bounded slope far from it.
    soft = max(0., value - .78)
    excess = max(0., value - 1.)
    transition = min(excess, .65)
    base = .08 if group != 3 else .055
    cost = base * value + .23 * soft * soft
    slope = base + .46 * soft
    cost += 2.6 * transition * (2. * excess - transition)
    slope += 5.2 * transition
    return cost, slope


@njit
def _relaxed_cost(residual, cuts, lower, upper, penalty):
    derivative = np.empty_like(residual)
    cost = 0.
    for group in range(len(cuts) - 1):
        a, b = cuts[group], cuts[group + 1]
        value = np.dot(residual[a:b], residual[a:b])
        term, slope = _group_cost(value, group)
        cost += term
        derivative[a:b] = 2. * slope * residual[a:b]
    for j in range(cuts[-1], len(residual)):
        violation = max(0., residual[j] - upper[j]) + min(0., residual[j] - lower[j])
        cost += penalty[j] * violation * violation
        derivative[j] = 2. * penalty[j] * violation
    return cost, derivative


@njit
def _project_pulses(x, allowed):
    projected = np.empty_like(x)
    for i in range(x.shape[0]):
        row = projected[i]
        for j in range(len(row)):
            row[j] = max(0., x[i, j]) if allowed[i, j] else 0.
        if row.sum() > 2.5:
            values = np.sort(row)
            total = 0.
            for j in range(len(row) - 1, -1, -1):
                total += values[j]
                offset = (total - 2.5) / (len(row) - j)
                if j == 0 or offset >= values[j - 1]:
                    break
            for j in range(len(row)):
                row[j] = max(0., row[j] - offset)
    return projected


@njit(fastmath=True)
def _bound_cost(value, lo, hi, scale):
    violation = max(0., value - hi) + min(0., value - lo)
    return scale * violation * violation


@njit(fastmath=True)
def _slot_update(matrix, cuts, squares, lower, upper, penalty, end_cooling,
                 heat_slots, heat_load, heat_start, picks, weights, residual,
                 slot, options, quantum):
    old = picks[slot]
    weight = weights[slot]
    if weight:
        residual -= weight * matrix[old]

    base = np.empty(len(cuts) - 1)
    for h in range(len(base)):
        a, b = cuts[h], cuts[h + 1]
        base[h] = np.dot(residual[a:b], residual[a:b])

    reference = residual.copy()
    for j in range(heat_start, len(reference)):
        future = heat_slots[j - heat_start]
        if future != slot:
            choice = picks[future]
            load = weights[future] * heat_load[choice]
            reference[j] = (residual[j] - load) * end_cooling[choice] + load

    # The quadratic dose statistics are exact. The linearization of the
    # one-sided penalties bounds their cost from below and screens actions.
    bound_base = 0.
    derivative = np.zeros(len(reference) - cuts[-1])
    for j in range(cuts[-1], len(reference)):
        if j >= heat_start and heat_slots[j - heat_start] == slot:
            continue
        bound_base += _bound_cost(reference[j], lower[j], upper[j], penalty[j])
        violation = max(0., reference[j] - upper[j]) + min(0., reference[j] - lower[j])
        derivative[j - cuts[-1]] = 2. * penalty[j] * violation
        if j >= heat_start:
            future = heat_slots[j - heat_start]
            derivative[j - cuts[-1]] *= end_cooling[picks[future]]

    best = old
    best_weight = weight
    best_score = 0.
    for h in range(len(base)):
        a, b = cuts[h], cuts[h + 1]
        part = residual[a:b] + weight * matrix[old, a:b]
        best_score += _group_cost(np.dot(part, part), h)[0]
    for j in range(cuts[-1], len(reference)):
        if j < heat_start:
            value = residual[j] + weight * matrix[old, j]
        else:
            future = heat_slots[j - heat_start]
            if future == slot:
                value = residual[j] * end_cooling[old] + weight * heat_load[old]
            else:
                value = reference[j] + weight * matrix[old, j] * end_cooling[picks[future]]
        best_score += _bound_cost(value, lower[j], upper[j], penalty[j])

    linear = np.empty(len(base))
    stats = np.empty(21)
    for col in range(slot * options, (slot + 1) * options):
        for h in range(len(base)):
            a, b = cuts[h], cuts[h + 1]
            linear[h] = 2. * np.dot(matrix[col, a:b], residual[a:b])
        bound_linear = np.dot(matrix[col, cuts[-1]:], derivative)
        lowest = 0
        for q in range(21):
            w = q * quantum
            value = bound_base + w * bound_linear
            for h in range(len(base)):
                value += _group_cost(base[h] + w * (linear[h] + w * squares[col, h]), h)[0]
            stats[q] = value
            if value < stats[lowest]:
                lowest = q

        # Test the fluence nearest the lower-bound minimizer first.
        for step in range(21):
            if step == 0:
                q = lowest
            elif step <= lowest:
                q = lowest - step
            else:
                q = step
            value = stats[q]
            if value >= best_score - 1e-12:
                continue
            w = q * quantum
            for j in range(cuts[-1], len(reference)):
                if j >= heat_start and heat_slots[j - heat_start] == slot:
                    actual = residual[j] * end_cooling[col] + w * heat_load[col]
                    value += _bound_cost(actual, lower[j], upper[j], penalty[j])
                else:
                    change = w * matrix[col, j]
                    actual = reference[j] + change
                    if j >= heat_start:
                        future = heat_slots[j - heat_start]
                        actual = reference[j] + change * end_cooling[picks[future]]
                    value += (_bound_cost(actual, lower[j], upper[j], penalty[j])
                              - _bound_cost(reference[j], lower[j], upper[j], penalty[j])
                              - change * derivative[j - cuts[-1]])
                if value >= best_score - 1e-12:
                    break
            if value < best_score - 1e-12:
                best_score, best, best_weight = value, col, w

    picks[slot] = best
    weights[slot] = best_weight
    if best_weight:
        residual += best_weight * matrix[best]
    return best_weight != weight or (weight > 0. and best != old)


@njit
def _sweep(matrix, cuts, squares, lower, upper, penalty, end_cooling, heat_slots,
           heat_load, heat_start, picks, weights, residual, order, options):
    changes = 0
    for slot in order:
        changes += _slot_update(matrix, cuts, squares, lower, upper, penalty,
                                end_cooling, heat_slots, heat_load, heat_start,
                                picks, weights, residual, slot, options, .125)
    return changes


class _PulsePlanner:
    def __init__(self, case, beams):
        self.case = case
        self.beams = beams
        self.scenarios, columns, _ = beams.shape
        self.slots, self.gates = case['gates'].shape
        self.ranges = case['ranges'].shape[1]
        self.options = self.gates * self.ranges
        self.live = case['live'].astype(bool)
        self.target = case['lab'] == 0
        self.distal = case['lab'] == 1
        self.stages = case['stage']
        self.rng = np.random.default_rng(725)
        self.full_passes = all(np.any(self.live[:, self.stages == p], axis=1).all()
                               for p in range(3))
        self.first = np.arange(self.slots) * self.options

        # Columns share a reservation across all paths on which it executes.
        scenario_dose = np.ascontiguousarray(beams.transpose(1, 0, 2))
        scenario_dose *= np.repeat(self.live.T, self.options, axis=0)[:, :, None]
        target = scenario_dose[:, :, self.target]
        distal = scenario_dose[:, :, self.distal]
        target_width = target.shape[1] * target.shape[2]
        stage_by_column = np.repeat(self.stages, self.options)
        self.goals = np.array([.550, .121, .507, 5.72])
        blocks = [
            (target, 10.),
            (target - target.mean(axis=1, keepdims=True), 0.),
            (np.concatenate([target * (stage_by_column <= p)[:, None, None]
                             for p in (0, 1)], axis=1), 0.),
            (distal, 0.),
        ]
        if not self.full_passes:
            blocks[2] = (np.empty((columns, 0, 0)), 0.)
            self.goals[1] = .40
            self.goals[3] = 12.

        cuts = [0]
        references = []
        pieces = []
        for index, (block, reference) in enumerate(blocks):
            flat = block.reshape(columns, -1)
            width = flat.shape[1]
            scale = self.goals[index] * np.sqrt(max(1, width))
            pieces.append(flat / scale)
            references.append(np.full(width, reference / scale))
            cuts.append(cuts[-1] + width)
        if self.full_passes:
            scale = self.goals[2] * np.sqrt(2 * target_width)
            references[2][:target_width] = (10. / 3.) / scale
            references[2][target_width:] = (20. / 3.) / scale

        heat_matrix = self._heat_columns()
        width = self.scenarios * beams.shape[2]
        self.cuts = np.array(cuts)
        self.heat_start = cuts[-1] + width
        pieces.extend([scenario_dose.reshape(columns, width), heat_matrix])
        self.matrix = np.ascontiguousarray(np.concatenate(pieces, axis=1))
        self.reference = np.concatenate([*references, np.zeros(width + heat_matrix.shape[1])])
        self.lower = np.full(len(self.reference), -np.inf)
        self.upper = np.full(len(self.reference), np.inf)
        self.penalty = np.zeros(len(self.reference))
        dose_slice = slice(cuts[-1], self.heat_start)
        dose_upper = np.choose(case['lab'], [13.65, 10.28, 12.78])
        self.upper[dose_slice] = np.tile(dose_upper, self.scenarios)
        self.lower[dose_slice] = np.tile(np.where(self.target, 7.60, -np.inf), self.scenarios)
        self.penalty[dose_slice] = np.tile(np.where(self.target, .65, 1.8), self.scenarios)
        self.upper[self.heat_start:] = 3.22 if self.full_passes else 3.40
        self.penalty[self.heat_start:] = 1.8
        self.squares = np.column_stack([
            np.einsum('ij,ij->i', p, p) for p in pieces[:4]
        ])

    def _heat_columns(self):
        case = self.case
        ends = (case['gates'][:, :, None] + case['delay'][:, None, :]
                + case['dwell'][:, None, None]).reshape(self.slots, self.options)
        earliest = ends.min(axis=1)
        self.end_cooling = np.exp(-(ends - earliest[:, None]) / 28000.).ravel()
        self.heat_load = np.broadcast_to(case['loss'][:, None, :],
                                        (self.slots, self.gates, self.ranges)).ravel()
        paths, checks = np.nonzero(self.live)
        self.heat_slots = checks
        heat = np.zeros((self.slots * self.options, len(checks)))
        for i in range(self.slots):
            rows = slice(self.first[i], self.first[i] + self.options)
            later = np.flatnonzero((i < checks) & self.live[paths, i])
            elapsed = ((case['origin'][checks[later]] - case['origin'][i]
                        + earliest[checks[later]])[None, :] - ends[i, :, None])
            own = np.flatnonzero(i == checks)
            heat[rows, later] = self.heat_load[rows, None] * np.exp(-elapsed / 28000.)
            heat[rows, own] = self.heat_load[rows, None]
        return heat

    def _relax(self, initial, allowed, iterations, deadline):
        from time import monotonic

        matrix = self.matrix
        x = initial.copy().ravel()
        y = x.copy()
        momentum = 1.
        step = 1.
        for iteration in range(iterations):
            if iteration % 8 == 0 and monotonic() >= deadline:
                break
            residual = y @ matrix - self.reference
            cost, dual = _relaxed_cost(residual, self.cuts, self.lower,
                                       self.upper, self.penalty)
            gradient = matrix @ dual
            step *= 1.12
            for _ in range(60):
                candidate = _project_pulses((y - step * gradient).reshape(allowed.shape),
                                             allowed).ravel()
                delta = candidate - y
                candidate_cost, _ = _relaxed_cost(residual + delta @ matrix, self.cuts,
                                                  self.lower, self.upper, self.penalty)
                if candidate_cost <= cost + gradient @ delta + (delta @ delta) / (2. * step) + 1e-11:
                    break
                step *= .5
            next_momentum = (1. + np.sqrt(1. + 4. * momentum**2)) / 2.
            if (y - candidate) @ (candidate - x) > 0.:
                next_momentum = 1.
                y = candidate
            else:
                y = candidate + ((momentum - 1.) / next_momentum) * (candidate - x)
            x, momentum = candidate, next_momentum
        return x.reshape(allowed.shape)

    def _residual(self, picks, weights):
        return weights @ self.matrix[picks] - self.reference

    def _rank(self, picks, weights, residual):
        values = np.array([
            np.linalg.norm(residual[a:b]) for a, b in zip(self.cuts[:-1], self.cuts[1:])
        ])
        dose = residual[self.cuts[-1]:self.heat_start].reshape(self.scenarios, -1)
        target, distal = dose[:, self.target], dose[:, self.distal]
        entrance = dose[:, self.case['lab'] == 2]
        d95 = np.sort(target, axis=1)[:, -1 - int(.95 * target.shape[1])]
        v95 = (target >= 9.5).mean(axis=1)
        loads = (weights * self.heat_load[picks])[self.heat_slots]
        cooling = self.end_cooling[picks][self.heat_slots]
        heat = (residual[self.heat_start:] - loads) * cooling + loads
        peak = heat.max(initial=0.)
        violation = np.maximum(0., np.array([
            target.max() - 13.8, distal.max() - 10.4, entrance.max() - 12.9,
            7.5 - d95.min(), 4. * (.65 - v95.min()),
        ]))
        if not self.full_passes:
            return values[0] + .05 * values[1] + .05 * values[3] + .05 * peak
        relative = np.r_[values, peak / 3.26]
        goal = np.r_[self.goals, 3.26]
        hard = np.r_[.570, .131, .550, 5.95, 3.41] / goal
        pooled = np.r_[.560, .125, .520, 5.78, 3.31] / goal
        return (30. * violation.sum() + 12. * np.maximum(relative - hard, 0.).sum()
                + 3. * np.maximum(relative - pooled, 0.).sum()
                + relative.max() + .16 * relative.sum())

    def _refine(self, picks, weights, sweeps, deadline, keep):
        from time import monotonic

        residual = self._residual(picks, weights)
        keep(picks, weights, residual)
        for iteration in range(sweeps):
            if monotonic() >= deadline:
                break
            order = self.rng.permutation(self.slots)
            changes = _sweep(self.matrix, self.cuts, self.squares, self.lower,
                             self.upper, self.penalty, self.end_cooling, self.heat_slots,
                             self.heat_load, self.heat_start, picks, weights,
                             residual, order, self.options)
            keep(picks, weights, residual)
            if changes == 0:
                break

    def solve(self):
        from time import monotonic

        start = monotonic()
        deadline = start + 49.
        if not self.full_passes:
            deadline = start + 18.
        allowed = np.ones((self.slots, self.options), dtype=bool)
        initial = np.zeros(allowed.shape)
        relaxed = self._relax(initial, allowed, 180, start + (15. if self.full_passes else 9.))
        preference = np.argsort(-relaxed, axis=1, kind='stable')
        best_score = np.inf
        best_picks = best_weights = None

        def keep(picks, weights, residual):
            nonlocal best_score, best_picks, best_weights
            score = self._rank(picks, weights, residual)
            if score < best_score:
                best_score = score
                best_picks, best_weights = picks.copy(), weights.copy()

        weights = (relaxed.sum(axis=1) * 8.).round().clip(0, 20) / 8.
        self._refine(self.first + preference[:, 0], weights, 36, deadline, keep)
        if not self.full_passes:
            return best_picks, best_weights

        for trial in range(22):
            if monotonic() >= deadline:
                break
            picks, weights = best_picks.copy(), best_weights.copy()
            if trial in (0, 3, 7):
                # Refit with a small set of alternatives from both the
                # relaxed solution and the best executable policy.
                subset = np.zeros_like(allowed)
                rows = np.arange(self.slots)
                subset[rows[:, None], preference[:, :2]] = True
                subset[rows, picks - self.first] = True
                fitted = self._relax(relaxed * subset, subset, 75, deadline)
                picks = self.first + fitted.argmax(axis=1)
                weights = (fitted.sum(axis=1) * 8.).round().clip(0, 20) / 8.
            else:
                # Remove or change a few correlated pulses before re-solving.
                count = min(self.slots, max(2, self.slots // (6 if trial % 4 == 0 else 13)))
                changed = self.rng.choice(self.slots, size=count, replace=False)
                rivals = self.rng.integers(0, min(self.options, 4), size=count)
                picks[changed] = self.first[changed] + preference[changed, rivals]
                steps = self.rng.integers(-3, 4, size=count) / 8.
                weights[changed] = (weights[changed] + steps).clip(0., 2.5)
            self._refine(picks, weights, 26, deadline, keep)

        return best_picks, best_weights
PY
PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 python3 smoke.py
