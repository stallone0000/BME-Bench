import numpy as np


class Optimisation:
    prescribed_gy = 10.

    def hard_radiation_criterion(self, dose_map, v95=0.95):
        #THIS IS NOT FULLY DIFFERENTIABLE! PLEAS ONLY USE FOR EVALUATION!
        pre_dose_95 = self.prescribed_gy * v95

        circle_dose_grey = np.ravel(dose_map[self.target_mask])
        sort_circle_dose_grey_index = np.argsort(-circle_dose_grey)
        sort_circle_dose_grey = circle_dose_grey[sort_circle_dose_grey_index]

        healthy_dose_grey = np.ravel(dose_map[~self.target_mask])

        # volume in % that has at least 95% of the prescribed dose. Target 100%
        V95_Tumor = np.sum((circle_dose_grey >= pre_dose_95)) * 100 / len(circle_dose_grey)

        # dose in gy that 95% of the volume has received at least. Target 10 Gy
        D95_Tumor = sort_circle_dose_grey[int(0.95 * len(sort_circle_dose_grey))]

        # maximum of dose received in %. Target: Not bigger than 107%
        D_max_Tumor = np.max(circle_dose_grey) * 100 / self.prescribed_gy

        # maximum of the dose received in gy. Target: As small as possible
        D_max_Healthy = np.max(healthy_dose_grey)

        return V95_Tumor, D95_Tumor, D_max_Tumor, D_max_Healthy

    def otimizing_weights(self, case, beams):
        """Return one shared schedule and pulse intensities."""
        from threadpoolctl import threadpool_limits

        with threadpool_limits(limits=1, user_api="blas"):
            planner = _PulsePlanner(case, beams)
            return planner.solve()


from numba import njit


@njit(fastmath=True)
def _group_cost(value, group):
    # A quadratic cost with increasing pressure near the planning goal.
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
def _relaxed_cost(residual, cuts, lower, upper, penalty, priority):
    derivative = np.empty_like(residual)
    cost = 0.
    for group in range(len(cuts) - 1):
        a, b = cuts[group], cuts[group + 1]
        value = np.dot(residual[a:b], residual[a:b])
        term, slope = _group_cost(value, group)
        cost += priority[group] * term
        derivative[a:b] = 2. * priority[group] * slope * residual[a:b]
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
def _slot_update(matrix, cuts, squares, lower, upper, penalty, priority, end_cooling,
                 heat_slots, heat_load, heat_start, picks, weights, residual,
                 slot, options, quantum):
    old = picks[slot]
    weight = weights[slot]
    if weight:
        residual -= np.float32(weight) * matrix[old]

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
    derivative = np.zeros(len(reference) - cuts[-1], dtype=residual.dtype)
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
        best_score += priority[h] * _group_cost(np.dot(part, part), h)[0]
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
                value += priority[h] * _group_cost(
                    base[h] + w * (linear[h] + w * squares[col, h]), h)[0]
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
        residual += np.float32(best_weight) * matrix[best]
    return best_weight != weight or (weight > 0. and best != old)


@njit
def _sweep(matrix, cuts, squares, lower, upper, penalty, priority, end_cooling, heat_slots,
           heat_load, heat_start, picks, weights, residual, order, options):
    changes = 0
    for slot in order:
        changes += _slot_update(matrix, cuts, squares, lower, upper, penalty,
                                priority, end_cooling, heat_slots, heat_load, heat_start,
                                picks, weights, residual, slot, options, .125)
    return changes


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
        scenario_dose = beams.transpose(1, 0, 2).copy(order="C")
        scenario_dose *= np.repeat(self.live.T, self.options, axis=0)[:, :, None]
        target = scenario_dose[:, :, self.target]
        distal = scenario_dose[:, :, self.distal]
        target_width = target.shape[1] * target.shape[2]
        stage_by_column = np.repeat(self.stages, self.options)
        # Normalize the four error blocks by goals inside the pooled limits.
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
        self.heat_columns = self.heat_start + np.arange(len(self.heat_slots))
        pieces.extend([scenario_dose.reshape(columns, width), heat_matrix])
        self.matrix = np.concatenate(pieces, axis=1, dtype=np.float32)
        self.reference = np.concatenate([*references, np.zeros(width + heat_matrix.shape[1])],
                                        dtype=np.float32)
        self.lower = np.full(len(self.reference), -np.inf)
        self.upper = np.full(len(self.reference), np.inf)
        self.penalty = np.zeros(len(self.reference))
        self.priority = np.ones(4)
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
        starts = case['gates'][:, :, None] + case['delay'][:, None, :]
        ends = (starts + case['dwell'][:, None, None]).reshape(self.slots, self.options)
        self.absolute_ends = (case['origin'][:, None, None] + starts
                              + case['dwell'][:, None, None]).ravel()
        # Cache heat at the earliest possible pulse end in each reservation.
        # Earlier deposits cool over the remaining interval for the selected
        # gate, while the deposit at this reservation is added at full load.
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

    def _relax(self, initial, allowed, iterations):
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
                                       self.upper, self.penalty, self.priority)
            gradient = matrix @ dual
            step *= 1.08
            for _ in range(35):
                candidate = _project_pulses((y - np.float32(step) * gradient).reshape(active.shape),
                                             active).ravel()
                delta = candidate - y
                candidate_residual = residual + delta @ matrix
                candidate_cost, _ = _relaxed_cost(candidate_residual, self.cuts, self.lower,
                                                  self.upper, self.penalty, self.priority)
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

    def _rank(self, picks, weights):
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
            score = (final_error / self.goals[0] + .05 * motion / self.goals[1]
                     + .05 * distal_rms / self.goals[3] + .05 * peak)
            return False, score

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
        exceeds_limit = np.any(violation > 0.) or np.any(relative > hard)
        score = (80. * max(0., mean_error - .9) + 30. * violation.sum()
                 + 12. * np.maximum(relative - hard, 0.).sum()
                 + 3. * np.maximum(relative - pooled, 0.).sum()
                 + relative.max() + .16 * relative.sum())
        return exceeds_limit, score

    def _pair_step(self, picks, weights):
        # At fixed alternatives the dose and the replayed heat are linear
        # in fluence. A pair can improve the plan even when neither weight
        # can move by one quantum on its own.
        residual = self._residual(picks, weights)
        directions = self.matrix[picks].copy() * np.float32(.125)
        cool = self.end_cooling[picks][self.heat_slots].astype(np.float32)
        loads = (weights * self.heat_load[picks])[self.heat_slots]
        residual[self.heat_start:] = (residual[self.heat_start:] - loads) * cool + loads
        directions[:, self.heat_start:] *= cool
        directions[self.heat_slots, self.heat_columns] = (
            .125 * self.heat_load[picks][self.heat_slots]
        )
        value, gradient = _relaxed_cost(residual, self.cuts, self.lower,
                                        self.upper, self.penalty, self.priority)
        local_curvature = np.zeros_like(residual)
        for group, (a, b) in enumerate(zip(self.cuts[:-1], self.cuts[1:])):
            _, slope = _group_cost(residual[a:b] @ residual[a:b], group)
            local_curvature[a:b] = self.priority[group] * slope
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
                                    self.upper, self.penalty, self.priority)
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

    def _refine(self, picks, weights, sweeps, keep):
        residual = self._residual(picks, weights)
        keep(picks, weights)
        for iteration in range(sweeps):
            if iteration % 8 == 7:
                residual = self._residual(picks, weights)
            order = self.rng.permutation(self.slots)
            changes = _sweep(self.matrix, self.cuts, self.squares, self.lower,
                             self.upper, self.penalty, self.priority,
                             self.end_cooling, self.heat_slots,
                             self.heat_load, self.heat_start, picks, weights,
                             residual, order, self.options)
            keep(picks, weights)
            if changes == 0:
                break

    def solve(self):
        allowed = np.ones((self.slots, self.options), dtype=bool)
        initial = np.zeros(allowed.shape)
        relaxed = self._relax(initial, allowed, 165 if self.full_passes else 90)
        preference = np.argsort(-relaxed, axis=1, kind='stable')
        best_score = (True, np.inf)
        best_picks = best_weights = None

        def keep(picks, weights):
            nonlocal best_score, best_picks, best_weights
            score = self._rank(picks, weights)
            if score < best_score:
                best_score = score
                best_picks, best_weights = picks.copy(), weights.copy()

        weights = (relaxed.sum(axis=1) * 8.).round().clip(0, 20) / 8.
        self._refine(self.first + preference[:, 0], weights, 32, keep)
        if not self.full_passes:
            return best_picks, best_weights

        if self.matrix.size > 40_000_000:
            trials, sweeps = 11, 16
        elif self.matrix.size > 15_000_000:
            trials, sweeps = 14, 20
        else:
            trials, sweeps = 25, 20
        for trial in range(trials):
            if trial in (1, 5, 9, 13, 18, 22):
                self._coverage_floor(best_picks, best_weights)
                residual = self._residual(best_picks, best_weights)
                current = np.array([
                    np.linalg.norm(residual[a:b]) for a, b in zip(self.cuts[:-1], self.cuts[1:])
                ])
                emphasis = 7. if trial in (5, 13, 22) else 3.
                self.priority[:] = 1. + np.clip(emphasis * (current - .975), 0., 2.5)
                self.penalty[self.heat_start:] = 3.8 if trial in (5, 13, 22) else 1.8
            picks, weights = best_picks.copy(), best_weights.copy()
            if trial == 0 and self.options > 2:
                # Fix gate/range choices in batches, refitting fluence and
                # the remaining alternatives after each batch.
                fitted = relaxed.copy()
                subset = np.zeros_like(allowed)
                rows = np.arange(self.slots)
                subset[rows[:, None], preference[:, :4]] = True
                for remaining in (self.slots * 2 // 3, self.slots // 3, 0):
                    leaders = np.where(subset, fitted, -1.).argmax(axis=1)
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
            elif trial in (3, 7):
                # Refit with a small set of alternatives from both the
                # relaxed solution and the best executable policy.
                subset = np.zeros_like(allowed)
                rows = np.arange(self.slots)
                subset[rows[:, None], preference[:, :2]] = True
                subset[rows, picks - self.first] = True
                fitted = self._relax(relaxed * subset, subset, 90)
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
            self._refine(picks, weights, sweeps, keep)
            if trial in (0, 2, 4, 8, trials - 1):
                picks, weights = best_picks.copy(), best_weights.copy()
                for _ in range(4):
                    if not self._pair_step(picks, weights):
                        break
                    self._refine(picks, weights, 4, keep)

        return best_picks, best_weights
