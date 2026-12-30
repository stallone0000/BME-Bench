python3 - <<'PY'
from pathlib import Path
p = Path('WeightOptimisation/Optimisation.py')
p.write_bytes(p.read_bytes().rsplit(b'        raise NotImplementedError', 1)[0])
PY
cat >> WeightOptimisation/Optimisation.py <<'PY'
        from threadpoolctl import threadpool_limits

        with threadpool_limits(limits=1, user_api="blas"):
            problem = _EnsembleObjective(beams, case["lab"], self.prescribed_gy)
            return _select_pulses(problem, len(case["couch"]))


class _EnsembleObjective:
    """Dose-space losses shared by the relaxation and delivery fits."""

    def __init__(self, beams, labels, prescription):
        scenarios, candidates, _ = beams.shape
        target, distal, entrance = (
            beams[:, :, labels == label].transpose(0, 2, 1)
            for label in range(3)
        )
        motion = target - target.mean(axis=0)
        blocks = [group.reshape(-1, candidates) for group in (target, motion, distal, entrance)]
        self.matrix = np.asfortranarray(np.concatenate(blocks))
        self.target, self.motion, self.distal, self.entrance = np.split(
            np.arange(len(self.matrix)), np.cumsum([len(block) for block in blocks[:-1]])
        )
        self.scenarios = scenarios
        self.prescription = prescription
        self.cold_edge = prescription - 0.34
        self.hot_edge = prescription + 0.39
        self.distal_goal = 4.65

    def loss(self, dose, curvature=False):
        target, motion, distal, entrance = (
            dose[group] for group in (self.target, self.motion, self.distal, self.entrance)
        )
        residuals = (
            (self.target, np.minimum(target - self.cold_edge, 0), 1., 4., 0.060),
            (self.target, np.maximum(target - self.hot_edge, 0), 1.8, 7., 0.043),
            (self.target, target - self.prescription, 0.018, 0., 0.),
            (self.motion, motion, 1.5, 6., 0.060),
            (self.distal, distal, 0.0015, 0.24, self.distal_goal),
            (self.entrance, entrance, 0.00015, 0., 0.),
        )
        gradient = np.zeros_like(dose)
        diagonal = np.zeros_like(dose) if curvature else None
        value = 0.
        for group, residual, base, extra, goal in residuals:
            mean_square = residual @ residual / len(group)
            rms = np.sqrt(mean_square)
            excess = max(rms - goal, 0.)
            value += 0.5 * (base * mean_square + extra * excess ** 2)
            scale = (base + extra * excess / max(rms, 1e-15)) / len(group)
            gradient[group] += scale * residual
            if curvature:
                diagonal[group] += scale * (residual != 0 if extra and group is self.target else 1)

        for group, block, cap in (
            (self.target, target, 11.94),
            (self.distal, distal, 9.14),
            (self.entrance, entrance, 11.94),
        ):
            over = np.maximum(block - cap, 0)
            scale = 6. / self.scenarios
            value += 0.5 * scale * (over @ over)
            gradient[group] += scale * over
            if curvature:
                diagonal[group] += scale * (over > 0)
        return value, gradient, diagonal

    def delivery_score(self, dose):
        target = dose[self.target].reshape(self.scenarios, -1)
        distal = dose[self.distal]
        entrance = dose[self.entrance]
        mean_square = lambda x: np.mean(x * x)
        cold = np.sqrt(mean_square(np.minimum(target - 9.5, 0)))
        hot = np.sqrt(mean_square(np.maximum(target - 10.45, 0)))
        motion = np.sqrt(mean_square(dose[self.motion]))
        distal_rms = np.sqrt(mean_square(distal))
        count = target.shape[1]
        v95_index = count - (7 * count + 9) // 10
        d95_index = count - 1 - int(0.95 * count)
        ordered = np.partition(target, (d95_index, v95_index), axis=1)
        violation = np.maximum(
            [cold / .090 - 1, hot / .062 - 1, motion / .091 - 1, distal_rms / 5.40 - 1,
             (target.max() - 12) / .5, (distal.max() - 9.2) / .5,
             (entrance.max() - 12) / .5, (7.8 - ordered[:, d95_index].min()) / .5,
             (9.500001 - ordered[:, v95_index].min()) / .25],
            0.,
        )
        # Aim below the across-phantom mean limits whenever a plan is feasible.
        metric = (
            (cold / .084) ** 2 + (hot / .056) ** 2 + (motion / .073) ** 2
            + (distal_rms / 4.98) ** 4
        )
        return (float(violation @ violation), float(metric))


def _fit_weights(problem, matrix, initial, iterations=100):
    from scipy.optimize import minimize

    def evaluate(weights):
        value, gradient, _ = problem.loss(matrix @ weights)
        return value, matrix.T @ gradient

    result = minimize(
        evaluate, np.clip(initial, 0., 2.5), jac=True, method="L-BFGS-B",
        bounds=[(0., 2.5)] * len(initial),
        options={"maxiter": iterations, "ftol": 3e-11, "gtol": 2e-7, "maxcor": 12},
    )
    weights = np.clip(result.x, 0., 2.5)
    dose = matrix @ weights
    return result.fun, weights, dose


def _project_reservations(weights, slots):
    """Project onto nonnegative fluences with a cap on the sum per slot."""
    weights = weights.reshape(slots, -1)
    positive = weights.clip(min=0.)
    saturated = positive.sum(axis=1) > 2.5
    if np.any(saturated):
        rows = weights[saturated]
        ordered = np.sort(rows, axis=1)[:, ::-1]
        shift = (ordered.cumsum(axis=1) - 2.5) / np.arange(1, rows.shape[1] + 1)
        positive[saturated] = np.maximum(rows - shift.max(axis=1, keepdims=True), 0.)
    return positive.ravel()


def _relax(problem, ids, initial, iterations):
    matrix = problem.matrix if ids.size == problem.matrix.shape[1] else problem.matrix[:, ids.ravel()]
    slots = ids.shape[0]
    current = initial.ravel()
    anchor = current
    momentum = 1.
    lipschitz = max(np.max(np.linalg.norm(matrix, axis=0)) ** 2 / len(problem.target), 1e-5)

    for iteration in range(iterations):
        value, dose_gradient, _ = problem.loss(matrix @ anchor)
        gradient = matrix.T @ dose_gradient
        lipschitz *= 0.93
        while True:
            step = _project_reservations(anchor - gradient / lipschitz, slots)
            change = step - anchor
            step_value = problem.loss(matrix @ step)[0]
            if step_value <= value + gradient @ change + 0.5 * lipschitz * (change @ change) + 1e-13:
                break
            lipschitz *= 2.
        if (anchor - step) @ (step - current) > 0:
            momentum = 1.
        next_momentum = 0.5 * (1. + np.sqrt(1. + 4. * momentum ** 2))
        anchor = step + (momentum - 1.) / next_momentum * (step - current)
        if iteration > 25 and np.max(np.abs(step - current)) < 2e-7:
            break
        momentum, current = next_momentum, step
    return step.reshape(ids.shape)


def _swap_model(problem, ids, weights, dose):
    """Estimate a swap after allowing the other fluences to move."""
    from scipy.linalg import cho_factor, cho_solve

    _, gradient, diagonal = problem.loss(dose, curvature=True)
    matrix = problem.matrix
    slots = np.arange(len(ids))
    per_slot = matrix.shape[1] // len(ids)
    owners = np.repeat(slots, per_slot)
    active = matrix[:, ids]
    weighted_active = active * diagonal[:, None]
    cross = weighted_active.T @ matrix
    gram = cross[:, ids].copy()
    gram = (gram + gram.T) * 0.5
    diagonal_gram = np.diag(gram).copy()
    gradient_all = gradient @ matrix
    gradient_active = gradient_all[ids]
    ridge = 0.009 * diagonal_gram + 1e-6
    bounded = (weights < 1e-7) | (weights > 2.5 - 1e-7)
    ridge[bounded] += 0.3 * np.abs(gradient_active[bounded])
    gram[slots, slots] += ridge
    factor = cho_factor(gram, check_finite=False)
    inverse = cho_solve(factor, np.eye(len(ids)), check_finite=False)
    projected = inverse @ cross
    shift = inverse @ gradient_active
    slot_projection = projected[owners, np.arange(matrix.shape[1])]
    inverse_diagonal = np.diag(inverse)
    release = weights - shift
    norms = diagonal @ np.square(matrix)
    quadratic = np.maximum(
        norms - np.einsum("ij,ij->j", cross, projected)
        + slot_projection ** 2 / inverse_diagonal[owners],
        norms * 0.005 + 1e-9,
    )
    linear = (
        gradient_all - shift @ cross
        - (release / inverse_diagonal)[owners] * slot_projection
    )
    fluence = np.clip(-linear / quadratic, 0., 2.5)
    predicted = (
        (release ** 2 / inverse_diagonal)[owners]
        + fluence * (2 * linear + quadratic * fluence)
    )
    coordinate_linear = gradient_all - weights[owners] * cross[owners, np.arange(matrix.shape[1])]
    coordinate_fluence = np.clip(-coordinate_linear / np.maximum(norms, 1e-12), 0., 2.5)
    coordinate_score = (
        (diagonal_gram * weights ** 2 - 2 * gradient_active * weights)[owners]
        + coordinate_fluence * (2 * coordinate_linear + norms * coordinate_fluence)
    )
    predicted[ids] = coordinate_score[ids] = np.inf
    return predicted, coordinate_score, fluence, projected, inverse, shift, release


def _improve_schedule(problem, ids, weights, rounds, record):
    matrix = problem.matrix
    per_slot = matrix.shape[1] // len(ids)
    value, weights, dose = _fit_weights(problem, matrix[:, ids], weights, 160)
    record(ids, weights, dose)
    if per_slot == 1:
        return ids, weights

    for _ in range(rounds):
        predicted, coordinate, fluence, projected, inverse, shift, release = _swap_model(
            problem, ids, weights, dose
        )
        projected_order = np.argsort(predicted, kind="stable")
        coordinate_order = np.argsort(coordinate, kind="stable")
        proposals = []
        for column in np.r_[projected_order[:5], coordinate_order[:3], projected_order[5:10]]:
            if np.isfinite(predicted[column]) and column not in proposals:
                proposals.append(column)

        best = (value, ids, weights, dose)
        # Try a batch across distinct slots before testing single exchanges.
        batch = []
        for column in proposals[:5]:
            if predicted[column] < 0 and all(column // per_slot != c // per_slot for c in batch):
                batch.append(column)

        trials = ([batch] if len(batch) > 1 else []) + [[c] for c in proposals]
        for trial in trials:
            trial_ids = ids.copy()
            trial_weights = weights.copy()
            if len(trial) == 1:
                column = trial[0]
                slot = column // per_slot
                amount = fluence[column]
                correction = (projected[slot, column] * amount - release[slot]) / inverse[slot, slot]
                trial_weights -= shift + projected[:, column] * amount - inverse[:, slot] * correction
            for column in trial:
                slot = column // per_slot
                trial_ids[slot] = column
                trial_weights[slot] = fluence[column]
            candidate = _fit_weights(problem, matrix[:, trial_ids], trial_weights, 65)
            objective, candidate_weights, candidate_dose = candidate
            record(trial_ids, candidate_weights, candidate_dose)
            if objective < best[0] - 1e-10:
                best = (objective, trial_ids, candidate_weights, candidate_dose)
                if objective < value - 2e-5:
                    break
        if best[0] >= value - 1e-10:
            break
        value, ids, weights, dose = best
    return ids, weights


def _select_pulses(problem, slots):
    columns = problem.matrix.shape[1]
    alternatives = columns // slots
    available = np.arange(columns).reshape(slots, alternatives)
    best = None

    def record(ids, weights, dose):
        nonlocal best
        score = problem.delivery_score(dose)
        if best is None or score < best[0]:
            best = (score, ids.copy(), weights.copy())

    if alternatives == 1:
        ids = available.ravel()
        _, weights, _ = _fit_weights(problem, problem.matrix, np.zeros(slots), 280)
        return ids, weights

    work = problem.matrix.size * slots
    rounds = int(np.clip(10e9 / max(work, 1), 14, 55))
    relaxed = _relax(problem, available, np.zeros(available.shape), 220)
    direct = available[np.arange(slots), relaxed.argmax(axis=1)]
    initial_fluence = relaxed.sum(axis=1)

    # Round in stages, allowing fluence to redistribute after each reduction.
    reduced, fluence = available, relaxed
    while reduced.shape[1] > 2:
        keep = (reduced.shape[1] + 1) // 2
        order = np.argsort(-fluence, axis=1, kind="stable")[:, :keep]
        reduced = np.take_along_axis(reduced, order, axis=1)
        fluence = _relax(problem, reduced, np.take_along_axis(fluence, order, axis=1), 105)
    staged = reduced[np.arange(slots), fluence.argmax(axis=1)]
    _improve_schedule(problem, staged, fluence.sum(axis=1), rounds, record)

    if not np.array_equal(direct, staged):
        _improve_schedule(problem, direct, initial_fluence, max(6, rounds // 2), record)

    _, ids, weights = best
    dose = problem.matrix[:, ids] @ weights
    target = dose[problem.target].reshape(problem.scenarios, -1)
    if np.any(np.mean(target >= 9.505, axis=1) < 0.72):
        problem.cold_edge += 0.12
    if np.sqrt(np.mean(dose[problem.distal] ** 2)) > 4.96:
        problem.distal_goal -= 0.25
    _improve_schedule(problem, ids, weights, max(5, rounds // 2), record)

    return best[1], best[2]
PY
python3 smoke.py