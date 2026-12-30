from functools import cmp_to_key
from itertools import combinations

import numpy as np
from numba import njit
from scipy.optimize import minimize

from dataset.sampler import IPSWeightedSampler


_MIN_WEIGHT = 0.055
_MAX_WEIGHT = 0.50
_CEILINGS = np.array([0.0220, 0.0440, 0.0245, 0.0192])
_INDIVIDUAL_CEILINGS = np.array([0.0375, 0.0630, 0.0418, 0.0330])


@njit
def _triangle(gram, linear, a, b, c, mass):
    """Minimize the quadratic on three weights with fixed mass."""
    aa, bb, cc = gram[a, a], gram[b, b], gram[c, c]
    ab, ac, bc = gram[a, b], gram[a, c], gram[b, c]
    uu = aa + cc - 2.0 * ac
    vv = bb + cc - 2.0 * bc
    uv = ab + cc - ac - bc
    u = linear[a] - linear[c] + mass * (ac - cc)
    v = linear[b] - linear[c] + mass * (bc - cc)
    base = mass * (mass * cc + 2.0 * linear[c])

    determinant = uu * vv - uv * uv
    if determinant > 1e-14 * uu * vv:
        wa = (uv * v - vv * u) / determinant
        wb = (uv * u - uu * v) / determinant
        wc = mass - wa - wb
        if (_MIN_WEIGHT <= wa <= _MAX_WEIGHT
                and _MIN_WEIGHT <= wb <= _MAX_WEIGHT
                and _MIN_WEIGHT <= wc <= _MAX_WEIGHT):
            return base + wa * u + wb * v, wa, wb

    best = np.inf
    best_a, best_b = 0.0, 0.0
    for bound in (_MIN_WEIGHT, _MAX_WEIGHT):
        remaining = mass - bound
        low = max(_MIN_WEIGHT, remaining - _MAX_WEIGHT)
        high = min(_MAX_WEIGHT, remaining - _MIN_WEIGHT)
        if low > high:
            continue

        # Each edge fixes one weight. Minimize along the other two.
        wa = bound
        wb = min(high, max(low, -(v + uv * wa) / max(vv, 1e-30)))
        value = base + wa * (uu * wa + 2.0 * u) + wb * (vv * wb + 2.0 * (v + uv * wa))
        if value < best:
            best, best_a, best_b = value, wa, wb

        wb = bound
        wa = min(high, max(low, -(u + uv * wb) / max(uu, 1e-30)))
        value = base + wb * (vv * wb + 2.0 * v) + wa * (uu * wa + 2.0 * (u + uv * wb))
        if value < best:
            best, best_a, best_b = value, wa, wb

        curvature = uu + vv - 2.0 * uv
        wa = min(high, max(low, -(u - v + remaining * (uv - vv)) / max(curvature, 1e-30)))
        wb = remaining - wa
        value = base + wa * (uu * wa + 2.0 * u) + wb * (vv * wb + 2.0 * (v + uv * wa))
        if value < best:
            best, best_a, best_b = value, wa, wb
    return best, best_a, best_b


@njit
def _pass(rows, grams, triples, sizes, masses, choices, weights,
          residual, order, center_each=False):
    """Match one stratum at a time against the residual from the others."""
    changed = False
    for group in order:
        old_indices = choices[group].copy()
        old_weights = weights[group].copy()
        current = old_weights @ rows[group, old_indices]
        other = residual - current
        target = np.zeros_like(other) if center_each else other
        linear = rows[group, :sizes[group]] @ target
        if group % 2 == 0:
            winner = old_indices[0]
            best = masses[group] * grams[group, winner, winner] + 2.0 * linear[winner]
            for a in range(sizes[group]):
                score = masses[group] * grams[group, a, a] + 2.0 * linear[a]
                if score < best - 1e-10:
                    best, winner = score, a
            choices[group, 0] = winner
        else:
            a, b, c = old_indices
            best, wa, wb = _triangle(grams[group], linear, a, b, c, masses[group])
            for i, j, k in triples[group]:
                value, first, second = _triangle(
                    grams[group], linear, i, j, k, masses[group]
                )
                if value < best - 1e-10:
                    best, a, b, c, wa, wb = value, i, j, k, first, second
            choices[group, 0], choices[group, 1], choices[group, 2] = a, b, c
            weights[group, 0], weights[group, 1] = wa, wb
            weights[group, 2] = masses[group] - wa - wb
        new_contribution = weights[group] @ rows[group, choices[group]]
        residual[:] = other + new_contribution
        changed |= np.any(old_indices != choices[group])
    return changed


@njit
def _residual(rows, choices, weights):
    residual = np.zeros(rows.shape[-1])
    for group in range(weights.shape[0]):
        residual += weights[group] @ rows[group][choices[group]]
    return residual


@njit
def _fit_weights(rows, choices, weights):
    """Solve the bounded least-squares problem on a fixed set of stays."""
    survivors = rows[1::2]
    count = survivors.shape[0]
    dimension = rows.shape[-1]
    atoms = np.empty((3 * count, dimension))
    current = np.empty(3 * count)
    for group in range(count):
        atoms[3 * group:3 * group + 3] = survivors[group][choices[2 * group + 1]]
        current[3 * group:3 * group + 3] = weights[2 * group + 1]
    residual = _residual(rows, choices, weights)
    active = np.zeros(3 * count, dtype=np.int64)
    directions = np.empty((2 * count, dimension))
    free = np.empty(2 * count, dtype=np.int64)
    anchor = np.empty(count, dtype=np.int64)
    for _ in range(12 * count + 12):
        n_free = 0
        for group in range(count):
            anchor[group] = -1
            for index in range(3 * group, 3 * group + 3):
                if active[index] != 0:
                    continue
                if anchor[group] < 0:
                    anchor[group] = index
                else:
                    free[n_free] = index
                    directions[n_free] = atoms[index] - atoms[anchor[group]]
                    n_free += 1

        if n_free:
            basis = directions[:n_free]
            gram = basis @ basis.T
            for i in range(n_free):
                gram[i, i] += 1e-10
            delta = np.linalg.solve(gram, -(basis @ residual))
            if np.max(np.abs(delta)) > 1e-10:
                direction = np.zeros_like(current)
                for i in range(n_free):
                    index = free[i]
                    direction[index] = delta[i]
                    direction[anchor[index // 3]] -= delta[i]
                hit, side, step = -1, 0, 1.0
                for i in range(current.size):
                    if direction[i] < -1e-12:
                        ratio = (_MIN_WEIGHT - current[i]) / direction[i]
                        if ratio < step:
                            hit, side, step = i, -1, ratio
                    elif direction[i] > 1e-12:
                        ratio = (_MAX_WEIGHT - current[i]) / direction[i]
                        if ratio < step:
                            hit, side, step = i, 1, ratio
                step = max(step, 0.0)
                current += step * direction
                residual += step * (delta @ basis)
                if hit >= 0:
                    active[hit] = side
                    continue

        gradient = atoms @ residual
        release, violation = -1, 1e-9
        for i in range(current.size):
            pivot = anchor[i // 3]
            if active[i] and pivot >= 0:
                candidate = active[i] * (gradient[i] - gradient[pivot])
                if candidate > violation:
                    release, violation = i, candidate
        if release < 0:
            break
        active[release] = 0

    for group in range(count):
        weights[2 * group + 1] = current[3 * group:3 * group + 3]
    return _residual(rows, choices, weights)


@njit
def _projected_moves(rows, sizes, masses, choices, weights, residual, damping):
    """Rank support changes while allowing other survivor weights to adjust."""
    count, _, dimension = rows.shape
    directions = np.zeros((count, dimension))
    for s in range(1, count, 2):
        a, b, c = choices[s]
        directions[s - 1] = rows[s, a] - rows[s, c]
        directions[s] = rows[s, b] - rows[s, c]
    gram = directions @ directions.T
    for i in range(count):
        gram[i, i] += damping

    slots = 3
    proposed = np.empty((count * slots, 3), dtype=np.int64)
    proposed_weights = np.empty((count * slots, 3))
    rankings = np.full(count * slots, np.inf)
    shifts = np.zeros((count * slots, dimension))
    inverse = np.linalg.solve(gram, np.eye(count))
    projection = inverse @ directions
    projected_residual = residual - (residual @ directions.T) @ projection
    for s in range(count):
        local = rows[s, :sizes[s]]
        projected = local - (local @ directions.T) @ projection
        contribution = weights[s] @ local[choices[s]]
        other = residual - contribution
        projected_other = projected_residual - weights[s] @ projected[choices[s]]
        if s % 2:
            # Undo the projection on this stratum's own weight directions.
            local_basis = projection[s - 1:s + 1]
            complement = np.linalg.inv(inverse[s - 1:s + 1, s - 1:s + 1])
            correction = complement @ local_basis
            projected += (local @ local_basis.T) @ correction
            projected_other += (other @ local_basis.T) @ correction
        gram_local = projected @ local.T
        linear = local @ projected_other
        initial = weights[s] @ gram_local[choices[s]][:, choices[s]] @ weights[s]
        initial += 2.0 * (weights[s] @ linear[choices[s]])

        if s % 2 == 0:
            scores = masses[s] ** 2 * np.diag(gram_local) + 2 * masses[s] * linear
            scores[choices[s, 0]] = np.inf
            for slot in range(min(slots, sizes[s] - 1)):
                winner = np.argmin(scores)
                index = s * slots + slot
                proposed[index] = choices[s]
                proposed[index, 0] = winner
                proposed_weights[index] = weights[s]
                rankings[index] = scores[winner] - initial
                scores[winner] = np.inf
        else:
            for slot in range(slots):
                index = s * slots + slot
                a, b, c = choices[s]
                first, second, third = a, b, c
                best = np.inf
                wa, wb = weights[s, 0], weights[s, 1]
                for i in range(sizes[s]):
                    if i == a or i == b or i == c:
                        continue
                    if slot == 0:
                        u, v, w = i, b, c
                    elif slot == 1:
                        u, v, w = a, i, c
                    else:
                        u, v, w = a, b, i
                    value, x, y = _triangle(gram_local, linear, u, v, w, masses[s])
                    if value < best:
                        best, first, second, third, wa, wb = value, u, v, w, x, y
                proposed[index, 0] = first
                proposed[index, 1] = second
                proposed[index, 2] = third
                proposed_weights[index, 0] = wa
                proposed_weights[index, 1] = wb
                proposed_weights[index, 2] = masses[s] - wa - wb
                rankings[index] = best - initial
        for index in range(s * slots, (s + 1) * slots):
            if np.isfinite(rankings[index]):
                shifts[index] = proposed_weights[index] @ local[proposed[index]] - contribution
    return proposed, proposed_weights, rankings, shifts, directions, projection


@njit
def _refine(rows, sizes, masses, choices, weights, residual, damping, limit):
    """Try projected changes and accept them after a full weight refit."""
    slots = 3
    objective = residual @ residual
    for _ in range(limit):
        move, move_weights, rankings, shifts, directions, projection = _projected_moves(
            rows, sizes, masses, choices, weights, residual, damping
        )
        order = np.argsort(rankings)
        best = objective - 1e-10
        best_move, second_move = -1, -1
        best_weights = weights.copy()
        best_residual = residual.copy()
        for index in order[:10]:
            if not np.isfinite(rankings[index]):
                break
            trial_choices = choices.copy()
            trial_weights = weights.copy()
            trial_choices[index // slots] = move[index]
            trial_weights[index // slots] = move_weights[index]
            trial_residual = _fit_weights(rows, trial_choices, trial_weights)
            value = trial_residual @ trial_residual
            if value < best:
                best, best_move = value, index
                best_weights, best_residual = trial_weights, trial_residual

        if best_move < 0:
            # Score pairs in the same projected space so their changes can cancel.
            projected = shifts - (shifts @ directions.T) @ projection
            single = (projected * (shifts + 2 * residual)).sum(axis=1)
            pair_rank = single[:, None] + single + 2 * (projected @ shifts.T)
            for i in range(pair_rank.shape[0]):
                pair_rank[i, :(i // slots + 1) * slots] = np.inf
                if not np.isfinite(rankings[i]):
                    pair_rank[i, :] = np.inf
                    pair_rank[:, i] = np.inf
            pair_order = np.argsort(pair_rank.ravel())
            for pair in pair_order[:18]:
                first = pair // rankings.size
                second = pair % rankings.size
                if not np.isfinite(pair_rank[first, second]):
                    break
                trial_choices = choices.copy()
                trial_weights = weights.copy()
                trial_choices[first // slots] = move[first]
                trial_choices[second // slots] = move[second]
                trial_weights[first // slots] = move_weights[first]
                trial_weights[second // slots] = move_weights[second]
                trial_residual = _fit_weights(rows, trial_choices, trial_weights)
                value = trial_residual @ trial_residual
                if value < best:
                    best, best_move, second_move = value, first, second
                    best_weights, best_residual = trial_weights, trial_residual
            if best_move < 0:
                break
        choices[best_move // slots] = move[best_move]
        if second_move >= 0:
            choices[second_move // slots] = move[second_move]
        weights[:] = best_weights
        objective, residual = best, best_residual
    return residual



def _bounded_weights(weights, mass):
    """Project three weights onto their feasible fixed-mass interval."""
    low, high = weights.min() - _MAX_WEIGHT, weights.max() - _MIN_WEIGHT
    for _ in range(42):
        offset = (low + high) / 2
        if np.clip(weights - offset, _MIN_WEIGHT, _MAX_WEIGHT).sum() > mass:
            low = offset
        else:
            high = offset
    result = np.clip(weights - (low + high) / 2, _MIN_WEIGHT, _MAX_WEIGHT)
    result[np.argmax(np.minimum(result - _MIN_WEIGHT, _MAX_WEIGHT - result))] += mass - result.sum()
    return result


def _round_support(coordinates, sizes, masses, rng, rank):
    """Sparsify the full distribution using mass-preserving transfers."""
    count = len(sizes)
    weights = [np.full(size, mass / size) for size, mass in zip(sizes, masses)]
    live = [list(range(size)) for size in sizes]
    budgets = [1, 3] * (count // 2)
    while True:
        eligible = [s for s in range(count) if len(live[s]) > budgets[s]]
        if not eligible:
            break

        groups, left, right = [], [], []
        for s in eligible:
            entries = rng.permutation(live[s])
            take = min(entries.size - 1, 4)
            groups.extend([s] * take)
            left.extend(entries[1:take + 1])
            right.extend([entries[0]] * take)
        helpers = []
        for s in range(1, count, 2):
            if len(live[s]) != 3:
                continue
            entries = [i for i in live[s] if _MIN_WEIGHT + 1e-12 < weights[s][i] < _MAX_WEIGHT - 1e-12]
            if len(entries) >= 2:
                helpers.append(s)
                groups.extend([s] * (len(entries) - 1))
                left.extend(entries[1:])
                right.extend([entries[0]] * (len(entries) - 1))
        groups, left, right = map(np.asarray, (groups, left, right))
        columns = groups.size
        keep = min(rank, columns - 1)
        direction = rng.standard_normal(columns)
        if keep:
            difference = coordinates[groups, left, :keep] - coordinates[groups, right, :keep]
            basis, _ = np.linalg.qr(difference)
            direction -= basis @ (basis.T @ direction)

        change = np.zeros(coordinates.shape[:2])
        np.add.at(change, (groups, left), direction)
        np.add.at(change, (groups, right), -direction)
        hits = []
        for s in eligible:
            falling = np.where(change[s, :sizes[s]] < -1e-13)[0]
            if falling.size:
                limits = -weights[s][falling] / change[s, falling]
                index = np.argmin(limits)
                hits.append((limits[index], s, falling[index], 0.0))
        for s in helpers:
            for i in live[s]:
                delta = change[s, i]
                if abs(delta) > 1e-13:
                    bound = _MIN_WEIGHT if delta < 0 else _MAX_WEIGHT
                    hits.append(((bound - weights[s][i]) / delta, s, i, bound))

        if hits:
            step, group, atom, bound = min(hits)
            for s in (*eligible, *helpers):
                weights[s] += max(0.0, step) * change[s, :sizes[s]]
            weights[group][atom] = bound
            if bound != 0.0:
                continue
        else:
            # A degenerate projection still permits a direct mass transfer.
            group, atom, recipient = groups[0], left[0], right[0]
            weights[group][recipient] += weights[group][atom]
            weights[group][atom] = 0.0
        live[group].remove(atom)
        if group % 2 and len(live[group]) == 3:
            entries = live[group]
            weights[group][entries] = _bounded_weights(weights[group][entries], masses[group])

    choices = np.zeros((count, 3), dtype=np.int64)
    result = np.zeros((count, 3))
    for s, entries in enumerate(live):
        choices[s, :len(entries)] = entries
        if s % 2:
            result[s] = _bounded_weights(weights[s][entries], masses[s])
        else:
            result[s, 0] = masses[s]
    return choices, result


def _balance_errors(rows, choices, weights, masses, cuts):
    """Minimize the worst normalized block error on a fixed support."""
    count = len(masses) // 2
    survivors = rows[1::2][np.arange(count)[:, None], choices[1::2]].reshape(3 * count, -1)
    deaths = (rows[::2][np.arange(count), choices[::2, 0]] * masses[::2, None]).sum(axis=0)
    origin = np.split(deaths, cuts)
    features = np.split(survivors, cuts, axis=1)
    equalities = np.zeros((count, 3 * count + 1))
    equalities[:, :-1] = np.repeat(np.eye(count), 3, axis=1)
    objective_gradient = np.zeros(3 * count + 1)
    objective_gradient[-1] = 1.0

    def errors(point):
        return [offset + point[:-1] @ block for offset, block in zip(origin, features)]

    def constraints(point):
        return np.array([point[-1] - error @ error for error in errors(point)])

    def jacobian(point):
        return np.array([np.append(-2 * (block @ error), 1.0)
                         for block, error in zip(features, errors(point))])

    point = np.append(weights[1::2].ravel(), 0.0)
    point[-1] = -constraints(point).min()
    result = minimize(
        lambda candidate: candidate[-1], point, jac=lambda _: objective_gradient,
        method="SLSQP", bounds=[(_MIN_WEIGHT, _MAX_WEIGHT)] * (3 * count) + [(0, None)],
        constraints=[
            {"type": "eq", "fun": lambda candidate: equalities @ candidate - masses[1::2],
             "jac": lambda _: equalities},
            {"type": "ineq", "fun": constraints, "jac": jacobian},
        ],
        options={"maxiter": 80, "ftol": 1e-10},
    )
    fitted = weights.copy()
    if np.isfinite(result.x).all():
        for s in range(count):
            fitted[2 * s + 1] = _bounded_weights(result.x[3 * s:3 * s + 3], masses[2 * s + 1])
    return fitted


def _prepare(blocks, domain, y):
    groups = []
    masses = []
    for source in np.unique(domain):
        admission = np.flatnonzero(domain == source)
        for outcome in (1, 0):
            group = admission[y[admission] == outcome]
            groups.append(group)
            masses.append(group.size / admission.size)

    centered_blocks = []
    for block, ceiling in zip(blocks, _CEILINGS):
        centered = np.empty_like(block)
        variance = 1e-24
        for s, (group, mass) in enumerate(zip(groups, masses)):
            data = block[group] - block[group[0]]
            data -= data.mean(axis=0)
            centered[group] = data
            budget = 1 if s % 2 == 0 else 3
            variance += mass**2 * (1 / budget - 1 / group.size) * (
                np.square(data).sum() / (group.size - 1)
            )
        centered_blocks.append(centered / (ceiling * np.sqrt(variance)))
    return groups, np.asarray(masses), np.concatenate(centered_blocks, axis=1)


def _error_rank(errors):
    worst = errors.max()
    individual = (errors * (_CEILINGS / _INDIVIDUAL_CEILINGS)).max()
    return max(1.0, individual), max(1.0, worst), worst + 0.12 * np.linalg.norm(errors)


class ReplaySampler(IPSWeightedSampler):
    @staticmethod
    def sources(embedding, target, count):
        """Return ordered source IDs."""
        def integer_row(row):
            ratios = [value.as_integer_ratio() for value in row]
            denominator = max(d for _, d in ratios)
            return [n * (denominator // d) for n, d in ratios]

        # Positive rescaling of a row leaves its cosine unchanged. Comparing
        # signed squared cosines by cross multiplication preserves exact ties
        # in the supplied float64 values, including collinear rows.
        query = integer_row(embedding[target])
        candidates = [i for i in range(len(embedding)) if i != target]
        scores = {}
        for i in candidates:
            vector = integer_row(embedding[i])
            dot = sum(a * b for a, b in zip(query, vector))
            scores[i] = dot * abs(dot), sum(a * a for a in vector)

        def compare(left, right):
            left_dot, left_norm = scores[left]
            right_dot, right_norm = scores[right]
            difference = right_dot * left_norm - left_dot * right_norm
            return (difference > 0) - (difference < 0)

        ordered = sorted(candidates, key=cmp_to_key(compare))
        return np.asarray(ordered[:count], dtype=np.int64)

    @staticmethod
    def compress(blocks, domain, y):
        """Return one conditional replay weight per selected stay."""
        groups, masses, centered = _prepare(blocks, domain, y)
        sizes = np.array([group.size for group in groups])
        members = len(groups)
        rows = np.zeros((members, sizes.max(), centered.shape[1]))
        triples = tuple(
            np.array(list(combinations(range(size), 3)), dtype=np.int64).reshape(-1, 3)
            if group % 2 else np.empty((0, 3), dtype=np.int64)
            for group, size in enumerate(sizes)
        )
        for s, group in enumerate(groups):
            rows[s, :sizes[s]] = centered[group]
        rng = np.random.default_rng(0)
        _, singular_values, axes = np.linalg.svd(centered, full_matrices=False)
        coordinates = rows @ axes.T
        cuts = np.cumsum([block.shape[1] for block in blocks])[:-1]
        pool = []
        best_score = (np.inf, np.inf, np.inf)
        restarts = 150 if members >= 26 else 185
        for restart in range(restarts):
            weights = np.zeros((members, 3))
            weights[::2, 0] = masses[::2]
            weights[1::2] = masses[1::2, None] / 3
            choices = np.zeros((members, 3), dtype=np.int64)
            for s, size in enumerate(sizes):
                budget = 3 if s % 2 else 1
                choices[s, :budget] = np.sort(rng.choice(size, budget, replace=False))

            phase = restart % 6
            if phase in (1, 2):
                rank = members if phase == 1 else members // 2
                choices, weights = _round_support(coordinates, sizes, masses, rng, rank)
            elif phase >= 3 and pool:
                parent = pool[rng.integers(len(pool))]
                if phase == 5 and len(pool) > 1:
                    donor = pool[rng.integers(len(pool))]
                    subset = rng.random(members) < 0.28
                    choices[subset], weights[subset] = donor[2][subset], donor[3][subset]
                    subset = ~subset
                else:
                    subset = np.ones(members, dtype=bool)
                    subset[rng.choice(members, rng.integers(1, 1 + max(2, members // 5)),
                                      replace=False)] = False
                choices[subset], weights[subset] = parent[2][subset], parent[3][subset]

            # Downweight the dominant singular directions on some starts.
            # Final refits and comparisons use normalized block errors.
            if phase == 2:
                floor = max(singular_values[0] * 0.04, 1e-15)
                seed_rows = coordinates / np.sqrt(np.maximum(singular_values, floor))
            else:
                seed_rows = rows
            grams = seed_rows @ seed_rows.transpose(0, 2, 1)
            residual = _residual(seed_rows, choices, weights)
            for sweep in range(18 if phase < 3 else 5):
                changed = _pass(seed_rows, grams, triples, sizes, masses,
                                choices, weights, residual, rng.permutation(members),
                                restart == 0 and sweep == 0)
                if not changed and sweep % 3 == 2:
                    break

            if restart % 4 == 3 and pool:
                importance = np.maximum(pool[0][1], 0.65)
                importance = np.clip(importance / importance.mean(), 0.6, 1.6)
                metric = np.concatenate([np.full(block.shape[1], factor)
                                         for block, factor in zip(blocks, importance)])
                fit_rows = rows * metric
            else:
                fit_rows = rows
            residual = _fit_weights(fit_rows, choices, weights)
            damping = (0.15, 1.5, 12.0)[restart % 3]
            _refine(fit_rows, sizes, masses, choices, weights, residual, damping, 38)
            residual = _residual(rows, choices, weights)
            errors = np.array([np.linalg.norm(part) for part in np.split(residual, cuts)])
            score = _error_rank(errors)
            if score < best_score:
                best_score = score
                best_choices, best_weights = choices.copy(), weights.copy()
            if errors.max() <= 0.9:
                best_choices, best_weights = choices, weights
                break

            key = tuple(tuple(sorted(row)) for row in choices)
            previous = next((i for i, entry in enumerate(pool) if entry[4] == key), None)
            if previous is None or score < pool[previous][0]:
                if previous is not None:
                    pool.pop(previous)
                pool.append((score, errors, choices, weights, key))
                pool.sort(key=lambda entry: entry[0])
                del pool[8:]
        if errors.max() > 0.9:
            candidates = [(best_choices, best_weights)]
            candidates.extend((entry[2], entry[3]) for entry in pool[1:5])
            for choices, weights in candidates:
                fitted = _balance_errors(rows, choices, weights, masses, cuts)
                residual = _residual(rows, choices, fitted)
                errors = np.array([np.linalg.norm(part) for part in np.split(residual, cuts)])
                score = _error_rank(errors)
                if score < best_score:
                    best_score = score
                    best_choices, best_weights = choices, fitted
        result = np.zeros(domain.size, dtype=np.float64)
        for s, group in enumerate(groups):
            budget = 3 if s % 2 else 1
            result[group[best_choices[s, :budget]]] = best_weights[s, :budget]
        return result
