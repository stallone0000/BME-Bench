"""Fit a sparse, shared quadrature rule for the four acquisitions."""

import numpy as np
from scipy.linalg import cho_factor, cho_solve
from scipy.special import expit, softmax


SCALES = (24, 12, 6)
ENDS = (0, 24, 36, 42)
GOALS = np.array([.00855, .00990, .00565, .00924, .00204])


def _peak(values):
    modified = values.copy()
    attenuation = values[:, :, 3]
    delta = attenuation - attenuation[0]
    source = np.zeros(delta.shape, dtype=int)
    peak = np.zeros_like(delta[0])
    for phase in range(1, 4):
        use_current = delta[phase] > peak
        source[phase] = np.where(use_current, phase, source[phase - 1])
        peak = np.where(use_current, delta[phase], peak)
        modified[phase, :, 3] += 2.5 * peak
    return modified, source


def _moments(values, questions, log_prior):
    scores = questions @ values[:, :, :4].transpose(0, 2, 1) + log_prior
    maximum = scores.max(axis=-1, keepdims=True)
    exponents = np.exp(scores - maximum)
    totals = exponents.sum(axis=-1, keepdims=True)
    weights = exponents / totals
    z = (maximum + np.log(totals))[..., 0]
    y = weights @ values
    products = (values[..., :, None] * values[..., None, :4]).reshape(*values.shape[:2], 32)
    covariance = weights @ products - (y[..., :, None] * y[..., None, :4]).reshape(*y.shape[:2], 32)
    return np.concatenate((z[..., None], y, covariance), axis=-1), weights


def _initial_support(tracks, rng, trial):
    """Cluster complete trajectories, then group nearby slots for pooling."""
    n = len(tracks)
    spatial = tracks[:, 0, :3]
    raw = tracks[:, :, 3:]
    emitted, _ = _peak(tracks.transpose(1, 0, 2))
    retained = emitted[:, :, 3].T
    contrast_scale = .85 if trial == 2 else 1.6
    features = np.column_stack((spatial, contrast_scale * retained / 2,
                                raw.reshape(n, -1) * .27))
    size = 24
    if trial == 2:
        # Initialize quartets on opposite faces of the spatial domain.
        face = 2 * np.abs(spatial).argmax(1)
        face += spatial[np.arange(n), face // 2] > 0
        ordered = np.argsort(face, kind="stable")
        groups = [ordered[face[ordered] == index] for index in range(6)]
        if all(len(group) >= 4 for group in groups):
            labels = np.empty(n, dtype=int)
            seeds = []
            for group in groups:
                subset = features[group]
                axis = np.linalg.svd(subset - subset.mean(0), full_matrices=False)[2][0]
                ordered = group[np.argsort(subset @ axis, kind="stable")]
                for part in np.array_split(ordered, 4):
                    labels[part] = len(seeds)
                    seeds.append(features[part].mean(0))
            return _select_pairs(features, np.stack(seeds), labels, np.arange(size))
    centers = np.empty((size, features.shape[1]))
    centers[0] = features[rng.integers(n)]
    distances = np.full(n, np.inf)
    for slot in range(1, size):
        distances = np.minimum(distances, np.sum((features - centers[slot - 1]) ** 2, axis=1))
        total = distances.sum()
        index = rng.choice(n, p=distances / total) if total > 0 else rng.integers(n)
        centers[slot] = features[index]
    for _ in range(22):
        distances = ((features[:, None] - centers) ** 2).sum(-1)
        assignment = distances.argmin(1)
        for slot in range(size):
            members = features[assignment == slot]
            if len(members):
                centers[slot] = members.mean(0)
    return _select_pairs(features, centers, assignment, _pool_order(centers))


def _pool_order(centers):
    # Pair the closest representatives, then pair the resulting pairs.
    order = np.arange(len(centers))[:, None]
    for _ in range(2):
        summary = centers[order].mean(1)
        distances = ((summary[:, None] - summary) ** 2).sum(-1)
        np.fill_diagonal(distances, np.inf)
        groups = []
        for _ in range(len(order) // 2):
            i, j = np.unravel_index(distances.argmin(), distances.shape)
            groups.append(np.concatenate((order[i], order[j])))
            distances[[i, j], :] = np.inf
            distances[:, [i, j]] = np.inf
        order = np.stack(groups)
    return order.ravel()


def _select_pairs(features, centers, assignment, order):
    support = np.empty((24, 2), dtype=int)
    initial = np.zeros(66)
    for slot, cluster in enumerate(order):
        distances = np.sum((features - centers[cluster]) ** 2, axis=1)
        close = np.argsort(distances, kind="stable")[:22]
        first, second = np.triu_indices(len(close), 1)
        start = features[close[first]]
        direction = features[close[second]] - start
        fraction = np.clip(np.sum((centers[cluster] - start) * direction, axis=1)
                           / np.maximum(np.sum(direction ** 2, axis=1), 1e-20), .03, .97)
        error = np.sum((start + fraction[:, None] * direction - centers[cluster]) ** 2, axis=1)
        best = error.argmin()
        support[slot] = close[[first[best], second[best]]]
        initial[slot] = np.log(fraction[best] / (1 - fraction[best]))
        initial[24 + slot] = np.log(max(1, np.count_nonzero(assignment == cluster)))
    initial[24:48] -= initial[24:48].mean()
    return support, initial


def _moment_support(problem, rng):
    """Seed with a positive quadrature rule for low-order dense moments."""
    from scipy.optimize import linprog

    tracks = problem.tracks
    spatial = tracks[:, 0, :3]
    emitted, _ = _peak(tracks.transpose(1, 0, 2))
    attenuation = emitted[:, :, 3].T
    x, y, z = spatial.T
    baseline = attenuation[:, 0]
    features = np.column_stack((
        problem.integral, x*x, y*y, z*z, x*y, x*z, y*z,
        baseline*baseline, baseline*x, baseline*y, baseline*z,
        attenuation[:, 1:] - attenuation[:, :1],
        tracks[:, 1:, 7] - tracks[:, :1, 7],
    ))
    features -= features.mean(0)
    u, singular, _ = np.linalg.svd(features, full_matrices=False)
    constraints = np.vstack((np.ones(len(tracks)), u[:, singular > 1e-10].T))
    objective = rng.uniform(-1, 1, len(tracks))
    target = np.r_[1., np.zeros(len(constraints) - 1)]
    solution = linprog(objective, A_eq=constraints, b_eq=target, method="highs-ds")
    if not solution.success:
        return _initial_support(tracks, rng, 0)
    selected = np.flatnonzero(solution.x > 1e-10)
    if len(selected) > 24:
        return _initial_support(tracks, rng, 0)
    geometry = np.column_stack((spatial, attenuation * .65))
    neighbors = ((geometry[selected, None] - geometry[None]) ** 2).sum(-1)
    neighbors[np.arange(len(selected)), selected] = np.inf
    partners = neighbors.argmin(1)
    while len(selected) < 24:
        extra = rng.choice(selected)
        selected = np.r_[selected, extra]
        partners = np.r_[partners, rng.integers(len(tracks))]
        if partners[-1] == extra:
            partners[-1] = (extra + 1) % len(tracks)
    order = _pool_order(geometry[selected])
    support = np.stack((selected[order], partners[order]), axis=1)
    params = np.zeros(66)
    params[:24] = -3.9
    counts = np.bincount(selected, minlength=len(tracks))
    params[24:48] = np.log(solution.x[selected[order]] / counts[selected[order]])
    params[24:48] -= params[24:48].mean()
    return support, params


class _Fit:
    def __init__(self, tracks, questions, gates):
        self.tracks = tracks
        self.flat = tracks.reshape(len(tracks), 32)
        self.questions = questions
        self.count = len(questions)
        self.log_gates = np.log(gates).T
        self.block = np.repeat(np.arange(3), SCALES)
        self.positions = np.stack((np.arange(24), 24 + np.arange(24) // 2,
                                   36 + np.arange(24) // 4), axis=1)
        self.pool_weights = np.array([1., .5, .25])
        dense, _ = _peak(tracks.transpose(1, 0, 2))
        self.target, _ = _moments(dense, questions, -np.log(len(tracks)))
        integral = np.column_stack((tracks[:, 0, :3], tracks[:, :, 3]))
        centered = integral - integral.mean(0)
        _, singular, axes = np.linalg.svd(centered, full_matrices=False)
        keep = singular > 1e-10
        self.integral_map = axes[keep] * (np.sqrt(len(tracks)) / singular[keep, None])
        self.integral = centered @ self.integral_map.T
        self.rank = keep.sum()
        self.importance = np.ones(5)
        self.scales = 1 / (GOALS * np.sqrt(self.count * np.array([4, 12, 20, 128, 6])))

    def weighted(self, array):
        curve = array[1:, :, [4, 8]] - array[:1, :, [4, 8]]
        spans = (array[:, :, :1], array[:, :, 1:4], array[:, :, 4:9],
                 array[:, :, 9:], curve)
        return np.concatenate([part.reshape((-1, array.shape[-1])) * scale
                               for part, scale in zip(spans, self.scales * self.importance)], axis=0)

    def evaluate(self, support, params, penalty, derivatives=False):
        fraction = expit(params[:24])
        endpoints = self.tracks[support]
        fine = endpoints[:, 0] + fraction[:, None, None] * (endpoints[:, 1] - endpoints[:, 0])
        values, source = _peak(np.concatenate((fine, fine.reshape(12, 2, 4, 8).mean(1),
                                               fine.reshape(6, 4, 4, 8).mean(1))).transpose(1, 0, 2))
        probabilities = np.concatenate([softmax(params[24 + a:24 + b])
                                        for a, b in zip(ENDS, ENDS[1:])])
        log_prior = np.log(probabilities) + self.log_gates[self.block].T
        observed, weights = _moments(values, self.questions, log_prior)
        endpoints_i = self.integral[support]
        fine_i = endpoints_i[:, 0] + fraction[:, None] * (endpoints_i[:, 1] - endpoints_i[:, 0])
        mean = probabilities[:24] @ fine_i
        residual = np.r_[self.weighted((observed - self.target)[..., None]).ravel(),
                         penalty * mean]
        if not derivatives:
            return residual

        # Propagate changes in one pair's interpolation coefficient through
        # all three pools, the selected peak source, and the attention moments.
        direction = ((endpoints[:, 1] - endpoints[:, 0])
                     * (fraction * (1 - fraction))[:, None, None])
        value_jac = np.zeros((4, 42, 8, 24))
        for scale, contribution in enumerate(self.pool_weights):
            positions = self.positions[:, scale]
            value_jac[:, positions, :, np.arange(24)] = direction * contribution
        raw_attenuation = value_jac[:, :, 3].copy()
        for phase in range(1, 4):
            for earlier in range(1, phase + 1):
                active = source[phase] == earlier
                value_jac[phase, active, 3] += 2.5 * (
                    raw_attenuation[earlier, active] - raw_attenuation[0, active]
                )
        scores_jac = np.einsum("md,frds->fmrs", self.questions,
                               value_jac[:, :, :4], optimize=False)
        weighted_score = weights[..., None] * scores_jac
        products = (values[..., :, None] * values[..., None, :4]).reshape(4, 42, 32)
        features = np.concatenate((np.ones((4, 42, 1)), values, products), axis=-1)
        slot_jac = (weighted_score.transpose(0, 1, 3, 2) @ features[:, None]).transpose(0, 1, 3, 2)
        slot_jac[:, :, 1:9] += (weights @ value_jac.reshape(4, 42, -1)).reshape(4, self.count, 8, 24)
        product_jac = (value_jac[..., :, None, :] * values[..., None, :4, None]
                       + values[..., :, None, None] * value_jac[..., None, :4, :])
        slot_jac[:, :, 9:] += (weights @ product_jac.reshape(4, 42, -1)).reshape(4, self.count, 32, 24)
        mass_jac = (weights[..., None] * features[:, None]).transpose(0, 1, 3, 2).copy()
        for a, b in zip(ENDS, ENDS[1:]):
            mass_jac[..., a:b] -= (mass_jac[..., a:b].sum(-1, keepdims=True)
                                   * probabilities[a:b])
        jac = np.concatenate((slot_jac, mass_jac), axis=-1)
        y = observed[:, :, 1:9]
        uncentered = observed[:, :, 9:] + (y[..., :, None] * y[..., None, :4]).reshape(4, self.count, 32)
        jac[:, :, 1:9] -= y[..., None] * jac[:, :, :1]
        jac[:, :, 9:] -= uncentered[..., None] * jac[:, :, :1]
        mean_jac = jac[:, :, 1:9]
        outer_jac = (mean_jac[..., :, None, :] * y[..., None, :4, None]
                     + y[..., :, None, None] * mean_jac[..., None, :4, :])
        jac[:, :, 9:] -= outer_jac.reshape(4, self.count, 32, 66)
        jac = self.weighted(jac)
        integral_jac = np.zeros((self.rank, 66))
        integral_jac[:, :24] = ((endpoints_i[:, 1] - endpoints_i[:, 0])
                                * (fraction * (1 - fraction) * probabilities[:24])[:, None]).T
        integral_jac[:, 24:48] = ((fine_i - mean) * probabilities[:24, None]).T
        jac = np.vstack((jac, penalty * integral_jac))
        return residual, jac, (values, source, observed, weights, fine, probabilities)

    def refine(self, support, params, penalty, steps, damping=.003):
        for _ in range(steps):
            residual, jac, _ = self.evaluate(support, params, penalty, True)
            score = residual @ residual
            gradient = jac.T @ residual
            hessian = jac.T @ jac
            diagonal = np.maximum(hessian.diagonal(), .015)
            for _ in range(8):
                regularized = hessian + np.diag(diagonal * damping)
                step = cho_solve(cho_factor(regularized), -gradient)
                step = np.clip(step, -1.8, 1.8)
                proposal = np.clip(params + step, -16, 16)
                proposal[:24] = np.clip(proposal[:24], -7, 7)
                error = self.evaluate(support, proposal, penalty)
                if error @ error < score:
                    params = proposal
                    damping = max(damping * .42, 1e-7)
                    break
                damping *= 6
            else:
                break
            if np.max(np.abs(step)) < 1e-6:
                break
        return params

    def refine_conserved(self, support, params, steps):
        """Refine the readouts within the manifold of conserved fine rules."""
        if self.rank == 0:
            return self.refine(support, params, 0., steps)
        damping = .003
        for _ in range(steps):
            residual, jac, _ = self.evaluate(support, params, 1., True)
            conservation = jac[-self.rank:]
            residual, jac = residual[:-self.rank], jac[:-self.rank]
            score = residual @ residual
            gradient = jac.T @ residual
            hessian = jac.T @ jac
            diagonal = np.maximum(hessian.diagonal(), .015)
            for _ in range(8):
                factor = cho_factor(hessian + np.diag(diagonal * damping))
                step = cho_solve(factor, -gradient)
                directions = cho_solve(factor, conservation.T)
                adjust = np.linalg.lstsq(conservation @ directions, conservation @ step,
                                         rcond=1e-11)[0]
                step -= directions @ adjust
                step /= max(1., np.max(np.abs(step)) / 1.25)
                candidate = self.conserve(support, params + step)
                if candidate is not None:
                    error = self.evaluate(support, candidate, 0.)
                    if error @ error < score:
                        params = candidate
                        damping = max(damping * .5, 1e-7)
                        break
                damping *= 5.
            else:
                break
            if np.max(np.abs(step)) < 1e-6:
                break
        return params

    def proposals(self, support, params, penalty, trust=.025):
        residual, jac, (values, source, observed, weights, fine, probabilities) = self.evaluate(
            support, params, penalty, True)
        gram = jac.T @ jac
        inverse = cho_factor(gram + np.diag(np.maximum(gram.diagonal(), .05) * .004))
        # Eliminate continuous refitting directions from the local quadratic
        # before estimating whether a discrete pair replacement will help.
        projected_residual = residual - jac @ cho_solve(inverse, jac.T @ residual)
        results = []
        eye = np.eye(8)
        # The conservation coordinates are linear in the original channels.
        features = np.zeros((self.rank, 4, 8))
        features[:, 0, :3] = self.integral_map[:, :3]
        features[:, :, 3] = self.integral_map[:, 3:]
        features = features.reshape(self.rank, 32)
        for slot, (positions, ends) in enumerate(zip(self.positions, support)):
            centered = values[:, None, positions] - observed[:, :, None, 1:9]
            keys = centered[..., :4]
            covariance = observed[:, :, None, 9:].reshape(4, self.count, 1, 8, 4)
            cov_score = centered[..., :, None] * keys[..., None, :] - covariance
            score = np.concatenate((np.ones_like(centered[..., :1]), centered,
                                    cov_score.reshape(4, self.count, 3, 32)), axis=-1)
            local = np.zeros((4, self.count, 3, 41, 8))
            local[..., :4] = score[..., None] * self.questions[None, :, None, None]
            local[..., 1:9, :] += eye
            direct = (eye[:, None, :] * keys[..., None, :, None]
                      + centered[..., :, None, None] * eye[None, :4])
            local[..., 9:, :] += direct.reshape(4, self.count, 3, 32, 8)
            local *= weights[:, :, positions, None, None] * self.pool_weights[None, None, :, None, None]
            raw = np.zeros((4, self.count, 41, 4, 8))
            for phase in range(4):
                raw[phase, :, :, phase, :] = local[phase].sum(1)
                for earlier in range(1, phase + 1):
                    active = source[phase, positions] == earlier
                    change = 2.5 * local[phase, ..., 3][:, active].sum(1)
                    raw[phase, :, :, earlier, 3] += change
                    raw[phase, :, :, 0, 3] -= change

            local_jac = np.vstack((self.weighted(raw.reshape(4, self.count, 41, 32)),
                                   penalty * probabilities[slot] * features))
            cross = jac.T @ local_jac
            curvature = local_jac.T @ local_jac
            metric = curvature - cross.T @ cho_solve(inverse, cross)
            gradient = local_jac.T @ projected_residual
            current = fine[slot].ravel()
            displacement = self.flat - current
            # The local model only follows the current peak branch. Discourage
            # extrapolation far from that branch, especially after a failed move.
            metric += np.diag(np.maximum(curvature.diagonal(), .001) * trust)
            single_score = np.sum((displacement @ metric) * displacement, axis=1)
            single_score += 2 * (displacement @ gradient)
            nearby = np.argsort(single_score, kind="stable")[:12]
            anchors = np.unique(np.r_[ends, nearby])
            projected = displacement @ metric
            origins = displacement[anchors]
            directions_dot = single_score[None] - single_score[anchors, None]
            quadratic = np.maximum(
                np.sum(projected * displacement, axis=1)[None]
                + np.sum(projected[anchors] * origins, axis=1)[:, None]
                - 2 * (projected[anchors] @ displacement.T), 1e-15)
            linear = (directions_dot - quadratic) * .5
            fractions = np.clip(-linear / quadratic, .015, .985)
            prediction = single_score[anchors, None] + fractions * (2 * linear + fractions * quadratic)
            prediction[np.arange(len(anchors)), anchors] = np.inf
            prediction[np.isin(anchors, ends)[:, None] & np.isin(np.arange(len(self.flat)), ends)] = np.inf
            best = prediction.argmin()
            row, replacement = np.unravel_index(best, prediction.shape)
            anchor = anchors[row]
            fraction = fractions[row, replacement]
            move = displacement[anchor] * (1 - fraction) + displacement[replacement] * fraction
            correction = -cho_solve(inverse, cross @ move)
            correction[slot] = 0.
            results.append((prediction[row, replacement], slot, anchor, replacement,
                            fraction, correction))
        return sorted(results)

    def regroup(self, support, params, penalty):
        """Try changing which trajectories are pooled together."""
        candidates = []
        for width in (1, 2):
            for first in range(0, 24, width):
                for second in range(first + width, 24, width):
                    if first // (2 * width) == second // (2 * width):
                        continue
                    permutation = np.arange(24)
                    permutation[first:first + width] = np.arange(second, second + width)
                    permutation[second:second + width] = np.arange(first, first + width)
                    reordered = params.copy()
                    reordered[:48] = params[np.r_[permutation, 24 + permutation]]
                    changed = support[permutation]
                    error = self.evaluate(changed, reordered, penalty)
                    candidates.append((error @ error, changed, reordered))
        current = self.evaluate(support, params, penalty)
        score = current @ current
        for _, changed, reordered in sorted(candidates, key=lambda item: item[0])[:5]:
            refined = self.refine(changed, reordered, penalty, 9)
            error = self.evaluate(changed, refined, penalty)
            if error @ error < score * .99999:
                return changed, refined
        return None

    def errors(self, support, params):
        r = self.evaluate(support, params, 0)
        m = self.count
        ends = np.cumsum([0, 4*m, 12*m, 20*m, 128*m, 6*m])
        return np.array([np.linalg.norm(r[a:b]) for a, b in zip(ends, ends[1:])]) / self.importance

    def conserve(self, support, params):
        """Polish the fine masses by a linear correction in probability space."""
        a = expit(params[:24])[:, None]
        moments = self.integral[support]
        moments = moments[:, 0] * (1 - a) + moments[:, 1] * a
        system = np.vstack((np.ones(24), moments.T))
        b = softmax(params[24:48])
        target = np.r_[1., np.zeros(self.rank)]
        correction = np.linalg.lstsq(system * b, target - system @ b, rcond=1e-13)[0]
        corrected = b * (1 + correction)
        if correction.min() <= -.99 or np.max(np.abs(system @ corrected - target)) > 1e-9:
            return None
        result = params.copy()
        result[24:48] += np.log1p(correction)
        if any(np.ptp(result[24 + a:24 + b]) > 39.9 for a, b in zip(ENDS, ENDS[1:])):
            return None
        return result


def fit(tracks, questions, gates):
    problem = _Fit(tracks, questions, gates)
    rng = np.random.default_rng(1776)
    best = None
    best_score = np.inf
    # Bound the search by question count so long question lists fit the CPU budget.
    sweeps = 32 if len(questions) <= 48 else (21 if len(questions) <= 85 else 15)
    for trial in range(4):
        problem.importance.fill(1.)
        penalty = 4.
        trial_sweeps = sweeps
        if trial == 3:
            if best is None:
                break
            support, params = best
            errors = problem.errors(support, params)
            if np.max(errors) > 2.3:
                break
            problem.importance = np.clip(errors / max(.6, np.median(errors)), .55, 2.2)
            penalty = 10.
            trial_sweeps = sweeps // 2
        elif trial == 1:
            support, params = _moment_support(problem, rng)
        else:
            support, params = _initial_support(tracks, rng, trial)
        params = problem.refine(support, params, penalty, 21)
        trust = .025
        regrouped = 0
        for sweep in range(trial_sweeps):
            if sweep > 0 and sweep % 5 == 0:
                errors = problem.errors(support, params)
                desired = np.clip(errors / max(.5, np.median(errors)), .55, 2.15)
                problem.importance = .55 * problem.importance + .45 * desired
                params = problem.refine(support, params, penalty, 5)
            proposals = problem.proposals(support, params, penalty, trust)
            original = problem.evaluate(support, params, penalty)
            score = original @ original
            accepted = False
            for width, skip in ((5, 0), (2, 0), (1, 0), (2, 2)):
                next_support, next_params = support.copy(), params.copy()
                used = []
                correction = np.zeros_like(params)
                for pred, slot, anchor, other, fraction, offset in proposals[skip:]:
                    if pred >= -1e-10:
                        break
                    next_support[slot] = (anchor, other)
                    next_params[slot] = np.log(fraction / (1 - fraction))
                    correction += offset
                    used.append(slot)
                    if len(used) == width:
                        break
                if not used:
                    break
                correction[used] = 0.
                next_params = np.clip(next_params + np.clip(correction, -1., 1.), -16., 16.)
                next_params = problem.refine(next_support, next_params, penalty, 6)
                error = problem.evaluate(next_support, next_params, penalty)
                if error @ error < score * .999999:
                    support, params = next_support, next_params
                    trust = max(.015, trust * .7)
                    accepted = True
                    break
            if not accepted:
                if trust < .12:
                    trust *= 4
                elif regrouped < 2:
                    regrouped += 1
                    regrouping = problem.regroup(support, params, penalty)
                    if regrouping is None:
                        break
                    support, params = regrouping
                    trust = .025
                else:
                    break
            conserved = problem.conserve(support, params)
            if conserved is not None:
                errors = problem.errors(support, conserved)
                quality = errors @ errors + np.max(errors) ** 2
                if quality < best_score:
                    best, best_score = (support.copy(), conserved), quality
                if np.max(errors) < .72:
                    return support, conserved
        params = problem.refine(support, params, 60., 14)
        conserved = problem.conserve(support, params)
        if conserved is not None:
            conserved = problem.refine_conserved(support, conserved, 15)
            errors = problem.errors(support, conserved)
            quality = errors @ errors + np.max(errors) ** 2
            if quality < best_score:
                best, best_score = (support.copy(), conserved), quality
    if best is None:
        # A feasible rule can always be obtained by reducing the uniform measure
        # to at most eight tracks while retaining its seven specified integrals.
        return _conservative_support(problem, support, params)
    support, params = best
    previous = problem.errors(support, params)
    problem.importance = np.clip(previous / max(.5, np.median(previous)), .65, 2.1)
    improved = problem.refine_conserved(support, params, 20)
    errors = problem.errors(support, improved)
    if errors @ errors + np.max(errors) ** 2 < best_score:
        params = improved
    return support, params


def _conservative_support(problem, support, params):
    from scipy.optimize import linprog

    equalities = np.vstack((np.ones(len(problem.tracks)), problem.integral.T))
    target = np.r_[1., np.zeros(problem.rank)]
    solution = linprog(np.zeros(len(problem.tracks)), A_eq=equalities, b_eq=target,
                       method="highs-ds").x
    keep = np.flatnonzero(solution > 0)
    support = support.copy()
    params = params.copy()
    probability = np.full(24, 1e-12)
    for slot, track in enumerate(keep):
        support[slot] = (track, (track + 1) % len(solution))
        params[slot] = -32.
        probability[slot] = solution[track]
    params[24:48] = np.log(probability)
    return support, params
