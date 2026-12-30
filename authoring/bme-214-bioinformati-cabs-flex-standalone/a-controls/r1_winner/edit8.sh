python3 - <<'PY'
from pathlib import Path
p = Path('trajectory.py')
s = p.read_text()
p.write_text(s.replace('        raise NotImplementedError', '''        frames = self.coordinates.reshape(-1, self.coordinates.shape[-2], 3)
        probabilities = np.asarray(probabilities, dtype=float)
        shape = (len(probabilities), frames.shape[1])
        # Work relative to one frame to keep small excursions accurate.
        offsets = frames - frames[0]
        centers = (probabilities @ offsets.reshape(len(frames), -1)).reshape(*shape, 3)
        means = centers + frames[0]
        excursions = np.empty(shape)
        correlations = np.empty((*shape, shape[1]))
        for row, (weights, center) in enumerate(zip(probabilities, centers)):
            displacement = offsets - center
            excursions[row] = weights @ np.linalg.norm(displacement, axis=-1)
            weighted = displacement * np.sqrt(weights)[:, None, None]
            flattened = weighted.transpose(1, 0, 2).reshape(shape[1], -1)
            correlations[row] = flattened @ flattened.T
        return means, excursions, correlations'''))
PY
python3 - <<'PY'
from pathlib import Path
p = Path('cluster.py')
s = p.read_text()
p.write_text(s[:s.index('    def reduce')])
PY
cat >> cluster.py <<'PY'
    def reduce(self, k, base, bias):
        """Select observed frames and preserve each replica's initial mass."""
        coords = self.trajectory.coordinates
        replicas, length, sites, _ = coords.shape
        frames = coords.reshape(-1, sites, 3)
        groups = np.repeat(np.eye(replicas), length, axis=0)
        objective = _archive_metric(frames, self.selection, base, bias)
        ids, weights = _select_panel(objective, groups, base, k)
        masses = groups.T @ base
        replica_ids = ids // length
        weights = np.maximum(weights, 1e-15 * masses[replica_ids])
        weights *= (masses / np.bincount(
            replica_ids, weights=weights, minlength=replicas
        ))[replica_ids]
        return ids, weights


def _archive_metric(frames, contacts, base, bias):
    from pipeline import fractions

    profiles, activity = fractions(base, bias)
    affinity = np.tile(bias, (2, 1))
    free = 1 / (1 + np.exp(activity[:, None]) * affinity)
    stages, count = free.shape
    routes = profiles / base
    # At fixed activities, earlier steps affect every later distribution
    # through the mass that escapes collection.
    log_derivative = np.zeros((stages + 1, count, stages))
    for stage in range(stages):
        log_derivative[stage, :, :stage] = (free[:stage] - 1).T
        log_derivative[stage, :, stage] = free[stage]
    log_derivative[-1] = (free - 1).T
    derivatives = profiles[:, :, None] * log_derivative
    # Differentiate the recovery constraints to account for the change in
    # activities when initial populations change.
    activity_response = np.linalg.solve(-derivatives.sum(axis=1)[:-1], routes[:-1])
    metric = (activity_response.T @ activity_response) / (stages * .0134**2)

    frames = frames - frames[0]
    varying = np.any(contacts != contacts[0], axis=0)
    contacts = contacts[:, varying]
    contact_gram = contacts @ contacts.T
    for stage, (weights, route, derivative) in enumerate(zip(profiles, routes, derivatives)):
        center = np.einsum('f,fij->ij', weights, frames)
        displacement = frames - center
        distance = np.linalg.norm(displacement, axis=-1)
        variance = max(weights @ np.sum(distance**2, axis=1), 1e-300)
        contact_mean = weights @ contacts
        contact_variance = max(np.sum(contact_mean * (1 - contact_mean)), 1e-300)
        # Each row describes the response of one frame's normalized stage
        # population to a change in the archive's initial populations.
        response = activity_response.T @ derivative.T
        response -= (response.sum(axis=1) + route)[:, None] * weights

        position = displacement.reshape(count, -1)
        directions = np.divide(displacement, distance[..., None],
                               out=np.zeros_like(displacement), where=distance[..., None] > 0)
        mean_direction = np.einsum('f,fij->ij', weights, directions)
        excursion = distance - np.einsum('fij,ij->fi', displacement, mean_direction)
        linear = np.concatenate((position / (.0715 * np.sqrt(variance)),
                                 excursion / (.0537 * np.sqrt(variance))), axis=1)
        linear = route[:, None] * linear + response @ linear
        metric += (linear @ linear.T) / (stages + 1)

        # The Frobenius inner product of two per-frame covariance matrices
        # equals the sum of nine squared dot products along Cartesian axes.
        covariance_gram = np.zeros((count, count))
        axes = np.ascontiguousarray(displacement.transpose(2, 0, 1))
        for i in range(3):
            covariance_gram += (axes[i] @ axes[i].T)**2
            for j in range(i):
                cross = (axes[i] @ axes[j].T)**2
                covariance_gram += cross + cross.T
        gram = (covariance_gram / (.0871 * variance)**2 +
                contact_gram / (.1684**2 * contact_variance))
        # Apply the diagonal plus low-rank response without dense cubic
        # products. Center the feature Gram matrix under this stage's feed.
        average = gram @ weights
        gram -= average[:, None] + average[None, :] - weights @ average
        low_rank = activity_response.T
        cross = derivative.T @ gram
        mixed = low_rank @ (cross * route)
        metric += (gram * route[:, None] * route + mixed + mixed.T +
                   (low_rank @ (cross @ derivative)) @ low_rank.T) / (stages + 1)
    return (metric + metric.T) * .5


def _panel_system(metric, groups, target, masses):
    """Build the equality-constrained least-squares system on a support."""
    count, replicas = groups.shape
    system = np.zeros((count + replicas, count + replicas))
    system[:count, :count] = metric
    system[:count, count:] = groups
    system[count:, :count] = groups.T
    inverse = np.linalg.inv(system)
    return inverse, inverse @ np.concatenate((target, masses))


def _select_panel(metric, groups, base, k):
    count, replicas = groups.shape
    # A small ridge stabilizes repeated downdates for near-duplicate frames.
    ridge = max(1., np.max(np.diag(metric))) * 1e-9
    metric.flat[::count + 1] += ridge
    target = metric @ base
    masses = groups.T @ base
    replica_ids = np.argmax(groups, axis=1)
    ids = np.arange(count)
    population = base.copy()
    while len(ids) > k:
        inverse, solution = _panel_system(metric[np.ix_(ids, ids)], groups[ids],
                                          target[ids], masses)
        inverse = inverse[:len(ids), :len(ids)].copy()
        population = solution[:len(ids)].copy()
        # Refresh periodically so roundoff does not accumulate in the
        # inverse as the support shrinks.
        for _ in range(min(24, len(ids) - k)):
            diagonal = inverse.diagonal()
            removable = np.bincount(replica_ids[ids], minlength=replicas)[replica_ids[ids]] > 1
            cost = population * np.abs(population) / np.maximum(diagonal, 1e-300)
            remove = np.argmin(np.where(removable, cost, np.inf))
            keep = np.arange(len(ids)) != remove
            direction = inverse[remove, keep] / diagonal[remove]
            population = population[keep] - population[remove] * direction
            inverse = inverse[np.ix_(keep, keep)] - np.outer(
                inverse[keep, remove], direction)
            ids = ids[keep]

    return _improve_panel(metric, groups, target, masses, ids, population)


def _improve_panel(metric, groups, target, masses, ids, population):
    count, replicas = groups.shape
    size = len(ids)
    for _ in range(40):
        inverse, solution = _panel_system(metric[np.ix_(ids, ids)], groups[ids],
                                          target[ids], masses)
        population = solution[:size]
        outside = np.setdiff1d(np.arange(count), ids, assume_unique=True)
        cross = np.vstack((metric[np.ix_(ids, outside)], groups[outside].T))
        direction = inverse @ cross
        curvature = np.maximum(metric.diagonal()[outside] -
                               np.einsum('ij,ij->j', cross, direction), 1e-15)
        amounts = (target[outside] - solution @ cross) / curvature
        slopes = direction[:size]
        extended = population[:, None] - slopes * amounts
        diagonal = inverse.diagonal()[:size, None] + slopes**2 / curvature
        score = extended**2 / np.maximum(diagonal, 1e-300) - curvature * amounts**2
        panel_groups = groups[ids]
        removes_replica = (panel_groups @ (panel_groups.sum(axis=0) == 1)) > 0
        same_replica = (panel_groups @ groups[outside].T) > 0
        score[removes_replica[:, None] & ~same_replica] = np.inf
        # A negative population can be repaired by a swap even if the
        # unconstrained objective temporarily increases.
        if np.any(population < 0):
            score[population >= 0] = np.inf
        swapped = False
        for candidate in np.argsort(score, axis=None, kind='stable')[:80]:
            remove, add = divmod(candidate, len(outside))
            if not np.isfinite(score[remove, add]):
                break
            if score[remove, add] >= -1e-10 and np.all(population >= 0):
                break
            step = extended[remove, add] / diagonal[remove, add]
            addition = amounts[add] + step * slopes[remove, add] / curvature[add]
            updated = extended[:, add] - step * (
                inverse[:size, remove] + slopes[:, add] * slopes[remove, add] / curvature[add])
            updated[remove] = addition
            if np.min(updated) >= -1e-12 or (
                np.minimum(updated, 0).sum() > np.minimum(population, 0).sum() + 1e-12
            ):
                ids[remove] = outside[add]
                population = updated
                swapped = True
                break
        if not swapped:
            break
    if np.any(population <= 0):
        population = _positive_fit(metric[np.ix_(ids, ids)], groups[ids],
                                   target[ids], masses, population)
    return ids, population


def _positive_fit(metric, groups, target, masses, population):
    from scipy.optimize import minimize

    group_mass = groups @ masses
    start = np.maximum(population / group_mass, 1e-12)
    start /= groups @ (groups.T @ start)
    matrix = metric * group_mass[:, None] * group_mass
    linear = target * group_mass
    result = minimize(lambda x: (x @ matrix @ x / 2 - linear @ x, matrix @ x - linear),
                      start, jac=True, method='SLSQP', bounds=[(1e-14, 1.)] * len(start),
                      constraints={'type': 'eq', 'fun': lambda x: groups.T @ x - 1,
                                   'jac': lambda x: groups.T},
                      options={'ftol': 1e-11, 'maxiter': 150})
    return group_mass * (result.x if result.success else start)
PY
OPENBLAS_NUM_THREADS=1 python3 smoke.py
