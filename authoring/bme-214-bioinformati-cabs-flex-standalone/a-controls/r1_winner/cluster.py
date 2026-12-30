import numpy as np
from trajectory import Trajectory

class Clustering:
    def __init__(self, trajectory, selection):
        """Cluster an aligned trajectory with a frame-by-contact selection matrix."""
        super().__init__()
        self.trajectory = trajectory
        self.selection = selection
        self.distance_matrix = None

    def representatives(self, k, base, bias):
        medoid_ndx, weights = self.reduce(k, base, bias)
        medoid_ndx = np.asarray(medoid_ndx)
        weights = np.asarray(weights, dtype=float)
        if medoid_ndx.shape != (k,) or medoid_ndx.dtype.kind not in 'iu':
            raise ValueError("expected k integer indices")
        if weights.shape != (k,):
            raise ValueError("expected k populations")
        model_length = len(self.trajectory.template)
        models = self.trajectory.coordinates.reshape(-1, model_length, 3)
        medoids = Trajectory(
            self.trajectory.template,
            np.array([models[medoid_ndx, :, :]]),
            [self.trajectory.headers[i] for i in medoid_ndx],
        )
        return medoids, weights

    # EDIT BELOW
    def reduce(self, k, base, bias):
        """Select observed frames and preserve each replica's initial mass."""
        coords = self.trajectory.coordinates
        replicas, length, sites, _ = coords.shape
        frames = coords.reshape(-1, sites, 3)
        groups = np.repeat(np.eye(replicas), length, axis=0)
        frames = frames - frames[0]
        contacts = self.selection[:, np.any(self.selection != self.selection[0], axis=0)]
        objective, profiles, activity = _archive_metric(frames, contacts, base, bias)
        masses = groups.T @ base
        target = _profile_targets(frames, contacts, profiles, activity)

        rng = np.random.default_rng(0)
        panels = []
        for attempt in range(4):
            ids, weights = _select_panel(objective, groups, base, k,
                                         rng if attempt else None)
            loss, fit = _population_objective(frames[ids], contacts[ids], bias[:, ids],
                                              groups[ids], masses, target)
            panels.append((loss(weights), ids, weights, fit))
        panels.sort(key=lambda panel: panel[0])
        best_loss, ids, weights, _ = panels[0]
        for _, candidate, initial, fit in panels[:2]:
            error, fitted = fit(initial)
            if error < best_loss:
                best_loss, ids, weights = error, candidate, fitted
        replica_ids = ids // length
        weights = np.maximum(weights, 1e-15 * masses[replica_ids])
        weights *= (masses / np.bincount(
            replica_ids, weights=weights, minlength=replicas
        ))[replica_ids]
        return ids, weights


def _protocol_response(profiles, activity, bias):
    """Return stage routes and derivatives of the serial recovery constraints."""
    affinity = np.tile(bias, (2, 1))
    free = 1 / (1 + np.exp(activity[:, None]) * affinity)
    stages, count = free.shape
    routes = np.empty_like(profiles)
    remaining = np.ones(count)
    derivatives = np.zeros((stages + 1, count, stages))
    for stage in range(stages):
        recovery = .35 if stage < len(bias) else .48
        routes[stage] = remaining * (1 - free[stage]) / recovery
        remaining *= free[stage] / (1 - recovery)
        derivatives[stage, :, :stage] = (free[:stage] - 1).T
        derivatives[stage, :, stage] = free[stage]
    routes[-1] = remaining
    derivatives[-1] = (free - 1).T
    derivatives *= profiles[:, :, None]
    # Vary the activities so each collection retains its specified mass.
    activity_response = np.linalg.solve(-derivatives.sum(axis=1)[:-1], routes[:-1])
    return routes, derivatives, activity_response


def _contact_variance(weights, contacts):
    frequency = weights @ contacts
    complement = (weights.sum(axis=-1)[..., None] - frequency).clip(0)
    return np.maximum((frequency * complement).sum(axis=-1), 1e-30)


def _archive_metric(frames, contacts, base, bias):
    from pipeline import fractions

    profiles, activity = fractions(base, bias)
    routes, derivatives, activity_response = _protocol_response(profiles, activity, bias)
    stages, count = len(activity), len(base)
    # Scale each error family by its acceptance limit and average over stages.
    metric = (activity_response.T @ activity_response) / (stages * .0134**2)

    contact_gram = contacts @ contacts.T
    for stage, (weights, route, derivative) in enumerate(zip(profiles, routes, derivatives)):
        center = np.einsum('f,fij->ij', weights, frames)
        displacement = frames - center
        distance = np.linalg.norm(displacement, axis=-1)
        variance = max(weights @ np.sum(distance**2, axis=1), 1e-150)
        contact_variance = _contact_variance(weights, contacts)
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
    metric = (metric + metric.T) * .5
    # Stabilize repeated downdates for near-duplicate frames.
    metric.flat[::count + 1] += max(1., np.max(np.diag(metric))) * 1e-9
    return metric, profiles, activity


def _panel_system(metric, groups, target, masses):
    """Build the equality-constrained least-squares system on a support."""
    count, replicas = groups.shape
    system = np.zeros((count + replicas, count + replicas))
    system[:count, :count] = metric
    system[:count, count:] = groups
    system[count:, :count] = groups.T
    inverse = np.linalg.inv(system)
    return inverse, inverse @ np.concatenate((target, masses))


def _select_panel(metric, groups, base, k, rng):
    count, replicas = groups.shape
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
            if rng is not None:
                cost *= rng.uniform(.5, 1.5, size=len(ids))
            remove = np.argmin(np.where(removable, cost, np.inf))
            keep = np.arange(len(ids)) != remove
            direction = inverse[remove, keep] / diagonal[remove]
            population = population[keep] - population[remove] * direction
            inverse = inverse[np.ix_(keep, keep)] - np.outer(
                inverse[keep, remove], direction)
            ids = ids[keep]

    return _improve_panel(metric, groups, target, masses, ids, population)


def _improve_panel(metric, groups, target, masses, ids, population):
    count = len(groups)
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
        # Score every one-frame exchange after refitting the populations.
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


def _profile_targets(frames, contacts, profiles, activity):
    # The profile calculation uses the same coordinate origin for both
    # ensembles so that the mean differences are small and well resolved.
    trajectory = Trajectory(None, frames[None], [])
    means, excursions, covariance = trajectory.profiles(profiles)
    variance = np.maximum(np.trace(covariance, axis1=1, axis2=2), 1e-150)
    scales = np.array([1 / (.0715**2 * variance),
                       1 / (.0537**2 * variance),
                       1 / (.0871 * variance)**2,
                       1 / (.1684**2 * _contact_variance(profiles, contacts))])
    return means, excursions, covariance, profiles @ contacts, activity, scales


def _population_objective(frames, contacts, bias, groups, masses, target):
    from pipeline import fractions
    from scipy.optimize import minimize

    mean, excursion, covariance, contact, activity, scales = target
    group_mass = groups @ masses
    flat_frames = frames.reshape(len(frames), -1)
    # A centered contact Gram matrix gives both squared errors and gradients
    # without rebuilding every contact profile at each solver iteration.
    contact_residuals = contacts[None, :, :] - contact[:, None, :]
    contact_grams = contact_residuals @ contact_residuals.transpose(0, 2, 1)

    def evaluate(population, gradient=False):
        profiles, log_activity = fractions(population, bias)
        means = (profiles @ flat_frames).reshape(mean.shape)
        profile_gradient = np.empty_like(profiles)
        loss = 0.
        for stage, weights in enumerate(profiles):
            displacement = frames - means[stage]
            distance = np.linalg.norm(displacement, axis=2)
            weighted = displacement * np.sqrt(weights)[:, None, None]
            weighted = weighted.transpose(1, 0, 2).reshape(frames.shape[1], -1)
            dm = means[stage] - mean[stage]
            da = weights @ distance - excursion[stage]
            dc = weighted @ weighted.T - covariance[stage]
            contact_step = contact_grams[stage] @ weights
            sm, sa, sc, sh = scales[:, stage]
            loss += (sm * np.sum(dm**2) + sa * (da @ da) +
                     sc * np.sum(dc**2) + sh * (weights @ contact_step))
            if gradient:
                directions = np.divide(displacement, distance[..., None],
                                       out=np.zeros_like(displacement),
                                       where=distance[..., None] > 0)
                mean_direction = np.einsum('f,fij->ij', weights, directions)
                center_gradient = sm * dm - sa * da[:, None] * mean_direction
                profile_gradient[stage] = 2 * (
                    displacement.reshape(len(frames), -1) @ center_gradient.ravel() +
                    sa * (distance @ da) + sh * contact_step +
                    sc * np.sum((dc @ displacement) * displacement, axis=(1, 2)))
        delta = log_activity - activity
        activity_scale = 1 / (.0134**2 * len(activity))
        loss = loss / len(profiles) + activity_scale * (delta @ delta)
        if not gradient:
            return loss
        routes, derivatives, response = _protocol_response(profiles, log_activity, bias)
        profile_gradient -= (profiles * profile_gradient).sum(axis=1, keepdims=True)
        profile_gradient /= len(profiles)
        derivative = (routes * profile_gradient).sum(axis=0) + (
            2 * activity_scale * delta +
            np.einsum('sf,sfl->l', profile_gradient, derivatives)) @ response
        derivative -= derivative @ (population / population.sum())
        return loss, derivative / population.sum()

    def fit(initial):
        def objective(x):
            loss, gradient = evaluate(group_mass * x, gradient=True)
            return loss, group_mass * gradient

        result = minimize(objective, initial / group_mass, jac=True, method='SLSQP',
                          bounds=[(1e-14, 1.)] * len(initial),
                          constraints={'type': 'eq', 'fun': lambda x: groups.T @ x - 1,
                                       'jac': lambda x: groups.T},
                          options={'ftol': 1e-8, 'maxiter': 32})
        updated = result.x / (groups @ (groups.T @ result.x)) * group_mass
        return evaluate(updated), updated

    return evaluate, fit
