python3 - <<'PY'
from pathlib import Path
p=Path('cluster.py')
s=p.read_text()
s=s.replace('''        objective = _archive_metric(frames, self.selection, base, bias)
        ids, weights = _select_panel(objective, groups, base, k)
        masses = groups.T @ base''','''        frames = frames - frames[0]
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
                best_loss, ids, weights = error, candidate, fitted''')
start=s.index('def _archive_metric')
end=s.index('    metric = (activity_response',start)
s=s[:start]+'''def _protocol_response(profiles, activity, bias):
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
'''+s[end:]
s=s.replace('''    frames = frames - frames[0]
    varying = np.any(contacts != contacts[0], axis=0)
    contacts = contacts[:, varying]
''','')
s=s.replace('''        contact_mean = weights @ contacts
        contact_variance = max(np.sum(contact_mean * (1 - contact_mean)), 1e-300)''','''        contact_variance = _contact_variance(weights, contacts)''')
s=s.replace('''    return (metric + metric.T) * .5''','''    metric = (metric + metric.T) * .5
    # Stabilize repeated downdates for near-duplicate frames.
    metric.flat[::count + 1] += max(1., np.max(np.diag(metric))) * 1e-9
    return metric, profiles, activity''')
s=s.replace('def _select_panel(metric, groups, base, k):','def _select_panel(metric, groups, base, k, rng):')
s=s.replace('''    # A small ridge stabilizes repeated downdates for near-duplicate frames.
    ridge = max(1., np.max(np.diag(metric))) * 1e-9
    metric.flat[::count + 1] += ridge
''','')
s=s.replace('''            remove = np.argmin(np.where(removable, cost, np.inf))''','''            if rng is not None:
                cost *= rng.uniform(.5, 1.5, size=len(ids))
            remove = np.argmin(np.where(removable, cost, np.inf))''')
p.write_text(s)
PY
cat >> cluster.py <<'PY'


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
                          options={'ftol': 1e-10, 'maxiter': 55})
        updated = result.x / (groups @ (groups.T @ result.x)) * group_mass
        return evaluate(updated), updated

    return evaluate, fit
PY
OPENBLAS_NUM_THREADS=1 python3 smoke.py
