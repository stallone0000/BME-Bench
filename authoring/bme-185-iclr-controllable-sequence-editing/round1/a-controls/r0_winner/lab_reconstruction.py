"""Causal replay and retrospective inference for the laboratory panel."""

import numpy as np
import torch
from scipy.linalg import solve_triangular
from scipy.optimize import minimize
from numba import njit, prange, set_num_threads


_DATE_KEYS = ("year", "month", "day", "time")
_LABS = 8
_EDITED = 3
_WINDOW = 6


class Trajectory:
    def __init__(self, model, batch):
        self.model = model
        self.calendar = torch.from_numpy(batch["calendar"])
        self.condition = torch.from_numpy(batch["condition"])
        history = torch.from_numpy(batch["history"])
        missing = history.isnan()
        future = history.new_zeros((len(history), self.condition.shape[1], _LABS))
        self.initial = torch.cat((history.masked_fill(missing, 0.0), future), dim=1)
        self.missing = torch.cat((missing, future.bool()), dim=1)

    def _panel(self, time, window, repeat=1):
        positions = self.calendar[:, time:time + _WINDOW + 1]
        missing = self.missing[:, time:time + _WINDOW]
        condition = self.condition[:, time]
        if repeat != 1:
            positions = positions.repeat(repeat, 1, 1)
            missing = missing.repeat(repeat, 1, 1)
            condition = condition.repeat(repeat, 1)
        dates = {key: positions[:, :-1, i] for i, key in enumerate(_DATE_KEYS)}
        destination = {key: positions[:, -1:, i] for i, key in enumerate(_DATE_KEYS)}
        no_override = window.new_full((len(window), _LABS), float("nan"))
        panel, _ = self.model.inference_edit(
            no_override, window, missing, dates, destination, condition, True,
            device=window.device,
        )
        return panel

    @torch.no_grad()
    def run(self, edits, linearize=False):
        n, visits, _ = edits.shape
        trajectory = self.initial.clone()
        multiplier = torch.from_numpy(edits).exp()
        if linearize:
            gradient = np.zeros((n, visits, _LABS, visits * _EDITED))
            identity = np.eye(_EDITED)
            # Perturb the already generated rows in log space to differentiate
            # the current prediction, then propagate those local derivatives.
            step = 1.0e-5
        for time in range(visits):
            window = trajectory[:, time:time + _WINDOW]
            panel = self._panel(time, window)
            if linearize:
                count = min(_WINDOW, time)
                if count:
                    dimensions = count * _LABS
                    columns = torch.arange(dimensions)
                    inputs = window.repeat(dimensions, 1, 1).reshape(
                        dimensions, n, _WINDOW * _LABS
                    )
                    inputs[columns, :, (_WINDOW - count) * _LABS + columns] *= np.exp(step)
                    shifted = self._panel(
                        time, inputs.reshape(dimensions * n, _WINDOW, _LABS), dimensions
                    )
                    local = (shifted.reshape(dimensions, n, _LABS) / panel).log().numpy()
                    local = local.transpose(1, 2, 0) / step
                    past = gradient[:, time - count:time].reshape(n, dimensions, -1)
                    gradient[:, time, :, :time * _EDITED] = local @ past[:, :, :time * _EDITED]
                gradient[:, time, :_EDITED, time * _EDITED:(time + 1) * _EDITED] = identity
            panel[:, :_EDITED] *= multiplier[:, time]
            trajectory[:, time + _WINDOW] = panel
        result = trajectory[:, _WINDOW:].numpy()
        return (result, gradient) if linearize else result


def simulate(model, batch, edits):
    return Trajectory(model, batch).run(edits)


def linearized_readings(trajectory, edits, batch):
    panels, panel_gradient = trajectory.run(edits, linearize=True)
    patients = np.arange(len(edits))[:, None]
    channels = batch["channel"]
    concentrations = batch["mix"] * panels.transpose(0, 2, 1)[patients, channels]
    pooled = concentrations.sum(axis=-1)
    weights = concentrations / pooled[:, :, None]
    gradient = panel_gradient.transpose(0, 2, 1, 3)[patients, channels]
    jacobian = np.einsum("nmt,nmtd->nmd", weights, gradient)
    return np.log(pooled), jacobian


def marginal_system(prediction, jacobian, center, batch):
    """Integrate the Gaussian edits out of each local observation model."""
    factor = batch["factor"]
    sigma = batch["sigma"]
    bias = batch["bias"]
    residual = batch["log_reading"] - prediction + np.einsum(
        "nmd,nd->nm", jacobian, center.reshape(len(center), -1)
    )
    design = (jacobian @ factor) / sigma[:, :, None]
    whitened_bias = bias / sigma[:, :, None]
    whitened_residual = residual / sigma
    covariance = design @ design.transpose(0, 2, 1)
    diagonal = np.arange(covariance.shape[1])
    covariance[:, diagonal, diagonal] += 1.0
    square_root = np.linalg.cholesky(covariance)
    rhs = np.concatenate((whitened_residual[:, :, None], whitened_bias, design), axis=2)
    whitened = np.empty_like(rhs)
    for patient in range(len(rhs)):
        whitened[patient] = solve_triangular(
            square_root[patient], rhs[patient], lower=True, check_finite=False
        )
    observation = whitened[:, :, 0]
    response = whitened[:, :, 1:1 + bias.shape[2]]
    edit_gain = factor @ whitened[:, :, 1 + bias.shape[2]:].transpose(0, 2, 1)
    interactions = response.transpose(0, 2, 1) @ response
    field = np.einsum("nmk,nm->nk", response, observation)
    return interactions, field, edit_gain, observation, response, design


@njit
def _exact_spin_mean(coupling, field, draws):
    """Enumerate small systems in Gray code order."""
    size = len(field)
    signs = np.ones(size)
    local = field - coupling @ signs
    score = np.dot(signs, field + local) * 0.5
    best = score
    total = 0.0
    means = np.zeros(size)
    log_mass = np.empty((1 << size) if len(draws) else 0)
    for entry in range(1 << size):
        if entry:
            changing = entry
            index = 0
            while changing & 1 == 0:
                changing >>= 1
                index += 1
            flip = -2.0 * signs[index]
            score += flip * local[index]
            signs[index] = -signs[index]
            local -= flip * coupling[index]
        if len(draws):
            log_mass[entry] = score
        if score > best:
            ratio = np.exp(best - score)
            means *= ratio
            total *= ratio
            best = score
        weight = np.exp(score - best)
        total += weight
        means += weight * signs
    if len(draws):
        cumulative = np.cumsum(np.exp(log_mass - best))
        for row in range(len(draws)):
            entry = np.searchsorted(cumulative, np.random.random() * cumulative[-1])
            gray = entry ^ (entry >> 1)
            for j in range(size):
                draws[row, j] = -1 if gray & (1 << j) else 1
    return means / total


@njit(inline="always")
def _flip(signs, local, coupling, index):
    difference = -2.0 * signs[index]
    signs[index] = -signs[index]
    for j in range(len(signs)):
        local[j] -= difference * coupling[index, j]


@njit
def _tempered_spin_mean(coupling, field, reference, sweeps, draws):
    """Parallel tempering with single-site and correlated pair updates."""
    size = len(field)
    strength = np.sqrt(np.sum(coupling * coupling) / size)
    hottest = 1.0 / max(5.0, 4.0 * strength)
    replicas = min(24, max(8, int(np.ceil(-np.log(hottest) / 0.36)) + 1))
    beta = np.exp(np.linspace(0.0, np.log(hottest), replicas))
    states = np.empty((replicas, size))
    local = np.empty_like(states)
    scores = np.empty(replicas)
    order = np.arange(replicas)
    neighbors = np.empty((size, min(size - 1, 4)), dtype=np.int64)
    for i in range(size):
        ranked = np.argsort(-np.abs(coupling[i]))
        n = 0
        for j in ranked:
            if j != i:
                neighbors[i, n] = j
                n += 1
                if n == neighbors.shape[1]:
                    break
    for r in range(replicas):
        for j in range(size):
            states[r, j] = 1.0 if np.random.random() * 2 - 1 < reference[j] else -1.0
        local[r] = field - coupling @ states[r]
        scores[r] = 0.5 * np.dot(states[r], field + local[r])

    means = np.zeros(size)
    samples = 0
    for sweep in range(sweeps):
        offset = np.random.randint(size)
        for r in range(replicas):
            row = order[r]
            signs = states[row]
            fields = local[row]
            inverse_temperature = beta[r]
            score = scores[row]
            for k in range(size):
                i = (k + offset) % size
                delta = -2.0 * signs[i] * fields[i]
                odds = np.exp(-abs(inverse_temperature * delta))
                threshold = odds / (1.0 + odds)
                probability = 1.0 - threshold if delta > 0.0 else threshold
                if np.random.random() < probability:
                    _flip(signs, fields, coupling, i)
                    score += delta
                if k % 2 == 0:
                    j = neighbors[i, np.random.randint(neighbors.shape[1])]
                    delta = -2.0 * (signs[i] * fields[i] + signs[j] * fields[j])
                    delta -= 4.0 * signs[i] * signs[j] * coupling[i, j]
                    if delta >= 0.0 or np.random.random() < np.exp(inverse_temperature * delta):
                        _flip(signs, fields, coupling, i)
                        _flip(signs, fields, coupling, j)
                        score += delta
            scores[row] = score

        for r in range(sweep % 2, replicas - 1, 2):
            cold, hot = order[r], order[r + 1]
            delta = (beta[r] - beta[r + 1]) * (scores[hot] - scores[cold])
            if delta >= 0.0 or np.random.random() < np.exp(delta):
                order[r], order[r + 1] = hot, cold

        if sweep >= sweeps // 3:
            cold = order[0]
            # Spread the saved draws evenly over the same cold chain used
            # for the Rao-Blackwell estimate.
            index = samples * len(draws) // (sweeps - sweeps // 3)
            if index < len(draws):
                draws[index] = states[cold]
            cold_field = local[cold]
            means += np.tanh(cold_field)
            samples += 1
    return means / samples


@njit(parallel=True)
def _calibration_means(interactions, fields, reference, sweeps, draw_count):
    result = np.zeros_like(fields)
    draws = np.zeros((len(fields), draw_count, fields.shape[1]))
    for patient in prange(len(fields)):
        np.random.seed(5917 + patient)
        field = fields[patient].copy()
        gram = interactions[patient]
        support = np.diag(gram) > 0.0
        coupling = gram.copy()
        for i in range(len(field)):
            coupling[i, i] = 0.0
        # Eliminate spins whose conditional mean is effectively fixed
        # for every configuration of the other sources.
        for _ in range(len(field)):
            changed = False
            for i in range(len(field)):
                if support[i]:
                    bound = 0.0
                    for j in range(len(field)):
                        if support[j]:
                            bound += abs(coupling[i, j])
                    if abs(field[i]) - bound > 17.0:
                        value = np.sign(field[i])
                        result[patient, i] = value
                        draws[patient, :, i] = value
                        support[i] = False
                        field -= coupling[i] * value
                        changed = True
            if not changed:
                break
        indices = np.flatnonzero(support)
        reduced_field = field[indices]
        reduced_coupling = np.empty((len(indices), len(indices)))
        for i in range(len(indices)):
            reduced_coupling[i] = coupling[indices[i], indices]
        reduced_draws = np.empty((draw_count, len(indices)))
        if len(indices) <= 16:
            estimate = _exact_spin_mean(reduced_coupling, reduced_field, reduced_draws)
        else:
            estimate = _tempered_spin_mean(
                reduced_coupling, reduced_field, reference[patient, indices], sweeps, reduced_draws
            )
        for i in range(len(indices)):
            result[patient, indices[i]] = estimate[i]
            draws[patient, :, indices[i]] = reduced_draws[:, i]
    return result, draws


def _edit_mean(system, states, center):
    _, _, gain, observation, response, _ = system
    residual = observation - np.einsum("nmk,nk->nm", response, states)
    return np.einsum("ndm,nm->nd", gain, residual).reshape(center.shape)


def _nonlinear_update(model, batch, expansion, prediction, jacobian, system, states, draws):
    """Correct the linearized posterior moments using the exact pooled likelihood."""
    n, repetitions, _ = draws.shape
    _, _, gain, observation, response, design = system
    square_root = np.linalg.cholesky(
        np.eye(design.shape[-1])[None] + design.transpose(0, 2, 1) @ design
    )
    flattened = expansion.reshape(n, -1)
    edits = np.zeros_like(flattened)
    updated_states = states.copy()
    rng = np.random.default_rng(27317)
    for start in range(0, n, 8):
        patients = slice(start, min(start + 8, n))
        count = patients.stop - start
        local_draws = draws[patients]
        residual = observation[patients, None, :] - local_draws @ response[patients].transpose(0, 2, 1)
        conditional_mean = residual @ gain[patients].transpose(0, 2, 1)
        # Each sign vector shares an antithetic pair of Gaussian edit draws.
        noise = rng.standard_normal(conditional_mean.shape)
        for offset, patient in enumerate(range(patients.start, patients.stop)):
            normal = solve_triangular(
                square_root[patient].T, noise[offset].T, lower=False, check_finite=False
            )
            noise[offset] = (batch["factor"][patient] @ normal).T
        sampled_edits = np.concatenate((conditional_mean + noise, conditional_mean - noise), axis=1)
        sampled_batch = {
            key: np.repeat(batch[key][patients], 2 * repetitions, axis=0)
            for key in ("history", "calendar", "condition")
        }
        panels = simulate(model, sampled_batch, sampled_edits.reshape(-1, expansion.shape[1], _EDITED))
        panels = panels.reshape(count, 2 * repetitions, expansion.shape[1], _LABS)
        selected = panels.transpose(0, 3, 1, 2)[
            np.arange(count)[:, None], batch["channel"][patients]
        ]
        pooled = np.einsum("nmrt,nmt->nrm", selected, batch["mix"][patients])
        valid = np.all(np.isfinite(pooled) & (pooled > 0.0), axis=2)
        exact = np.log(np.where(valid[:, :, None], pooled, 1.0))
        linear = prediction[patients, None] + (sampled_edits - flattened[patients, None]) @ (
            jacobian[patients].transpose(0, 2, 1)
        )
        offset = local_draws @ batch["bias"][patients].transpose(0, 2, 1)
        offset = np.concatenate((offset, offset), axis=1)
        sigma = batch["sigma"][patients, None]
        error = (batch["log_reading"][patients, None] - offset - linear) / sigma
        departure = (exact - linear) / sigma
        log_weight = np.einsum("nrm,nrm->nr", departure, error - 0.5 * departure)

        # Use the linear model's known moments as control variates. Revert
        # toward those moments if a few draws dominate the reweighting.
        log_weight = np.where(valid & np.isfinite(log_weight), log_weight, -np.inf)
        log_weight[~np.isfinite(log_weight).any(axis=1)] = 0.0
        weights = np.exp(log_weight - log_weight.max(axis=1, keepdims=True))
        weights /= weights.sum(axis=1, keepdims=True)
        effective = 1.0 / np.sum(weights ** 2, axis=1, keepdims=True)
        influence = np.minimum(1.0, effective / 40.0)
        paired_weights = weights[:, :repetitions] + weights[:, repetitions:]
        shift = paired_weights - 1.0 / repetitions
        edit_shift = np.einsum("nr,nrd->nd", shift, conditional_mean)
        edit_shift += np.einsum(
            "nr,nrd->nd", weights[:, :repetitions] - weights[:, repetitions:], noise
        )
        edits[patients] = influence * edit_shift
        updated_states[patients] += influence * np.einsum("nr,nrk->nk", shift, local_draws)
    return edits.reshape(expansion.shape), updated_states


def _enforce_panel_limits(model, trajectory, batch, edits):
    """Project estimates onto the panel limits if either replay exceeds them."""
    keep = batch["keep"]
    original = trajectory.run(edits)
    alternate = trajectory.run(edits * keep)
    panels = np.stack((original, alternate), axis=1)
    valid = np.all((panels >= 0.20) & (panels <= 4.0), axis=(1, 2, 3))
    for patient in np.flatnonzero(~valid):
        patient_batch = {
            key: batch[key][patient:patient + 1] for key in ("calendar", "history", "condition")
        }
        simulator = Trajectory(model, patient_batch)
        target = edits[patient].flatten()
        retained = keep[patient:patient + 1]
        last_x = None
        last_constraints = None
        last_jacobian = None

        def check(x):
            nonlocal last_x, last_constraints, last_jacobian
            if not np.array_equal(x, last_x):
                visit_edits = x.reshape(1, -1, _EDITED)
                full, full_jacobian = simulator.run(visit_edits, linearize=True)
                masked, masked_jacobian = simulator.run(visit_edits * retained, linearize=True)
                values = np.concatenate((full.ravel(), masked.ravel()))
                log_jacobian = np.concatenate((
                    full_jacobian.reshape(-1, len(x)),
                    masked_jacobian.reshape(-1, len(x)) * retained.ravel(),
                ))
                derivative = values[:, None] * log_jacobian
                last_x = x.copy()
                last_constraints = np.concatenate((values - 0.20000001, 3.99999999 - values))
                last_jacobian = np.concatenate((derivative, -derivative))
            return last_constraints, last_jacobian

        def objective(x):
            change = x - target
            return np.dot(change, change) * 0.5, change

        solution = minimize(
            objective, target, jac=True, method="SLSQP",
            bounds=[(-0.55, 0.55)] * len(target),
            constraints={"type": "ineq", "fun": lambda x: check(x)[0], "jac": lambda x: check(x)[1]},
            options={"ftol": 1e-11, "maxiter": 60},
        )
        if np.all(np.isfinite(solution.x)) and np.min(check(solution.x)[0]) >= -1e-9:
            edits[patient] = solution.x.reshape(-1, _EDITED)
            continue

        # A feasible zero-edit replay provides a fallback if the nonlinear
        # optimizer leaves the feasible region.
        def feasible(scale):
            candidate = (scale * target).reshape(1, -1, _EDITED)
            full = simulator.run(candidate)
            masked = simulator.run(candidate * retained)
            panels = np.stack((full, masked))
            return np.all((panels >= 0.20) & (panels <= 4.0))

        if feasible(0.0):
            lower, upper = 0.0, 1.0
            for _ in range(24):
                middle = (lower + upper) * 0.5
                if feasible(middle):
                    lower = middle
                else:
                    upper = middle
            edits[patient] *= lower
    return edits


def reconstruct(model, batch):
    set_num_threads(2)
    trajectory = Trajectory(model, batch)
    center = np.zeros(batch["condition"].shape[:2] + (_EDITED,), dtype=np.float64)
    reference = np.zeros((len(center), batch["bias"].shape[-1]), dtype=np.float64)
    prediction, jacobian = linearized_readings(trajectory, center, batch)
    system = marginal_system(prediction, jacobian, center, batch)
    states, _ = _calibration_means(system[0], system[1], reference, 600, 0)
    center = np.clip(_edit_mean(system, states, center), -0.55, 0.55)

    prediction, jacobian = linearized_readings(trajectory, center, batch)
    system = marginal_system(prediction, jacobian, center, batch)
    states, draws = _calibration_means(system[0], system[1], states, 5000, 128)
    edits = _edit_mean(system, states, center)
    edit_shift, states = _nonlinear_update(
        model, batch, center, prediction, jacobian, system, states, draws
    )
    edits = np.clip(edits + edit_shift, -0.55, 0.55)
    return _enforce_panel_limits(model, trajectory, batch, edits), np.clip(states, -1.0, 1.0)
