"""Numerical inference for the visual-field acquisition model."""

import itertools

import numpy as np
from scipy.linalg import cho_factor, cho_solve, eigh
from scipy.sparse.linalg import LinearOperator, cg
from threadpoolctl import threadpool_limits

try:
    from numba import njit
except ImportError:
    def njit(function):
        return function


def profiles(data):
    grid_x, grid_y = np.meshgrid(np.arange(8) - 3.5, np.arange(8) - 3.5)
    centers = data['gaze'][:, None, :] + data['xy'][None, :, :]
    distance = ((centers[..., 0, None] - grid_x.ravel()) ** 2
                + (centers[..., 1, None] - grid_y.ravel()) ** 2)
    log_weights = distance / (-2 * data['sigma'][None, :, None] ** 2)
    weights = np.exp(log_weights - log_weights.max(axis=-1, keepdims=True))
    return weights / weights.sum(axis=-1, keepdims=True)


@njit
def adaptation(drive, strength, retain):
    amplitude = np.empty_like(drive)
    drive_gain = np.empty_like(drive)
    state_gain = np.empty_like(drive)
    transition_gain = np.empty_like(drive)
    for v in range(drive.shape[1]):
        state = 0.0
        for e in range(drive.shape[0]):
            value = drive[e, v]
            inverse = 1 / (1 + strength[v] * state)
            amplitude[e, v] = value * inverse
            drive_gain[e, v] = inverse
            state_gain[e, v] = -strength[v] * value * inverse * inverse
            transition_gain[e, v] = 0.0
            if e < len(retain):
                denominator = 0.64 + value * value
                transition_gain[e, v] = (1 - retain[e]) * 1.28 * value / denominator**2
                state = retain[e] * state + (1 - retain[e]) * value**2 / denominator
    return amplitude, (drive_gain, state_gain, transition_gain)


@njit
def adaptation_tangent(delta, drive_gain, state_gain, transition_gain, retain):
    result = np.empty_like(delta)
    state = np.zeros(delta.shape[1])
    for e in range(delta.shape[0]):
        for v in range(delta.shape[1]):
            result[e, v] = drive_gain[e, v] * delta[e, v] + state_gain[e, v] * state[v]
            if e < len(retain):
                state[v] = retain[e] * state[v] + transition_gain[e, v] * delta[e, v]
    return result


@njit
def adaptation_adjoint(delta, drive_gain, state_gain, transition_gain, retain):
    result = np.empty_like(delta)
    state = np.zeros(delta.shape[1])
    for e in range(delta.shape[0] - 1, -1, -1):
        for v in range(delta.shape[1]):
            result[e, v] = drive_gain[e, v] * delta[e, v] + transition_gain[e, v] * state[v]
            state[v] = (retain[e] * state[v] if e < len(retain) else 0.0) + state_gain[e, v] * delta[e, v]
    return result


def ar_filter(times, rho):
    if len(times) == 0:
        return np.empty(0), np.empty(0)
    correlation = rho ** np.diff(times)
    scale = 1 / np.sqrt(1 - correlation**2)
    return np.r_[1., scale], np.r_[0., -correlation * scale]


class Slab:
    def __init__(self, columns, good, times, z, noise, modes, rho):
        self.columns = columns
        self.rows = np.flatnonzero(good)
        self.variance_inverse = 1 / noise[columns]**2
        self.modes = modes[columns]
        self.diagonal, self.previous = ar_filter(times[self.rows], rho)
        self.z = self.whiten(z[self.rows])
        # An SVD also handles redundant or effectively constant nuisance columns.
        basis, singular, _ = np.linalg.svd(self.z, full_matrices=False)
        rank = np.count_nonzero(singular > singular.max(initial=0) * 1e-10)
        self.basis = basis[:, :rank].copy()
        self.z_inverse = np.linalg.pinv(self.z, rcond=1e-10)
        self.temporal = np.zeros((len(times), len(times)))
        if len(self.rows):
            temporal = self.apply_time(np.eye(len(self.rows)))
            self.temporal[np.ix_(self.rows, self.rows)] = temporal

    def whiten(self, values):
        result = self.diagonal[:, None] * values
        result[1:] += self.previous[1:, None] * values[:-1]
        return result

    def apply_time(self, values):
        white = self.whiten(values)
        white -= self.basis @ (self.basis.T @ white)
        result = self.diagonal[:, None] * white
        result[:-1] += self.previous[1:, None] * white[1:]
        return result


class NoisePrecision:
    """Profile temporal nuisance and integrate the Gaussian physiological modes."""

    def __init__(self, data, times, z, good, blocks):
        self.z = z
        self.modes = data['modes']
        self.slabs = [
            Slab(columns, good[:, i], times, z, data['noise'], self.modes, float(data['rho']))
            for i, columns in enumerate(blocks)
        ]
        self.shared = all(np.array_equal(good[:, 0], good[:, i]) for i in range(good.shape[1]))
        if self.shared:
            # Identical observation masks let spatial and temporal precision factor.
            self.inverse = 1 / data['noise']**2
            self.weighted_modes = self.inverse[:, None] * self.modes
            gram = self.modes.T @ self.weighted_modes
            gram.flat[::len(gram) + 1] += 1
            self.spatial = cho_factor(gram) if len(gram) else None
        elif self.modes.shape[1]:
            # The latent mode amplitudes live at all retained times. Each slab
            # contributes its own AR filter, accounting for gaps in its observations.
            diagonal, previous = ar_filter(times, float(data['rho']))
            temporal = np.diag(diagonal)
            if len(times) > 1:
                temporal += np.diag(previous[1:], -1)
            gram = np.kron(temporal.T @ temporal, np.eye(self.modes.shape[1]))
            for slab in self.slabs:
                weighted = slab.variance_inverse[:, None] * slab.modes
                gram += np.kron(slab.temporal, slab.modes.T @ weighted)
            self.joint = cho_factor(gram, overwrite_a=True, check_finite=False)

    def independent(self, values):
        output = np.zeros_like(values)
        for slab in self.slabs:
            columns, rows = slab.columns, slab.rows
            output[rows, columns] = slab.apply_time(values[rows, columns]) * slab.variance_inverse
        return output

    def mode_prediction(self, precision_residual):
        coefficient = cho_solve(self.joint, (precision_residual @ self.modes).ravel(),
                                check_finite=False)
        return coefficient.reshape(-1, self.modes.shape[1]) @ self.modes.T

    def apply(self, values):
        if self.shared:
            slab = self.slabs[0]
            rows = slab.rows
            result = np.zeros_like(values)
            independent = slab.apply_time(values[rows]) * self.inverse
            if self.spatial is not None:
                coef = cho_solve(self.spatial, (independent @ self.modes).T, check_finite=False)
                independent -= coef.T @ self.weighted_modes.T
            result[rows] = independent
            return result
        independent = self.independent(values)
        if self.modes.shape[1]:
            independent -= self.independent(self.mode_prediction(independent))
        return independent

    def raw_residual(self, residual):
        residual = residual.copy()
        if self.modes.shape[1] and not self.shared:
            residual -= self.mode_prediction(self.independent(residual))
        for slab in self.slabs:
            columns, rows = slab.columns, slab.rows
            coefficients = slab.z_inverse @ slab.whiten(residual[rows, columns])
            residual[:, columns] -= self.z @ coefficients
        if self.modes.shape[1] and self.shared:
            coef = cho_solve(self.spatial, (residual @ self.weighted_modes).T, check_finite=False)
            residual -= coef.T @ self.modes.T
        return residual


class Run:
    def __init__(self, data, run):
        self.data = data
        self.run = run
        self.times = np.flatnonzero(run['keep'])
        self.y = np.ascontiguousarray(run['y'][self.times])
        self.z = run['z'][self.times]
        self.h = np.ascontiguousarray(run['h'][:, self.times, :])
        self.ht = np.ascontiguousarray(self.h.transpose(0, 2, 1))
        self.groups = [np.flatnonzero(data['group'] == g) for g in range(len(self.h))]
        self.slot = run['slot']
        self.epoch = run['epoch']
        self.retain = run['retain']
        self.strength = run['strength']
        self.leak = run['leak'][self.times]
        self.segment = run['segment'][self.times]
        self.partner = (np.arange(self.y.shape[1]) + self.y.shape[1] // 2) % self.y.shape[1]
        self.blocks = [slice(i, i + 24) for i in range(0, self.y.shape[1], 24)]
        self.fraction = self.leak.mean(axis=1)
        self.good = np.ones((len(self.y), len(self.blocks)), dtype=bool)
        self.update_precision()
        self.initial_faults()

    def update_precision(self):
        self.precision = NoisePrecision(self.data, self.times, self.z, self.good, self.blocks)
        self.information = None

    def initial_faults(self):
        if len(self.blocks) == 1 or len(self.y) < 5:
            return
        # Local interpolation largely cancels the smooth evoked and nuisance signals.
        residual = self.precision.raw_residual(self.y)
        left = np.diff(self.times)[:-1]
        right = np.diff(self.times)[1:]
        a = right / (left + right)
        b = 1 - a
        rho = float(self.data['rho'])
        variance = 1 + a*a + b*b - 2*a*rho**left - 2*b*rho**right + 2*a*b*rho**(left + right)
        curvature = residual[1:-1] - a[:, None]*residual[:-2] - b[:, None]*residual[2:]
        scaled = curvature / np.sqrt(variance[:, None]) / self.data['noise']
        for i, columns in enumerate(self.blocks):
            score = np.sqrt(np.mean(scaled[:, columns]**2, axis=1))
            peak = (score >= np.r_[0., score[:-1]]) & (score >= np.r_[score[1:], 0.])
            self.good[1:-1, i] = ~(peak & (score > max(2.6, 2*np.median(score))))
        if not self.good.all():
            self.update_precision()

    def refine_faults(self, clean):
        if len(self.blocks) == 1 or len(self.y) < 5:
            return False
        scaled = self.precision.raw_residual(self.y - self.mix(clean)) / self.data['noise']
        updated = np.ones_like(self.good)
        for i, columns in enumerate(self.blocks):
            score = np.sqrt(np.mean(scaled[:, columns]**2, axis=1))
            bad = score > max(1.65, 1.72*np.median(score))
            limit = max(1, len(score) // 5)
            if np.count_nonzero(bad) > limit:
                bad[:] = False
                bad[np.argsort(score, kind='stable')[-limit:]] = True
            updated[:, i] = ~bad
        if np.array_equal(updated, self.good):
            return False
        self.good = updated
        self.update_precision()
        return True

    def choose_gaze(self, offsets):
        return self.run['options'][offsets[self.epoch], self.run['look']]

    def clean(self, amplitude):
        out = np.zeros_like(self.y)
        for g, columns in enumerate(self.groups):
            out[:, columns] = self.h[g] @ amplitude[:, columns]
        return out

    def clean_adjoint(self, values):
        out = np.zeros((len(self.slot), self.y.shape[1]))
        for g, columns in enumerate(self.groups):
            out[:, columns] = self.ht[g] @ values[:, columns]
        return out

    def mix(self, clean):
        return clean + self.fraction[:, None] * (clean[:, self.partner] - clean)

    def leakage(self, clean, update=True):
        """Profile the binary navigator labels in the current noise metric."""
        difference = clean[:, self.partner] - clean
        low = self.leak[:, 0]
        residual = self.y - clean - low[:, None] * difference
        q_residual = self.precision.apply(residual)
        loss = np.sum(residual * q_residual)
        segments = np.unique(self.segment[self.leak[:, 0] != self.leak[:, 1]])
        transitions = []
        for segment in segments:
            delta = ((self.segment == segment) * (self.leak[:, 1] - low))[:, None] * difference
            transitions.append(delta)
        fractions = low.copy()
        if transitions:
            delta = np.stack(transitions).reshape(len(segments), -1)
            q_delta = np.stack([self.precision.apply(d) for d in transitions]).reshape(delta.shape)
            gram = delta @ q_delta.T
            linear = np.diag(gram) - 2 * (delta @ q_residual.ravel())
            labels = np.zeros(len(segments))
            if len(segments) <= 10:
                candidates = np.array(list(itertools.product((0., 1.), repeat=len(segments))))
                scores = candidates @ linear
                interactions = gram.copy()
                np.fill_diagonal(interactions, 0.)
                scores += np.sum((candidates @ interactions) * candidates, axis=1)
                best = np.argmin(scores)
                labels = candidates[best]
                loss += scores[best]
            else:
                interactions = gram.copy()
                np.fill_diagonal(interactions, 0.)
                for _ in range(5):
                    for i in range(len(labels)):
                        labels[i] = linear[i] + 2 * (interactions[i] @ labels) < 0
                loss += labels @ (linear + interactions @ labels)
            selected = np.isin(self.segment, segments[labels.astype(bool)])
            fractions[selected] = self.leak[selected, 1]
        if update and not np.array_equal(fractions, self.fraction):
            self.fraction = fractions
            self.information = None
        return loss

    def drive_information(self):
        if self.information is not None:
            return self.information
        result = np.zeros((len(self.slot), self.y.shape[1]))
        self_weight = 1 - self.fraction
        indices = np.arange(self.y.shape[1])
        for slab in self.precision.slabs:
            measured = indices[slab.columns]
            for tissue, fraction in ((measured, self_weight), (self.partner[measured], self.fraction)):
                for g in range(len(self.h)):
                    use = self.data['group'][tissue] == g
                    if use.any():
                        response = self.h[g] * fraction[:, None]
                        energy = np.sum(response * (slab.temporal @ response), axis=0)
                        result[:, tissue[use]] += energy[:, None] * slab.variance_inverse[use]
        self.information = result
        return result


class Design:
    def __init__(self, run, matrix, calibration=False):
        self.run = run
        self.matrix = np.ascontiguousarray(matrix)
        self.calibration = calibration
        self.order = np.argsort(run.slot)

    def drive(self, value):
        if self.calibration:
            return np.einsum('evk,vk->ev', self.matrix, value)
        return np.einsum('evk,ek->ev', self.matrix, value[self.run.slot])

    def transpose(self, value):
        if self.calibration:
            return np.einsum('evk,ev->vk', self.matrix, value)
        return np.einsum('evk,ev->ek', self.matrix, value)[self.order]

    def predict(self, value):
        amplitude, gains = adaptation(self.drive(value), self.run.strength, self.run.retain)
        return self.run.clean(amplitude), gains

    def tangent(self, value, gains):
        delta = adaptation_tangent(self.drive(value), *gains, self.run.retain)
        return self.run.mix(self.run.clean(delta))

    def adjoint(self, value, gains):
        # Each pair's mixing matrix is symmetric at a given readout time.
        delta = self.run.clean_adjoint(self.run.mix(value))
        return self.transpose(adaptation_adjoint(delta, *gains, self.run.retain))

    def information(self, gains):
        weights = self.run.drive_information() * gains[0]**2
        if self.calibration:
            return np.einsum('evk,evl,ev->vkl', self.matrix, self.matrix, weights)
        weighted = self.matrix * np.sqrt(weights)[:, :, None]
        return (weighted.transpose(0, 2, 1) @ weighted)[self.order]


def fit(designs, value, iterations, penalty=1., tolerance=.012, preconditioner=None):
    """Gauss–Newton with a matrix-free derivative and per-identity prior blocks."""
    shape = value.shape
    for iteration in range(iterations):
        states = [design.predict(value) for design in designs]
        residuals = [d.run.y - d.run.mix(state[0]) for d, state in zip(designs, states)]
        weighted = [d.run.precision.apply(r) for d, r in zip(designs, residuals)]
        objective = sum(np.sum(r * w) for r, w in zip(residuals, weighted)) + penalty*np.sum(value**2)
        gradient = -penalty * value
        for design, (_, gains), weight in zip(designs, states, weighted):
            gradient += design.adjoint(weight, gains)
        if preconditioner is None:
            info = sum(d.information(g) for d, (_, g) in zip(designs, states))
            info += penalty * np.eye(shape[1])
            chol = np.linalg.cholesky(info)
            preconditioner = np.stack([cho_solve((block, True), np.eye(shape[1]),
                                                 check_finite=False) for block in chol])

        def normal(vector):
            step = vector.reshape(shape)
            out = penalty * step
            for design, (_, gains) in zip(designs, states):
                out += design.adjoint(design.run.precision.apply(design.tangent(step, gains)), gains)
            return out.ravel()

        def precondition(vector):
            return np.einsum('nij,nj->ni', preconditioner, vector.reshape(shape)).ravel()

        size = value.size
        limit = max(tolerance, .055 / (iteration + 1)) if iterations > 1 else tolerance
        direction, _ = cg(LinearOperator((size, size), matvec=normal, dtype=np.float64),
                          gradient.ravel(), M=LinearOperator((size, size), matvec=precondition,
                                                            dtype=np.float64),
                          rtol=limit, maxiter=85)
        direction = direction.reshape(shape)
        if np.linalg.norm(direction) <= 0.00015 * max(1, np.linalg.norm(value)):
            break
        step = 1.
        for _ in range(8):
            trial = value + step * direction
            trial_objective = penalty * np.sum(trial**2)
            for design in designs:
                clean, _ = design.predict(trial)
                residual = design.run.y - design.run.mix(clean)
                trial_objective += np.sum(residual * design.run.precision.apply(residual))
            if trial_objective <= objective:
                value = trial
                break
            step *= .5
        else:
            break
    return value, preconditioner


def calibrate(localizer):
    with threadpool_limits(limits=2, user_api='blas'):
        run = Run(localizer, localizer['runs'][0])
        gaze = run.choose_gaze(np.zeros(run.epoch.max() + 1, dtype=np.int64))
        known = localizer['known'][run.slot].reshape(len(run.slot), 2, 64)
        matrix = np.einsum('evp,ecp->evc', profiles(localizer)[gaze], known)
        design = Design(run, matrix, calibration=True)
        value, preconditioner = fit([design], np.zeros(matrix.shape[1:]), 5, penalty=.08)
        for rounds in (4, 3, 2):
            clean, _ = design.predict(value)
            previous = run.fraction
            run.leakage(clean)
            changed = run.refine_faults(clean) or previous is not run.fraction
            if not changed and rounds < 4:
                break
            value, preconditioner = fit([design], value, rounds, penalty=.08, tolerance=.005,
                                        preconditioner=None if changed else preconditioner)
        norm = np.linalg.norm(value, axis=1)
        value *= (np.clip(norm, .6, 1.4) / np.maximum(norm, 1e-12))[:, None]
        return np.ascontiguousarray(value)


def field_design(run, basis_maps, offsets):
    return Design(run, basis_maps[run.choose_gaze(offsets)])


def register(run, basis_maps, value):
    options = run.run['options']
    looks = run.run['look']
    event_fields = value[run.slot]
    drives = np.stack([np.einsum('evk,ek->ev', basis_maps[row[looks]], event_fields)
                       for row in options])
    epochs = np.unique(run.epoch)
    offsets = np.zeros(run.epoch.max() + 1, dtype=np.int64)
    scores = []
    for candidate in itertools.product(range(len(options)), repeat=len(epochs)):
        offsets[epochs] = candidate
        drive = drives[offsets[run.epoch], np.arange(len(run.slot))]
        amplitude, _ = adaptation(drive, run.strength, run.retain)
        scores.append(run.leakage(run.clean(amplitude), update=False))
    best = np.argmin(scores)
    offsets[epochs] = np.unravel_index(best, (len(options),) * len(epochs))
    return offsets


def recover(scan, maps):
    with threadpool_limits(limits=2, user_api='blas'):
        runs = [Run(scan, run) for run in scan['runs']]
        # Fit in prior-whitened field coordinates, with unit ridge precision.
        eigenvalues, eigenvectors = eigh(scan['cov'], check_finite=False)
        basis = eigenvectors * np.sqrt(np.maximum(eigenvalues, 0))
        basis_maps = maps @ basis
        count = len(runs[0].slot)
        epochs = max(run.epoch.max() for run in runs) + 1
        offsets = np.zeros((len(runs), epochs), dtype=np.int64)
        anchor = field_design(runs[0], basis_maps, offsets[0])
        value, preconditioner = fit([anchor], np.zeros((count, maps.shape[-1])), 4)
        clean, _ = anchor.predict(value)
        previous = runs[0].fraction
        runs[0].leakage(clean)
        changed = runs[0].refine_faults(clean) or previous is not runs[0].fraction
        value, _ = fit([anchor], value, 3, preconditioner=None if changed else preconditioner)
        clean, _ = anchor.predict(value)
        runs[0].leakage(clean)
        designs = [anchor]
        for i, run in enumerate(runs[1:], 1):
            choice = register(run, basis_maps, value)
            offsets[i, :len(choice)] = choice
            design = field_design(run, basis_maps, offsets[i])
            clean, _ = design.predict(value)
            run.leakage(clean)
            run.refine_faults(clean)
            designs.append(design)
        if len(runs) > 1:
            value, preconditioner = fit(designs, value, 4)
            for rounds in (3, 2):
                changed = False
                for i, run in enumerate(runs):
                    if i and rounds == 3:
                        choice = register(run, basis_maps, value)
                        if not np.array_equal(choice, offsets[i, :len(choice)]):
                            offsets[i, :len(choice)] = choice
                            designs[i] = field_design(run, basis_maps, offsets[i])
                            changed = True
                    clean, _ = designs[i].predict(value)
                    previous = run.fraction
                    run.leakage(clean)
                    changed |= run.refine_faults(clean) or previous is not run.fraction
                if changed or rounds == 3:
                    value, preconditioner = fit(designs, value, rounds, tolerance=.005,
                                                preconditioner=None if changed else preconditioner)
        return offsets, np.ascontiguousarray(np.clip(value @ basis.T, -8, 8))
