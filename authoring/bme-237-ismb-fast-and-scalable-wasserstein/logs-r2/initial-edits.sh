cat > panel/ot.py <<'PY'
# Modified 2026-12-30, GPL-3.0. Replace training and checkpoint I/O with plate calibration.
import numpy as np
from numba import njit, prange, set_num_threads
from scipy.special import ndtr
from threadpoolctl import threadpool_limits

from .geometry import Geometry


# The interpolation error is below one event even in the deepest histograms.
_GRID_SCALE = 256
_GRID_RADIUS = 8
_GRID = np.arange(-_GRID_RADIUS * _GRID_SCALE, _GRID_RADIUS * _GRID_SCALE + 1)
_CDF = ndtr(_GRID / _GRID_SCALE)
_PDF = np.exp(-0.5 * (_GRID / _GRID_SCALE) ** 2) / np.sqrt(2 * np.pi)


@njit(inline="always")
def _normal(z):
    position = (z + _GRID_RADIUS) * _GRID_SCALE
    index = int(position)
    t = position - index
    left, right = _CDF[index], _CDF[index + 1]
    left_slope, right_slope = _PDF[index], _PDF[index + 1]
    # Cubic Hermite interpolation, using the derivative of the same interpolant.
    delta = (right - left) * _GRID_SCALE
    curve = 3 * delta - 2 * left_slope - right_slope
    cubic = left_slope + right_slope - 2 * delta
    return (left + t * (left_slope + t * (curve + t * cubic)) / _GRID_SCALE,
            left_slope + t * (2 * curve + 3 * t * cubic))


@njit
def _trajectory(coef, basis, log_dose, duration, read_time):
    """Read and endpoint distances and derivatives with respect to cell log parameters."""
    profile = basis @ coef.T.copy()
    times, doses = log_dose.shape
    cells = len(basis)
    steps = np.empty((times, doses, cells))
    endpoint = np.empty_like(steps)
    gradient = np.empty((times, doses, cells, 4))
    for i in range(cells):
        rate = np.exp(profile[i, 0])
        half = profile[i, 1]
        hill = np.exp(profile[i, 2])
        tau = np.exp(profile[i, 3])
        for d in range(doses):
            activity, integral = 0., 0.
            activity_c, activity_h, activity_tau = 0., 0., 0.
            integral_c, integral_h, integral_tau = 0., 0., 0.
            for t in range(times):
                log_ratio = hill * (half - log_dose[t, d])
                drive = 1 / (1 + np.exp(log_ratio))
                slope = drive * (1 - drive)
                drive_c, drive_h = -hill * slope, -log_ratio * slope
                for point in range(2):
                    u = read_time[t] if point == 0 else duration[t]
                    ratio = u / tau
                    remaining = np.exp(-ratio)
                    accumulated = -tau * np.expm1(-ratio)
                    accumulated_tau = accumulated - u * remaining
                    amount = integral + u * drive + (activity - drive) * accumulated
                    if point == 0:
                        amount_c = integral_c + u * drive_c + (activity_c - drive_c) * accumulated
                        amount_h = integral_h + u * drive_h + (activity_h - drive_h) * accumulated
                        amount_tau = (integral_tau + activity_tau * accumulated
                                      + (activity - drive) * accumulated_tau)
                        scale = 3 * rate * np.exp(-rate * amount)
                        steps[t, d, i] = -3 * np.expm1(-rate * amount)
                        gradient[t, d, i, 0] = scale * amount
                        gradient[t, d, i, 1] = scale * amount_c
                        gradient[t, d, i, 2] = scale * amount_h
                        gradient[t, d, i, 3] = scale * amount_tau
                    else:
                        endpoint[t, d, i] = -3 * np.expm1(-rate * amount)
                        integral = amount
                        integral_c += u * drive_c + (activity_c - drive_c) * accumulated
                        integral_h += u * drive_h + (activity_h - drive_h) * accumulated
                        integral_tau += (activity_tau * accumulated
                                         + (activity - drive) * accumulated_tau)
                        activity_c = drive_c + (activity_c - drive_c) * remaining
                        activity_h = drive_h + (activity_h - drive_h) * remaining
                        activity_tau = (activity_tau + (activity - drive) * ratio) * remaining
                        activity = drive + (activity - drive) * remaining
    return steps, gradient, endpoint


@njit
def _fresh(steps, gradient, basis, center, direction, edges, sigma, mix):
    times, _, cells = steps.shape
    modes = basis.shape[1]
    parameters = 4 * modes
    probabilities = np.zeros((times, 3, 2, 24))
    jacobian = np.zeros((times, 3, 2, 24, parameters))
    for t in range(times):
        for j in range(5):
            for p in range(2):
                cumulative = np.zeros(23)
                full = np.zeros(24)
                derivative = np.zeros((23, cells))
                for i in range(cells):
                    mean = center[p, i] + direction[p, i] * steps[t, 2 * j, i]
                    start = np.searchsorted(edges[p], mean - _GRID_RADIUS * sigma[p], side="right")
                    stop = np.searchsorted(edges[p], mean + _GRID_RADIUS * sigma[p])
                    full[stop] += 1.
                    scale = -direction[p, i] / sigma[p]
                    for b in range(start, stop):
                        z = (edges[p, b] - mean) / sigma[p]
                        cdf, pdf = _normal(z)
                        cumulative[b] += cdf
                        derivative[b, i] = scale * pdf
                # Factor the rank basis out of the detector derivative.
                cell_jacobian = np.empty((cells, parameters))
                for i in range(cells):
                    for k in range(4):
                        for m in range(modes):
                            cell_jacobian[i, k * modes + m] = gradient[t, 2 * j, i, k] * basis[i, m]
                cut_jacobian = derivative @ cell_jacobian
                total = 0.
                previous = 0.
                for b in range(24):
                    total += full[b]
                    current = total + cumulative[b] if b < 23 else cells
                    probability = (current - previous) / cells
                    previous = current
                    for w in range(3):
                        weight = mix[t, w, j]
                        probabilities[t, w, p, b] += weight * probability
                        for k in range(parameters):
                            right = cut_jacobian[b, k] if b < 23 else 0.
                            left = cut_jacobian[b - 1, k] if b > 0 else 0.
                            jacobian[t, w, p, b, k] += weight * (right - left) / cells
    return probabilities, jacobian


@njit
def _pair_model(coef, basis, log_dose, duration, read_time, center, direction, edges, sigma, mix):
    times = len(duration)
    ncoef = coef.shape[1]
    probabilities = np.empty((2, times, 3, 2, 24))
    jacobian = np.empty((2, times, 3, 2, 24, ncoef))
    for g in range(2):
        profile = coef[g].reshape((4, basis.shape[1]))
        steps, gradient, _ = _trajectory(profile, basis, log_dose, duration, read_time)
        fresh, derivative = _fresh(steps, gradient, basis, center[g], direction[g], edges[g], sigma[g], mix)
        probabilities[g] = fresh
        jacobian[g] = derivative
    return probabilities, jacobian


@njit
def _likelihood(probabilities, jacobian, counts, totals, bleed, carry):
    """Multinomial deviance and Fisher-scoring system for a barcode pair."""
    times = len(carry)
    ncoef = jacobian.shape[-1]
    weighted = np.empty((2 * times * 3 * 2 * 24, 2 * ncoef))
    residual = np.empty(len(weighted))
    loss = 0.
    row = 0
    for g in range(2):
        for t in range(times):
            for w in range(3):
                for p in range(2):
                    depth = totals[g, t, w, p]
                    for b in range(24):
                        q = 0.
                        for source in range(2):
                            weight = 1 - bleed[t, g] if source == g else bleed[t, g]
                            fresh = weight * (1 - carry[t])
                            old = weight * carry[t]
                            q += fresh * probabilities[source, t, w, p, b]
                            if t:
                                q += old * probabilities[source, t - 1, w, p, b]
                            for k in range(ncoef):
                                value = fresh * jacobian[source, t, w, p, b, k]
                                if t:
                                    value += old * jacobian[source, t - 1, w, p, b, k]
                                weighted[row, source * ncoef + k] = value
                        # A tiny uniform floor keeps trial fits finite in empty tails.
                        expected = max(q * depth, 0.) + .02
                        observed = counts[g, t, w, p, b]
                        loss += expected - observed
                        if observed:
                            loss += observed * np.log(observed / expected)
                        scale = np.sqrt(expected)
                        weighted[row] *= depth / scale
                        residual[row] = (observed - expected) / scale
                        row += 1
    return loss, weighted.T @ weighted, weighted.T @ residual


@njit
def _fit_pair(initial, prior, precision, basis, log_dose, duration, read_time,
              center, direction, edges, sigma, mix, counts, totals, bleed, carry, iterations):
    coef = initial.copy()
    best = coef.copy()
    best_loss = np.inf
    ncoef = coef.shape[1]
    damping = .003
    for iteration in range(iterations):
        probabilities, jacobian = _pair_model(
            coef, basis, log_dose, duration, read_time, center, direction, edges, sigma, mix)
        loss, curvature, score = _likelihood(probabilities, jacobian, counts, totals, bleed, carry)
        displacement = (coef - prior).flatten()
        loss += .5 * np.sum(precision * displacement ** 2)
        if loss < best_loss:
            improvement = best_loss - loss
            best_loss = loss
            best = coef.copy()
            best_curvature = curvature
            best_score = score - precision * displacement
            damping = max(.00003, damping * .35)
            if improvement < .025:
                break
        else:
            damping = min(100., damping * 8)
        system = best_curvature.copy()
        for k in range(2 * ncoef):
            system[k, k] += precision[k] + damping * best_curvature[k, k]
        step = np.linalg.solve(system, best_score).reshape((2, ncoef))
        largest = np.max(np.abs(step))
        coef = best + step / max(1., largest / .45)
    for k in range(2 * ncoef):
        best_curvature[k, k] += precision[k]
    return best, best_curvature


@njit(parallel=True)
def _fit_plate(initial, prior, precision, basis, log_dose, duration, read_time,
               center, direction, edges, sigma, mix, counts, totals, bleed, carry, iterations):
    fitted = np.empty_like(initial)
    pairs = len(initial) // 2
    ncoef = initial.shape[1]
    information = np.empty((pairs, 2 * ncoef, 2 * ncoef))
    for pair in prange(pairs):
        gates = slice(2 * pair, 2 * pair + 2)
        fit, curvature = _fit_pair(initial[gates], prior, precision, basis, log_dose, duration,
                                   read_time, center[gates], direction[gates], edges[gates],
                                   sigma[gates], mix, counts[gates], totals[gates],
                                   bleed[:, gates], carry, iterations)
        fitted[gates] = fit
        information[pair] = curvature
    return fitted, information


@njit(parallel=True)
def _endpoints(fitted, basis, log_dose, duration, read_time):
    output = np.empty((len(fitted), log_dose.shape[1], len(basis)))
    for g in prange(len(fitted)):
        profile = fitted[g].reshape((4, basis.shape[1]))
        _, _, endpoint = _trajectory(profile, basis, log_dose, duration, read_time)
        output[g] = endpoint[-1]
    return output


class Transport(Geometry):
    def _initialize(self, data):
        gates, cells = self.score.shape
        self._rank = np.argsort(self.score, axis=1, kind="stable")
        self._inverse_rank = np.argsort(self._rank, axis=1)
        gate = np.arange(gates)[:, None]
        self._ordered_score = self.score[gate, self._rank]
        projection = np.einsum("gnf,gf->gn", self.source, data["reporter"]) + data["bias"][:, None]
        slope = np.einsum("gnf,gf->gn", self.direction, data["reporter"])
        self._center = np.stack((self._ordered_score, projection[gate, self._rank]), axis=1)
        self._direction = np.stack((np.ones_like(slope), slope[gate, self._rank]), axis=1)

        modes = min(cells, 7)
        rank = (np.arange(cells) + .5) / cells
        self._basis = np.cos(np.pi * rank[:, None] * np.arange(modes))
        self._nominal = np.log([.5, 1., 1.5, .55])
        self._mean = self._nominal.copy()
        # Standard deviations for population offsets and progressively finer rank modes.
        scale = np.array([
            [.24, .16, .15, .095, .080, .050, .040],
            [.30, .19, .17, .105, .085, .055, .045],
            [.23, .13, .12, .075, .065, .040, .035],
            [.25, .14, .13, .085, .070, .045, .040],
        ])[:, :modes]
        self._precision = np.tile(scale.ravel() ** -2, 2)
        self._fitted = np.zeros((gates, 4, modes))
        self._fitted[:, :, 0] = self._mean
        self._fitted = self._fitted.reshape(gates, -1)
        self._history = {key: [] for key in ("duration", "read_time", "log_dose", "mix",
                                             "carry", "bleed", "counts", "totals")}
        self._concentration = np.zeros_like(data["dose"])
        self._previous = np.zeros((gates, len(data["dose"]), cells))

        # The calibrated segment already guarantees this cap is at least three.
        # Compute it explicitly to protect the reconstruction at its numeric boundary.
        source = self.source[gate, self._rank]
        direction = self.direction[gate, self._rank]
        limits = np.full_like(source, np.inf)
        np.divide(source, -direction, out=limits, where=direction < 0)
        cap = np.minimum(3., limits.min(axis=-1))
        self._cap = np.minimum.accumulate((cap + self._ordered_score)[:, ::-1], axis=-1)[:, ::-1]
        self._cap = np.minimum(cap, np.maximum(0., self._cap - self._ordered_score))

    def _update_mean(self, information):
        """Estimate the shared plate offset, accounting for gate-level uncertainty."""
        modes = self._basis.shape[1]
        indices = np.arange(8) * modes
        weights = self._precision[indices]
        mean_score = ((self._fitted[:, ::modes] - self._mean) * weights[:4]).sum(axis=0)
        # Marginal information is the Schur complement over the gate coefficients.
        rhs = np.eye(information.shape[1])[:, indices] * weights
        covariance = np.linalg.solve(information, np.broadcast_to(rhs, (len(information), *rhs.shape)))
        marginal = np.diag(weights) - weights[:, None] * covariance[:, indices]
        curvature = marginal.reshape(-1, 2, 4, 2, 4).sum(axis=(0, 1, 3))
        shared_precision = np.array([.15, .42, .30, .35]) ** -2
        curvature += np.diag(shared_precision)
        mean_score -= shared_precision * (self._mean - self._nominal)
        offset = np.linalg.solve(curvature, mean_score)
        self._mean += np.clip(offset, -.35, .35)

    def fit_distance_function(self, data):
        """Fit the available reads and commit this interval's end field."""
        if not self._history_exists():
            self._initialize(data)
        history = self._history
        duration = float(data["dt"])
        self._concentration = (float(data["retain"]) * self._concentration
                               + float(data["pulse"]) * data["dose"])
        history["log_dose"].append(np.log(self._concentration))
        history["duration"].append(duration)
        history["read_time"].append(duration * float(data["fraction"]))
        for key in ("mix", "carry", "bleed", "counts"):
            history[key].append(data[key])
        history["totals"].append(data["counts"].sum(axis=-1))

        log_dose, duration, read_time, mix, carry, bleed = (
            np.asarray(history[key]) for key in
            ("log_dose", "duration", "read_time", "mix", "carry", "bleed"))
        counts = np.ascontiguousarray(np.stack(history["counts"], axis=1))
        totals = np.ascontiguousarray(np.stack(history["totals"], axis=1))
        prior = np.zeros((4, self._basis.shape[1]))
        args = (self._precision, self._basis, log_dose, duration, read_time, self._center,
                self._direction, data["edge"], data["sigma"], mix, counts, totals, bleed, carry)
        set_num_threads(2)
        with threadpool_limits(limits=1, user_api="blas"):
            prior[:, 0] = self._mean
            self._fitted, information = _fit_plate(self._fitted, prior.ravel(), *args, 9)
            if len(self._fitted) >= 12:
                self._update_mean(information)
                prior[:, 0] = self._mean
                self._fitted, _ = _fit_plate(self._fitted, prior.ravel(), *args, 5)
            endpoint = _endpoints(self._fitted, self._basis, log_dose, duration, read_time)

        # The maximum of two ordered score fields is ordered. Enforce the previous
        # commitment after repairing rank, so the correction cannot undo conversion.
        score = self._ordered_score[:, None, :]
        endpoint = np.clip(endpoint, 0., self._cap[:, None, :])
        ordered = np.minimum.accumulate((endpoint + score)[..., ::-1], axis=-1)[..., ::-1] - score
        endpoint = np.maximum.accumulate(np.maximum(ordered, self._previous), axis=1)
        self._previous = endpoint
        return np.take_along_axis(endpoint, self._inverse_rank[:, None, :], axis=-1)

    def _history_exists(self):
        return hasattr(self, "_history")
PY
python3 - <<'PY'
p='panel/ot.py'
s=open(p).read().replace('from numba import njit, prange, set_num_threads','from numba import config, njit, prange, set_num_threads')
s=s.replace('index = int(position)','index = min(len(_CDF) - 2, int(position))')
s=s.replace('    gradient = np.empty((times, doses, cells, 4))','    gradient = np.empty((times, doses, cells, 4))\n    end_gradient = np.empty_like(gradient)')
start=s.index('                    if point == 0:')
end=s.index('                        activity_c',start)
s=s[:start]+'''                    amount_c = integral_c + u * drive_c + (activity_c - drive_c) * accumulated
                    amount_h = integral_h + u * drive_h + (activity_h - drive_h) * accumulated
                    amount_tau = (integral_tau + activity_tau * accumulated
                                  + (activity - drive) * accumulated_tau)
                    converted = -3 * np.expm1(-rate * amount)
                    scale = 3 * rate * np.exp(-rate * amount)
                    if point == 0:
                        steps[t, d, i] = converted
                        target = gradient
                    else:
                        endpoint[t, d, i] = converted
                        target = end_gradient
                    target[t, d, i, 0] = scale * amount
                    target[t, d, i, 1] = scale * amount_c
                    target[t, d, i, 2] = scale * amount_h
                    target[t, d, i, 3] = scale * amount_tau
                    if point == 1:
                        integral = amount
                        integral_c, integral_h, integral_tau = amount_c, amount_h, amount_tau
'''+s[end:]
s=s.replace('return steps, gradient, endpoint','return steps, gradient, endpoint, end_gradient')
start=s.index('@njit\ndef _pair_model')
s=s[:start]+'''@njit
def _rank_residual(steps, gradient, basis, score):
    """Linearize adjacent score crossings in the latent trajectory."""
    times, doses, cells = steps.shape
    modes = basis.shape[1]
    jacobian = np.empty((times * doses * (cells - 1), 4 * modes))
    residual = np.empty(len(jacobian))
    rows = 0
    weight = 250.
    for t in range(times):
        for d in range(doses):
            for i in range(cells - 1):
                violation = (steps[t, d, i] - steps[t, d, i + 1]
                             + (score[i] - score[i + 1]))
                if violation <= 0:
                    continue
                residual[rows] = weight * violation
                for k in range(4):
                    for m in range(modes):
                        jacobian[rows, k * modes + m] = weight * (
                            gradient[t, d, i, k] * basis[i, m]
                            - gradient[t, d, i + 1, k] * basis[i + 1, m])
                rows += 1
    active = jacobian[:rows]
    errors = residual[:rows]
    return .5 * np.dot(errors, errors), active.T @ active, active.T @ errors


'''+s[start:]
s=s.replace('    for g in range(2):\n        profile =', '''    rank_loss = 0.
    rank_curvature = np.zeros((2 * ncoef, 2 * ncoef))
    rank_score = np.empty(2 * ncoef)
    for g in range(2):
        profile =''',1)
s=s.replace('        steps, gradient, _ = _trajectory(profile, basis, log_dose, duration, read_time)','''        steps, gradient, endpoint, end_gradient = _trajectory(profile, basis, log_dose, duration, read_time)
        block = slice(g * ncoef, (g + 1) * ncoef)
        loss, curvature, score = _rank_residual(steps, gradient, basis, center[g, 0])
        end_loss, end_curvature, end_score = _rank_residual(endpoint, end_gradient, basis, center[g, 0])
        rank_loss += loss + end_loss
        rank_curvature[block, block] = curvature + end_curvature
        rank_score[block] = score + end_score''')
s=s.replace('    return probabilities, jacobian\n\n\n@njit\ndef _likelihood','    return probabilities, jacobian, rank_loss, rank_curvature, rank_score\n\n\n@njit\ndef _likelihood')
s=s.replace('        probabilities, jacobian = _pair_model(','        probabilities, jacobian, rank_loss, rank_curvature, rank_score = _pair_model(')
s=s.replace('        displacement = (coef - prior).flatten()','''        loss += rank_loss
        curvature += rank_curvature
        score -= rank_score
        displacement = (coef - prior).flatten()''')
s=s.replace('    for k in range(2 * ncoef):\n        best_curvature[k, k] += precision[k]\n    return best, best_curvature','    return best')
s=s.replace('    ncoef = initial.shape[1]\n    information = np.empty((pairs, 2 * ncoef, 2 * ncoef))\n','')
s=s.replace('        fit, curvature = _fit_pair(', '        fitted[gates] = _fit_pair(')
s=s.replace('        fitted[gates] = fit\n        information[pair] = curvature\n    return fitted, information','    return fitted')
s=s.replace('        _, _, endpoint = _trajectory','        _, _, endpoint, _ = _trajectory')
s=s.replace('self._fitted, _ = _fit_plate','self._fitted = _fit_plate')
s=s.replace('set_num_threads(2)','set_num_threads(min(2, config.NUMBA_NUM_THREADS))')
open(p,'w').write(s)
PY
python3 - <<'PY'
p='panel/ot.py';s=open(p).read()
s=s.replace('from scipy.special import ndtr','from scipy.optimize import minimize_scalar\nfrom scipy.special import ndtr')
s=s.replace('def _endpoints(fitted, basis, log_dose, duration, read_time):\n    output = np.empty((len(fitted), log_dose.shape[1], len(basis)))','''def _endpoints(fitted, basis, log_dose, duration, read_time):
    output = np.empty((len(fitted), 2, log_dose.shape[1], len(basis)))''')
s=s.replace('        output[g] = endpoint[-1]','''        output[g, 0] = endpoint[-1]
        output[g, 1] = endpoint[-2] if len(duration) > 1 else 0.''')
s=s.replace('    def _update_mean(self):','    def _update_mean(self, read_time):')
s=s.replace('        self._mean += np.clip(estimate - self._mean, -.25, .25)','''        if len(read_time) == 1:
            # At the first read only the product of conversion rate and the
            # integrated relaxation kernel is observable. Allocate its shared
            # offset using the plate-level priors on rate and relaxation time.
            elapsed = read_time[0]

            def log_kernel(log_tau):
                tau = np.exp(log_tau)
                ratio = elapsed / tau
                kernel = np.where(ratio < 1e-4,
                                  elapsed * ratio * (.5 - ratio / 6),
                                  elapsed + tau * np.expm1(-ratio))
                return np.log(kernel)

            population = self._fitted[:, ::modes]
            log_amplitude = np.mean(population[:, 0] + log_kernel(population[:, 3]))

            def penalty(log_tau):
                rate_offset = log_amplitude - log_kernel(log_tau) - self._nominal[0]
                tau_offset = log_tau - self._nominal[3]
                return (rate_offset / .15) ** 2 + (tau_offset / .35) ** 2

            estimate[3] = minimize_scalar(penalty, bounds=(self._nominal[3] - 1.,
                                                         self._nominal[3] + 1.),
                                          method="bounded").x
            estimate[0] = log_amplitude - log_kernel(estimate[3])
        self._mean = estimate''')
s=s.replace('self._update_mean()','self._update_mean(read_time)')
s=s.replace('            endpoint = _endpoints(self._fitted, self._basis, log_dose, duration, read_time)','''            fitted_path = _endpoints(self._fitted, self._basis, log_dose, duration, read_time)
        endpoint = fitted_path[:, 0]
        if len(duration) > 1:
            # Give partial weight to the inferred interval increment from the
            # committed boundary when the new fit shifts the preceding boundary.
            endpoint += .20 * (self._previous - fitted_path[:, 1])''')
open(p,'w').write(s)
PY
sed -i 's/output\[g, 1\] = endpoint\[-2\] if len(duration) > 1 else 0\./if len(duration) > 1:\n            output[g, 1] = endpoint[-2]\n        else:\n            output[g, 1] = 0./' panel/ot.py
