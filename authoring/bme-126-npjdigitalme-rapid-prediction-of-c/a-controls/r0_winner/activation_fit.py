"""Shortest-path sensitivities and the likelihood of sorted deflections."""

from copy import copy
from math import erfc, pi, sqrt

import numpy as np
from numba import njit
from scipy.linalg import cho_factor, cho_solve
from scipy.ndimage import gaussian_filter1d
from scipy.optimize import minimize
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import dijkstra
from scipy.spatial.distance import cdist
from scipy.special import ndtr
from threadpoolctl import threadpool_limits


MIN_SLOWNESS = 1 / np.sqrt(2.0)
MAX_SLOWNESS = 1 / np.sqrt(0.1)


@njit
def contact_path_coefficients(predecessors, contacts, indptr, neighbors, edge_ids, coeff):
    paths = np.zeros((len(predecessors), 6))
    visited = predecessors < 0
    stack = np.empty(len(predecessors), dtype=np.int64)
    for contact in contacts:
        node = contact
        length = 0
        while not visited[node]:
            stack[length] = node
            length += 1
            node = predecessors[node]
        for i in range(length - 1, -1, -1):
            node = stack[i]
            parent = predecessors[node]
            for arc in range(indptr[node], indptr[node + 1]):
                if neighbors[arc] == parent:
                    paths[node] = paths[parent] + coeff[edge_ids[arc]]
                    break
            visited[node] = True
    return paths[contacts]


class Wall:
    def __init__(self, case, coeff):
        n = len(case["xyz"])
        first, second = case["edges"].T
        index = np.arange(len(coeff))
        self.graph = csr_matrix(
            (np.r_[index, index], (np.r_[first, second], np.r_[second, first])),
            shape=(n, n),
        )
        self.edge_ids = self.graph.data.copy()
        self.graph.data = np.empty(len(self.edge_ids))
        self.coeff = coeff
        self.contacts = case["contacts"]

    def distances(self, slowness, sources, derivatives=False):
        self.graph.data[:] = np.einsum("ek,k->e", self.coeff, slowness)[self.edge_ids]
        return dijkstra(self.graph, directed=True, indices=sources,
                        return_predecessors=derivatives)

    def arrivals(self, slowness, sources):
        distance, predecessors = self.distances(slowness, sources, derivatives=True)
        features = np.stack([
            contact_path_coefficients(parent, self.contacts, self.graph.indptr,
                                      self.graph.indices, self.edge_ids, self.coeff)
            for parent in predecessors
        ], axis=1)
        return 6 + distance[:, self.contacts].T, features


def deflection_tables(relative, blur, step):
    """Tabulate the per-list density as a function of the offset from pick 0.

    Channels 0–3 represent a dropout with that many positive extras.
    Channels 4–6 represent a local deflection at that rank.
    """
    left = -27 - 8 * blur
    right = max(27., relative.max() + 27) + 8 * blur
    # Build on a finer grid before smoothing to resolve the support endpoints.
    ratio = 4
    fine = step / ratio
    grid = left + fine * np.arange(int(np.ceil((right - left) / fine)) + 1)
    lo = grid - fine / 2
    hi = grid + fine / 2
    raw = np.zeros((*relative.shape[:2], 7, len(grid)))
    sigma = 0.50
    norm = 23 / fine
    for contact, beat in np.ndindex(relative.shape[:2]):
        row = relative[contact, beat]
        breaks = np.sort((row[:, None] + [-27, -4, 4, 27]).ravel())
        for lower, upper in zip(breaks[:-1], breaks[1:]):
            offsets = row - (lower + upper) / 2
            extra = (np.abs(offsets) >= 4) & (np.abs(offsets) <= 27)
            if extra.sum() < 2 or upper <= lower:
                continue
            start = np.searchsorted(hi, lower, side="right")
            end = np.searchsorted(lo, upper, side="left")
            a = np.maximum(lo[start:end], lower)
            b = np.minimum(hi[start:end], upper)
            if extra.all():
                raw[contact, beat, np.count_nonzero(offsets > 0), start:end] += (
                    (b - a) / fine
                )
            else:
                rank = np.flatnonzero(~extra)[0]
                raw[contact, beat, 4 + rank, start:end] += norm * (
                    ndtr((b - row[rank]) / sigma) - ndtr((a - row[rank]) / sigma)
                )
    smooth = gaussian_filter1d(raw, blur / fine, axis=-1, mode="constant", truncate=6)
    return np.ascontiguousarray(smooth[..., ::ratio]), left


def channel_weights(p, dropout):
    positive = np.array([0, 1, 2, 3, 2, 1, 0])
    extra = np.array([3, 3, 3, 3, 2, 2, 2])
    weights = p ** positive * (1 - p) ** (extra - positive)
    weights[:4] *= dropout
    weights[4:] *= (1 - dropout) / 3
    return weights


@njit(inline="always")
def interpolate(table, pos, inv_step):
    index = int(pos)
    if pos < 1 or index + 2 >= len(table):
        return 0., 0.
    t = pos - index
    a = table[index]
    b = table[index + 1]
    da = (b - table[index - 1]) * 0.5
    db = (table[index + 2] - a) * 0.5
    c = 3 * (b - a) - 2 * da - db
    d = 2 * (a - b) + da + db
    val = a + t * (da + t * (c + t * d))
    if val <= 0:
        return 0., 0.
    return val, (da + t * (2 * c + 3 * t * d)) * inv_step


@njit
def integrate(center, tables, grid, prior, left, step, floor, moments):
    """Marginalize the scalar contact offset and differentiate in arrival time."""
    count, beats = center.shape
    jac = np.zeros_like(center)
    evidence = np.empty(count)
    means = np.zeros(count)
    variances = np.zeros(count)
    factor = np.empty(beats)
    slope = np.empty(beats)
    inv_step = 1. / step
    for i in range(count):
        total = 0.
        first = 0.
        second = 0.
        for j in range(grid.shape[1]):
            offset = grid[i, j]
            mass = prior[i, j]
            for beat in range(beats):
                pos = (center[i, beat] + offset - left) * inv_step
                factor[beat], slope[beat] = interpolate(tables[i, beat], pos, inv_step)
                mass *= factor[beat]
            total += mass
            if moments:
                first += offset * mass
                second += offset * offset * mass
            for beat in range(beats):
                if factor[beat] > 0.:
                    jac[i, beat] += mass * slope[beat] / factor[beat]
        denom = total + floor
        evidence[i] = np.log(denom)
        jac[i] /= denom
        if moments:
            if total > 1.e-15:
                means[i] = first / total
                variances[i] = max(0.02, second / total - means[i] ** 2)
            else:
                means[i] = np.sum(grid[i] * prior[i])
                variances[i] = np.sum((grid[i] - means[i]) ** 2 * prior[i])
    return evidence, jac, means, variances


@njit
def category_probabilities(center, tables, channels, weights, grid, prior, left, step):
    count, beats = center.shape
    probs = np.zeros((count, beats, 7))
    factors = np.empty(beats)
    positions = np.empty(beats)
    for i in range(count):
        for j in range(grid.shape[1]):
            mass = prior[i, j]
            for beat in range(beats):
                pos = (center[i, beat] + grid[i, j] - left) / step
                positions[beat] = pos
                factors[beat] = interpolate(tables[i, beat], pos, 1. / step)[0]
                mass *= factors[beat]
            if mass <= 0.:
                continue
            for beat in range(beats):
                multiplier = mass / factors[beat]
                for channel in range(7):
                    val = interpolate(channels[i, beat, channel], positions[beat],
                                      1. / step)[0]
                    probs[i, beat, channel] += multiplier * weights[channel] * val
        for beat in range(beats):
            total = np.sum(probs[i, beat])
            if total > 0.:
                probs[i, beat] /= total
            else:
                probs[i, beat, 1] = 1.
    return probs


class Deflections:
    def __init__(self, picks, blur, p, dropout):
        self.anchor = picks[..., 0]
        self.blur = blur
        self.step = min(0.65, blur * 0.75)
        self.channels, self.left = deflection_tables(picks - self.anchor[..., None],
                                                     blur, self.step)
        self.set_rates(p, dropout)
        self.offset_prior(np.zeros(len(picks)), np.full(len(picks), 8.))

    def set_rates(self, p, dropout):
        self.weights = channel_weights(p, dropout)
        self.tables = np.ascontiguousarray(np.einsum("mbcg,c->mbg", self.channels,
                                                      self.weights))

    def offset_prior(self, mean, sigma):
        # Composite quadrature keeps narrow likelihood peaks resolved even
        # under a broad contact-offset prior.
        spacing = min(2.0, max(0.21, self.blur * 0.9))
        extent = 5.6 * max(sigma)
        offsets = spacing * np.arange(-np.ceil(extent / spacing),
                                      np.ceil(extent / spacing) + 1)
        self.grid = np.ascontiguousarray(mean[:, None] + offsets)
        self.prior = np.exp(-0.5 * (offsets / sigma[:, None]) ** 2)
        self.prior /= self.prior.sum(axis=1, keepdims=True)

    def evaluate(self, arrivals, moments=False, floor=None):
        if floor is None:
            floor = 2.e-9 if self.blur >= 0.8 else 2.e-10
        return integrate(arrivals - self.anchor, self.tables, self.grid, self.prior,
                         self.left, self.step, floor, moments)

    def probabilities(self, arrivals):
        return category_probabilities(
            arrivals - self.anchor, self.tables, self.channels, self.weights,
            self.grid, self.prior, self.left, self.step,
        )

    def rates(self, arrivals):
        probabilities = self.probabilities(arrivals)
        dropout = (probabilities[..., :4].sum() + 1.4) / (
            np.prod(probabilities.shape[:2]) + 10
        )
        positive = np.sum(probabilities * [0, 1, 2, 3, 2, 1, 0])
        extra = np.sum(probabilities * [3, 3, 3, 3, 2, 2, 2])
        return np.clip((positive + 2) / (extra + 4), .10, .90), np.clip(dropout, .05, .20)


def fit_slowness(wall, model, sources, initial, iterations, shrink=0.0):
    def objective(slowness):
        arrivals, features = wall.arrivals(slowness, sources)
        scores, slopes, _, _ = model.evaluate(arrivals)
        deviation = slowness - slowness.mean()
        return (-scores.sum() + shrink * (deviation @ deviation),
                -np.einsum("mb,mbk->k", slopes, features) + 2 * shrink * deviation)

    result = minimize(objective, initial, jac=True, method="L-BFGS-B",
                      bounds=[(MIN_SLOWNESS, MAX_SLOWNESS)] * 6,
                      options={"maxiter": iterations, "ftol": 2.e-10,
                               "gtol": 0.002, "maxls": 30})
    return result.x, -result.fun


class OffsetField:
    """Gaussian spatial prior with per-contact likelihoods supplied by quadrature."""

    def __init__(self, xyz, means, variances):
        self.distance2 = cdist(xyz, xyz, "sqeuclidean")
        n = len(xyz)
        self.site_precision = np.zeros(n)
        self.site_linear = np.zeros(n)
        self.mean = np.zeros(n)
        self.sigma = np.full(n, 8.)
        good = variances < 5
        if np.count_nonzero(good) < 12:
            self.covariance = self.kernel(4., 9., 3.)
        else:
            squared_distances = self.distance2[np.ix_(good, good)]
            values = means[good]
            measurement = np.maximum(variances[good], 0.12)

            def objective(params):
                spatial, length, nugget = np.exp(params)
                correlation = spatial ** 2 * np.exp(-squared_distances / (2 * length ** 2))
                covariance = correlation + 9.
                covariance.flat[::len(values) + 1] += nugget ** 2 + measurement
                cholesky = cho_factor(covariance, lower=True, check_finite=False)
                inverse = cho_solve(cholesky, np.eye(len(values)), check_finite=False)
                alpha = inverse @ values
                score = 0.5 * (values @ alpha) + np.log(np.diag(cholesky[0])).sum()
                residual = inverse - np.outer(alpha, alpha)
                slopes = np.array([
                    np.sum(residual * correlation),
                    0.5 * np.sum(residual * correlation * squared_distances / length ** 2),
                    nugget ** 2 * np.trace(residual),
                ])
                regularizer = (params - np.log([4., 10., 2.5])) / [1.3, 0.6, 1.2]
                return score + 0.5 * (regularizer @ regularizer), (
                    slopes + regularizer / [1.3, 0.6, 1.2]
                )

            fit = minimize(
                objective, np.log([4., 10., 2.5]), jac=True, method="L-BFGS-B",
                bounds=np.log([[0.3, 13.], [3.5, 26.], [0.7, 10.]]),
                options={"maxiter": 35},
            )
            self.covariance = self.kernel(*np.exp(fit.x))
        self.precision = cho_solve(cho_factor(self.covariance, lower=True),
                                   np.eye(n), check_finite=False)

    def kernel(self, spatial, length, nugget):
        covariance = 9. + spatial ** 2 * np.exp(-self.distance2 / (2 * length ** 2))
        covariance.flat[::len(covariance) + 1] += nugget ** 2
        return covariance

    def update(self, model, arrivals, damping=0.7):
        for _ in range(3):
            _, _, post_mean, post_var = model.evaluate(arrivals, moments=True)
            cavity_precision = 1. / self.sigma ** 2
            new_precision = 1. / post_var - cavity_precision
            new_linear = post_mean / post_var - self.mean * cavity_precision
            # Broad or multimodal posteriors carry little information about
            # nearby contacts. Use only positive Gaussian site precisions.
            informative = new_precision > 0.01
            new_precision = np.where(informative, new_precision, 0.)
            new_linear = np.where(informative, new_linear, 0.)
            self.site_precision += damping * (new_precision - self.site_precision)
            self.site_linear += damping * (new_linear - self.site_linear)
            combined = self.precision.copy()
            combined.flat[::len(combined) + 1] += self.site_precision
            posterior = cho_solve(cho_factor(combined, lower=True), np.eye(len(combined)),
                                  check_finite=False)
            full_mean = posterior @ self.site_linear
            full_precision = 1. / posterior.diagonal()
            marginal_precision = np.maximum(full_precision - self.site_precision, 1.e-6)
            self.mean = (full_mean * full_precision - self.site_linear) / marginal_precision
            self.sigma = np.sqrt(1. / marginal_precision)
            model.offset_prior(self.mean, self.sigma)

    def apply(self, model):
        model.offset_prior(self.mean, self.sigma)

    def copy_prior(self):
        other = copy(self)
        other.site_precision = np.zeros_like(self.site_precision)
        other.site_linear = np.zeros_like(self.site_linear)
        other.mean = np.zeros_like(self.mean)
        other.sigma = np.sqrt(self.covariance.diagonal())
        return other

    def evidence(self, model, arrivals):
        combined = self.precision + np.diag(self.site_precision)
        chol = cho_factor(combined, lower=True, check_finite=False)
        posterior_mean = cho_solve(chol, self.site_linear, check_finite=False)
        global_normalizer = (
            0.5 * self.site_linear @ posterior_mean - np.log(np.diag(chol[0])).sum()
        )
        # Remove the Gaussian site normalizers and replace them with the
        # integrated likelihoods. The prior determinant is shared by the foci.
        cavity_precision = 1. / self.sigma ** 2
        cavity_linear = self.mean * cavity_precision
        combined_precision = cavity_precision + self.site_precision
        site_normalizers = 0.5 * (
            np.log(cavity_precision / combined_precision)
            + (cavity_linear + self.site_linear) ** 2 / combined_precision
            - cavity_linear * self.mean
        )
        return global_normalizer + (
            model.evaluate(arrivals)[0] - site_normalizers
        ).sum()


def infer(case, coeff):
    with threadpool_limits(limits=1):
        return fit_subject(case, Wall(case, coeff))


def fit_subject(case, wall):
    probes = case["probes"]
    foci = np.sort(case["foci"])
    picks = case["picks"]
    reference = wall.distances(np.ones(6), probes)[:, case["contacts"]].T
    useful = reference > 10
    observed = np.median(picks[:, 1:, :], axis=-1) - 6
    scale = np.median(observed[useful] / reference[useful]) if useful.any() else 1.
    slowness = np.full(6, np.clip(scale, MIN_SLOWNESS, MAX_SLOWNESS))
    p, dropout = .5, .13
    for blur, steps in [(7., 45), (2.5, 48), (0.85, 55)]:
        model = Deflections(picks[:, 1:], blur, p, dropout)
        slowness, _ = fit_slowness(wall, model, probes, slowness, steps, shrink=.13)
        p, dropout = model.rates(wall.arrivals(slowness, probes)[0])
        model.set_rates(p, dropout)
        slowness, _ = fit_slowness(wall, model, probes, slowness, steps // 2, shrink=.13)
        p, dropout = model.rates(wall.arrivals(slowness, probes)[0])

    model = Deflections(picks, 1.75, p, dropout)
    probe_times = wall.arrivals(slowness, probes)[0]
    focus_times = 6 + wall.distances(slowness, foci)[:, case["contacts"]]
    arrivals = np.column_stack((focus_times[0], probe_times))
    scores = np.empty(len(foci))
    for index, times in enumerate(focus_times):
        arrivals[:, 0] = times
        scores[index] = model.evaluate(arrivals)[0].sum()
    ranking = np.argsort(-scores, kind="stable")
    candidates = []
    for index in ranking[:10]:
        if len(candidates) >= 4 and scores[ranking[0]] - scores[index] > 37:
            break
        sources = np.r_[foci[index], probes]
        fitted, score = fit_slowness(wall, model, sources, slowness, 35, shrink=.07)
        candidates.append((score, sources, fitted))
    candidates.sort(key=lambda result: -result[0])

    model = Deflections(picks, 0.60, p, dropout)
    refined = []
    for _, sources, fitted in candidates[:5]:
        fitted, score = fit_slowness(wall, model, sources, fitted, 50)
        refined.append((score, sources, fitted))
    refined.sort(key=lambda result: -result[0])
    _, sources, fitted = refined[0]
    arrivals = wall.arrivals(fitted, sources)[0]
    p, dropout = model.rates(arrivals)
    model.set_rates(p, dropout)
    fitted, _ = fit_slowness(wall, model, sources, fitted, 30)
    arrivals = wall.arrivals(fitted, sources)[0]
    _, _, means, variances = model.evaluate(arrivals, moments=True)
    offset = OffsetField(case["xyz"][case["contacts"]], means, variances)
    offset.update(model, arrivals)

    # Resolve close foci under the same offset prior and likelihood.
    model = Deflections(picks, 0.30, p, dropout)
    close = []
    for score, candidate, start in refined[:3]:
        if refined[0][0] - score > 23:
            break
        if candidate[0] == sources[0]:
            start = fitted
            field = offset
        else:
            field = offset.copy_prior()
        field.apply(model)
        for _ in range(2):
            start, _ = fit_slowness(wall, model, candidate, start, 40)
            candidate_arrivals = wall.arrivals(start, candidate)[0]
            field.update(model, candidate_arrivals)
        close.append((field.evidence(model, candidate_arrivals), candidate, start, field))
    _, sources, fitted, offset = max(close, key=lambda result: result[0])
    arrivals = wall.arrivals(fitted, sources)[0]
    offset.apply(model)
    p, dropout = model.rates(arrivals)

    model = Deflections(picks, 0.20, p, dropout)
    offset.apply(model)
    for _ in range(2):
        fitted, _ = fit_slowness(wall, model, sources, fitted, 45)
        arrivals = wall.arrivals(fitted, sources)[0]
        offset.update(model, arrivals)
    model = PreciseDeflections(model, picks)
    offset.apply(model)
    for _ in range(3):
        fitted = fit_precise(wall, model, sources, fitted)
        arrivals = wall.arrivals(fitted, sources)[0]
        offset.update(model, arrivals)
    probabilities = model.probabilities(arrivals)
    ranks = probabilities[..., 4:].argmax(axis=-1)
    confidence = np.take_along_axis(probabilities[..., 4:], ranks[..., None],
                                    axis=-1)[..., 0]
    ranks[confidence < 0.50] = -1
    return int(sources[0]), np.clip(fitted ** -2, 0.1, 2.0), ranks


@njit(inline="always")
def normal_interval(a, b):
    scale = 1. / sqrt(2.)
    if a > 0.:
        return 0.5 * (erfc(a * scale) - erfc(b * scale))
    return 0.5 * (erfc(-b * scale) - erfc(-a * scale))


@njit
def exact_integrals(center, relative, prior_mean, prior_sigma, weights, jitter):
    """Integrate the piecewise Gaussian likelihood over the contact offset."""
    count, beats = center.shape
    evidence = np.zeros(count)
    jac = np.zeros_like(center)
    first = np.zeros(count)
    second = np.zeros(count)
    jitter_score = np.zeros(count)
    categories = np.zeros((count, beats, 7))
    event_count = beats * 12
    events = np.empty(event_count)
    residuals = np.empty((beats, 3))
    valid = np.empty((beats, 3), np.int32)
    local_residual = np.empty(beats)
    category = np.empty(beats, np.int32)
    endpoints = (-27., -4., 4., 27.)
    inv_jitter2 = 1. / jitter ** 2
    gaussian_scale = 23. / (sqrt(2. * pi) * jitter)

    for i in range(count):
        for beat in range(beats):
            for rank in range(3):
                value = relative[i, beat, rank] - center[i, beat]
                residuals[beat, rank] = value
                for event in range(4):
                    events[12 * beat + 4 * rank + event] = value + endpoints[event]
        order = np.argsort(events)
        valid[:, :] = 0
        for j in range(event_count - 1):
            index = order[j]
            beat = index // 12
            rank = index % 12 // 4
            event = index % 4
            if event == 0:
                valid[beat, rank] = 1
            elif event == 2:
                valid[beat, rank] = -1
            else:
                valid[beat, rank] = 0

            lower = events[index]
            upper = events[order[j + 1]]
            if lower >= upper:
                continue
            product = 1.
            num_local = 0
            sum_local = 0.
            for k in range(beats):
                invalid = 0
                positive = 0
                rank_local = -1
                for r in range(3):
                    state = valid[k, r]
                    if state == 0:
                        invalid += 1
                        rank_local = r
                    elif state == 1:
                        positive += 1
                if invalid > 1:
                    product = 0.
                    break
                if invalid == 1:
                    category[k] = 4 + rank_local
                    local_residual[k] = residuals[k, rank_local]
                    num_local += 1
                    sum_local += local_residual[k]
                    product *= gaussian_scale
                else:
                    category[k] = positive
                product *= weights[category[k]]
            if product <= 0.:
                continue

            prior_precision = 1. / prior_sigma[i] ** 2
            spread = 1. / sqrt(prior_precision + num_local * inv_jitter2)
            mean = spread ** 2 * (prior_mean[i] * prior_precision + sum_local * inv_jitter2)
            a = (lower - mean) / spread
            b = (upper - mean) / spread
            if a > 11. or b < -11.:
                continue
            square = (mean - prior_mean[i]) ** 2 * prior_precision
            for k in range(beats):
                if category[k] >= 4:
                    square += (mean - local_residual[k]) ** 2 * inv_jitter2
            normalization = product * spread / prior_sigma[i] * np.exp(-0.5 * square)
            mass = normalization * normal_interval(a, b)
            if mass <= 0.:
                continue
            density_a = normalization * np.exp(-0.5 * a ** 2) / sqrt(2. * pi)
            density_b = normalization * np.exp(-0.5 * b ** 2) / sqrt(2. * pi)
            centered_first = spread * (density_a - density_b)
            centered_second = spread ** 2 * (mass + a * density_a - b * density_b)
            evidence[i] += mass
            first[i] += mean * mass + centered_first
            second[i] += mean ** 2 * mass + 2 * mean * centered_first + centered_second
            jac[i, index // 12] += density_a / spread
            jac[i, order[j + 1] // 12] -= density_b / spread
            for k in range(beats):
                categories[i, k, category[k]] += mass
                if category[k] >= 4:
                    difference = local_residual[k] - mean
                    jac[i, k] += (difference * mass - centered_first) * inv_jitter2
                    rss = (difference ** 2 * mass - 2 * difference * centered_first
                           + centered_second)
                    jitter_score[i] += rss * inv_jitter2 - mass
    return evidence, jac, first, second, jitter_score, categories


class PreciseDeflections:
    def __init__(self, soft_model, picks, jitter=0.50):
        self.soft_model = soft_model
        self.anchor = soft_model.anchor
        self.relative = picks - self.anchor[..., None]
        self.jitter = jitter
        self.weights = soft_model.weights
        self.mix = 0.015

    def offset_prior(self, mean, sigma):
        self.mean = mean
        self.sigma = sigma
        self.soft_model.offset_prior(mean, sigma)

    def integrals(self, arrivals, jitter):
        return exact_integrals(arrivals - self.anchor, self.relative, self.mean,
                               self.sigma, self.weights, jitter)

    def score(self, arrivals, jitter, moments=False):
        mass, jac, first, second, jitter_score, _ = self.integrals(arrivals, jitter)
        scores, soft_jac, soft_mean, soft_var = self.soft_model.evaluate(
            arrivals, moments=moments, floor=1.e-13
        )
        soft_mass = np.exp(scores) * self.mix
        exact_weight = 1 - self.mix
        total = exact_weight * mass + soft_mass
        jac = (exact_weight * jac + soft_mass[:, None] * soft_jac) / total[:, None]
        if moments:
            mean = (exact_weight * first + soft_mass * soft_mean) / total
            variance = np.maximum(
                0.02, (exact_weight * second + soft_mass * (soft_var + soft_mean ** 2))
                / total - mean ** 2
            )
        else:
            mean, variance = soft_mean, soft_var
        return np.log(total), jac, mean, variance, exact_weight * jitter_score / total

    def evaluate(self, arrivals, moments=False):
        return self.score(arrivals, self.jitter, moments)[:4]

    def probabilities(self, arrivals):
        mass, _, _, _, _, categories = self.integrals(arrivals, self.jitter)
        soft_score = self.soft_model.evaluate(arrivals, floor=1.e-13)[0]
        soft_prob = self.soft_model.probabilities(arrivals)
        soft_mass = np.exp(soft_score) * self.mix
        return ((1 - self.mix) * categories + soft_mass[:, None, None] * soft_prob
                ) / ((1 - self.mix) * mass + soft_mass)[:, None, None]


def fit_precise(wall, model, sources, initial):
    # The softness component keeps a finite likelihood while the optimizer
    # crosses hard support boundaries and fits the subject's jitter scale.
    def objective(params):
        arrivals, features = wall.arrivals(params[:6], sources)
        scores, slopes, _, _, jitter_score = model.score(arrivals, np.exp(params[6]))
        shift = (params[6] - np.log(.50)) / .22
        return (-scores.sum() + 0.5 * shift ** 2,
                np.r_[-np.einsum("mb,mbk->k", slopes, features),
                      -jitter_score.sum() + shift / .22])

    result = minimize(objective, np.r_[initial, np.log(model.jitter)], jac=True,
                      method="L-BFGS-B",
                      bounds=[(MIN_SLOWNESS, MAX_SLOWNESS)] * 6
                      + [(np.log(.35), np.log(.65))],
                      options={"maxiter": 58, "ftol": 1.e-10, "gtol": 0.002, "maxls": 35})
    model.jitter = np.exp(result.x[6])
    return result.x[:6]
