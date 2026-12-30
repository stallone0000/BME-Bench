cat >> /dev/null <<'EOF'
EOF
python3 - <<'PY'
from pathlib import Path
p=Path('integral_transform.py')
s=p.read_text()
s=s.replace('    raise NotImplementedError','''    first, second = edges.T
    displacement = xyz[second] - xyz[first]
    squared_length = np.einsum("ei,ei->e", displacement, displacement)

    def endpoint_coefficients(nodes):
        directional_moment = np.einsum(
            "ei,eij,ej->e", displacement, moment[nodes], displacement
        )
        length = np.sqrt(squared_length - 0.8 * directional_moment)
        return length[:, None] * fractions[nodes]

    return (endpoint_coefficients(first) + endpoint_coefficients(second)) / 1.5''')
p.write_text(s)
PY
cat > activation_fit.py <<'EOF'
"""Shortest-path sensitivities and the likelihood of sorted deflections."""

import numpy as np
from numba import njit
from scipy.linalg import cho_factor, cho_solve
from scipy.ndimage import gaussian_filter1d
from scipy.optimize import minimize
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import dijkstra
from scipy.spatial.distance import cdist
from scipy.special import ndtr, roots_legendre
from threadpoolctl import threadpool_limits


MIN_SLOWNESS = 1 / np.sqrt(2.0)
MAX_SLOWNESS = 1 / np.sqrt(0.1)


@njit
def path_coefficients(distances, predecessors, indptr, neighbors, edge_ids, coeff):
    paths = np.zeros((len(distances), 6))
    for node in np.argsort(distances):
        parent = predecessors[node]
        if parent < 0:
            continue
        for arc in range(indptr[node], indptr[node + 1]):
            if neighbors[arc] == parent:
                paths[node] = paths[parent] + coeff[edge_ids[arc]]
                break
    return paths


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
        self.graph.data[:] = (self.coeff @ slowness)[self.edge_ids]
        return dijkstra(self.graph, directed=True, indices=sources,
                        return_predecessors=derivatives)

    def arrivals(self, slowness, sources):
        distance, predecessors = self.distances(slowness, sources, derivatives=True)
        features = np.stack([
            path_coefficients(row, parent, self.graph.indptr, self.graph.indices,
                              self.edge_ids, self.coeff)[self.contacts]
            for row, parent in zip(distance, predecessors)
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
EOF
