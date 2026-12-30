"""Exact population search, calibration, and assay-aware archive selection."""

import ctypes
from pathlib import Path
import subprocess
import tempfile

import numpy as np
from scipy.optimize import minimize
from scipy.special import logsumexp
from threadpoolctl import threadpool_limits


def _load_search():
    source = Path(__file__).with_name("lineage_search.cpp")
    binary = source.with_suffix(".so")
    try:
        library = ctypes.CDLL(str(binary))
    except OSError:
        # Keep the source usable when the workspace moves to a different CPU.
        with tempfile.TemporaryDirectory() as directory:
            local = Path(directory) / binary.name
            subprocess.run(
                ["g++", "-std=c++20", "-O3", "-DNDEBUG", "-shared", "-fPIC",
                 str(source), "-o", str(local)],
                check=True,
            )
            library = ctypes.CDLL(str(local))
    pointer = ctypes.c_void_p
    search = library.lineage_population
    search.argtypes = [ctypes.c_int, ctypes.c_int, pointer, pointer, pointer, ctypes.c_int]
    search.restype = ctypes.c_int
    return search


_SEARCH = _load_search()


def _probabilities(cost):
    values = np.exp(cost.min() - cost)
    return values / values.sum()


def _population(tree, organs):
    adjacency, distances, leaves = (tensor.detach().numpy() for tensor in tree)
    k, w = leaves.shape
    n = len(adjacency) - w
    children = np.arange(1, n + w)
    parent = np.ascontiguousarray(adjacency.argmax(axis=0), dtype=np.int32)
    witness_sites = leaves.argmax(axis=0)
    witness_mask = np.zeros(n, dtype=np.int32)
    np.bitwise_or.at(witness_mask, parent[n:], 1 << witness_sites)
    labels = np.empty((12000, n), dtype=np.uint8)
    count = _SEARCH(n, k, parent.ctypes.data, witness_mask.ctypes.data,
                    labels.ctypes.data, len(labels))
    if count > len(labels):
        raise ValueError("Eligible population exceeds the supported limit")
    labels = labels[:count].copy()

    a = labels[:, parent[1:]]
    b = np.empty_like(a)
    b[:, :n - 1] = labels[:, 1:]
    b[:, n - 1:] = witness_sites
    moved = a != b
    migrations = moved.sum(axis=1)
    route = a * k + b
    route_bits = np.left_shift(np.uint64(1), route.astype(np.uint64))
    route_bits[~moved] = 0
    route_sets = np.bitwise_or.reduce(route_bits, axis=1)
    distinct = np.zeros(count, dtype=np.int32)
    for j in range(k*k):
        distinct += ((route_sets >> j) & 1).astype(np.int32)

    recurring = np.zeros(count, dtype=np.int32)
    # A migrating edge is recurrent if its route occurs below its child.
    below = np.zeros((count, n), dtype=np.uint64)
    for edge in range(n - 1, len(children)):
        below[:, parent[edge + 1]] |= route_bits[:, edge]
    for node in range(n - 1, 0, -1):
        incoming = route_bits[:, node - 1]
        recurring += (below[:, node] & incoming) != 0
        below[:, parent[node]] |= below[:, node] | incoming

    seeders = np.zeros((count, n), dtype=bool)
    outgoing_sites = np.zeros((count, k), dtype=bool)
    rows = np.arange(count)[:, None]
    np.logical_or.at(seeders, (rows, parent[1:]), moved)
    np.logical_or.at(outgoing_sites, (rows, a), moved)
    x = np.column_stack((migrations, distinct + recurring, outgoing_sites.sum(axis=1)))

    g = (moved @ -np.log(0.01 + distances[parent[1:], children])) / migrations
    primary = moved & (a == 0)
    penalties = -np.log(0.01 + organs.detach().numpy())
    o = (primary * penalties[b]).sum(axis=1) / primary.sum(axis=1)
    return labels, b, route, moved, seeders, x, g, o, parent[1:], k


def _calibrate(populations):
    data = []
    for _, _, _, _, _, x, g, o, _, _ in populations:
        targets = (_probabilities(7*g) + _probabilities(4*o)) * 0.5
        scores, counts = np.unique(x, axis=0, return_counts=True)
        data.append((scores - targets @ x, np.log(counts)))

    def objective(theta):
        loss = 0.04 * (theta @ theta)
        gradient = 0.08 * theta
        for scores, counts in data:
            logits = counts - scores @ theta
            normalizer = logsumexp(logits)
            loss += normalizer / len(data)
            gradient -= (np.exp(logits - normalizer) @ scores) / len(data)
        return loss, gradient

    solution = minimize(
        objective, np.full(3, 1/3), jac=True, method="SLSQP", bounds=[(0, 1)] * 3,
        constraints=[{"type": "eq", "fun": lambda t: t.sum() - 1,
                      "jac": lambda t: np.ones(3)}],
        options={"ftol": 1e-13, "maxiter": 100},
    )
    theta = np.clip(solution.x, 0, 1)
    theta /= theta.sum()
    # Polish on the active simplex face. The signature probabilities use
    # theta as well, so solve the stationarity equations beyond the SLSQP
    # objective tolerance.
    for _ in range(8):
        loss, gradient = objective(theta)
        active = theta > 1e-12
        active |= gradient < gradient[active].min() - 1e-11
        basis = np.eye(3)[active]
        tangent = (basis[:-1] - basis[-1]).T
        projected = tangent.T @ gradient
        if not len(projected) or np.max(np.abs(projected)) < 1e-12:
            break
        hessian = 0.08 * (tangent.T @ tangent)
        for scores, counts in data:
            probability = _probabilities(scores @ theta - counts)
            local = scores @ tangent
            local -= probability @ local
            hessian += ((local.T * probability) @ local) / len(data)
        direction = -tangent @ np.linalg.solve(hessian, projected)
        falling = direction < 0
        step = min(1., float(np.min(-theta[falling] / direction[falling])))
        if step < 1e-13:
            break
        trial = np.maximum(theta + step * direction, 0.)
        trial /= trial.sum()
        while objective(trial)[0] > loss + 1e-14 and step > 1e-9:
            step *= 0.5
            trial = np.maximum(theta + step * direction, 0.)
            trial /= trial.sum()
        theta = trial
    return theta


def _signatures(seeders):
    signature = np.zeros(len(seeders), dtype=np.int8)
    for _ in range(3):
        splits = np.zeros(seeders.shape[1], dtype=np.int64)
        for group in np.unique(signature):
            members = seeders[signature == group]
            positives = members.sum(axis=0)
            splits += positives * (len(members) - positives)
        signature = 2 * signature + seeders[:, splits.argmax()]
    return signature


def _assay_metric(signatures, masses):
    bits = (signatures[:, None] >> np.arange(2, -1, -1)) & 1
    positive = np.where(bits[None, :, :],
                        np.array([0.95, 0.54])[:, None, None],
                        np.array([0.04, 0.12])[:, None, None])
    quality = np.array([0.72, 0.28])
    coefficients = []
    for depth in range(4):
        for word in range(1 << depth):
            likelihood = np.ones((2, len(masses)))
            outcomes = [(word >> i) & 1 for i in range(depth - 1, -1, -1)]
            order = (0, 2, 1) if outcomes and outcomes[0] else (0, 1, 2)
            used = 0
            for marker, answer in zip(order, outcomes):
                rate = 0.74**used * positive[:, :, marker]
                likelihood *= rate if answer else 1 - rate
                used += answer
            probabilities = (quality @ likelihood) * masses
            coefficients.append(probabilities / (probabilities.sum() * np.sqrt(4 << depth)))
    coefficients = np.array(coefficients)
    return coefficients.T @ coefficients


def _features(population):
    labels, destination, route, moved, seeder, _, _, _, parent, k = population
    h, n = labels.shape
    row, edge = np.nonzero(moved)
    routes = np.zeros((h, k*k), dtype=np.int8)
    carriers = np.zeros((h, n*k), dtype=np.int8)
    np.add.at(routes, (row, route[row, edge]), 1)
    np.add.at(carriers, (row, parent[edge]*k + destination[row, edge]), 1)
    i, j = np.triu_indices(n)
    arrays = ((labels[..., None] == np.arange(k)).reshape(h, -1),
              seeder, routes, carriers, seeder[:, i] & seeder[:, j])
    scales = (1/(0.142*np.sqrt(n)), 1/(0.0915*np.sqrt(n)), 1/(0.15*np.sqrt(k)),
              1/(0.113*np.sqrt(n)), np.where(i == j, 1, np.sqrt(2))/(0.0915*n))
    columns = []
    sizes = []
    for array, scale in zip(arrays, scales):
        varies = (array != array[0]).any(axis=0)
        if np.ndim(scale):
            scale = scale[varies]
        part = array[:, varies].astype(np.float32)
        part *= scale
        columns.append(part)
        sizes.append(part.shape[1])
    cuts = np.r_[0, np.cumsum(sizes)]
    return np.ascontiguousarray(np.concatenate(columns, axis=1)), [
        slice(a, b) for a, b in zip(cuts[:-1], cuts[1:])]


class Archive:
    def __init__(self, population, theta):
        labels, _, _, _, seeder, x, g, o, _, _ = population
        signature = _signatures(seeder)
        q = _probabilities(3*(x @ theta) + 2*g + o)
        features, self.measurements = _features(population)
        signatures, inverse = np.unique(signature, return_inverse=True)
        order = np.argsort(inverse, kind="stable")
        self.labels = labels[order]
        self.group = inverse[order]
        self.features = features[order]
        self.mass = np.bincount(inverse, weights=q)
        self.metric = _assay_metric(signatures, self.mass)
        group_bounds = np.r_[0, np.cumsum(np.bincount(inverse))]
        self.slices = [slice(a, b) for a, b in zip(group_bounds[:-1], group_bounds[1:])]
        q = q[order]

        # Center within each signature. A panel with unit conditional weight in
        # each group then has the zero vector as its feature target.
        self.support = []
        for group, rows in enumerate(self.slices):
            vectors = self.features[rows]
            vectors -= (q[rows] / self.mass[group]) @ vectors
            norms = np.einsum("ij,ij->i", vectors, vectors)
            self.support.append(rows.start + int(norms.argmin()))
        self.norms = np.einsum("ij,ij->i", self.features, self.features)
        self.weights = np.ones(len(self.support))
        self.correct()

    def correct(self):
        """Fully reweight the selected histories under the signature constraints."""
        support = np.array(self.support)
        groups = self.group[support]
        vectors = self.features[support].astype(float)
        gram = (vectors @ vectors.T) * self.metric[groups[:, None], groups]
        gram.flat[::len(gram) + 1] += 1e-11
        weights = self.weights.copy()
        free = weights > 1e-12
        incidence = np.eye(len(self.mass))[groups].T
        unit = np.ones(len(self.mass))

        if len(support) > len(unit):
            for _ in range(4 * len(support)):
                active = np.flatnonzero(free)
                constraint = incidence[:, active]
                system = np.block([[gram[np.ix_(active, active)], constraint.T],
                                   [constraint, np.zeros((len(unit), len(unit)))]])
                answer = np.linalg.solve(system, np.r_[np.zeros(len(active)), unit])
                proposal = answer[:len(active)]
                negative = proposal < -1e-12
                if negative.any():
                    step = np.ones(len(active))
                    previous = weights[active]
                    step[negative] = previous[negative] / (previous[negative] - proposal[negative])
                    dropped = step.argmin()
                    weights[active] += step[dropped] * (proposal - previous)
                    weights[active[dropped]] = 0
                    free[active[dropped]] = False
                else:
                    weights[active] = np.maximum(proposal, 0)
                    gradient = gram @ weights + incidence.T @ answer[len(active):]
                    gradient[free] = 0
                    candidate = gradient.argmin()
                    if gradient[candidate] >= -1e-10:
                        break
                    free[candidate] = True

        keep = weights > 1e-11
        self.support = support[keep].tolist()
        self.weights = weights[keep]
        groups = groups[keep]
        self.weights /= np.bincount(groups, weights=self.weights, minlength=len(unit))[groups]
        self._update_residual()

    def _update_residual(self):
        vectors = self.features[self.support].astype(float)
        self.residual = np.zeros((len(self.mass), vectors.shape[1]))
        np.add.at(self.residual, self.group[self.support], self.weights[:, None] * vectors)
        self.gradient = self.metric @ self.residual

    def _errors(self, residual):
        gradient = self.metric @ residual
        return np.array([np.sqrt(max(0, np.sum(residual[:, part] * gradient[:, part])))
                         for part in self.measurements])

    def _projected_proposal(self, excluded):
        """Rank additions after accounting for the current weight degrees of freedom."""
        groups = self.group[self.support]
        representatives = self.features[self.support].astype(float)
        free, anchors = [], []
        for group in range(len(self.mass)):
            slots = np.flatnonzero(groups == group)
            anchor = slots[self.weights[slots].argmax()]
            for slot in slots[slots != anchor]:
                free.append(slot)
                anchors.append(anchor)
        free = np.array(free, dtype=int)
        anchors = np.array(anchors, dtype=int)
        tangent = representatives[free] - representatives[anchors]
        tangent_groups = groups[free]
        tangent_gram = (tangent @ tangent.T) * self.metric[tangent_groups[:, None], tangent_groups]
        tangent_gram.flat[::len(tangent_gram) + 1] += 1e-10
        inverse = np.linalg.inv(tangent_gram) if len(free) else tangent_gram
        tangent_f32 = tangent.T.astype(np.float32)
        best_drop, best = 0., None
        for group, rows in enumerate(self.slices):
            if rows.stop - rows.start < 2:
                continue
            vectors = self.features[rows]
            center = self.residual[group]
            gradient = self.gradient[group]
            slope = center @ gradient - vectors @ gradient.astype(np.float32)
            curvature = self.metric[group, group] * np.maximum(
                self.norms[rows] - 2*(vectors @ center.astype(np.float32)) + center @ center, 1e-12)
            step = np.clip(slope / np.maximum(curvature, 1e-12), 0, 1)
            drop = step * (2*slope - step*curvature)
            if len(free):
                cross = (vectors @ tangent_f32 - center @ tangent.T) * self.metric[group, tangent_groups]
                shift = -cross @ inverse
                projected = np.maximum(curvature + np.sum(cross * shift, axis=1), 1e-12)
                derivatives = np.broadcast_to(-self.weights * (groups == group),
                                              (len(vectors), len(groups))).copy()
                derivatives[:, free] += shift
                for j, anchor in enumerate(anchors):
                    derivatives[:, anchor] -= shift[:, j]
                bound = np.min(self.weights / np.maximum(-derivatives, 1e-15), axis=1)
                step = np.clip(slope / projected, 0, np.minimum(bound, 1))
                drop = np.maximum(drop, step * (2*slope - step*projected))
            for used in [*self.support, excluded]:
                if rows.start <= used < rows.stop:
                    drop[used - rows.start] = 0
            candidate = int(drop.argmax())
            if drop[candidate] > best_drop + 1e-10:
                best_drop = drop[candidate]
                best = rows.start + candidate
        return best

    def _deletion_order(self):
        groups = self.group[self.support]
        vectors = self.features[self.support]
        distances = np.sum((vectors[:, None] - vectors)**2, axis=2)
        distances[(groups[:, None] != groups) | np.eye(len(groups), dtype=bool)] = np.inf
        deletion = distances.min(axis=1) * self.metric[groups, groups] * self.weights**2
        return [slot for slot in np.argsort(deletion, kind="stable") if np.isfinite(deletion[slot])]

    def _remove(self, slot):
        removed = self.support.pop(slot)
        weight = self.weights[slot]
        self.weights = np.delete(self.weights, slot)
        remaining = np.flatnonzero(self.group[self.support] == self.group[removed])
        self.weights[remaining] /= 1 - weight
        self.correct()
        return removed

    def exchange(self, attempts):
        """Try moving a panel slot to another history or signature."""
        if len(self.support) <= len(self.mass):
            return
        baseline = self.snapshot()
        for slot in self._deletion_order()[:attempts]:
            self.restore(baseline)
            removed = self._remove(slot)
            candidate = self._projected_proposal(removed)
            if candidate is None:
                continue
            self.add(candidate)
            self.refine(2)
            trial = self.snapshot()
            if trial[2] @ trial[2] < baseline[2] @ baseline[2] - 1e-9:
                return
        self.restore(baseline)

    def refine(self, sweeps):
        """Exchange representatives, allowing weight to move within the signature."""
        for _ in range(sweeps):
            changed = False
            groups = self.group[self.support]
            for slot, current in enumerate(self.support):
                group = groups[slot]
                rows = self.slices[group]
                metric = self.metric[group, group]
                if rows.stop - rows.start < 2 or metric < 1e-22:
                    continue
                vectors = self.features[rows]
                weight = self.weights[slot]
                old = self.features[current].astype(float)
                peers = np.flatnonzero(groups == group)
                peers = peers[peers != slot]
                gradient = self.gradient[group]

                if len(peers):
                    anchor = peers[self.weights[peers].argmax()]
                    fixed = self.features[self.support[anchor]].astype(float)
                    combined = weight + self.weights[anchor]
                    start_gradient = gradient + metric * weight * (fixed - old)
                    dots = vectors @ np.stack((fixed, start_gradient), axis=1).astype(np.float32)
                    curvature = metric * np.maximum(self.norms[rows] - 2*dots[:, 0] + fixed @ fixed,
                                                    1e-12)
                    slope = fixed @ start_gradient - dots[:, 1]
                    steps = np.clip(slope / curvature, 0, combined)
                    costs = steps * (steps*curvature - 2*slope)
                    base_dir = old - fixed
                    baseline = weight * (metric * weight * (base_dir @ base_dir)
                                         + 2 * (base_dir @ start_gradient))
                else:
                    direction = (2 * (gradient - metric * weight * old)).astype(np.float32)
                    costs = weight * (vectors @ direction + metric * weight * self.norms[rows])
                    baseline = costs[current - rows.start]

                for used in self.support:
                    if rows.start <= used < rows.stop:
                        costs[used - rows.start] = np.inf
                offset = int(costs.argmin())
                if baseline - costs[offset] > 1e-9:
                    candidate = rows.start + offset
                    self.support[slot] = candidate
                    if len(peers):
                        step = float(steps[offset])
                        self.weights[slot] = step
                        self.weights[anchor] = combined - step
                        delta = step * (self.features[candidate] - fixed) + weight * (fixed - old)
                    else:
                        delta = weight * (self.features[candidate] - old)
                    self.residual[group] += delta
                    self.gradient += self.metric[:, group, None] * delta
                    changed = True
            if not changed:
                break
            self.correct()

    def add(self, candidate):
        self.support.append(candidate)
        self.weights = np.r_[self.weights, 2e-12]
        group = self.group[candidate]
        previous = np.flatnonzero(self.group[self.support[:-1]] == group)
        self.weights[previous] *= 1 - self.weights[-1]
        self.correct()

    def snapshot(self):
        return self.support.copy(), self.weights.copy(), self._errors(self.residual)

    def restore(self, state):
        self.support, self.weights, _ = state
        self.support = self.support.copy()
        self.weights = self.weights.copy()
        self._update_residual()

    def profile(self):
        self.refine(3)
        states = {len(self.support): self.snapshot()}
        for _ in range(24):
            if len(self.support) >= min(20, len(self.labels)):
                break
            candidate = self._projected_proposal(-1)
            if candidate is None:
                break
            before = len(self.support)
            self.add(candidate)
            self.refine(2)
            size = len(self.support)
            state = self.snapshot()
            if size not in states or state[2].sum() < states[size][2].sum() - 1e-9:
                states[size] = state
            elif size <= before:
                break
        return states

    def restart(self, budget, rng):
        """Explore an alternative set of representatives within a fixed budget."""
        support = []
        for rows in self.slices:
            distances = self.norms[rows]
            count = min(len(distances), max(2, int(np.sqrt(len(distances)))))
            near = np.argpartition(distances, count - 1)[:count]
            support.append(rows.start + int(rng.choice(near)))
        self.support = support
        self.weights = np.ones(len(support))
        self.correct()
        for _ in range(budget + 3):
            if len(self.support) >= budget:
                break
            candidate = self._projected_proposal(-1)
            if candidate is None:
                break
            self.add(candidate)
            self.refine(1)
        self.refine(4)

    def panel(self):
        return [(self.labels[index].tolist(), float(weight * self.mass[self.group[index]]))
                for index, weight in zip(self.support, self.weights)]


_REGIME_SCALE = np.array([1, 1, 0.15/0.17, 1, 1])
_POOLED_SCALE = np.array([1, 1, 0.15/0.135, 1, 1])


def _portfolio_loss(errors):
    regime = np.sum((errors * _REGIME_SCALE)**8, axis=-1)
    pooled = np.sum((errors * _POOLED_SCALE)**8, axis=-1)
    return regime + 0.35 * pooled


def _priorities(errors):
    return (errors**7) * (_REGIME_SCALE**8 + 0.35 * _POOLED_SCALE**8)


def _allocate(profiles, priorities, capacity):
    """Find the best available patient budgets for a linear error objective."""
    cost = np.full(capacity + 1, np.inf)
    cost[0] = 0
    paths = []
    for profile in profiles:
        new_cost = np.full_like(cost, np.inf)
        choice = np.zeros(capacity + 1, dtype=int)
        for size, state in sorted(profile.items()):
            candidate = cost[:-size] + state[2] @ priorities
            take = candidate < new_cost[size:]
            new_cost[size:][take] = candidate[take]
            choice[size:][take] = size
        paths.append(choice)
        cost = new_cost
    remaining = int(cost.argmin())
    sizes = []
    for choice in reversed(paths):
        size = choice[remaining]
        sizes.append(size)
        remaining -= size
    return np.array(sizes[::-1])


def _allocate_portfolio(profiles, capacity, initial=None):
    priorities = np.ones(5)
    best_loss = np.inf
    if initial is not None:
        initial_mean = np.mean([p[s][2] for p, s in zip(profiles, initial)], axis=0)
        best_loss = _portfolio_loss(initial_mean)
        best_sizes = np.asarray(initial)
    for _ in range(6):
        sizes = _allocate(profiles, priorities, capacity)
        mean = np.mean([p[s][2] for p, s in zip(profiles, sizes)], axis=0)
        loss = _portfolio_loss(mean)
        if loss < best_loss:
            best_loss, best_sizes = loss, sizes
        updated = _priorities(mean)
        if updated.sum() == 0:
            break
        priorities = 0.55 * priorities + 0.45 * (5 * updated / updated.sum())

    sizes = best_sizes
    count = len(sizes)
    # Improve the nonlinear cohort objective by exchanging budget between patients.
    options = np.array([(i, size, *state[2]) for i, p in enumerate(profiles)
                        for size, state in p.items()])
    patient = options[:, 0].astype(int)
    size = options[:, 1].astype(int)
    option_errors = options[:, 2:]
    for _ in range(30):
        errors = np.array([p[s][2] for p, s in zip(profiles, sizes)])
        total = errors.sum(axis=0)
        delta = option_errors - errors[patient]
        cost = size - sizes[patient]
        slack = capacity - sizes.sum()
        losses = _portfolio_loss((total + delta) / count)
        losses[cost > slack] = np.inf
        single = int(losses.argmin())
        best = losses[single]
        change = [single]

        # Pair moves only need to cover purchases that exceed the unused budget.
        buy = np.flatnonzero(cost > slack)
        sell = np.flatnonzero(cost < 0)
        if len(buy) and len(sell):
            pair = _portfolio_loss((total + delta[buy, None] + delta[sell]) / count)
            pair[(cost[buy, None] + cost[sell] > slack)
                 | (patient[buy, None] == patient[sell])] = np.inf
            first, second = np.unravel_index(pair.argmin(), pair.shape)
            if pair[first, second] < best:
                best = pair[first, second]
                change = [buy[first], sell[second]]
        if best >= _portfolio_loss(total / count) - 1e-12:
            break
        sizes[patient[change]] = size[change]
    return sizes


def _balance(archives):
    """Refit each archive with emphasis on the cohort's largest errors."""
    count = len(archives)
    states = [archive.snapshot() for archive in archives]
    total = np.sum([state[2] for state in states], axis=0)
    rng = np.random.default_rng(57421)
    for sweep in range(2):
        alternatives = []
        for i, archive in enumerate(archives):
            original = states[i]
            error = original[2]
            if np.max(error) < 1e-6:
                alternatives.append({len(original[0]): original})
                continue
            priorities = _priorities(total / count)
            scales = np.sqrt(priorities / np.maximum(error, 0.1))
            scales = np.clip(scales / np.max(scales), 0.28, 1.0)
            original_features = archive.features
            archive.features = original_features.copy()
            for part, scale in zip(archive.measurements, scales):
                archive.features[:, part] *= scale
            original_norms = archive.norms
            archive.norms = np.einsum("ij,ij->i", archive.features, archive.features)
            archive.correct()
            archive.refine(3)
            archive.exchange(4)
            if np.linalg.norm(error) > 0.8:
                archive.exchange(4)
            attempts = [archive.snapshot()]
            if np.linalg.norm(error) > 0.8:
                archive.restart(len(original[0]), rng)
                attempts.append(archive.snapshot())
            rest = total - error
            for support, weights, scaled_error in attempts:
                candidate = (support, weights, scaled_error / scales)
                candidate_total = rest + candidate[2]
                if _portfolio_loss(candidate_total / count) < _portfolio_loss(total / count) - 1e-12:
                    states[i] = candidate
                    total = candidate_total
            if sweep == 0:
                selected = states[i]
                size = len(selected[0])
                options = {size: selected}
                archive.restore(selected)
                if size < min(20, len(archive.labels)):
                    addition = archive._projected_proposal(-1)
                    if addition is not None:
                        archive.add(addition)
                        archive.refine(3)
                        support, weights, scaled_error = archive.snapshot()
                        if len(support) > size:
                            options[len(support)] = support, weights, scaled_error / scales
                    archive.restore(selected)
                deletion_order = archive._deletion_order()
                if deletion_order:
                    archive._remove(deletion_order[0])
                    archive.refine(3)
                    support, weights, scaled_error = archive.snapshot()
                    options[len(support)] = support, weights, scaled_error / scales
                alternatives.append(options)
            archive.features = original_features
            archive.norms = original_norms
            archive.restore(states[i])
        if sweep == 0:
            sizes = _allocate_portfolio(alternatives, 12 * count, [len(s[0]) for s in states])
            states = [options[size] for options, size in zip(alternatives, sizes)]
            total = np.sum([state[2] for state in states], axis=0)
            for archive, state in zip(archives, states):
                archive.restore(state)


def infer(trees, organs):
    with threadpool_limits(limits=1, user_api="blas"):
        populations = [_population(tree, organ) for tree, organ in zip(trees, organs, strict=True)]
        theta = _calibrate(populations)
        archives = [Archive(population, theta) for population in populations]
        del populations
        profiles = [archive.profile() for archive in archives]
        sizes = _allocate_portfolio(profiles, 12 * len(archives))
        for archive, profile, size in zip(archives, profiles, sizes):
            archive.restore(profile[size])
        _balance(archives)
        return theta.tolist(), [archive.panel() for archive in archives]
