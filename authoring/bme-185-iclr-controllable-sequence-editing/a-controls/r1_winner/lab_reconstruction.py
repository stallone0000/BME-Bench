"""Paired inference for the released laboratory panel."""

import numpy as np
import torch
from scipy.linalg import solve_triangular
from numba import njit, prange, set_num_threads


# The six balanced states are the signed vectors in this orthogonal basis.
BRIDGE = np.array([[1., 1., 1.], [1., -1., -1.],
                   [-1., 1., -1.], [-1., -1., 1.]])


class Replay:
    def __init__(self, model, batch):
        self.model = model
        self.device = torch.device("cpu")
        self.history = torch.from_numpy(batch["history"])
        self.missing = torch.isnan(self.history)
        self.history = self.history.masked_fill(self.missing, 0.)
        self.calendar = torch.from_numpy(batch["calendar"])
        self.condition = torch.from_numpy(batch["condition"])

    @torch.no_grad()
    def run(self, edits, patients=None):
        # The optional axis batches independent perturbations of the same path.
        edits = torch.from_numpy(np.ascontiguousarray(edits))
        n, visits = edits.shape[:2]
        repetitions = edits.shape[3] if edits.ndim == 4 else 1
        if edits.ndim == 4:
            edits = edits.permute(0, 3, 1, 2).reshape(-1, visits, 3)
        history, missing = self.history, self.missing
        calendar, condition = self.calendar, self.condition
        if patients is not None:
            history, missing = history[patients], missing[patients]
            calendar, condition = calendar[patients], condition[patients]
        if repetitions > 1:
            history, missing, calendar, condition = (
                x.repeat_interleave(repetitions, dim=0)
                for x in (history, missing, calendar, condition)
            )
        unedited = torch.full((n * repetitions, 8), torch.nan, dtype=torch.float64)
        observed = torch.zeros((n * repetitions, visits, 8), dtype=torch.bool)
        missing = torch.cat((missing, observed), dim=1)
        rows = list(history.unbind(dim=1))
        keys = ("year", "month", "day", "time")
        for t in range(visits):
            dates = {key: calendar[:, t:t + 6, c] for c, key in enumerate(keys)}
            next_date = {key: calendar[:, t + 6:t + 7, c] for c, key in enumerate(keys)}
            panel, _ = self.model.inference_edit(
                unedited, torch.stack(rows[t:t + 6], dim=1), missing[:, t:t + 6],
                dates, next_date, condition[:, t], True, self.device,
            )
            panel[:, :3] *= edits[:, t].exp()
            rows.append(panel)
        panels = torch.stack(rows[6:], dim=1)
        if repetitions > 1:
            panels = panels.reshape(n, repetitions, visits, 8).permute(0, 2, 3, 1)
        return panels.numpy()

    def linearize(self, edits):
        n, visits, _ = edits.shape
        dimension = 3 * visits
        step = 2.e-5
        perturbation = (step * np.eye(dimension)).reshape(visits, 3, dimension)
        result = []
        jacobian = []
        for start in range(0, n, 24):
            patients = np.arange(start, min(start + 24, n))
            center = edits[patients]
            probes = np.concatenate((center[..., None], center[..., None] + perturbation), axis=-1)
            paths = self.run(probes, patients)
            base = paths[..., 0]
            result.append(base)
            jacobian.append((paths[..., 1:] - base[..., None]) / step)
        return np.concatenate(result), np.concatenate(jacobian)


class Assays:
    """Compose pooling, per-channel chamber memory and downstream exchange."""

    def __init__(self, batch):
        n, rows, visits = batch["mix"].shape
        self.n = n
        self.rows = rows
        chamber = np.zeros((n, 8, visits))
        intercept = np.ones((n, 8))
        weights = np.empty((n, rows, visits))
        constant = np.empty((n, rows))
        ports = np.arange(n)
        for m, labs in enumerate(batch["channel"].T):
            retain = batch["retain"][:, m]
            storage = chamber[ports, labs] * retain[:, None]
            storage += batch["mix"][:, m] * (1. - retain[:, None])
            chamber[ports, labs] = storage
            intercept[ports, labs] *= retain
            weights[:, m] = storage
            constant[:, m] = intercept[ports, labs]
        self.weights = weights
        self.constant = self.exchange(constant, batch["exchange"])
        self.port_exchange = batch["exchange"]
        self.labs = batch["channel"]
        self.bias = batch["bias"].reshape(n, rows, -1, 4) @ BRIDGE
        self.slope = batch["slope"].reshape(n, rows, -1, 4) @ BRIDGE
        self.sigma = batch["sigma"]
        self.reading = batch["log_reading"]

    @staticmethod
    def exchange(values, fraction):
        neighbor = np.arange(values.shape[0]) ^ 1
        return (1. - fraction) * values + fraction * values[neighbor]

    def linearize(self, panels, panel_jacobian):
        n, rows = self.n, self.rows
        visits = panels.shape[1]
        ports = np.arange(n)[:, None]
        picked = panels.transpose(0, 2, 1)[ports, self.labs]
        stored = np.einsum("nmt,nmt->nm", self.weights, picked)
        ratio = self.constant + self.exchange(stored, self.port_exchange)
        picked_jacobian = panel_jacobian.transpose(0, 2, 1, 3)[ports, self.labs]
        gradient = np.einsum("nmt,nmtd->nmd", self.weights, picked_jacobian)
        denominator = ratio[..., None]
        exchange = self.port_exchange[..., None]
        local = (1. - exchange) * gradient / denominator
        remote = exchange * gradient[np.arange(n) ^ 1] / denominator
        jacobian = np.concatenate((
            np.concatenate((local[::2], remote[::2]), axis=2),
            np.concatenate((remote[1::2], local[1::2]), axis=2),
        ), axis=1)
        return np.log(ratio), jacobian.reshape(n // 2, 2 * rows, 6 * visits)

    def system(self, log_ratio, jacobian, center, states, factor):
        pairs = self.n // 2
        rows = 2 * self.rows
        jacobian = jacobian.copy()
        design = (self.bias + log_ratio[..., None, None] * self.slope).reshape(pairs, rows, -1)
        if states is not None:
            adjustment = self.slope.reshape(pairs, rows, -1) @ states[..., None]
            jacobian *= 1. + adjustment
        center_response = (jacobian @ center.reshape(pairs, -1, 1)).squeeze(-1)
        offset = (self.reading - log_ratio).reshape(pairs, rows) + center_response
        whiten = 1. / self.sigma.reshape(pairs, rows)
        return (offset * whiten, design * whiten[..., None],
                (jacobian @ factor) * whiten[..., None])


def block_factor(factor):
    n, dimension, _ = factor.shape
    result = np.zeros((n // 2, dimension * 2, dimension * 2))
    result[:, :dimension, :dimension] = factor[::2]
    result[:, dimension:, dimension:] = factor[1::2]
    return result


def marginal_system(response, design, jacobian):
    # Integrate the independent Gaussian innovations of both patients.
    rows = response.shape[-1]
    covariance = jacobian @ jacobian.transpose(0, 2, 1)
    covariance += np.eye(rows)
    lower = np.linalg.cholesky(covariance)
    whitened = np.empty((len(response), rows, design.shape[-1] + 1))
    for p in range(len(response)):
        rhs = np.column_stack((response[p], design[p]))
        whitened[p] = solve_triangular(lower[p], rhs, lower=True, check_finite=False)
    target, basis = whitened[..., 0], whitened[..., 1:]
    return lower, target, basis


def continuous_fit(response, design, jacobian, factor):
    covariance = jacobian @ jacobian.transpose(0, 2, 1)
    covariance += (design @ design.transpose(0, 2, 1)) / 3.
    covariance += np.eye(response.shape[1])
    dual = np.linalg.solve(covariance, response[..., None])
    states = (design.transpose(0, 2, 1) @ dual)[..., 0] / 3.
    edits = (factor @ (jacobian.transpose(0, 2, 1) @ dual))[..., 0]
    return edits.reshape(-1, factor.shape[1] // 6, 3), states


def bridge_totals(size):
    counts = {(0, 0, 0): 1}
    for _ in range(size):
        extended = {}
        for total, count in counts.items():
            for axis in range(3):
                for sign in (1, -1):
                    changed = list(total)
                    changed[axis] += sign
                    key = tuple(changed)
                    extended[key] = extended.get(key, 0) + count
        counts = extended
    return np.array(list(counts), dtype=np.float64), np.log(list(counts.values()))


def initialize_bridges(batch_bias, response, design, jacobian, states, candidates=8):
    """Rank common reference totals after integrating approximate individual responses."""
    pairs, rows, columns = design.shape
    groups = columns // 3
    if groups not in (12, 24, 36) or rows != 40 * (groups // 12):
        return np.broadcast_to(states[:, None], (pairs, candidates, columns)).copy(), None
    port_rows = rows // 2
    strong = (np.abs(batch_bias).reshape(pairs, rows, groups, 4) > .030).any(axis=(1, 3))
    result = np.broadcast_to(states[:, None], (pairs, candidates, columns)).copy()
    catalogs = {size: bridge_totals(size) for size in (4, 5, 6)}
    for p in range(pairs):
        for release in range(groups // 12):
            first = release * 12
            bright = [np.flatnonzero(strong[p, b:b + 6]) + b for b in (first, first + 6)]
            if any(len(bank) not in catalogs for bank in bright):
                continue
            a = np.arange(release * 20, release * 20 + 20)
            obs = np.concatenate((a, a + port_rows))
            all_columns = design[p, obs].reshape(40, groups, 3)
            means = [all_columns[:, bank].mean(axis=1) for bank in bright]
            remaining = all_columns.copy()
            for bank, mean in zip(bright, means):
                remaining[:, bank] -= mean[:, None]
            remaining = remaining.reshape(40, -1)
            x = jacobian[p, obs]
            covariance = np.eye(40) + x @ x.T + remaining @ remaining.T / 3.
            lower = np.linalg.cholesky(covariance)
            data = solve_triangular(
                lower, np.column_stack((response[p, obs], *means)), lower=True, check_finite=False,
            )
            totals1, prior1 = catalogs[len(bright[0])]
            totals2, prior2 = catalogs[len(bright[1])]
            pred1 = totals1 @ data[:, 1:4].T
            pred2 = totals2 @ data[:, 4:7].T
            distance = pred1 @ pred2.T
            distance += (.5 * (pred1**2).sum(axis=1) - pred1 @ data[:, 0] - prior1)[:, None]
            distance += (.5 * (pred2**2).sum(axis=1) - pred2 @ data[:, 0] - prior2)[None, :]
            best = np.argsort(distance, axis=None)[:candidates]
            for replica, candidate in enumerate(best):
                indices = divmod(candidate, len(totals2))
                for bank, (totals, index) in zip(bright, zip((totals1, totals2), indices)):
                    total = totals[index].astype(int)
                    preference = states[p].reshape(groups, 3)[bank]
                    assigned = np.zeros((len(bank), 3))
                    available = np.ones(len(bank), dtype=bool)
                    for axis, count in enumerate(total):
                        if count:
                            sign = np.sign(count)
                            for _ in range(abs(count)):
                                pick = np.argmax(np.where(available, sign * preference[:, axis], -np.inf))
                                assigned[pick, axis] = sign
                                available[pick] = False
                    while available.any():
                        scores = preference[available]
                        difference = scores[:, None] - scores[None, :]
                        i, j, axis = np.unravel_index(np.argmax(np.where(
                            np.eye(len(scores), dtype=bool)[..., None], -np.inf, difference,
                        )), difference.shape)
                        i, j = np.flatnonzero(available)[[i, j]]
                        assigned[i, axis] = 1.
                        assigned[j, axis] = -1.
                        available[[i, j]] = False
                    result[p, replica].reshape(groups, 3)[bank] = assigned
    return result, strong


@njit(inline="always")
def signed_axis(state):
    return state % 3, 1. if state < 3 else -1.


@njit(inline="always")
def move_energy(gram, field, group, before, after):
    old_axis, old_sign = signed_axis(before)
    new_axis, new_sign = signed_axis(after)
    old = 3 * group + old_axis
    new = 3 * group + new_axis
    return (
        new_sign * field[new] - old_sign * field[old]
        + .5 * (gram[new, new] + gram[old, old])
        - new_sign * old_sign * gram[new, old]
    )


@njit(inline="always")
def update_field(gram, field, group, before, after):
    old_axis, old_sign = signed_axis(before)
    new_axis, new_sign = signed_axis(after)
    old = 3 * group + old_axis
    new = 3 * group + new_axis
    for column in range(field.size):
        field[column] += new_sign * gram[new, column] - old_sign * gram[old, column]


@njit(inline="always")
def pair_interaction(gram, first, second, a, b, new_a, new_b):
    aa, sa = signed_axis(a)
    bb, sb = signed_axis(b)
    na, sn = signed_axis(new_a)
    nb, sm = signed_axis(new_b)
    a0, a1 = 3 * first + aa, 3 * first + na
    b0, b1 = 3 * second + bb, 3 * second + nb
    return (sn * sm * gram[a1, b1] + sa * sb * gram[a0, b0]
            - sn * sb * gram[a1, b0] - sa * sm * gram[a0, b1])


def bridge_catalog():
    basis = np.concatenate((np.eye(3, dtype=np.int64), -np.eye(3, dtype=np.int64)))
    codes_by_size = []
    offsets_by_size = np.zeros((7, 2198), dtype=np.int64)
    offset = 0
    for size in (4, 5, 6):
        codes = np.indices((6,) * size).reshape(size, -1).T
        totals = basis[codes].sum(axis=1)
        key = (totals + 6) @ np.array([169, 13, 1])
        order = np.argsort(key, kind="stable")
        offsets_by_size[size] = offset + np.searchsorted(key[order], np.arange(2198))
        codes_by_size.append(np.pad(codes[order], ((0, 0), (0, 6 - size))))
        offset += len(codes)
    return np.concatenate(codes_by_size), offsets_by_size


@njit(inline="always")
def install_slot(gram, field, state, group, choice):
    old = state[group]
    if old == choice:
        return 0.
    delta = move_energy(gram, field, group, old, choice)
    update_field(gram, field, group, old, choice)
    state[group] = choice
    return delta


@njit
def bank_orders(gram, bright, sizes, catalog, starts):
    banks = len(bright)
    local = np.empty((banks, len(catalog)))
    for bank in range(banks):
        size = sizes[bank]
        for c in range(starts[size, 0], starts[size, -1]):
            score = 0.
            for i in range(size):
                axis, sign = signed_axis(catalog[c, i])
                row = 3 * bright[bank, i] + axis
                score += .5 * gram[row, row]
                for j in range(i):
                    other_axis, other_sign = signed_axis(catalog[c, j])
                    col = 3 * bright[bank, j] + other_axis
                    score += sign * other_sign * gram[row, col]
            local[bank, c] = score
    return local


@njit
def bank_update(gram, field, state, bright, sizes, bank, catalog, starts, internal, temperature, work):
    members = bright[bank]
    size = sizes[bank]
    axes = np.empty(size, dtype=np.int64)
    signs = np.empty(size)
    key = 1098  # Flattened index of a sum of (0, 0, 0).
    for i in range(size):
        axis, sign = signed_axis(state[members[i]])
        axes[i] = 3 * members[i] + axis
        signs[i] = sign
        key += int(sign) * (169 if axis == 0 else 13 if axis == 1 else 1)

    external = np.empty((size, 6))
    for i in range(size):
        for axis in range(3):
            column = 3 * members[i] + axis
            value = field[column]
            for j in range(size):
                value -= signs[j] * gram[axes[j], column]
            external[i, axis] = value
            external[i, axis + 3] = -value
    start, end = starts[size, key], starts[size, key + 1]
    best = np.inf
    pick = start
    for c in range(start, end):
        value = internal[bank, c]
        for i in range(size):
            value += external[i, catalog[c, i]]
        work[c - start] = value
        if value < best:
            best = value
            pick = c
    if temperature > 0.:
        total = 0.
        for c in range(end - start):
            total += np.exp((best - work[c]) / temperature)
            work[c] = total
        draw = np.random.random() * total
        pick = start
        while pick + 1 < end and draw > work[pick - start]:
            pick += 1
    delta = 0.
    for i in range(size):
        delta += install_slot(gram, field, state, members[i], catalog[pick, i])
    return delta


@njit(cache=False, parallel=True)
def locate_modes(gram, linear, initial, strong, catalog, starts):
    pairs, dimension = linear.shape
    groups = dimension // 3
    banks = groups // 6
    output = initial.copy()
    for p in prange(pairs):
        np.random.seed(70531 + 71 * p + dimension)
        coupling = gram[p]
        bright = np.empty((banks, 6), dtype=np.int64)
        weak = np.empty((banks, 6), dtype=np.int64)
        sizes = np.zeros(banks, dtype=np.int64)
        valid = True
        for bank in range(banks):
            count = 0
            faint = 0
            for g in range(6 * bank, 6 * bank + 6):
                if strong[p, g]:
                    bright[bank, count] = g
                    count += 1
                else:
                    weak[bank, faint] = g
                    faint += 1
            sizes[bank] = count
            if count < 4:
                valid = False
        if not valid:
            continue
        internal = bank_orders(coupling, bright, sizes, catalog, starts)
        work = np.empty(len(catalog))
        configurations = np.empty((initial.shape[1], groups), dtype=np.int64)
        for candidate in range(len(configurations)):
            for group in range(groups):
                estimate = initial[p, candidate, 3 * group:3 * group + 3]
                axis = np.argmax(np.abs(estimate))
                configurations[candidate, group] = axis if estimate[axis] >= 0. else axis + 3
        base = configurations[0].copy()
        field = linear[p].copy()
        for group in range(groups):
            axis, sign = signed_axis(base[group])
            field += sign * coupling[3 * group + axis]
        score = 0.
        for group in range(groups):
            axis, sign = signed_axis(base[group])
            k = 3 * group + axis
            score += .5 * sign * (field[k] + linear[p, k])
        for sweep in range(4):
            for release in range(banks // 2):
                first = 12 * release
                best = score
                best_state = base.copy()
                best_field = field.copy()
                for candidate in range(-1, len(configurations)):
                    trial = base.copy()
                    trial_field = field.copy()
                    energy = score
                    if candidate >= 0:
                        for g in range(first, first + 12):
                            energy += install_slot(coupling, trial_field, trial, g, configurations[candidate, g])
                    for iteration in range(20):
                        temperature = 9. * (1. - iteration / 18.) if iteration < 18 else 0.
                        for bank in range(2 * release, 2 * release + 2):
                            energy += bank_update(coupling, trial_field, trial, bright, sizes, bank,
                                                  catalog, starts, internal, temperature, work)
                            for j in range(6 - sizes[bank]):
                                group = weak[bank, j]
                                choice = trial[group]
                                value = 0.
                                for option in range(6):
                                    delta = move_energy(coupling, trial_field, group, trial[group], option)
                                    if temperature > 0.:
                                        delta += temperature * np.log(-np.log(max(1.e-16, np.random.random())))
                                    if option == 0 or delta < value:
                                        choice, value = option, delta
                                energy += install_slot(coupling, trial_field, trial, group, choice)
                        if energy < best:
                            best = energy
                            best_state[:] = trial
                            best_field[:] = trial_field
                base, field, score = best_state, best_field, best
        for candidate in range(len(configurations)):
            for group in range(groups):
                axis, sign = signed_axis(base[group])
                output[p, candidate, 3 * group:3 * group + 3] = 0.
                output[p, candidate, 3 * group + axis] = sign
    return output


@njit(cache=False, parallel=True)
def sample_bridges(gram, linear, initial, strong, sweeps):
    pairs, dimension = linear.shape
    groups = dimension // 3
    ladder = np.array([1., .69, .48, .33, .225, .15, .095, .055])
    levels = len(ladder)
    averages = np.zeros((pairs, dimension))
    samples = np.zeros((pairs, groups, (sweeps - sweeps // 3 + 11) // 12), dtype=np.int8)
    best_config = np.zeros((pairs, dimension))
    best_energy = np.full(pairs, np.inf)
    for p in prange(pairs):
        np.random.seed(14163 + 397 * p + dimension)
        coupling = gram[p]
        energies = np.zeros(levels)
        order = np.arange(levels)
        configurations = np.empty((levels, groups), dtype=np.int64)
        fields = np.empty((levels, dimension))
        weights = np.empty(6)
        for replica in range(levels):
            code = np.empty(dimension)
            for group in range(groups):
                estimate = initial[p, replica, 3 * group:3 * group + 3]
                axis = np.argmax(np.abs(estimate))
                state = axis if estimate[axis] >= 0. else axis + 3
                configurations[replica, group] = state
                axis, sign = signed_axis(state)
                for k in range(3):
                    code[3 * group + k] = sign if k == axis else 0.
            for column in range(dimension):
                value = linear[p, column]
                for k in range(dimension):
                    value += coupling[column, k] * code[k]
                fields[replica, column] = value
                energies[replica] += .5 * (value + linear[p, column]) * code[column]

        for sweep in range(sweeps):
            for level in range(levels):
                replica = order[level]
                beta = ladder[level]
                config = configurations[replica]
                field = fields[replica]
                start = np.random.randint(groups)
                for index in range(groups):
                    group = (start + index) % groups
                    state = config[group]
                    best = 0.
                    for option in range(6):
                        delta = move_energy(coupling, field, group, state, option)
                        weights[option] = delta
                        best = min(best, delta)
                    total = 0.
                    for option in range(6):
                        total += np.exp(beta * (best - weights[option]))
                        weights[option] = total
                    draw = np.random.random() * total
                    option = 0
                    while option < 5 and draw > weights[option]:
                        option += 1
                    if option != state:
                        energies[replica] += move_energy(coupling, field, group, state, option)
                        update_field(coupling, field, group, state, option)
                        config[group] = option

                # Within each bank these moves preserve the sum of the bridge
                # vectors, so large shared reference coefficients cancel.
                for index in range(2 * groups):
                    first = index % groups
                    bank = (first // 6) * 6
                    width = min(6, groups - bank)
                    second = bank + np.random.randint(width)
                    if first == second or strong[p, first] != strong[p, second]:
                        continue
                    a, b = config[first], config[second]
                    if a == b:
                        continue
                    new_a, new_b = b, a
                    if (a + 3) % 6 == b:
                        new_a = np.random.randint(6)
                        new_b = (new_a + 3) % 6
                    delta = move_energy(coupling, field, first, a, new_a)
                    delta += move_energy(coupling, field, second, b, new_b)
                    delta += pair_interaction(coupling, first, second, a, b, new_a, new_b)
                    if delta <= 0. or np.random.random() < np.exp(-beta * delta):
                        energies[replica] += delta
                        update_field(coupling, field, first, a, new_a)
                        update_field(coupling, field, second, b, new_b)
                        config[first], config[second] = new_a, new_b

            for level in range(sweep % 2, levels - 1, 2):
                i, j = order[level], order[level + 1]
                log_ratio = (ladder[level] - ladder[level + 1]) * (energies[i] - energies[j])
                if log_ratio >= 0. or np.random.random() < np.exp(log_ratio):
                    order[level], order[level + 1] = j, i

            if energies[order[0]] < best_energy[p]:
                best_energy[p] = energies[order[0]]
                best_config[p] = 0.
                for group in range(groups):
                    axis, sign = signed_axis(configurations[order[0], group])
                    best_config[p, 3 * group + axis] = sign
            if sweep >= sweeps // 3:
                index = sweep - sweeps // 3
                for group in range(groups):
                    code = configurations[order[0], group]
                    axis, sign = signed_axis(code)
                    averages[p, 3 * group + axis] += sign
                    if index % 12 == 0:
                        samples[p, group, index // 12] = code

    return averages / (sweeps - sweeps // 3), best_config, samples


def discrete_system(response, design, jacobian):
    lower, target, basis = marginal_system(response, design, jacobian)
    transposed = basis.transpose(0, 2, 1)
    gram = np.ascontiguousarray(transposed @ basis)
    linear = -(transposed @ target[..., None])[..., 0]
    return lower, gram, linear, .5 * (target**2).sum(axis=1)


def conditional_edits(response, design, jacobian, lower, factor, states):
    residual = response - (design @ states[..., None])[..., 0]
    edited = np.empty((len(states), factor.shape[-1]))
    for p in range(len(edited)):
        dual = solve_triangular(lower[p], residual[p], lower=True, check_finite=False)
        dual = solve_triangular(lower[p].T, dual, lower=False, check_finite=False)
        edited[p] = factor[p] @ (jacobian[p].T @ dual)
    return edited.reshape(-1, factor.shape[-1] // 6, 3)


def slope_correction(assays, response, design, jacobian, lower, factor, center_states, states, samples):
    # A bridge changes the assay sensitivity as well as its offset. The
    # first-order Gaussian likelihood correction accounts for that change.
    axes = np.concatenate((np.eye(3), -np.eye(3)))
    rows = response.shape[1]
    slope = assays.slope.reshape(len(states), rows, -1)
    edited = np.empty((len(states), factor.shape[-1]))
    for p in range(len(states)):
        configurations = axes[samples[p].T].reshape(samples.shape[-1], -1).T
        deviations = configurations - center_states[p, :, None]
        change = (slope[p] @ deviations) / (1. + slope[p] @ center_states[p])[:, None]
        residual = response[p, :, None] - design[p] @ configurations
        inverse_lower = solve_triangular(lower[p], np.eye(rows), lower=True, check_finite=False)
        precision = inverse_lower.T @ inverse_lower
        dual = precision @ residual
        trace_part = (1. - np.diag(precision))[:, None]
        log_weights = np.sum(change * (dual * (residual - dual) - trace_part), axis=0)
        weights = np.exp(np.clip(log_weights, -5., 5.))
        weights /= weights.sum()
        # Use the full chain for the uncorrected mean and the thinned chain
        # only for the difference induced by the changed assay sensitivity.
        sampled_mean = configurations.mean(axis=1)
        corrected = states[p] + configurations @ weights - sampled_mean
        states[p] = corrected
        mean_residual = response[p] - design[p] @ corrected
        correction = (change * (2. * dual - residual)) @ weights
        edited[p] = factor[p] @ (jacobian[p].T @ (precision @ (mean_residual + correction)))
    return edited.reshape(-1, factor.shape[-1] // 6, 3)


def fit(replay, assays, factor, visits, batch):
    center = np.zeros((assays.n, visits, 3))
    panels, derivatives = replay.linearize(center)
    log_ratio, assay_derivatives = assays.linearize(panels, derivatives)
    linear_system = assays.system(log_ratio, assay_derivatives, center, None, factor)
    center, states = continuous_fit(*linear_system, factor)
    center = np.clip(center, -.45, .45)
    panels, derivatives = replay.linearize(center)
    log_ratio, assay_derivatives = assays.linearize(panels, derivatives)
    response, design, jacobian = assays.system(log_ratio, assay_derivatives, center, states, factor)
    lower, gram, linear, constant = discrete_system(response, design, jacobian)
    set_num_threads(2)
    starts, strong = initialize_bridges(batch["bias"], response, design, jacobian, states)
    scored_design = strong is not None
    if not scored_design:
        strong = np.ones((assays.n // 2, states.shape[-1] // 3), dtype=bool)
    else:
        catalog, offsets = bridge_catalog()
        modes = locate_modes(gram, linear, starts, strong, catalog, offsets)
        starts[:, :5] = modes[:, :5]
    states, best, _ = sample_bridges(gram, linear, starts, strong, 1250 if assays.n >= 16 else 400)
    if assays.n >= 16:
        mode_energy = constant + (best * linear).sum(axis=1)
        mode_energy += .5 * (best * (gram @ best[..., None])[..., 0]).sum(axis=1)
        rows = response.shape[1]
        retry = np.flatnonzero(mode_energy > .5 * rows + 1.8 * np.sqrt(.5 * rows))
        if len(retry) and scored_design:
            biases = batch["bias"].reshape(len(states), 2, assays.rows, -1)
            alternatives, _ = initialize_bridges(
                biases[retry].reshape(-1, assays.rows, biases.shape[-1]),
                response[retry], design[retry], jacobian[retry], states[retry], candidates=64,
            )
            alternatives[:, 0] = best[retry]
            alternatives = locate_modes(gram[retry], linear[retry], alternatives, strong[retry], catalog, offsets)
            starts[retry, :5] = alternatives[:, :5]
            recovered, recovered_best, _ = sample_bridges(gram[retry], linear[retry], starts[retry], strong[retry], 1800)
            states[retry] = recovered
            best[retry] = recovered_best
    edits = conditional_edits(response, design, jacobian, lower, factor, states)
    if assays.n < 16:
        return edits, states, log_ratio, derivatives / panels[..., None]

    center_states = states.copy()
    center = np.clip(edits, -.5, .5)
    panels, derivatives = replay.linearize(center)
    log_ratio, assay_derivatives = assays.linearize(panels, derivatives)
    response, design, jacobian = assays.system(log_ratio, assay_derivatives, center, center_states, factor)
    lower, gram, linear, _ = discrete_system(response, design, jacobian)
    starts[:, :6] = best[:, None]
    states, _, samples = sample_bridges(gram, linear, starts, strong, 2000)
    edits = slope_correction(assays, response, design, jacobian, lower, factor, center_states, states, samples)
    return edits, states, log_ratio, derivatives / panels[..., None]


def previous_commit(model, batch):
    prior = getattr(model, "_lab_release", None)
    model._lab_release = None
    if prior is None:
        return None
    history, calendar, readings, edits, states = prior
    if (
        batch["condition"].shape[1] == edits.shape[1] + 4
        and batch["log_reading"].shape[1] == readings.shape[1] + 20
        and np.array_equal(history, batch["history"], equal_nan=True)
        and np.array_equal(calendar, batch["calendar"][:, :calendar.shape[1]])
        and np.array_equal(readings, batch["log_reading"][:, :readings.shape[1]])
    ):
        return edits, states
    return None


def project_edits(replay, edits, keep, old_edits, log_gradient):
    """Align the new visits to the posterior targets after enforcing past commits."""
    n, visits, _ = edits.shape
    boundary = old_edits.shape[1]
    size = 3 * (visits - boundary)
    baseline = edits.copy()
    baseline[:, :boundary] = old_edits
    target = replay.run(edits)
    actual = replay.run(baseline)
    alternate = replay.run(edits * keep)
    actual_alternate = replay.run(baseline * keep)
    primary_error = np.log(actual[:, boundary:] / target[:, boundary:])
    contrast_error = primary_error - np.log(actual_alternate[:, boundary:] / alternate[:, boundary:])
    difference_error = np.zeros((n, visits - boundary, 3))
    difference_error[:, 0] = edits[:, boundary - 1] - old_edits[:, -1]
    difference_map = np.eye(size)
    difference_map[3:] -= np.eye(size, k=-3)[3:]
    gradient = log_gradient[:, boundary:, :, 3 * boundary:]
    contrast_map = gradient * (1. - keep[:, None, None, boundary:, :].reshape(n, 1, 1, size))
    terms = (
        (np.broadcast_to(difference_map, (n, size, size)), difference_error, .65, 3, .0277),
        (gradient[:, :, :3], primary_error[:, :, :3], 1., 3, .0186),
        (gradient[:, :, 3:], primary_error[:, :, 3:], 2., 5, .0015),
        (contrast_map, contrast_error, 1., 8, .0086),
    )
    matrices, errors = [], []
    for derivative, error, weight, channels, scale in terms:
        multiplier = np.sqrt(weight / channels) / scale
        matrices.append(derivative.reshape(n, -1, size) * multiplier)
        errors.append(error.reshape(n, -1, 1) * multiplier)
    matrix = np.concatenate(matrices, axis=1)
    residual = np.concatenate(errors, axis=1)
    transpose = matrix.transpose(0, 2, 1)
    delta = np.linalg.solve(transpose @ matrix, -(transpose @ residual))
    baseline[:, boundary:] += delta.reshape(n, -1, 3)
    return baseline


def project_calibration(batch, log_ratio, states, old):
    n, coordinates = states.shape
    previous = old.shape[1]
    row = batch["bias"].shape[1] - 20
    design = batch["bias"][:, row:] + log_ratio[:, row:, None] * batch["slope"][:, row:]
    target = np.einsum("nmk,nk->nm", design[:, :, :previous], states[:, :previous] - old)
    design = design[:, :, previous:].reshape(n // 2, 40, coordinates - previous)
    target = target.reshape(n // 2, 40)
    estimate = states[::2, previous:].copy()
    center = estimate.copy()
    ridge = .00012
    norms = (design**2).sum(axis=1) + ridge
    for _ in range(28):
        for k in range(design.shape[-1]):
            column = design[:, :, k]
            update = ((column * target).sum(axis=1) + ridge * (center[:, k] - estimate[:, k])) / norms[:, k]
            step = np.clip(estimate[:, k] + update, -1., 1.) - estimate[:, k]
            estimate[:, k] += step
            target -= step[:, None] * column
    return np.concatenate((old, np.repeat(estimate, 2, axis=0)), axis=1)


def reconstruct(model, batch):
    prior = previous_commit(model, batch)
    replay = Replay(model, batch)
    assays = Assays(batch)
    factor = block_factor(batch["factor"])
    _, visits, _ = batch["condition"].shape
    edits, states, log_ratio, log_gradient = fit(replay, assays, factor, visits, batch)
    states = (states.reshape(assays.n // 2, -1, 3) @ BRIDGE.T).reshape(assays.n // 2, -1)
    states = np.repeat(np.clip(states, -1., 1.), 2, axis=0)
    if prior is not None:
        edits = project_edits(replay, edits, batch["keep"], prior[0], log_gradient)
        states = project_calibration(batch, log_ratio, states, prior[1])
    edits = np.clip(edits, -.55, .55)
    if visits in (4, 8) and assays.n == 144:
        model._lab_release = (
            batch["history"].copy(), batch["calendar"].copy(), batch["log_reading"].copy(),
            edits.copy(), states.copy(),
        )
    return edits, states
