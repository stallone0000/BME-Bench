import numpy as np
from numba import njit
from scipy.linalg import cholesky, cho_solve, solve_triangular
from scipy.special import logsumexp, ndtri
from scipy.stats import qmc


@njit(inline="always", fastmath={"reassoc", "contract"})
def _gaussian_integral(information, added, natural, lower, work, mean):
    """Solve for the mean and return the Gaussian log integral up to constants."""
    dims = len(natural)
    half_logdet = 0.0
    square = 0.0
    for j in range(dims):
        for k in range(j):
            value = information[j, k] + added[j, k]
            for l in range(k):
                value -= lower[j, l] * lower[k, l]
            lower[j, k] = value / lower[k, k]
        value = information[j, j] + added[j, j]
        residual = natural[j]
        for k in range(j):
            value -= lower[j, k] ** 2
            residual -= lower[j, k] * work[k]
        lower[j, j] = np.sqrt(value)
        work[j] = residual / lower[j, j]
        half_logdet += np.log(lower[j, j])
        square += work[j] ** 2
    for j in range(dims - 1, -1, -1):
        value = work[j]
        for k in range(j + 1, dims):
            value -= lower[k, j] * mean[k]
        mean[j] = value / lower[j, j]
    return 0.5 * square - half_logdet


def _run_likelihood(p, run, target, foil):
    """Reduce a run to Gaussian likelihood factors in the two image vectors."""
    live = np.flatnonzero(p["live"][run])
    leads = live.size
    groups, samples = p["eeg"].shape[1], p["eeg"].shape[-1]
    dims = p["h"].shape[0]
    slots = p["polarity"].shape[1]
    size = slots * dims
    response = p["h"][:, live, :] * p["gain"][run, live][None, :, None]
    attention = p["attention"][live] * p["gain"][run, live, None]
    design = np.zeros((leads, samples, size + slots))
    for j in range(slots):
        onset = 40 + j * p["isi"]
        window = slice(onset, onset + response.shape[-1])
        design[:, window, size + j] = attention
        for k in range(j + 1):
            adaptation = 1.0 if j == k else -p["depth"] * p["decay"] ** (j - k - 1)
            columns = slice(k * dims, (k + 1) * dims)
            design[:, window, columns] += (
                adaptation * p["polarity"][run, k] * response.transpose(1, 2, 0)
            )

    lead_factor = cholesky(p["cov"][np.ix_(live, live)], lower=True)
    rho = p["rho"]
    stationary = np.sqrt(1.0 - rho**2)

    def whiten(values):
        values = solve_triangular(
            lead_factor, values.reshape(leads, -1), lower=True
        ).reshape(values.shape)
        values[:, 1:] -= rho * values[:, :-1]
        values[:, 0] *= stationary
        return values.reshape(leads * samples, -1)

    design = whiten(design)
    modes = p["nuisance"][run][:, live, :].transpose(1, 2, 0)
    background = np.column_stack((whiten(modes), design[:, :size]))
    low_rank = cholesky(np.eye(background.shape[1]) + background.T @ background, lower=True)
    dual = design - background @ cho_solve((low_rank, True), background.T @ design)
    gram = design.T @ dual
    gram = (gram + gram.T) * 0.5

    # Apply the adjoint of whitening to the templates, rather than the recordings.
    dual = dual.reshape(leads, samples, -1)
    dual[:, 0] *= stationary
    dual[:, :-1] -= rho * dual[:, 1:]
    dual = solve_triangular(lead_factor, dual.reshape(leads, -1), lower=True, trans="T")
    scores = p["eeg"][run, :, :, :][:, live, :].reshape(groups, -1) @ dual.reshape(
        leads * samples, -1
    )

    a = np.sqrt(1.0 - p["scatter"] ** 2)
    width = 2 * dims
    precision = np.empty((len(target), width, width))
    linear = np.empty((groups, len(target), width))
    offset = np.empty((groups, len(target)))
    eye = np.eye(width)
    coordinates = np.arange(dims)
    for state, (j, k) in enumerate(zip(target, foil)):
        selected = np.r_[j * dims + coordinates, k * dims + coordinates]
        pos = size + j
        factor = cholesky(eye - a**2 * gram[np.ix_(selected, selected)], lower=True)
        inverse = cho_solve((factor, True), eye)
        residual = scores[:, selected] - gram[selected, pos]
        linear[:, state] = (a * residual) @ inverse
        precision[state] = inverse - eye
        offset[:, state] = (
            scores[:, pos] - 0.5 * gram[pos, pos]
            - np.log(factor.diagonal()).sum()
            - 0.5 * a * np.einsum("nd,nd->n", residual, linear[:, state])
        )
    return precision, linear, offset


def _packed(matrix, row, col):
    """Coefficients for evaluating a symmetric quadratic form."""
    return matrix[..., row, col] * np.where(row == col, 1.0, 2.0)


def _beam_tables(precision, order):
    """Precompute exact two-run updates and the screening updates for longer paths."""
    dims = precision.shape[-1]
    eye = np.eye(dims)
    row, col = np.tril_indices(dims)
    first = precision[order[0]]
    inverses = np.linalg.inv(eye + first)
    one_det = -0.5 * np.linalg.slogdet(eye + first)[1]
    second = precision[order[1]]
    pair = eye + first[:, None] + second[None, :]
    pair_inv = np.linalg.inv(pair)
    pair_det = -0.5 * np.linalg.slogdet(pair)[1]

    # Use the average prefix precision to screen extensions. Every retained
    # extension is subsequently scored with its own exact Gaussian integral.
    ref = eye + first.mean(axis=0)
    transforms = []
    for run in order[1:]:
        update = ref + precision[run]
        inverse = np.linalg.inv(update)
        transform = ref @ inverse
        quadratic = ref - transform @ ref
        log_norm = 0.5 * (np.linalg.slogdet(ref)[1] - np.linalg.slogdet(update)[1])
        transforms.append((transform, -0.5 * _packed(quadratic, row, col), inverse, log_norm))
        ref = ref + precision[run].mean(axis=0)
    return inverses, one_det, pair_inv, pair_det, transforms


@njit
def _extend_paths(precision, linear, offset, link, paths, prefix_info, prefix_linear,
                  prefix_offset, parents, states, pair_inv, pair_det, step):
    count = len(parents)
    dims = linear.shape[-1]
    scores = np.empty(count)
    means = np.empty((count, dims))
    information = np.empty((count, dims, dims))
    natural = np.empty((count, dims))
    constants = np.empty(count)
    new_paths = np.empty((count, step + 1), dtype=np.int64)
    lower = np.empty((dims, dims))
    work = np.empty(dims)
    for i in range(count):
        parent = parents[i]
        state = states[i]
        new_paths[i, :step] = paths[parent]
        new_paths[i, step] = state
        constants[i] = prefix_offset[parent] + offset[state] + link[paths[parent, -1], state]
        natural[i] = prefix_linear[parent] + linear[state]
        information[i] = prefix_info[parent] + precision[state]
        if step == 1:
            earlier = paths[parent, 0]
            inv = pair_inv[earlier, state]
            means[i] = inv @ natural[i]
            scores[i] = constants[i] + pair_det[earlier, state] + 0.5 * (means[i] @ natural[i])
            continue
        scores[i] = constants[i] + _gaussian_integral(
            prefix_info[parent], precision[state], natural[i], lower, work, means[i]
        )
    return new_paths, information, natural, constants, scores, means


def _top(values, count):
    if values.size > count:
        order = np.argpartition(values, -count)[-count:]
        return order[np.argsort(-values[order], kind="stable")]
    return np.argsort(-values, kind="stable")


def _beam(precision, linear, offset, initial, links, order, tables):
    states, dims = linear.shape[1:]
    row, col = np.tril_indices(dims)
    inverse, logdet, pair_inv, pair_det, transforms = tables
    first = order[0]
    paths = np.arange(states)[:, None]
    information = np.eye(dims) + precision[first]
    natural = linear[first].copy()
    constants = offset[first] + initial
    means = (inverse @ natural[..., None])[..., 0]
    scores = constants + logdet + 0.5 * np.einsum("sd,sd->s", means, natural)

    for step, run in enumerate(order[1:], 1):
        link = links[step - 1]
        run_offset = offset[run]
        state_linear = linear[run]
        if step == 1:
            parent, state = np.where(np.isfinite(constants[:, None] + run_offset + link))
        else:
            transform, quadratic, covariance, norm = transforms[step - 1]
            effective = (transform @ state_linear[..., None])[..., 0]
            correction = 0.5 * np.einsum("si,sij,sj->s", state_linear, covariance, state_linear)
            approx = (
                scores[:, None] + link[paths[:, -1]] + run_offset + norm + correction
                + means @ effective.T + (means[:, row] * means[:, col]) @ quadratic.T
            )
            candidate = _top(approx.ravel(), 192)
            candidate = candidate[np.isfinite(approx.ravel()[candidate])]
            parent, state = np.divmod(candidate, states)
        paths, information, natural, constants, scores, means = _extend_paths(
            precision[run], state_linear, run_offset, link, paths, information, natural,
            constants, parent, state, pair_inv, pair_det, step
        )
        keep = _top(scores, 72)
        paths = paths[keep]
        information = information[keep]
        natural = natural[keep]
        constants = constants[keep]
        scores = scores[keep]
        means = means[keep]
    return paths[:, np.argsort(order)], information, scores, means


def _proposals(means, covariances, weights, broad_weight):
    """Cover the principal path modes and the diffuse part of the posterior."""
    dims = means.shape[-1]
    mean = weights @ means
    centered = means - mean
    cov = np.einsum("k,kij->ij", weights, covariances) + (centered.T * weights) @ centered
    diffuse = 1.25 * cov + 0.12 * np.eye(dims)
    candidates = [0]
    delta = means - means[0]
    distance = np.einsum("ki,ij,kj->k", delta, np.linalg.inv(covariances[0]), delta)
    for _ in range(5):
        priority = weights * np.minimum(distance / (2 * dims), 1)
        center = np.argmax(priority)
        if priority[center] < 0.003:
            break
        candidates.append(center)
        delta = means - means[center]
        distance = np.minimum(
            distance, np.einsum("ki,ij,kj->k", delta, np.linalg.inv(covariances[center]), delta)
        )

    local_means = means[candidates]
    local_covariances = covariances[candidates]
    delta = means[:, None, :] - local_means
    distance = np.einsum("kmi,mij,kmj->km", delta, np.linalg.inv(local_covariances), delta)
    assignment = np.argmin(distance, axis=1)
    local_weights = np.bincount(assignment, weights=weights, minlength=len(candidates))

    result_means = [mean, 0.65 * mean]
    result_cov = [diffuse, 0.55 * cov + 0.65 * np.eye(dims)]
    result_weights = [0.75 * broad_weight, 0.25 * broad_weight]
    for i in range(len(candidates)):
        chosen = assignment == i
        w = weights[chosen] / local_weights[i]
        mu = w @ means[chosen]
        delta = means[chosen] - mu
        sigma = np.einsum("k,kij->ij", w, covariances[chosen]) + (delta.T * w) @ delta
        result_means.append(mu)
        result_cov.append(1.12 * sigma)
        result_weights.append(local_weights[i] * (1 - broad_weight))
    return np.asarray(result_means), np.asarray(result_cov), np.asarray(result_weights)


def _quadrature(means, covariances, weights, normal):
    """Deterministic stratified draws and the corresponding mixture density."""
    pairs = len(normal)
    count = 2 * pairs
    factors = np.linalg.cholesky(covariances)
    sizes = np.floor(weights * (pairs - len(weights))).astype(int) + 1
    remaining = pairs - sizes.sum()
    if remaining:
        indices = _top(weights * (pairs - len(weights)) - sizes, remaining)
        sizes[indices] += 1
    splits = np.r_[0, np.cumsum(sizes)]
    samples = np.empty((count, normal.shape[1]))
    for i, factor in enumerate(factors):
        delta = normal[splits[i]:splits[i + 1]] @ factor.T
        region = samples[2 * splits[i]:2 * splits[i + 1]]
        region[::2] = means[i] + delta
        region[1::2] = means[i] - delta
    log_terms = np.empty((len(weights), count))
    for i, factor in enumerate(factors):
        centered = solve_triangular(factor, (samples - means[i]).T, lower=True)
        log_terms[i] = (
            np.log(sizes[i] / pairs) - np.log(factor.diagonal()).sum()
            - 0.5 * np.einsum("ds,ds->s", centered, centered)
        )
    return samples, logsumexp(log_terms, axis=0)


def _log_prob(values):
    result = np.full(values.shape, -np.inf)
    np.log(values, where=values > 0, out=result)
    return result


def _forward_filter(log_emissions, initial, transition):
    """Use scaled Markov messages with quadrature nodes batched in each update."""
    runs, nodes, _ = log_emissions.shape
    shifts = log_emissions.max(axis=-1)
    factors = np.exp(log_emissions - shifts[..., None])
    forward = np.empty_like(factors)
    forward[0] = factors[0] * initial
    normalizers = np.empty((runs, nodes))
    for run in range(runs):
        if run:
            forward[run] = (forward[run - 1] @ transition[run - 1]) * factors[run]
        normalizers[run] = forward[run].sum(axis=-1)
        forward[run] /= np.maximum(normalizers[run, :, None], 1e-280)
    log_evidence = (shifts + np.log(np.maximum(normalizers, 1e-280))).sum(axis=0)
    return forward, factors, log_evidence, normalizers.min(axis=0) < 1e-260


def _hmm(emissions, initial, transition, log_initial, log_transition):
    """Compute conditional state marginals at every quadrature node."""
    nodes, runs, states = emissions.shape
    log_emissions = emissions.transpose(1, 0, 2)
    forward, factors, log_evidence, bad = _forward_filter(log_emissions, initial, transition)
    marginals = np.empty_like(forward)
    marginals[-1] = forward[-1]
    backward = np.ones((nodes, states))
    for run in range(runs - 2, -1, -1):
        backward = (backward * factors[run + 1]) @ transition[run].T
        backward /= np.maximum(backward.max(axis=-1, keepdims=True), 1e-280)
        posterior = forward[run] * backward
        marginals[run] = posterior / np.maximum(posterior.sum(axis=-1, keepdims=True), 1e-280)

    # A deterministic or nearly deterministic schedule can require a path whose
    # emissions are below floating-point range relative to local alternatives.
    bad |= marginals.sum(axis=-1).min(axis=0) < 0.99
    if np.any(bad):
        local = log_emissions[:, bad]
        alpha = log_initial + local[0]
        forward_logs = [alpha]
        for run in range(1, runs):
            alpha = local[run] + logsumexp(alpha[:, :, None] + log_transition[run - 1], axis=1)
            forward_logs.append(alpha)
        total = logsumexp(alpha, axis=-1)
        log_evidence[bad] = total
        beta = np.zeros_like(alpha)
        for run in range(runs - 1, -1, -1):
            marginals[run, bad] = np.exp(forward_logs[run] + beta - total[:, None])
            if run:
                beta = logsumexp(
                    log_transition[run - 1] + (beta + local[run])[:, None, :], axis=-1
                )
    return log_evidence, marginals


@njit
def _subtract_paths(marginals, log_evidence, emissions, paths, log_priors):
    runs, nodes, _ = marginals.shape
    for n in range(nodes):
        for i in range(len(paths)):
            log_weight = log_priors[i] - log_evidence[n]
            for r in range(runs):
                log_weight += emissions[n, r, paths[i, r]]
            weight = np.exp(min(log_weight, 0.0))
            for r in range(runs):
                marginals[r, n, paths[i, r]] -= weight


def _emissions(theta, packed, linear, offset):
    row, col, coefficients = packed
    return (
        (theta[:, row] * theta[:, col]) @ coefficients
        + theta @ linear.reshape(-1, theta.shape[1]).T + offset.ravel()
    ).reshape(len(theta), *offset.shape)


def _candidate_paths(precision, linear, offset, searches):
    """Find high-evidence paths from both ends of the recording."""
    candidates = [
        _beam(precision, linear, offset, start, chain, order, tables)
        for start, chain, order, tables in searches
    ]
    paths, info, scores, means = [np.concatenate(parts) for parts in zip(*candidates)]
    _, unique = np.unique(paths, axis=0, return_index=True)
    best = unique[_top(scores[unique], 96)]
    paths, info, scores, means = paths[best], info[best], scores[best], means[best]
    finite = scores > scores[0] - 42
    return paths[finite], info[finite], scores[finite], means[finite]




def _continuous_posterior(linear, offset, initial, transition, log_initial,
                          links, candidates, packed, normal, target_map):
    """Integrate over continuous coordinates using conditional Markov messages."""
    runs, states, dims = linear.shape
    paths, info, scores, means = candidates
    core_size = min(48, len(paths))
    core_paths = paths[:core_size]
    core_scores = scores[:core_size]
    core_log_evidence = logsumexp(core_scores)
    core_weights = np.exp(core_scores - core_log_evidence)
    core_marginals = np.zeros((runs, states))
    np.add.at(core_marginals, (np.arange(runs)[:, None], core_paths.T), core_weights)
    core_moments = np.zeros((states, dims // 2))
    np.add.at(core_moments, core_paths[:, 0], core_weights[:, None] * means[:core_size, :dims // 2])

    weights = np.exp(scores - logsumexp(scores))
    mixture = _proposals(means, np.linalg.inv(info), weights, 0.32)
    theta, log_q = _quadrature(*mixture, normal)
    emissions = _emissions(theta, packed, linear, offset)
    log_evidence, marginals = _hmm(emissions, initial, transition, log_initial, links)
    log_priors = log_initial[core_paths[:, 0]].copy()
    for r in range(runs - 1):
        log_priors += links[r, core_paths[:, r], core_paths[:, r + 1]]
    _subtract_paths(marginals, log_evidence, emissions, core_paths, log_priors)
    np.maximum(marginals, 0.0, out=marginals)
    log_weight = log_evidence - 0.5 * np.einsum("sd,sd->s", theta, theta) - log_q
    log_weight -= np.log(len(theta))
    residual_mass = marginals[-1].sum(axis=-1)
    residual_log_evidence = logsumexp(log_weight + _log_prob(residual_mass))
    scale = max(core_log_evidence, residual_log_evidence)
    core_scale = np.exp(core_log_evidence - scale)
    residual_weights = np.exp(np.minimum(log_weight - scale, 50.0))
    probability = core_scale * core_marginals + np.einsum("s,rsj->rj", residual_weights, marginals)
    moments = core_scale * core_moments + marginals[0].T @ (
        residual_weights[:, None] * theta[:, :dims // 2]
    )
    probability = probability @ target_map
    moments = target_map.T @ moments
    scale = probability.sum(axis=-1, keepdims=True)
    return probability / scale, moments / scale[0]


def _pair_tables(precision):
    """Tabulate Gaussian integrals around the mean information of each run."""
    runs, _, dims, _ = precision.shape
    averages = precision.mean(axis=1)
    base = np.eye(dims) + averages.sum(axis=0)
    deviation = precision - averages[:, None]
    one = base + deviation
    pairs = [(i, j) for i in range(runs) for j in range(i + 1, runs)]
    two = np.stack([base + deviation[i, :, None] + deviation[j, None, :] for i, j in pairs])
    return pairs, np.linalg.inv(one), np.linalg.inv(two), (
        -0.5 * np.linalg.slogdet(one)[1], -0.5 * np.linalg.slogdet(two)[1]
    )


@njit(fastmath={"reassoc", "contract"})
def _pair_energy(inverse, center, delta, pairs):
    count, states, _, dims, _ = inverse.shape
    values = np.empty((count, states, states))
    eta = np.empty(dims)
    for k in range(count):
        left, right = pairs[k]
        for a in range(states):
            for b in range(states):
                for j in range(dims):
                    eta[j] = center[j] + delta[left, a, j] + delta[right, b, j]
                energy = 0.0
                for j in range(dims):
                    row = 0.5 * inverse[k, a, b, j, j] * eta[j]
                    for i in range(j):
                        row += inverse[k, a, b, j, i] * eta[i]
                    energy += eta[j] * row
                values[k, a, b] = energy
    return values


def _pair_model(linear, offset, initial, links, tables):
    """Approximate the path likelihood with one- and two-run interactions."""
    pairs, one, two, (norm1, norm2) = tables
    center = linear.mean(axis=1)
    total = center.sum(axis=0)
    delta = linear - center[:, None]
    eta1 = delta + total
    singly = norm1 + 0.5 * np.einsum("rsi,rsij,rsj->rs", eta1, one, eta1)
    doubly = norm2 + _pair_energy(two, total, delta, pairs)
    # Each single-run term also occurs in all the pairs containing that run.
    unary = offset - (linear.shape[0] - 2) * singly
    unary[0] += initial
    for i, (a, b) in enumerate(pairs):
        if b == a + 1:
            doubly[i] += links[a]
    return pairs, unary, doubly


def _initial_tail_law(linear, offset, initial, links, tables):
    """Sum out the first pair state in the four-run proposal."""
    _, unary, doubly = _pair_model(linear, offset, initial, links, tables)
    f01, f02, f03, f12, f13, f23 = doubly
    f01 += unary[0, :, None] + unary[1, None, :]
    f23 += unary[2, :, None] + unary[3, None, :]

    proposals = []
    for power in (1.0, 0.8):
        weights = np.exp(power * (doubly - doubly.max(axis=(1, 2), keepdims=True)))
        w01, w02, w03, w12, w13, w23 = weights
        result = ((w01.T[None] * w02.T[:, None]) @ w03).transpose(1, 0, 2)
        result *= w12[:, :, None] * w13[:, None, :] * w23
        norm = result.sum()
        if norm < 1e-280:
            # Widely separated local maxima can make the products underflow.
            full = (
                f01[:, :, None, None] + f02[:, None, :, None] + f03[:, None, None, :]
                + f12[None, :, :, None] + f13[None, :, None, :] + f23[None, None, :, :]
            )
            log_result = logsumexp(power * full, axis=0)
            proposals.append(np.exp(log_result - logsumexp(log_result)))
        else:
            proposals.append(result / norm)
    return 0.9 * proposals[0] + 0.1 * proposals[1]


@njit
def _invert_cdf(cdf, u):
    for j in range(len(cdf)):
        if u < cdf[j]:
            return j
    return len(cdf) - 1


@njit
def _draw_initial_tails(cdf1, cdf2, cdf3, grid):
    states = len(cdf1)
    codes = np.empty(len(grid), dtype=np.int64)
    for i in range(len(grid)):
        a = _invert_cdf(cdf1, grid[i, 0])
        b = _invert_cdf(cdf2[a], grid[i, 1])
        c = _invert_cdf(cdf3[a, b], grid[i, 2])
        codes[i] = (a * states + b) * states + c
    return codes


def _relative_mass(log_mass):
    return np.exp(log_mass - log_mass.max(axis=-1, keepdims=True))


def _draw_final_tails(linear, offset, initial, links, tables, grid):
    """Propose a tail using the interactions with its already sampled states.

    Messages from the full pair model approximate the omitted edges in
    the remaining chain. The exact path weights correct these approximations.
    """
    pairs, unary, doubly = _pair_model(linear, offset, initial, links, tables)
    runs, states = unary.shape
    edges = np.zeros((runs, runs, states, states))
    for i, (a, b) in enumerate(pairs):
        edges[a, b] = np.maximum(doubly[i] - np.max(doubly[i]), -600.0)
        edges[b, a] = edges[a, b].T
    unary -= unary.max(axis=-1, keepdims=True)
    unary = np.maximum(unary, -600.0)
    unary[0, ~np.isfinite(initial)] = -np.inf
    pair_factors = np.exp(edges)
    messages = np.zeros((runs, runs, states))
    for _ in range(5):
        fields = unary + messages.sum(axis=0)
        senders = fields[:, None, :] - messages.transpose(1, 0, 2)
        updated = (_relative_mass(senders)[..., None, :] @ pair_factors)[..., 0, :]
        updated = np.log(np.maximum(updated, 1e-100))
        updated -= updated.max(axis=-1, keepdims=True)
        updated[np.arange(runs), np.arange(runs)] = 0
        messages = 0.25 * messages + 0.75 * updated

    draws = len(grid)
    evidence = np.broadcast_to(unary[:, None, :], (runs, draws, states)).copy()
    tails = np.empty((draws, runs - 1), dtype=np.int64)
    log_q = np.zeros(draws)
    for start in range(1, runs):
        fields = evidence.copy()
        future = np.r_[0, np.arange(start, runs)]
        for r in range(start, runs):
            missing = future[np.abs(future - r) > 1]
            if r == start:
                missing = missing[missing != 0]
            fields[r] += messages[missing, r].sum(axis=0)
        oldest = fields[0] + messages[start + 1:, 0].sum(axis=0)
        first_message = _relative_mass(oldest) @ pair_factors[0, start]
        score = fields[start] + np.log(np.maximum(first_message, 1e-300))

        next_message = np.zeros((draws, states))
        for r in range(runs - 1, start, -1):
            mass = _relative_mass(fields[r] + next_message) @ pair_factors[r - 1, r].T
            next_message = np.log(np.maximum(mass, 1e-300))
        score += next_message
        relative = _relative_mass(score)
        # Temper a small part of the proposal to cover lower-scoring paths.
        temper = _relative_mass(0.85 * score)
        probs = (
            0.9 * relative / relative.sum(axis=-1, keepdims=True)
            + 0.1 * temper / temper.sum(axis=-1, keepdims=True)
        )
        cdf = probs.cumsum(axis=-1)
        cdf[:, -1] = 1.0
        sampled = np.sum(grid[:, start - 1, None] >= cdf, axis=-1)
        tails[:, start - 1] = sampled
        log_q += np.log(probs[np.arange(draws), sampled])
        evidence[0] += edges[start, 0, sampled]
        for r in range(start + 1, runs):
            evidence[r] += edges[start, r, sampled]
    return tails, log_q


@njit(fastmath={"reassoc", "contract"})
def _tail_integrals(tails, precision, natural, offset, initial, link, first_states):
    """Integrate both image vectors for every first state of each fixed tail."""
    count, steps = tails.shape
    dims = natural.shape[2]
    scores = np.empty((count, len(first_states)))
    means = np.empty((count, len(first_states), dims // 2))
    information = np.empty((dims, dims))
    vector = np.empty(dims)
    combined = np.empty(dims)
    lower = np.empty((dims, dims))
    work = np.empty(dims)
    mean = np.empty(dims)
    for t in range(count):
        tail = tails[t]
        vector[:] = natural[1, tail[0]]
        information[:] = precision[1, tail[0]]
        constant = offset[1, tail[0]]
        for r in range(1, steps):
            state = tail[r]
            vector += natural[r + 1, state]
            information += precision[r + 1, state]
            constant += offset[r + 1, state] + link[r, tail[r - 1], state]
        for j in range(dims):
            information[j, j] += 1.0
        for i in range(len(first_states)):
            state = first_states[i]
            prior = initial[state] + link[0, state, tail[0]]
            if not np.isfinite(prior + constant):
                scores[t, i] = -np.inf
                means[t, i] = 0.0
                continue
            for j in range(dims):
                combined[j] = vector[j] + natural[0, state, j]
            integral = _gaussian_integral(
                information, precision[0, state], combined, lower, work, mean
            )
            means[t, i] = mean[:dims // 2]
            scores[t, i] = constant + prior + offset[0, state] + integral
    return scores, means


def _possible_tails(initial, transition, limit):
    """Return the full tail support when it is small enough to sum directly."""
    tails = np.flatnonzero((initial > 0) @ (transition[0] > 0))[:, None]
    for link in transition[1:]:
        old, new = np.where(link[tails[:, -1]] > 0)
        if len(old) > limit:
            return None
        tails = np.column_stack((tails[old], new))
    return tails


@njit(fastmath={"reassoc", "contract"})
def _cached_tail_integrals(tails, precision, natural, offset, initial, link, first_states,
                           factors, logdet, ready):
    """Reuse the observation-independent triangular factors in the four-run batch."""
    count, steps = tails.shape
    states, dims = natural.shape[1:]
    scores = np.empty((count, len(first_states)))
    means = np.empty((count, len(first_states), dims // 2))
    information = np.empty((dims, dims))
    lower = np.empty((dims, dims))
    vector = np.empty(dims)
    eta = np.empty(dims)
    work = np.empty(dims)
    mean = np.empty(dims // 2)

    for t in range(count):
        tail = tails[t]
        code = tail[0]
        vector[:] = natural[1, tail[0]]
        constant = offset[1, tail[0]]
        for r in range(1, steps):
            state = tail[r]
            code = code * states + state
            vector += natural[r + 1, state]
            constant += offset[r + 1, state] + link[r, tail[r - 1], state]
        if not ready[code]:
            information[:] = precision[1, tail[0]]
            for r in range(1, steps):
                information += precision[r + 1, tail[r]]
            for j in range(dims):
                information[j, j] += 1.0
        for i in range(len(first_states)):
            state = first_states[i]
            prior = initial[state] + link[0, state, tail[0]]
            if not np.isfinite(prior + constant):
                scores[t, i] = -np.inf
                means[t, i] = 0.0
                continue
            packed = factors[code, i]
            if not ready[code]:
                half_logdet = 0.0
                for j in range(dims):
                    for k in range(j + 1):
                        value = information[j, k] + precision[0, state, j, k]
                        for l in range(k):
                            value -= lower[j, l] * lower[k, l]
                        lower[j, k] = np.sqrt(value) if j == k else value / lower[k, k]
                        packed[j * (j + 1) // 2 + k] = lower[j, k]
                    half_logdet += np.log(lower[j, j])
                logdet[code, i] = half_logdet
            square = 0.0
            for j in range(dims):
                eta[j] = vector[j] + natural[0, state, j]
                value = eta[j]
                row = j * (j + 1) // 2
                for k in range(j):
                    value -= packed[row + k] * work[k]
                work[j] = value / packed[row + j]
                square += work[j] ** 2
            for j in range(dims - 1, -1, -1):
                row = j * (j + 1) // 2
                value = work[j]
                for k in range(j + 1, dims):
                    value -= packed[k * (k + 1) // 2 + j] * eta[k]
                eta[j] = value / packed[row + j]
                if j < len(mean):
                    mean[j] = eta[j]
            means[t, i] = mean
            scores[t, i] = constant + prior + offset[0, state] + 0.5 * square - logdet[code, i]
        ready[code] = True
    return scores, means


def _tail_posterior(tails, log_weights, precision, linear, offset,
                    log_initial, links, target_map, cache):
    first_states = np.flatnonzero(np.isfinite(log_initial))
    args = tails, precision, linear, offset, log_initial, links, first_states
    if cache is None:
        scores, means = _tail_integrals(*args)
    else:
        scores, means = _cached_tail_integrals(*args, *cache)
    scores += log_weights[:, None]
    weight = np.exp(scores - logsumexp(scores))
    probability = np.empty((linear.shape[0], target_map.shape[1]))
    probability[0] = weight.sum(axis=0) @ target_map[first_states]
    tail_weight = weight.sum(axis=1)
    for run in range(1, len(probability)):
        probability[run] = tail_weight @ target_map[tails[:, run - 1]]
    moments = target_map[first_states].T @ np.einsum("ti,tid->id", weight, means)
    return probability, moments


def _cdf(mass):
    total = mass.sum(axis=-1, keepdims=True)
    probs = np.divide(mass, total, out=np.zeros_like(mass), where=total > 0)
    cumulative = probs.cumsum(axis=-1)
    cumulative[..., -1] = 1.0
    return cumulative


def _initial_samples(linear, offset, log_initial, links, tables, grid):
    law = _initial_tail_law(linear, offset, log_initial, links, tables)
    pair = law.sum(axis=-1)
    first = pair.sum(axis=-1)
    codes = _draw_initial_tails(_cdf(first), _cdf(pair), _cdf(law), grid)
    # Also integrate one strong tail for each feasible state in each tail run.
    # This avoids dropping events solely because no quadrature point selected them.
    anchors = []
    for axis in range(law.ndim):
        sliced = np.moveaxis(law, axis, 0).reshape(len(law), -1)
        indices = sliced.argmax(axis=1)
        other = [i for i in range(law.ndim) if i != axis]
        chosen = list(np.unravel_index(indices, tuple(law.shape[i] for i in other)))
        chosen.insert(axis, np.arange(len(law)))
        anchors.append(np.ravel_multi_index(tuple(chosen), law.shape))
    anchors = np.unique(np.concatenate([_top(law.ravel(), 32), *anchors]))
    anchors = anchors[law.ravel()[anchors] > 0]
    return codes, _log_prob(law.ravel()[codes]), anchors


def _sampled_tails(codes, log_q, anchors, radix, states):
    """Add the exact anchors and importance-weight the remaining sampled tails."""
    unique, first, count = np.unique(codes, return_index=True, return_counts=True)
    use = ~np.isin(unique, anchors) & np.isfinite(log_q[first])
    chosen = np.r_[anchors, unique[use]]
    log_weights = np.r_[np.zeros(len(anchors)), np.log(count[use] / len(codes)) - log_q[first[use]]]
    return chosen[:, None] // radix % states, log_weights


def infer(p):
    """Return target slot probabilities and conditional coordinates at this deadline."""
    seen = p["seen"]
    runs, groups = p["eeg"].shape[:2]
    slots = len(p["initial"])
    dims = p["h"].shape[0]
    target, foil = np.where(~np.eye(slots, dtype=bool))
    states = len(target)
    target_map = np.eye(slots)[target]
    initial = p["initial"][target] / (slots - 1)
    transition = p["pair_transition"][:seen - 1]
    log_initial = _log_prob(initial)
    links = _log_prob(transition)
    precision, linear, offset = [
        np.stack(parts) for parts in zip(*[
            _run_likelihood(p, r, target, foil) for r in range(seen)
        ])
    ]
    linear = linear.transpose(1, 0, 2, 3).copy()
    offset = offset.transpose(1, 0, 2).copy()
    exact_tails = _possible_tails(initial, transition, 1024)
    radix = states ** np.arange(seen - 2, -1, -1)
    cache = None
    if exact_tails is None:
        pair_tables = _pair_tables(precision)
        grid = qmc.Sobol(seen - 1, scramble=False).random_base2(10 if seen < runs else 9)
        grid += 0.5 / len(grid)
        if seen < runs and groups >= 128:
            tail_count = states ** (seen - 1)
            valid = np.count_nonzero(initial)
            cache = (
                np.empty((tail_count, valid, dims * (2 * dims + 1)), dtype=np.float32),
                np.empty((tail_count, valid)),
                np.zeros(tail_count, dtype=np.bool_),
            )
        if seen == runs:
            grid = grid[:384]
            prior = log_initial
            reverse = []
            for link in links:
                joint = prior[:, None] + link
                prior = logsumexp(joint, axis=0)
                reverse.append(joint.T - np.where(np.isfinite(prior), prior, 0.0)[:, None])
            orders = (tuple(range(seen)), tuple(range(seen - 1, -1, -1)))
            searches = [
                (start, chain, order, _beam_tables(precision, order))
                for start, chain, order in zip((log_initial, prior), (links, reverse[::-1]), orders)
            ]
            row, col = np.tril_indices(2 * dims)
            coeffs = -0.5 * _packed(precision, row, col).reshape(seen * states, -1).T
            packed = row, col, coeffs
            unit = qmc.Sobol(2 * dims, scramble=False).random_base2(8)
            normal = ndtri(unit + 0.5 / len(unit))

    probability = np.empty((groups, runs, slots))
    conditional = np.empty((groups, slots, dims))
    for n in range(groups):
        if exact_tails is not None:
            tails, log_weights = exact_tails, np.zeros(len(exact_tails))
        elif seen < runs:
            codes, log_q, anchors = _initial_samples(
                linear[n], offset[n], log_initial, links, pair_tables, grid
            )
            tails, log_weights = _sampled_tails(codes, log_q, anchors, radix, states)
        else:
            candidates = _candidate_paths(precision, linear[n], offset[n], searches)
            proposed, log_q = _draw_final_tails(
                linear[n], offset[n], log_initial, links, pair_tables, grid
            )
            anchors = np.unique(candidates[0][:56, 1:] @ radix)
            tails, log_weights = _sampled_tails(proposed @ radix, log_q, anchors, radix, states)

        observed, moments = _tail_posterior(
            tails, log_weights, precision, linear[n], offset[n], log_initial, links, target_map,
            cache
        )
        if exact_tails is None and seen == runs:
            smooth, smooth_moments = _continuous_posterior(
                linear[n], offset[n], initial, transition, log_initial,
                links, candidates, packed, normal, target_map
            )
            # The two integrals place their nodes in different spaces. Blend
            # joint moments along with probabilities before conditioning.
            observed = 0.72 * observed + 0.28 * smooth
            moments = 0.72 * moments + 0.28 * smooth_moments

        probability[n, :seen] = observed / observed.sum(axis=-1, keepdims=True)
        mass = observed[0, :, None]
        mean = np.divide(moments, mass, out=np.zeros_like(moments), where=mass > 0)
        conditional[n] = np.clip(mean, -12, 12)

    for r in range(seen, runs):
        probability[:, r] = probability[:, r - 1] @ p["transition"][r - 1]
    return probability, conditional
