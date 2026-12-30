"""Genotype and event inference for one rolling readout panel."""
import numpy as np
from numba import njit
from scipy.sparse import csr_matrix
from scipy.special import expit, logsumexp, softmax
from threadpoolctl import threadpool_limits


def _incoming(count, total, freq, het, ambient, rho, rate):
    """Convert transferred effective counts into a prior over diploid genotypes."""
    count = np.clip(count, 0, total)
    hw = np.array([(1 - freq)**2, 2 * freq * (1 - freq), freq**2]).T
    log_hw = np.log(hw)
    alternatives = []
    evidence = []
    for background, bias, leakage, strength in (
        (rho, het, .012 + .025 * rate, .91),
        (rho + .04, np.full_like(het, .5), .019, .91),
    ):
        x = np.column_stack((np.zeros_like(het), bias, np.ones_like(het)))
        draw = .009 + .982 * ((1 - background) * x + background * ambient[:, None])
        draw = (1 - leakage) * draw + leakage * ambient[:, None]
        log_g = log_hw + strength * (
            count[..., None] * np.log(draw) + (total - count)[..., None] * np.log1p(-draw)
        )
        alternatives.append(log_g)
        evidence.append(logsumexp(log_g, axis=-1).sum())
    discovery_weight = expit((evidence[0] - evidence[1]) / 2)
    posterior = discovery_weight * softmax(alternatives[0], axis=-1)
    posterior += (1 - discovery_weight) * softmax(alternatives[1], axis=-1)
    # Earlier assignments can contaminate effective counts. Keep a small
    # population component so new reads can overturn overly strong evidence.
    posterior = .999 * posterior + .001 * hw
    return np.log(np.maximum(posterior, 1e-16)).transpose(1, 0, 2).astype(np.float32, order="C")


def _family_links(incoming, freq):
    """Find well-supported related pairs on the overlap and retain a forest."""
    k = incoming.shape[1]
    w = len(freq) // 2
    if k < 2 or w == 0:
        return []
    p = freq[:, None]
    zeros = np.zeros_like(p)
    h0 = np.concatenate((1 - p, p, zeros), axis=1)
    h1 = np.concatenate((zeros, 1 - p, p), axis=1)
    hw = (1 - p) * h0 + p * h1
    ibd1 = ((1 - p[:, :, None]) * h0[:, :, None] * h0[:, None, :]
            + p[:, :, None] * h1[:, :, None] * h1[:, None, :])
    ibd1 /= hw[:, :, None] * hw[:, None, :]
    ibd2 = np.eye(3)[None] / hw[:, :, None]
    ratios = np.array((ibd1, .25 + .5 * ibd1 + .25 * ibd2, .5 + .5 * ibd1))
    genotype = softmax(incoming[:w], axis=-1)
    first, second = np.triu_indices(k, 1)
    left = genotype[:, first]
    right = genotype[:, second]
    evidence = np.zeros((len(ratios), len(first)))
    for model, ratio in enumerate(ratios):
        agreement = np.einsum("lxy,lhx,lhy->lh", ratio[:w], left, right, optimize=False)
        evidence[model] = np.log(np.maximum(1e-12, agreement)).sum(axis=0)
    kind = evidence.argmax(axis=0)
    best = evidence.max(axis=0)
    parents = np.arange(k)

    def root(node):
        while node != parents[node]:
            node = parents[node]
        return node

    edges = []
    for edge in np.argsort(-best):
        if best[edge] < 12.:
            break
        a, b = first[edge], second[edge]
        root_a, root_b = root(a), root(b)
        if root_a != root_b:
            parents[root_b] = root_a
            edges.append((a, b, .06 + .94 * ratios[kind[edge]]))
    if not edges:
        return []
    neighbors = [[] for _ in range(k)]
    for a, b, ratio in edges:
        neighbors[a].append((b, ratio))
        neighbors[b].append((a, ratio))
    order = []
    visited = set()
    for node in range(k):
        if node in visited:
            continue
        visited.add(node)
        queue = [node]
        for source in queue:
            for target, ratio in neighbors[source]:
                if target not in visited:
                    visited.add(target)
                    queue.append(target)
                    order.append((source, target, ratio))
    return order


def _with_family(log_g, links):
    """Propagate genotype evidence over the inferred family forest."""
    if not links:
        return log_g
    joint = log_g.copy()
    upward = []
    for parent, child, ratio in reversed(links):
        message = np.log(np.einsum("lxy,ly->lx", ratio, softmax(joint[:, child], axis=1)))
        joint[:, parent] += message
        upward.append(message)
    for (parent, child, ratio), message in zip(links, reversed(upward)):
        cavity = softmax(joint[:, parent] - message, axis=1)
        joint[:, child] += np.log(np.einsum("lxy,lx->ly", ratio, cavity))
    return joint


def _model(k, het, ambient, rho, burst, minor, depth_max, doublet_rate):
    """Index latent cell states and tabulate the per-locus emission law."""
    n_loci = len(het)
    expression = np.array([
        np.column_stack((np.zeros(n_loci), bias, np.ones(n_loci)))
        for bias in (het, 1 - het)
    ])
    background = rho + .04
    baseline = .009 + .982 * background * ambient[:, None, None]
    scale = .982 * (1 - background)
    fractions = [np.broadcast_to(x[:, :, None], (n_loci, 3, 3)) for x in expression]
    templates = [np.arange(2).repeat(k)]
    first = [np.tile(np.arange(k), 2)]
    second = [np.full(2 * k, -1)]
    groups = [first[0]]
    priors = [np.full(2 * k, np.log((1 - doublet_rate) / (2 * k)))]
    upper_a, upper_b = np.triu_indices(k, 1)
    n_pairs = len(upper_a)
    if n_pairs:
        for state_a in range(2):
            for state_b in range(2):
                for swapped in range(2):
                    a, b = (upper_b, upper_a) if swapped else (upper_a, upper_b)
                    templates.append(np.full(n_pairs, len(fractions)))
                    fractions.append(
                        (1 - minor) * expression[state_a, :, :, None]
                        + minor * expression[state_b, :, None, :]
                    )
                    first.append(a)
                    second.append(b)
                    groups.append(k + np.arange(n_pairs))
                    priors.append(np.full(n_pairs, np.log(max(1e-12, doublet_rate) / (8*n_pairs))))
    draw = baseline + scale * np.array(fractions)
    types = [(a, d-a) for d in range(1, depth_max + 1) for a in range(d + 1)]
    table = np.empty((len(types), n_loci, len(fractions), 3, 3), np.float32)
    for index, (a, r) in enumerate(types):
        value = (1 - burst) * draw ** a * (1 - draw) ** r
        if not a:
            value += burst * (1 - draw)
        if not r:
            value += burst * draw
        table[index] = value.transpose(1, 0, 2, 3)
    return (table.reshape(-1, len(fractions), 3, 3), np.concatenate(templates),
            np.concatenate(first), np.concatenate(second), np.concatenate(groups),
            np.concatenate(priors))


def _screen(observed, table, templates, first, second, genotype, n_loci, log_prior):
    """Score all hypotheses under product genotype marginals to screen pairs."""
    scores = np.broadcast_to(log_prior, (observed.shape[0], len(first))).copy()
    for template in range(table.shape[1]):
        columns = np.flatnonzero(templates == template)
        emission = table[:, template].reshape(-1, n_loci, 3, 3).transpose(1, 0, 2, 3)
        left = genotype[:, first[columns]]
        if template < 2:
            likelihood = emission[..., 0] @ left.transpose(0, 2, 1)
        else:
            right = genotype[:, second[columns]]
            weights = (left[..., None] * right[..., None, :]).reshape(n_loci, len(columns), 9)
            likelihood = emission.reshape(n_loci, -1, 9) @ weights.transpose(0, 2, 1)
        flat = likelihood.transpose(1, 0, 2).reshape(len(table), -1)
        scores[:, columns] += observed @ np.log(flat)
    return scores


def _candidates(scores, k, total_groups, previous=None):
    n_rows, n_hypotheses = scores.shape
    if n_hypotheses <= 2 * k + 104:
        return np.broadcast_to(np.arange(n_hypotheses), scores.shape).copy()
    pair_score = scores[:, 2*k:]
    # Preserve both strong latent states and pairs supported by several states.
    marginal = logsumexp(pair_score.reshape(n_rows, 8, total_groups - k), axis=1)
    rank = pair_score + .25 * np.tile(marginal - marginal.max(axis=1, keepdims=True), (1, 8))
    take = 104
    chosen = np.argpartition(rank, -take, axis=1)[:, -take:]
    rank_at_chosen = np.take_along_axis(rank, chosen, axis=1)
    # Keep a fixed minimum as well as the near-optimal states above it.
    cutoff = np.minimum(
        np.partition(rank_at_chosen, -25, axis=1)[:, -25],
        rank.max(axis=1) - 10.,
    )
    top = np.where(rank_at_chosen >= cutoff[:, None], chosen + 2*k, -1)
    singlet_score = scores[:, :2*k]
    cutoff = np.minimum(
        np.partition(singlet_score, -min(12, 2*k), axis=1)[:, -min(12, 2*k)],
        singlet_score.max(axis=1) - 15.,
    )
    singles = np.where(singlet_score >= cutoff[:, None], np.arange(2*k), -1)
    if previous is not None:
        keep = min(36, previous.shape[1])
        previous_rank = np.argpartition(previous, -keep, axis=1)[:, -keep:]
        recent_scores = np.take_along_axis(previous, previous_rank, axis=1)
        recent_max = previous.max(axis=1, keepdims=True)
        previous_rank = np.where(recent_scores >= recent_max - 14., previous_rank, -1)
        joined = np.column_stack((singles, top, previous_rank))
    else:
        joined = np.column_stack((singles, top))
    result = np.full_like(joined, -1)
    width = 0
    for i, row in enumerate(joined):
        unique = np.unique(row[row >= 0])
        result[i, :len(unique)] = unique
        width = max(width, len(unique))
    return np.ascontiguousarray(result[:, :width])


@njit(fastmath={"contract", "reassoc"})
def _event_pass(offsets, loci, observed, table, templates, first, second, selected,
                log_prior, genotype_log, previous, incoming, damping):
    """Send leave-one-droplet-out likelihood messages to the covered genotypes."""
    n = len(offsets) - 1
    k = genotype_log.shape[1]
    scores = np.full((n, selected.shape[1]), -np.inf)
    updated = np.zeros_like(previous)
    new_log = incoming.copy()
    for row in range(n):
        start, stop = offsets[row], offsets[row + 1]
        size = stop - start
        cavities = np.empty((size, k, 3), np.float32)
        for index in range(size):
            p = start + index
            for donor in range(k):
                locus = loci[p]
                x = genotype_log[locus, donor, 0] - previous[p, donor, 0]
                y = genotype_log[locus, donor, 1] - previous[p, donor, 1]
                z = genotype_log[locus, donor, 2] - previous[p, donor, 2]
                maximum = max(x, y, z)
                a = np.exp(x - maximum)
                b = np.exp(y - maximum)
                c = np.exp(z - maximum)
                denom = a + b + c
                cavities[index, donor, 0] = a / denom
                cavities[index, donor, 1] = b / denom
                cavities[index, donor, 2] = c / denom

        conditional_shape = (selected.shape[1], size, 3) if damping > 0 else (1, 1, 3)
        conditional_a = np.empty(conditional_shape, np.float32)
        conditional_b = np.empty_like(conditional_a)
        for slot in range(selected.shape[1]):
            h = selected[row, slot]
            if h < 0:
                continue
            a, b = first[h], second[h]
            state = templates[h]
            score = log_prior[h]
            for index in range(size):
                matrix = table[observed[start + index], state]
                p0 = cavities[index, a, 0]
                p1 = cavities[index, a, 1]
                p2 = cavities[index, a, 2]
                if b < 0:
                    u0, u1, u2 = matrix[0, 0], matrix[1, 0], matrix[2, 0]
                else:
                    q0 = cavities[index, b, 0]
                    q1 = cavities[index, b, 1]
                    q2 = cavities[index, b, 2]
                    u0 = matrix[0, 0]*q0 + matrix[0, 1]*q1 + matrix[0, 2]*q2
                    u1 = matrix[1, 0]*q0 + matrix[1, 1]*q1 + matrix[1, 2]*q2
                    u2 = matrix[2, 0]*q0 + matrix[2, 1]*q1 + matrix[2, 2]*q2
                likelihood = p0*u0 + p1*u1 + p2*u2
                score += np.log(likelihood)
                if damping > 0:
                    inv = 1 / likelihood
                    conditional_a[slot, index, 0] = u0 * inv
                    conditional_a[slot, index, 1] = u1 * inv
                    conditional_a[slot, index, 2] = u2 * inv
                    if b >= 0:
                        conditional_b[slot, index, 0] = inv * (matrix[0, 0]*p0 + matrix[1, 0]*p1 + matrix[2, 0]*p2)
                        conditional_b[slot, index, 1] = inv * (matrix[0, 1]*p0 + matrix[1, 1]*p1 + matrix[2, 1]*p2)
                        conditional_b[slot, index, 2] = inv * (matrix[0, 2]*p0 + matrix[1, 2]*p1 + matrix[2, 2]*p2)
            scores[row, slot] = score

        if damping == 0:
            continue
        maximum = np.max(scores[row])
        weights = np.exp(scores[row] - maximum)
        weights /= weights.sum()
        # Each hypothesis contributes its posterior mass times the change
        # in likelihood when one member's genotype is held fixed.
        ratios = np.zeros((size, k, 3), np.float32)
        for slot in range(selected.shape[1]):
            h = selected[row, slot]
            weight = weights[slot]
            if h < 0 or weight < 1e-6:
                continue
            a, b = first[h], second[h]
            for index in range(size):
                for g in range(3):
                    ratios[index, a, g] += weight * (conditional_a[slot, index, g] - 1)
                if b >= 0:
                    for g in range(3):
                        ratios[index, b, g] += weight * (conditional_b[slot, index, g] - 1)
        for index in range(size):
            p = start + index
            for donor in range(k):
                for g in range(3):
                    message = np.log(max(1e-8, 1 + ratios[index, donor, g]))
                    value = damping * message + (1 - damping) * previous[p, donor, g]
                    updated[p, donor, g] = value
                    new_log[loci[p], donor, g] += value
    return scores, updated, new_log


def _pair_offset(scores, is_pair, rate):
    """Condition approximately on the supplied total number of doublets."""
    if rate <= 0:
        return -80.
    odds = logsumexp(np.where(is_pair, scores, -np.inf), axis=1)
    odds -= logsumexp(np.where(is_pair, -np.inf, scores), axis=1)
    low, high = -odds.max() - 30., -odds.min() + 30.
    for _ in range(32):
        mid = (low + high) / 2
        if expit(odds + mid).mean() < rate:
            low = mid
        else:
            high = mid
    return (low + high) / 2


def _resolve(count, total, alt, ref, k, freq, het, ambient, rho, rate, burst, minor, prior):
    n, n_loci = alt.shape
    n_groups = k * (k + 1) // 2
    effective_rate = round(n * prior) / n if k > 1 else 0.
    depth = alt + ref
    rows, loci = np.nonzero(depth)
    depths = depth[rows, loci].astype(np.int64)
    observations = (depths * (depths + 1) // 2 - 1 + alt[rows, loci]) * n_loci + loci
    offsets = np.r_[0, np.cumsum(np.bincount(rows, minlength=n))]
    table, templates, first, second, groups, log_prior = _model(
        k, het, ambient, rho, burst, minor, int(depth.max(initial=1)), effective_rate
    )
    observed = csr_matrix(
        (np.ones(len(rows), np.float32), (rows, observations)),
        shape=(n, len(table)),
    )
    freq = np.clip(freq, 1e-8, 1 - 1e-8)
    incoming = _incoming(count, total, freq, het, ambient, rho, rate)
    links = _family_links(incoming, freq)
    log_g = _with_family(incoming, links)
    previous = np.zeros((len(rows), k, 3), np.float32)
    scores = _screen(observed, table, templates, first, second, softmax(log_g, axis=-1).astype(np.float32),
                     n_loci, log_prior)
    selected = _candidates(scores, k, n_groups)
    adjustment = _pair_offset(scores, second >= 0, effective_rate)
    for step, damping in enumerate((.80, .66, .66, .66, .66, .66)):
        if step == 3 and selected.shape[1] < len(first):
            global_scores = _screen(
                observed, table, templates, first, second, softmax(log_g, axis=-1).astype(np.float32),
                n_loci, log_prior,
            )
            previous_scores = np.full((n, len(first)), -np.inf)
            row, slot = np.nonzero(selected >= 0)
            previous_scores[row, selected[row, slot]] = scores[row, slot]
            selected = _candidates(global_scores, k, n_groups, previous_scores)
        adjusted = log_prior + adjustment * (second >= 0)
        scores, previous, log_g = _event_pass(
            offsets, loci, observations, table, templates, first, second, selected,
            adjusted, log_g, previous, incoming, damping,
        )
        log_g = _with_family(log_g, links)
        mask = (selected >= 0) & (second[selected] >= 0)
        adjustment += _pair_offset(scores, mask, effective_rate)
    full_scores = _screen(
        observed, table, templates, first, second,
        softmax(log_g, axis=-1).astype(np.float32), n_loci, log_prior,
    )
    previous_scores = np.full_like(full_scores, -np.inf)
    row, slot = np.nonzero(selected >= 0)
    previous_scores[row, selected[row, slot]] = scores[row, slot]
    selected = _candidates(full_scores, k, n_groups, previous_scores)
    scores, _, _ = _event_pass(
        offsets, loci, observations, table, templates, first, second, selected,
        log_prior, log_g, previous, incoming, 0.,
    )
    row, slot = np.nonzero(selected >= 0)
    exact = np.zeros(full_scores.shape, dtype=bool)
    exact[row, selected[row, slot]] = True
    full_scores[row, selected[row, slot]] = scores[row, slot]
    pair = second >= 0
    # Keep a bounded probability tail for hypotheses outside the cavity pass.
    for group, tail in ((~pair, .0005), (pair, .004)):
        if not group.any():
            continue
        calculated = exact[:, group]
        group_scores = full_scores[:, group]
        log_exact = logsumexp(np.where(calculated, group_scores, -np.inf), axis=1)
        log_tail = logsumexp(np.where(calculated, -np.inf, group_scores), axis=1)
        shrink = np.minimum(0., np.log(tail) + log_exact - log_tail)
        group_scores += np.where(calculated, 0., shrink[:, None])
        full_scores[:, group] = group_scores
    latent_probability = softmax(full_scores + pair * _pair_offset(full_scores, pair, effective_rate), axis=1)
    probability = np.zeros((n, n_groups), np.float64)
    for index, group in enumerate(groups):
        probability[:, group] += latent_probability[:, index]
    probability /= probability.sum(axis=1, keepdims=True)
    genotype = softmax(log_g, axis=-1)
    dosage = (genotype[..., 1] * .5 + genotype[..., 2]).T
    return np.clip(dosage, 0, 1), np.clip(probability, 0, 1)


def resolve(count, total, alt, ref, k, freq, het, ambient, rho, rate, burst, minor, prior):
    """Return posterior diploid dosages and singlet or pair probabilities."""
    with threadpool_limits(limits=1, user_api="blas"):
        return _resolve(count, total, alt, ref, k, freq, het, ambient, rho, rate,
                        burst, minor, prior)
