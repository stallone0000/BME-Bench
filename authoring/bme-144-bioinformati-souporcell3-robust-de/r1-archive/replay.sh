cat > cluster.py <<'PY'
"""Discovery profiles for the pooled allele engine."""
import numpy as np
from scipy.linalg import eigh
from scipy.sparse import csr_matrix
from scipy.special import logsumexp, softmax
from threadpoolctl import threadpool_limits


def observations(alt, ref):
    """Pack expressed loci in cell order. cell_data here is the REF fraction."""
    cells = len(alt)
    cell, locus = np.nonzero(alt+ref)
    size = np.bincount(cell, minlength=cells)
    max_loci = int(size.max())
    cell_data = np.zeros((cells, max_loci))
    cell_loci = np.zeros((cells, max_loci), dtype=int)
    weights = np.zeros((cells, max_loci))
    index = np.arange(len(cell))-(np.cumsum(size)-size)[cell]
    ref_c, alt_c = ref[cell,locus], alt[cell,locus]
    cell_data[cell,index] = ref_c/(ref_c+alt_c)
    cell_loci[cell,index] = locus
    weights[cell,index] = 1.0
    return cell_data, cell_loci, weights


def _embedding(alt, depth, model, genotype):
    """Find shared allele residuals while removing each droplet's self-similarity."""
    mean = (model * genotype).sum(axis=0)
    variance = (genotype * (model - mean) ** 2).sum(axis=0)
    coverage = np.count_nonzero(depth, axis=0)
    weight = np.sqrt(variance) / (0.065 + mean * (1 - mean))
    weight /= (coverage + np.mean(coverage) * 0.55) ** 0.28
    residual = ((alt - depth * mean) * weight).astype(np.float32)
    residual /= np.maximum(1, depth.sum(axis=1, keepdims=True)) ** 0.42
    kernel = residual @ residual.T
    np.fill_diagonal(kernel, 0)
    return kernel


def _partition(features, k, rng):
    """Seed and fit a spherical partition of the allele embedding."""
    n = len(features)
    centers = np.empty((k, features.shape[1]), np.float32)
    centers[0] = features[rng.integers(n)]
    closest = np.ones(n)
    for h in range(1, k):
        closest = np.minimum(closest, np.maximum(0, 1 - features @ centers[h - 1]))
        chance = closest ** 2
        centers[h] = features[rng.choice(n, p=chance / chance.sum())] if chance.sum() else features[h % n]
    previous = None
    for _ in range(35):
        scores = features @ centers.T
        labels = scores.argmax(axis=1)
        if previous is not None and np.array_equal(previous, labels):
            break
        previous = labels
        for h in range(k):
            members = features[labels == h]
            if len(members):
                center = members.sum(axis=0)
                centers[h] = center / max(1e-9, np.linalg.norm(center))
            else:
                centers[h] = features[np.argmin(scores.max(axis=1))]
    return labels


def _genotypes(mass, alt, ref, log_model, log_prior, strength):
    a = mass.T @ alt
    r = mass.T @ ref
    logits = log_prior + strength * (
        a[:, None, :] * log_model[0] + r[:, None, :] * log_model[1]
    )
    return softmax(logits, axis=1)


def _singlet_table(genotype, draw_alt, draw_ref, outcomes):
    likelihood = np.einsum("hgj,ogj->ojh", genotype, outcomes, optimize=False)
    return np.log(np.maximum(likelihood, 1e-12)).reshape(-1, len(genotype))


def _pair_table(genotype, model, pairs, types):
    first, second = pairs
    size, loci = len(first), model.shape[1]
    weights = genotype[first, :, None, :] * genotype[second, None, :, :]
    pair_model = (model[:, None, :] + model[None, :, :]) * .5
    log_table = np.empty((len(types), loci, size), np.float32)
    for index, (a, r) in enumerate(types):
        likelihood = np.einsum(
            "hgjl,gjl->lh", weights, pair_model ** a * (1 - pair_model) ** r,
            optimize=False,
        )
        log_table[index] = np.log(np.maximum(likelihood, 1e-12))
    return log_table.reshape(-1, size)


def _project_scores(start, reliability, locks, alt, ref):
    profiles = start.copy()
    depth = np.asarray(alt.sum(axis=1) + ref.sum(axis=1)).ravel()
    for scale in (13.5, 27.0):
        scores = alt @ np.log(profiles.T) + ref @ np.log1p(-profiles.T)
        w = softmax(scores * (scale / np.maximum(1, depth[:, None])), axis=1)
        w *= reliability[:, None]
        a = (alt.T @ w).T
        r = (ref.T @ w).T
        profiles[~locks] = ((1 + a) / (2 + a + r))[~locks]
    return alt @ np.log(profiles.T) + ref @ np.log1p(-profiles.T)


def _initialize(alt, ref, k, freq, het, ambient, rho, rate):
    n, loci = alt.shape
    depth = alt + ref
    a_float, r_float = alt.astype(np.float32), ref.astype(np.float32)
    model = (.009 + .982 * ((1 - rho) * np.array([np.zeros(loci), het, np.ones(loci)])
                             + rho * ambient)).astype(np.float32)
    prior = np.array([(1 - freq)**2, 2 * freq * (1 - freq), freq**2], np.float32)
    log_prior = np.log(prior)[None, :, :]
    logs = np.log(model), np.log1p(-model)

    types = [(a, d - a) for d in range(1, int(depth.max()) + 1) for a in range(d + 1)]
    row, col = np.nonzero(depth)
    d = depth[row, col].astype(int)
    obs = (d * (d + 1) // 2 - 1 + alt[row, col]) * loci + col
    observed = csr_matrix((np.ones(len(row), np.float32), (row, obs)), shape=(n, len(types)*loci))
    outcomes = np.array([model ** a * (1 - model) ** r for a, r in types], np.float32)
    alt_sparse, ref_sparse = csr_matrix(a_float), csr_matrix(r_float)

    kernel = _embedding(a_float, depth, model, prior)
    dims = min(n, k + max(4, k // 3))
    eigenvalues, eigenvectors = eigh(kernel, subset_by_index=(n - dims, n - 1), driver="evr")
    features = eigenvectors * np.sqrt(np.maximum(eigenvalues, 1e-6))
    features /= np.maximum(1e-8, np.linalg.norm(features, axis=1, keepdims=True))
    rng = np.random.default_rng(17291)
    one_hot = np.eye(k, dtype=np.float32)
    best_value = -np.inf
    pairs = np.triu_indices(k, 1)
    rate = round(n * rate) / n if k > 1 else 0.

    def fit(mass, steps):
        for step in range(steps):
            genotype = _genotypes(mass, a_float, r_float, logs, log_prior, .8)
            ll = observed @ _singlet_table(genotype, None, None, outcomes)
            abundance = (mass.sum(axis=0) + 8) / (mass.sum() + 8 * k)
            joint = ll + .6 * np.log(abundance)
            updated = softmax(joint * min(.93, .62 + step*.055), axis=1)
            if step >= 5 and np.mean(np.abs(updated - mass)) < .00013:
                mass = updated
                break
            mass = updated
        return mass, genotype, ll, abundance

    for attempt in range(6 if n >= 400 else 3):
        dim = min(dims, k + (attempt % 3) * 3)
        labels = _partition(np.ascontiguousarray(features[:, -dim:]), k, rng)
        mass, genotype, ll, abundance = fit(one_hot[labels], 15)
        value = logsumexp(ll + np.log(abundance), axis=1).sum()
        if value > best_value:
            best_value, best_mass = value, mass

    mass, genotype, ll, abundance = fit(best_mass, 18)
    if rate:
        for _ in range(6):
            pair_prior = abundance[pairs[0]] * abundance[pairs[1]]
            pair_prior *= 1 / (1 - abundance[pairs[0]]) + 1 / (1 - abundance[pairs[1]])
            pair_ll = observed @ _pair_table(genotype, model, pairs, types)
            joint = np.column_stack((ll + np.log((1 - rate) * abundance),
                                     pair_ll + np.log(rate * pair_prior)))
            mass = softmax(joint, axis=1)[:, :k].copy()
            genotype = _genotypes(mass, a_float, r_float, logs, log_prior, .88)
            ll = observed @ _singlet_table(genotype, None, None, outcomes)
            abundance = (mass.sum(axis=0) + 4) / (mass.sum() + 4*k)
    else:
        mass = softmax(ll + np.log(abundance), axis=1)

    reliability = np.clip(mass.sum(axis=1), 0, 1)
    start = (genotype * model).sum(axis=1)
    locks = np.zeros(k, dtype=bool)
    targets = mass.argmax(axis=1)
    trust = mass.max(axis=1)
    support = np.bincount(targets, weights=trust, minlength=k)
    for _ in range(k // 2):
        projected = _project_scores(start, reliability, locks, alt_sparse, ref_sparse)
        own = projected[np.arange(n), targets].copy()
        projected[np.arange(n), targets] = -np.inf
        margin = own - projected.max(axis=1)
        risk = trust / (1 + np.exp(np.clip(margin / 2.5, -30, 30)))
        loss = np.bincount(targets, weights=risk, minlength=k) / np.maximum(1, support)
        loss[locks] = -1
        locks[loss.argmax()] = True
    return np.clip(start, .001, .999), reliability, locks


def initialize(alt, ref, k, freq, het, ambient, rho, rate):
    with threadpool_limits(limits=1, user_api="blas"):
        return _initialize(alt, ref, k, freq, het, ambient, rho, rate)
PY
cat > consensus.py <<'PY'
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
    return np.log(np.maximum(posterior, 1e-16)).transpose(1, 0, 2).copy()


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
        emission = table[:, template].reshape(-1, n_loci, 3, 3)
        left = genotype[:, first[columns]]
        if template < 2:
            likelihood = np.einsum("olx,lhx->olh", emission[..., 0], left, optimize=False)
        else:
            right = genotype[:, second[columns]]
            likelihood = np.einsum("olxy,lhx,lhy->olh", emission, left, right, optimize=False)
        scores[:, columns] += observed @ np.log(likelihood.reshape(len(table), -1))
    return scores


def _candidates(scores, k, groups, total_groups, previous=None):
    n_rows, n_hypotheses = scores.shape
    if n_hypotheses <= 2 * k + 104:
        return np.broadcast_to(np.arange(n_hypotheses), scores.shape).copy()
    pair_score = scores[:, 2*k:]
    # Preserve both strong latent states and pairs supported by several states.
    marginal = logsumexp(pair_score.reshape(n_rows, 8, total_groups - k), axis=1)
    rank = pair_score + .25 * np.tile(marginal - marginal.max(axis=1, keepdims=True), (1, 8))
    take = 104
    top = np.argpartition(rank, -take, axis=1)[:, -take:] + 2*k
    if previous is not None:
        keep = min(48, previous.shape[1])
        previous_rank = np.argpartition(previous, -keep, axis=1)[:, -keep:]
        joined = np.column_stack((top, previous_rank))
        top = np.full_like(joined, -1)
        for i, row in enumerate(joined):
            unique = np.unique(row[row >= 2*k])
            top[i, :len(unique)] = unique
    return np.ascontiguousarray(np.column_stack((np.broadcast_to(np.arange(2*k), (n_rows, 2*k)), top)))


@njit
def _event_pass(offsets, loci, observed, table, templates, first, second, selected,
                log_prior, genotype_log, previous, incoming, damping):
    """Send leave-one-droplet-out likelihood messages to the covered genotypes."""
    n = len(offsets) - 1
    n_loci, k, _ = genotype_log.shape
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
                logits = genotype_log[loci[p], donor] - previous[p, donor]
                maximum = np.max(logits)
                a = np.exp(logits[0] - maximum)
                b = np.exp(logits[1] - maximum)
                c = np.exp(logits[2] - maximum)
                denom = a + b + c
                cavities[index, donor, 0] = a / denom
                cavities[index, donor, 1] = b / denom
                cavities[index, donor, 2] = c / denom

        conditional_a = np.empty((selected.shape[1], size, 3), np.float32)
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
                p0, p1, p2 = cavities[index, a]
                if b < 0:
                    u0, u1, u2 = matrix[0, 0], matrix[1, 0], matrix[2, 0]
                else:
                    q0, q1, q2 = cavities[index, b]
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
    low, high = -35., 35.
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
    incoming = _incoming(count, total, freq, het, ambient, rho, rate)
    log_g = incoming.copy()
    previous = np.zeros((len(rows), k, 3), np.float32)
    scores = _screen(observed, table, templates, first, second, softmax(log_g, axis=-1).astype(np.float32),
                     n_loci, log_prior)
    selected = _candidates(scores, k, groups, n_groups)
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
            selected = _candidates(global_scores, k, groups, n_groups, previous_scores)
        adjusted = log_prior + adjustment * (second >= 0)
        scores, previous, log_g = _event_pass(
            offsets, loci, observations, table, templates, first, second, selected,
            adjusted, log_g, previous, incoming, damping,
        )
        mask = (selected >= 0) & (second[selected] >= 0)
        adjustment += _pair_offset(scores, mask, effective_rate)
    scores, _, _ = _event_pass(
        offsets, loci, observations, table, templates, first, second, selected,
        log_prior, log_g, previous, incoming, 0.,
    )
    mask = (selected >= 0) & (second[selected] >= 0)
    latent_probability = softmax(scores + mask * _pair_offset(scores, mask, effective_rate), axis=1)
    probability = np.zeros((n, n_groups), np.float64)
    row, slot = np.nonzero(selected >= 0)
    np.add.at(probability, (row, groups[selected[row, slot]]), latent_probability[row, slot])
    probability /= probability.sum(axis=1, keepdims=True)
    genotype = softmax(log_g, axis=-1)
    dosage = (genotype[..., 1] * .5 + genotype[..., 2]).T
    return np.clip(dosage, 0, 1), np.clip(probability, 0, 1)


def resolve(count, total, alt, ref, k, freq, het, ambient, rho, rate, burst, minor, prior):
    with threadpool_limits(limits=1, user_api="blas"):
        return _resolve(count, total, alt, ref, k, freq, het, ambient, rho, rate,
                        burst, minor, prior)
PY
python3 - <<'PY'
p='cluster.py'
s=open(p).read().replace('from scipy.special import logsumexp, softmax','from scipy.special import expit, logsumexp, softmax')
s=s.replace('    mean = (model * genotype).sum(axis=0)\n','    mean = (model * genotype).sum(axis=0)\n    mean = (alt.sum(axis=0) + 12 * mean) / (depth.sum(axis=0) + 12)\n',1)
s=s.replace('_singlet_table(genotype, draw_alt, draw_ref, outcomes)', '_singlet_table(genotype, outcomes)').replace('_singlet_table(genotype, None, None, outcomes)', '_singlet_table(genotype, outcomes)')
i=s.index('    for attempt in range(')
j=s.index('    if rate:',i)
s=s[:i]+'''    null = observed @ _singlet_table(prior[None], outcomes)
    num_loci = np.maximum(1, np.bincount(row, minlength=n))
    splits = (np.arange(0, n, 2), np.arange(1, n, 2))

    def held_out(mass):
        scores = np.empty_like(mass)
        for train, test in (splits, splits[::-1]):
            genotype = _genotypes(mass[train], a_float[train], r_float[train],
                                  logs, log_prior, .88)
            scores[test] = observed[test] @ _singlet_table(genotype, outcomes)
        return scores

    def objective(mass, abundance):
        cross = held_out(mass)
        score = logsumexp(cross + np.log(abundance), axis=1)
        # A donor candidate should explain cells that were unassigned even
        # when their own counts are left out of its fitted genotype.
        return np.maximum(score, null[:, 0] - 1.).sum(), cross

    for attempt in range(8 if n >= 400 else 3):
        dim = min(dims, k + (attempt % 3) * 3)
        labels = _partition(np.ascontiguousarray(features[:, -dim:]), k, rng)
        mass, genotype, ll, abundance = fit(one_hot[labels], 16)
        value, cross = objective(mass, abundance)
        if value > best_value:
            best_value, best_mass = value, mass

    mass, genotype, ll, abundance = fit(best_mass, 18)
    best_value, cross = objective(mass, abundance)
    if n >= 400:
        tried = np.zeros(k)
        for attempt in range(min(10, k)):
            signal = (cross - null) / num_loci[:, None]
            strength = (mass * signal).sum(axis=0) / (1 + mass.sum(axis=0))
            profile = (genotype * model).sum(axis=1)
            profile -= profile.mean(axis=0)
            profile /= np.maximum(1e-8, np.linalg.norm(profile, axis=1, keepdims=True))
            similarity = profile @ profile.T
            np.fill_diagonal(similarity, -1)
            duplicate = np.maximum(0, similarity.max(axis=1) - .50)
            candidate = np.argmin(strength - .45 * duplicate + tried)
            tried[candidate] += .18
            keep = np.arange(k) != candidate
            best_known = signal[:, keep].max(axis=1)
            unexplained = expit((.055 - best_known) / .038).astype(np.float32)
            if rate:
                others = np.flatnonzero(keep)
                local_pairs = np.triu_indices(len(others), 1)
                table = _pair_table(genotype[others], model, local_pairs, types)
                pair_gain = ((observed @ table).max(axis=1) - null[:, 0]) / num_loci
                unexplained *= expit((.103 - pair_gain) / .040)
            weighted_kernel = kernel * unexplained[:, None] * unexplained
            d = min(6, n)
            values, vectors = eigh(weighted_kernel, subset_by_index=(n-d, n-1), driver="evr")
            embedding = vectors * np.sqrt(np.maximum(1e-6, values))
            embedding /= np.maximum(1e-9, np.linalg.norm(embedding, axis=1, keepdims=True))
            pool = np.flatnonzero(unexplained >= np.quantile(unexplained, .70))
            partition = _partition(embedding[pool], min(5, len(pool)), rng)
            seed_mass = np.zeros((n, 8), np.float32)
            seed_mass[pool, partition] = unexplained[pool]
            direction = vectors[:, -1]
            seed_mass[:, 5] = np.maximum(0, direction) * unexplained
            seed_mass[:, 6] = np.maximum(0, -direction) * unexplained
            seed_mass[:, 5:7] *= 40 / np.maximum(.001, seed_mass[:, 5:7].sum(axis=0))
            seed_mass[:, 7] = mass[:, candidate]
            guesses = _genotypes(seed_mass, a_float, r_float, logs, log_prior, .88)
            guess_score = observed @ _singlet_table(guesses, outcomes)
            current_gain = (ll[:, keep].max(axis=1) - null[:, 0]) / num_loci
            gain = (guess_score[:, :7] - null) / num_loci[:, None]
            quality = (unexplained[:, None] * np.maximum(0, gain - current_gain[:, None] - .025)).sum(axis=0)
            for seed in np.argsort(-quality)[:2]:
                proposed = ll.copy()
                proposed[:, candidate] = guess_score[:, seed]
                new_mass = softmax(.8 * (proposed + .6 * np.log(abundance)), axis=1)
                proposal, new_g, new_ll, new_abundance = fit(new_mass, 18)
                value, new_cross = objective(proposal, new_abundance)
                if value > best_value + 1.:
                    best_value = value
                    mass, genotype, ll, abundance, cross = proposal, new_g, new_ll, new_abundance, new_cross
                    tried[:] = 0
                    break

'''+s[j:]
open(p,'w').write(s)
PY
python3 - <<'PY'
p='consensus.py'
s=open(p).read().replace('def _candidates(scores, k, groups, total_groups, previous=None):','def _candidates(scores, k, total_groups, previous=None):')
s=s.replace('selected = _candidates(scores, k, groups, n_groups)','selected = _candidates(scores, k, n_groups)').replace('selected = _candidates(global_scores, k, groups, n_groups, previous_scores)','selected = _candidates(global_scores, k, n_groups, previous_scores)')
start=s.index('    take = 104')
end=s.index('\n\n@njit',start)
s=s[:start]+'''    take = 104
    chosen = np.argpartition(rank, -take, axis=1)[:, -take:]
    rank_at_chosen = np.take_along_axis(rank, chosen, axis=1)
    cutoff = np.maximum(
        np.partition(rank_at_chosen, -25, axis=1)[:, -25],
        rank.max(axis=1) - 10.,
    )
    # Keep a fixed minimum as well as the near-optimal states above it.
    cutoff = np.minimum(cutoff, np.partition(rank_at_chosen, -25, axis=1)[:, -25])
    cutoff = np.minimum(cutoff, rank.max(axis=1) - 10.)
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
'''+s[end:]
s=s.replace('''    cutoff = np.maximum(
        np.partition(rank_at_chosen, -25, axis=1)[:, -25],
        rank.max(axis=1) - 10.,
    )
    # Keep a fixed minimum as well as the near-optimal states above it.
    cutoff = np.minimum(cutoff, np.partition(rank_at_chosen, -25, axis=1)[:, -25])
    cutoff = np.minimum(cutoff, rank.max(axis=1) - 10.)''','''    # Keep a fixed minimum as well as the near-optimal states above it.
    cutoff = np.minimum(
        np.partition(rank_at_chosen, -25, axis=1)[:, -25],
        rank.max(axis=1) - 10.,
    )''')
s=s.replace('@njit\ndef _event_pass','@njit(fastmath={"contract", "reassoc"})\ndef _event_pass')
s=s.replace('    n_loci, k, _ = genotype_log.shape','    k = genotype_log.shape[1]')
s=s.replace('''                logits = genotype_log[loci[p], donor] - previous[p, donor]
                maximum = np.max(logits)
                a = np.exp(logits[0] - maximum)
                b = np.exp(logits[1] - maximum)
                c = np.exp(logits[2] - maximum)''','''                locus = loci[p]
                x = genotype_log[locus, donor, 0] - previous[p, donor, 0]
                y = genotype_log[locus, donor, 1] - previous[p, donor, 1]
                z = genotype_log[locus, donor, 2] - previous[p, donor, 2]
                maximum = max(x, y, z)
                a = np.exp(x - maximum)
                b = np.exp(y - maximum)
                c = np.exp(z - maximum)''')
s=s.replace('''            for index in range(size):
                matrix = table[observed[start + index], state]
                p0, p1, p2 = cavities[index, a]
                if b < 0:
                    u0, u1, u2 = matrix[0, 0], matrix[1, 0], matrix[2, 0]
                else:
                    q0, q1, q2 = cavities[index, b]
                    u0 = matrix[0, 0]*q0 + matrix[0, 1]*q1 + matrix[0, 2]*q2
                    u1 = matrix[1, 0]*q0 + matrix[1, 1]*q1 + matrix[1, 2]*q2
                    u2 = matrix[2, 0]*q0 + matrix[2, 1]*q1 + matrix[2, 2]*q2''','''            for index in range(size):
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
                    u2 = matrix[2, 0]*q0 + matrix[2, 1]*q1 + matrix[2, 2]*q2''')
s=s.replace('np.log(np.maximum(posterior, 1e-16)).transpose(1, 0, 2).copy()','np.log(np.maximum(posterior, 1e-16)).transpose(1, 0, 2).astype(np.float32, order="C")')
open(p,'w').write(s)
PY
python3 - <<'PY'
p='consensus.py'
s=open(p).read().replace('conditional_a = np.empty((selected.shape[1], size, 3), np.float32)','conditional_shape = (selected.shape[1], size, 3) if damping > 0 else (1, 1, 3)\n        conditional_a = np.empty(conditional_shape, np.float32)')
s=s.replace('    scores, _, _ = _event_pass(\n','    selected = np.broadcast_to(np.arange(len(first)), (n, len(first))).copy()\n    scores, _, _ = _event_pass(\n')
open(p,'w').write(s)
PY
python3 - <<'PY'
p='consensus.py'
s=open(p).read()
where=s.index('def _model')
s=s[:where]+'''def _family_links(incoming, freq):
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
    integrated = np.einsum("mlxy,lhx,lhy->mh", np.log(np.ones((1, w, 3, 3))),
                           left, right, optimize=False) if False else None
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


'''+s[where:]
s=s.replace('''    integrated = np.einsum("mlxy,lhx,lhy->mh", np.log(np.ones((1, w, 3, 3))),
                           left, right, optimize=False) if False else None
''','')
s=s.replace('    log_g = incoming.copy()','    links = _family_links(incoming, freq)\n    log_g = _with_family(incoming, links)')
s=s.replace('        mask = (selected >= 0) & (second[selected] >= 0)','        log_g = _with_family(log_g, links)\n        mask = (selected >= 0) & (second[selected] >= 0)',1)
open(p,'w').write(s)
PY
python3 - <<'PY'
p='cluster.py'
s=open(p).read().replace('def _embedding(alt, depth, model, genotype):','def _embedding(alt, depth, model, genotype, expected=None):').replace('    residual = ((alt - depth * mean) * weight).astype(np.float32)','    residual = ((alt - depth * (mean if expected is None else expected)) * weight).astype(np.float32)')
s=s.replace('    prior = np.array([(1 - freq)**2, 2 * freq * (1 - freq), freq**2], np.float32)','    freq = np.clip(freq, 1e-8, 1 - 1e-8)\n    prior = np.array([(1 - freq)**2, 2 * freq * (1 - freq), freq**2], np.float32)')
s=s.replace('        for attempt in range(min(10, k)):','        for attempt in range(min(13, k)):',1)
s=s.replace('''            duplicate = np.maximum(0, similarity.max(axis=1) - .50)
            candidate''','''            duplicate = np.maximum(0, similarity.max(axis=1) - .50)
            if strength.min() > .105 and duplicate.max() < .045:
                break
            candidate''')
s=s.replace('''            best_known = signal[:, keep].max(axis=1)
            unexplained = expit((.055 - best_known) / .038).astype(np.float32)
            if rate:''','''            known_scores = signal[:, keep]
            best_known = known_scores.max(axis=1)
            pivot = np.clip(np.quantile(best_known, .36), .052, .125)
            unexplained = expit((pivot - best_known) / .034).astype(np.float32)
            if rate and attempt % 3 != 1:''')
s=s.replace('''                unexplained *= expit((.103 - pair_gain) / .040)
            weighted_kernel = kernel * unexplained[:, None] * unexplained
            d = min(6, n)''','''                unexplained *= expit((pivot + .045 - pair_gain) / .038)
            if attempt % 3:
                known_profile = (genotype[keep] * model).sum(axis=1)[known_scores.argmax(axis=1)]
                if attempt % 3 == 1:
                    known_profile = .65 * known_profile + .35 * (profile.mean()
                        + (genotype[keep] * model).sum(axis=1).mean(axis=0))
                residual_kernel = _embedding(a_float, depth, model, prior, known_profile)
            else:
                residual_kernel = kernel
            weighted_kernel = residual_kernel * unexplained[:, None] * unexplained
            d = min(6, n)''')
s=s.replace('''            pool = np.flatnonzero(unexplained >= np.quantile(unexplained, .70))
            partition = _partition(embedding[pool], min(5, len(pool)), rng)
            seed_mass = np.zeros((n, 8), np.float32)
            seed_mass[pool, partition] = unexplained[pool]
            direction = vectors[:, -1]
            seed_mass[:, 5] = np.maximum(0, direction) * unexplained
            seed_mass[:, 6] = np.maximum(0, -direction) * unexplained
            seed_mass[:, 5:7] *= 40 / np.maximum(.001, seed_mass[:, 5:7].sum(axis=0))
            seed_mass[:, 7] = mass[:, candidate]
''','''            pool = np.flatnonzero(unexplained >= np.quantile(unexplained, .72))
            partition = _partition(embedding[pool], min(6, len(pool)), rng)
            seed_mass = np.zeros((n, 12), np.float32)
            seed_mass[pool, partition] = unexplained[pool]
            for axis in range(3):
                direction = vectors[:, -axis-1]
                count = min(n, max(26, int(.025 * n)))
                low = np.argpartition(direction, count - 1)[:count]
                high = np.argpartition(direction, -count)[-count:]
                seed_mass[low, 6 + 2*axis] = .45 + .55 * unexplained[low]
                seed_mass[high, 7 + 2*axis] = .45 + .55 * unexplained[high]
''')
s=s.replace('gain = (guess_score[:, :7] - null)', 'gain = (guess_score - null)')
s=s.replace('for seed in np.argsort(-quality)[:2]:', 'for seed in np.argsort(-quality)[:(4 if strength[candidate] < .02 else 2)]:')
s=s.replace('known_profile = .65 * known_profile + .35 * (profile.mean()\n                        + (genotype[keep] * model).sum(axis=1).mean(axis=0))','known_profile = .65 * known_profile + .35 * (genotype[keep] * model).sum(axis=1).mean(axis=0)')
open(p,'w').write(s)
PY
python3 - <<'PY'
p='consensus.py'
s=open(p).read()
s=s.replace('    incoming = _incoming(count, total, freq, het, ambient, rho, rate)','    freq = np.clip(freq, 1e-8, 1 - 1e-8)\n    incoming = _incoming(count, total, freq, het, ambient, rho, rate)')
start=s.index('    selected = np.broadcast_to(np.arange(len(first))')
stop=s.index('    genotype = softmax(log_g, axis=-1)',start)
s=s[:start]+'''    full_scores = _screen(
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
'''+s[stop:]
open(p,'w').write(s)
PY
python3 - <<'PY'
p='cluster.py'
s=open(p).read()
i=s.index('            keep = np.arange(k) != candidate')
s=s[:i]+'''            if attempt % 3 == 0 and strength[candidate] < .075:
                # A weak slot can be used to separate two donors that were
                # merged into one of the other profiles during initialization.
                split_found = False
                possible = np.argsort(strength)
                for source in possible[possible != candidate][:4]:
                    members = np.flatnonzero(mass[:, source] > .28)
                    if len(members) < 40:
                        continue
                    local = kernel[np.ix_(members, members)]
                    center = local.mean(axis=0)
                    local = local - center - center[:, None] + center.mean()
                    dims = min(4, len(members))
                    values, vectors = eigh(local, subset_by_index=(len(members)-dims, len(members)-1))
                    vectors *= np.sqrt(np.maximum(1e-6, values))
                    vectors /= np.maximum(1e-8, np.linalg.norm(vectors, axis=1, keepdims=True))
                    for split in (_partition(vectors, 2, rng),
                                  (vectors[:, -1] > np.median(vectors[:, -1])).astype(int)):
                        if np.bincount(split, minlength=2).min() < 14:
                            continue
                        seed_mass = np.zeros((n, 2), np.float32)
                        seed_mass[members, split] = mass[members, source]
                        guesses = _genotypes(seed_mass, a_float, r_float, logs, log_prior, .88)
                        proposed = ll.copy()
                        proposed[:, [source, candidate]] = observed @ _singlet_table(guesses, outcomes)
                        new_mass = softmax(.8 * (proposed + .6 * np.log(abundance)), axis=1)
                        proposal, new_g, new_ll, new_abundance = fit(new_mass, 18)
                        value, new_cross = objective(proposal, new_abundance)
                        if value > best_value + max(6., .007 * len(members) * num_loci[members].mean()):
                            best_value = value
                            mass, genotype, ll, abundance, cross = proposal, new_g, new_ll, new_abundance, new_cross
                            tried[:] = 0
                            split_found = True
                            break
                    if split_found:
                        break
                if split_found:
                    continue
'''+s[i:]
s=s.replace('''    types = [(a, d - a)''','''    if not depth.any():
        start = np.broadcast_to((prior * model).sum(axis=0), (k, loci)).copy()
        return start, np.full(n, 1 - rate), np.zeros(k, dtype=bool)

    types = [(a, d - a)''')
open(p,'w').write(s)
PY
python3 - <<'PY'
p='cluster.py'
s=open(p).read()
where=s.index('def _project_scores')
s=s[:where]+'''def _singlet_mass(singlet_score, pair_score, rate, target_rate):
    odds = logsumexp(pair_score, axis=1) - logsumexp(singlet_score, axis=1)
    odds += np.log(rate / (1 - rate))
    low, high = -30., 30.
    for _ in range(24):
        shift = (low + high) / 2
        if expit(odds + shift).mean() < target_rate:
            low = shift
        else:
            high = shift
    return softmax(singlet_score, axis=1) * expit(-odds - (low + high) / 2)[:, None]


'''+s[where:]
s=s.replace('def _singlet_mass(singlet_score, pair_score, rate, target_rate):','def _singlet_mass(singlet_score, pair_score, rate):').replace('    odds += np.log(rate / (1 - rate))\n','').replace('expit(odds + shift).mean() < target_rate','expit(odds + shift).mean() < rate')
s=s.replace('''            joint = np.column_stack((ll + np.log((1 - rate) * abundance),
                                     pair_ll + np.log(rate * pair_prior)))
            mass = softmax(joint, axis=1)[:, :k].copy()''','''            mass = _singlet_mass(ll + np.log(abundance), pair_ll + np.log(pair_prior), rate)''')
s=s.replace('    reliability = np.clip(mass.sum(axis=1), 0, 1)','''    singlet = mass.sum(axis=1)
    certainty = mass.max(axis=1) / np.maximum(singlet, 1e-12)
    reliability = np.clip(singlet * certainty ** .3, 0, 1)''')
open(p,'w').write(s)
PY
python3 - <<'PY'
p='consensus.py'
s=open(p).read()
a=s.index('        emission = table[:, template]')
b=s.index('    return scores',a)
s=s[:a]+'''        emission = table[:, template].reshape(-1, n_loci, 3, 3).transpose(1, 0, 2, 3)
        left = genotype[:, first[columns]]
        if template < 2:
            likelihood = emission[..., 0] @ left.transpose(0, 2, 1)
        else:
            right = genotype[:, second[columns]]
            weights = (left[..., None] * right[..., None, :]).reshape(n_loci, len(columns), 9)
            likelihood = emission.reshape(n_loci, -1, 9) @ weights.transpose(0, 2, 1)
        flat = likelihood.transpose(1, 0, 2).reshape(len(table), -1)
        scores[:, columns] += observed @ np.log(flat)
'''+s[b:]
open(p,'w').write(s)
PY
python3 - <<'PY'
p='cluster.py'
s=open(p).read()
mark=s.index('def _partition')
s=s[:mark]+'''def _genotype_kernel(prior, outcomes, row, col, obs, a_float, depth):
    """Compare the genotype information contributed by overlapping observations."""
    n, loci = a_float.shape
    posterior = outcomes * prior
    posterior /= posterior.sum(axis=1, keepdims=True)
    code = obs // loci
    coverage = np.bincount(col, minlength=loci)
    locus_scale = (coverage + .55 * coverage.mean()) ** -.28
    row_scale = np.maximum(1, depth.sum(axis=1)) ** -.42
    kernel = np.zeros((n, n), np.float32)
    features = np.zeros_like(a_float)
    for g in range(3):
        direction = posterior[code, g, col]
        center = (np.bincount(col, weights=direction, minlength=loci) + 8 * prior[g]) / (coverage + 8)
        scaled = (direction - center[col]) * locus_scale[col] * row_scale[row]
        scaled /= np.sqrt(.08 + prior[g, col])
        features[row, col] = scaled
        kernel += features @ features.T
    np.fill_diagonal(kernel, 0)
    return kernel


'''+s[mark:]
s=s.replace('    kernel = _embedding(a_float, depth, model, prior)','    kernel = _genotype_kernel(prior, outcomes, row, col, obs, a_float, depth)')
open(p,'w').write(s)
PY
python3 - <<'PY'
p='cluster.py'
s=open(p).read().replace('def _embedding(alt, depth, model, genotype, expected=None):','def _residual_kernel(alt, depth, model, genotype, expected):').replace('(mean if expected is None else expected)','expected').replace('_embedding(a_float, depth, model, prior, known_profile)','_residual_kernel(a_float, depth, model, prior, known_profile)')
start=s.index('    weights = genotype[first')
stop=s.index('\n\ndef _singlet_mass',start)
s=s[:start]+'''    first_genotype = genotype[first].transpose(2, 0, 1)
    second_genotype = genotype[second].transpose(2, 0, 1)
    weights = (first_genotype[..., None] * second_genotype[..., None, :]).reshape(loci, size, 9)
    pair_model = (model.T[:, :, None] + model.T[:, None, :]) * .5
    emissions = np.stack([pair_model ** a * (1 - pair_model) ** r for a, r in types], axis=1)
    likelihood = emissions.reshape(loci, len(types), 9) @ weights.transpose(0, 2, 1)
    return np.log(np.maximum(likelihood, 1e-12)).transpose(1, 0, 2).reshape(-1, size)
'''+s[stop:]
s=s.replace('    if n >= 400:\n        tried','    if n >= 400 and k > 1:\n        tried').replace('            if rate and attempt % 3 != 1:','            if rate and k > 2 and attempt % 3 != 1:')
where=s.index('def _initialize')
helper='''def _lock_profiles(start, reliability, mass, alt, ref):
    """Protect the profiles most vulnerable to the projection's soft passes."""
    k = len(start)
    n = len(mass)
    locks = np.zeros(k, dtype=bool)
    targets = mass.argmax(axis=1)
    trust = mass.max(axis=1)
    support = np.bincount(targets, weights=trust, minlength=k)
    for _ in range(k // 2):
        projected = _project_scores(start, reliability, locks, alt, ref)
        own = projected[np.arange(n), targets].copy()
        projected[np.arange(n), targets] = -np.inf
        margin = own - projected.max(axis=1)
        risk = trust * expit(-margin / 2.5)
        loss = np.bincount(targets, weights=risk, minlength=k) / np.maximum(1, support)
        loss[locks] = -1
        locks[loss.argmax()] = True
    return locks


'''
s=s[:where]+helper+s[where:]
i=s.index('    locks = np.zeros(k, dtype=bool)',s.index('def _initialize'))
j=s.index('    return np.clip(start',i)
s=s[:i]+'''    locks = _lock_profiles(start, reliability, mass, alt_sparse, ref_sparse)
'''+s[j:]
s=s.replace('def initialize(alt, ref, k, freq, het, ambient, rho, rate):\n','def initialize(alt, ref, k, freq, het, ambient, rho, rate):\n    """Estimate observation-space profiles, singlet weights and projection locks."""\n')
s=s.replace('    def objective(mass, abundance):','    def objective(mass, abundance):')
open(p,'w').write(s)
PY
python3 - <<'PY'
p='cluster.py'
s=open(p).read().replace('        profiles[~locks] = ((1 + a) / (2 + a + r))[~locks]','        profiles[~locks] = np.clip((1 + a) / (2 + a + r), .01, .99)[~locks]')
s=s.replace('''            if attempt % 3:
                known_profile = (genotype[keep] * model).sum(axis=1)[known_scores.argmax(axis=1)]
                if attempt % 3 == 1:
                    known_profile = .65 * known_profile + .35 * (genotype[keep] * model).sum(axis=1).mean(axis=0)
                residual_kernel = _residual_kernel(a_float, depth, model, prior, known_profile)''','''            if attempt % 3:
                profiles = (genotype[keep] * model).sum(axis=1)
                known_profile = profiles[known_scores.argmax(axis=1)]
                if attempt % 3 == 1:
                    known_profile = .65 * known_profile + .35 * profiles.mean(axis=0)
                residual_kernel = _residual_kernel(a_float, depth, model, prior, known_profile)''')
s=s.replace('''            for axis in range(3):
                direction = vectors[:, -axis-1]
                count = min(n, max(26, int(.025 * n)))''','''            count = min(n, max(26, int(.025 * n)))
            for axis in range(3):
                direction = vectors[:, -axis-1]''')
open(p,'w').write(s)

p='consensus.py'
s=open(p).read().replace('def resolve(count, total, alt, ref, k, freq, het, ambient, rho, rate, burst, minor, prior):\n','def resolve(count, total, alt, ref, k, freq, het, ambient, rho, rate, burst, minor, prior):\n    """Return posterior diploid dosages and singlet or pair probabilities."""\n')
s=s.replace('''        ratios = np.zeros((size, k, 3), np.float32)
        for slot''','''        # Each hypothesis contributes its posterior mass times the change
        # in likelihood when one member's genotype is held fixed.
        ratios = np.zeros((size, k, 3), np.float32)
        for slot''')
s=s.replace('''    effective_rate = round(n * prior) / n if k > 1 else 0.
    depth''','''    effective_rate = round(n * prior) / n if k > 1 else 0.
    pair = None
    depth''').replace('''    pair = None
    depth''','''    depth''')
open(p,'w').write(s)
PY
python3 - <<'PY'
p='consensus.py'
s=open(p).read()
s=s.replace('''    posterior = discovery_weight * softmax(alternatives[0], axis=-1)
    posterior += (1 - discovery_weight) * softmax(alternatives[1], axis=-1)
    return np.log''','''    posterior = discovery_weight * softmax(alternatives[0], axis=-1)
    posterior += (1 - discovery_weight) * softmax(alternatives[1], axis=-1)
    # Earlier assignments can contaminate effective counts. Keep a small
    # population component so new reads can overturn overly strong evidence.
    posterior = .999 * posterior + .001 * hw
    return np.log''')
s=s.replace('    low, high = -35., 35.','    low, high = -odds.max() - 30., -odds.min() + 30.')
open(p,'w').write(s)
p='cluster.py'
s=open(p).read().replace('    low, high = -30., 30.','    low, high = -odds.max() - 30., -odds.min() + 30.')
open(p,'w').write(s)
PY
