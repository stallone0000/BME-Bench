"""Discovery profiles for the pooled allele engine."""
import numpy as np
from scipy.linalg import eigh
from scipy.sparse import csr_matrix
from scipy.special import expit, logsumexp, softmax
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


def _residual_kernel(alt, depth, model, genotype, expected):
    """Find shared allele residuals while removing each droplet's self-similarity."""
    mean = (model * genotype).sum(axis=0)
    mean = (alt.sum(axis=0) + 12 * mean) / (depth.sum(axis=0) + 12)
    variance = (genotype * (model - mean) ** 2).sum(axis=0)
    coverage = np.count_nonzero(depth, axis=0)
    weight = np.sqrt(variance) / (0.065 + mean * (1 - mean))
    weight /= (coverage + np.mean(coverage) * 0.55) ** 0.28
    residual = ((alt - depth * expected) * weight).astype(np.float32)
    residual /= np.maximum(1, depth.sum(axis=1, keepdims=True)) ** 0.42
    kernel = residual @ residual.T
    np.fill_diagonal(kernel, 0)
    return kernel


def _genotype_kernel(prior, outcomes, row, col, obs, a_float, depth):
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


def _singlet_table(genotype, outcomes):
    likelihood = np.einsum("hgj,ogj->ojh", genotype, outcomes, optimize=False)
    return np.log(np.maximum(likelihood, 1e-12)).reshape(-1, len(genotype))


def _pair_table(genotype, model, pairs, types):
    first, second = pairs
    size, loci = len(first), model.shape[1]
    first_genotype = genotype[first].transpose(2, 0, 1)
    second_genotype = genotype[second].transpose(2, 0, 1)
    weights = (first_genotype[..., None] * second_genotype[..., None, :]).reshape(loci, size, 9)
    pair_model = (model.T[:, :, None] + model.T[:, None, :]) * .5
    emissions = np.stack([pair_model ** a * (1 - pair_model) ** r for a, r in types], axis=1)
    likelihood = emissions.reshape(loci, len(types), 9) @ weights.transpose(0, 2, 1)
    return np.log(np.maximum(likelihood, 1e-12)).transpose(1, 0, 2).reshape(-1, size)


def _singlet_mass(singlet_score, pair_score, rate):
    odds = logsumexp(pair_score, axis=1) - logsumexp(singlet_score, axis=1)
    low, high = -odds.max() - 30., -odds.min() + 30.
    for _ in range(24):
        shift = (low + high) / 2
        if expit(odds + shift).mean() < rate:
            low = shift
        else:
            high = shift
    return softmax(singlet_score, axis=1) * expit(-odds - (low + high) / 2)[:, None]


def _project_scores(start, reliability, locks, alt, ref):
    profiles = start.copy()
    depth = np.asarray(alt.sum(axis=1) + ref.sum(axis=1)).ravel()
    for scale in (13.5, 27.0):
        scores = alt @ np.log(profiles.T) + ref @ np.log1p(-profiles.T)
        w = softmax(scores * (scale / np.maximum(1, depth[:, None])), axis=1)
        w *= reliability[:, None]
        a = (alt.T @ w).T
        r = (ref.T @ w).T
        profiles[~locks] = np.clip((1 + a) / (2 + a + r), .01, .99)[~locks]
    return alt @ np.log(profiles.T) + ref @ np.log1p(-profiles.T)


def _lock_profiles(start, reliability, mass, alt, ref):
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


def _initialize(alt, ref, k, freq, het, ambient, rho, rate):
    n, loci = alt.shape
    depth = alt + ref
    a_float, r_float = alt.astype(np.float32), ref.astype(np.float32)
    model = (.009 + .982 * ((1 - rho) * np.array([np.zeros(loci), het, np.ones(loci)])
                             + rho * ambient)).astype(np.float32)
    freq = np.clip(freq, 1e-8, 1 - 1e-8)
    prior = np.array([(1 - freq)**2, 2 * freq * (1 - freq), freq**2], np.float32)
    log_prior = np.log(prior)[None, :, :]
    logs = np.log(model), np.log1p(-model)

    if not depth.any():
        start = np.broadcast_to((prior * model).sum(axis=0), (k, loci)).copy()
        return start, np.full(n, 1 - rate), np.zeros(k, dtype=bool)

    types = [(a, d - a) for d in range(1, int(depth.max()) + 1) for a in range(d + 1)]
    row, col = np.nonzero(depth)
    d = depth[row, col].astype(int)
    obs = (d * (d + 1) // 2 - 1 + alt[row, col]) * loci + col
    observed = csr_matrix((np.ones(len(row), np.float32), (row, obs)), shape=(n, len(types)*loci))
    outcomes = np.array([model ** a * (1 - model) ** r for a, r in types], np.float32)
    alt_sparse, ref_sparse = csr_matrix(a_float), csr_matrix(r_float)

    kernel = _genotype_kernel(prior, outcomes, row, col, obs, a_float, depth)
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
            ll = observed @ _singlet_table(genotype, outcomes)
            abundance = (mass.sum(axis=0) + 8) / (mass.sum() + 8 * k)
            joint = ll + .6 * np.log(abundance)
            updated = softmax(joint * min(.93, .62 + step*.055), axis=1)
            if step >= 5 and np.mean(np.abs(updated - mass)) < .00013:
                mass = updated
                break
            mass = updated
        return mass, genotype, ll, abundance

    null = observed @ _singlet_table(prior[None], outcomes)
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
    if n >= 400 and k > 1:
        tried = np.zeros(k)
        for attempt in range(min(13, k)):
            signal = (cross - null) / num_loci[:, None]
            strength = (mass * signal).sum(axis=0) / (1 + mass.sum(axis=0))
            profile = (genotype * model).sum(axis=1)
            profile -= profile.mean(axis=0)
            profile /= np.maximum(1e-8, np.linalg.norm(profile, axis=1, keepdims=True))
            similarity = profile @ profile.T
            np.fill_diagonal(similarity, -1)
            duplicate = np.maximum(0, similarity.max(axis=1) - .50)
            if strength.min() > .105 and duplicate.max() < .045:
                break
            candidate = np.argmin(strength - .45 * duplicate + tried)
            tried[candidate] += .18
            if attempt % 3 == 0 and strength[candidate] < .075:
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
            keep = np.arange(k) != candidate
            known_scores = signal[:, keep]
            best_known = known_scores.max(axis=1)
            pivot = np.clip(np.quantile(best_known, .36), .052, .125)
            unexplained = expit((pivot - best_known) / .034).astype(np.float32)
            if rate and k > 2 and attempt % 3 != 1:
                others = np.flatnonzero(keep)
                local_pairs = np.triu_indices(len(others), 1)
                table = _pair_table(genotype[others], model, local_pairs, types)
                pair_gain = ((observed @ table).max(axis=1) - null[:, 0]) / num_loci
                unexplained *= expit((pivot + .045 - pair_gain) / .038)
            if attempt % 3:
                profiles = (genotype[keep] * model).sum(axis=1)
                known_profile = profiles[known_scores.argmax(axis=1)]
                if attempt % 3 == 1:
                    known_profile = .65 * known_profile + .35 * profiles.mean(axis=0)
                residual_kernel = _residual_kernel(a_float, depth, model, prior, known_profile)
            else:
                residual_kernel = kernel
            weighted_kernel = residual_kernel * unexplained[:, None] * unexplained
            d = min(6, n)
            values, vectors = eigh(weighted_kernel, subset_by_index=(n-d, n-1), driver="evr")
            embedding = vectors * np.sqrt(np.maximum(1e-6, values))
            embedding /= np.maximum(1e-9, np.linalg.norm(embedding, axis=1, keepdims=True))
            pool = np.flatnonzero(unexplained >= np.quantile(unexplained, .72))
            partition = _partition(embedding[pool], min(6, len(pool)), rng)
            seed_mass = np.zeros((n, 12), np.float32)
            seed_mass[pool, partition] = unexplained[pool]
            count = min(n, max(26, int(.025 * n)))
            for axis in range(3):
                direction = vectors[:, -axis-1]
                low = np.argpartition(direction, count - 1)[:count]
                high = np.argpartition(direction, -count)[-count:]
                seed_mass[low, 6 + 2*axis] = .45 + .55 * unexplained[low]
                seed_mass[high, 7 + 2*axis] = .45 + .55 * unexplained[high]
            guesses = _genotypes(seed_mass, a_float, r_float, logs, log_prior, .88)
            guess_score = observed @ _singlet_table(guesses, outcomes)
            current_gain = (ll[:, keep].max(axis=1) - null[:, 0]) / num_loci
            gain = (guess_score - null) / num_loci[:, None]
            quality = (unexplained[:, None] * np.maximum(0, gain - current_gain[:, None] - .025)).sum(axis=0)
            for seed in np.argsort(-quality)[:(4 if strength[candidate] < .02 else 2)]:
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

    if rate:
        for _ in range(6):
            pair_prior = abundance[pairs[0]] * abundance[pairs[1]]
            pair_prior *= 1 / (1 - abundance[pairs[0]]) + 1 / (1 - abundance[pairs[1]])
            pair_ll = observed @ _pair_table(genotype, model, pairs, types)
            mass = _singlet_mass(ll + np.log(abundance), pair_ll + np.log(pair_prior), rate)
            genotype = _genotypes(mass, a_float, r_float, logs, log_prior, .88)
            ll = observed @ _singlet_table(genotype, outcomes)
            abundance = (mass.sum(axis=0) + 4) / (mass.sum() + 4*k)
    else:
        mass = softmax(ll + np.log(abundance), axis=1)

    singlet = mass.sum(axis=1)
    certainty = mass.max(axis=1) / np.maximum(singlet, 1e-12)
    reliability = np.clip(singlet * certainty ** .3, 0, 1)
    start = (genotype * model).sum(axis=1)
    locks = _lock_profiles(start, reliability, mass, alt_sparse, ref_sparse)
    return np.clip(start, .001, .999), reliability, locks


def initialize(alt, ref, k, freq, het, ambient, rho, rate):
    """Estimate observation-space profiles, singlet weights and projection locks."""
    with threadpool_limits(limits=1, user_api="blas"):
        return _initialize(alt, ref, k, freq, het, ambient, rho, rate)
