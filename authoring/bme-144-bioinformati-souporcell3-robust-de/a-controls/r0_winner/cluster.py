"""Discover diploid donor profiles from sparse allele counts."""
import numpy as np
from scipy import linalg, sparse
from scipy.special import expit, gammaln, logsumexp, softmax


COMBINATION = np.array([1, 1, 1, 2, 1, 1, 3, 3, 1, 1, 4, 6, 4, 1])
DEPTH = np.repeat(np.arange(1, 5), np.arange(2, 6))
ALT = np.concatenate([np.arange(d + 1) for d in range(1, 5)])


def observations(alt, ref):
    """Pack observed REF fractions, ascending locus indices and validity masks."""
    cell, locus = np.nonzero(alt + ref)
    size = np.bincount(cell, minlength=len(alt))
    shape = (len(alt), int(size.max(initial=0)))
    cell_data = np.zeros(shape)
    cell_loci = np.zeros(shape, dtype=int)
    weights = np.zeros(shape)
    index = np.arange(len(cell)) - (np.cumsum(size) - size)[cell]
    ref_c, alt_c = ref[cell, locus], alt[cell, locus]
    cell_data[cell, index] = ref_c / (ref_c + alt_c)
    cell_loci[cell, index] = locus
    weights[cell, index] = 1
    return cell_data, cell_loci, weights


class Discovery:
    def __init__(self, alt, ref, freq, het, ambient, rho):
        self.alt = sparse.csr_matrix(alt, dtype=np.float32)
        self.ref = sparse.csr_matrix(ref, dtype=np.float32)
        self.n, self.loci = alt.shape
        depth = alt + ref
        self.size = depth.sum(1)
        frequency = np.clip(freq, 1e-5, 1 - 1e-5)
        self.log_prior = np.log(np.array([
            (1 - frequency)**2, 2 * frequency * (1 - frequency), frequency**2
        ]).T)
        self.p = .009 + .982 * ((1 - rho) * np.stack([
            np.zeros_like(het), het, np.ones_like(het)
        ], axis=-1) + rho * ambient[:, None])
        self.log_p = np.log(self.p)
        self.log_q = np.log1p(-self.p)
        a = ALT[None, None, :]
        r = (DEPTH - ALT)[None, None, :]
        p = self.p[:, :, None]
        self.likelihood = p**a * (1 - p)**r
        background = np.einsum("lg,lgc->lc", np.exp(self.log_prior), self.likelihood)
        self.background = background
        self.relative = self.likelihood / background[:, None, :]
        p_pair = (self.p[:, :, None] + self.p[:, None, :]) * .5
        pair = p_pair[..., None]**ALT * (1 - p_pair[..., None])**(DEPTH - ALT)
        self.pair_likelihood = (pair.transpose(0, 3, 1, 2) /
                                background[:, :, None, None]).astype(np.float32)
        dosage = np.array([0., .5, 1.])
        ibd_one = (np.outer(dosage, dosage)[None] / frequency[:, None, None]
                   + np.outer(1 - dosage, 1 - dosage)[None] / (1 - frequency[:, None, None]))
        ibd_two = np.eye(3)[None] / np.exp(self.log_prior[:, :, None])
        self.sibling = .25 + .45 * ibd_one + .30 * ibd_two
        row, locus = np.nonzero(depth)
        d = depth[row, locus].astype(int)
        category = d * (d + 1) // 2 - 1 + alt[row, locus]
        self.features = sparse.csr_matrix(
            (np.ones(len(row), np.float32), (row, 14 * locus + category)),
            shape=(len(alt), 14 * self.loci)
        )
        self.by_locus = self.features.tocsc()
        sizes = np.bincount(row, minlength=self.n)
        slot = np.arange(len(row)) - (np.cumsum(sizes) - sizes)[row]
        packed_shape = (self.n, sizes.max(initial=0))
        self.packed = np.zeros(packed_shape, np.int32)
        self.packed[row, slot] = 1 + locus * 14 + category
        self.packed_likelihood = np.vstack((
            np.ones((1, 3), np.float32),
            self.relative.transpose(0, 2, 1).reshape(-1, 3).astype(np.float32)
        ))

    def evidence(self, weights):
        return self.alt.T @ weights, self.ref.T @ weights

    def posterior(self, weights, strength=1.0, extra=0.):
        a, r = self.evidence(weights.astype(np.float32))
        return softmax(self.log_prior[:, :, None] + extra + strength * (
            a[:, None, :] * self.log_p[:, :, None] + r[:, None, :] * self.log_q[:, :, None]
        ), axis=1)

    def scores(self, post):
        relative = np.einsum("lgk,lgc->lck", post, self.relative)
        return self.features @ np.log(relative).reshape(14 * self.loci, -1).astype(np.float32)

    def graph(self):
        prior = np.exp(self.log_prior)
        ratio = np.einsum("lgc,lg,lgd->lcd", self.relative, prior, self.relative)
        local = np.log(ratio).astype(np.float32)
        similarity = np.zeros((self.n, self.n), dtype=np.float32)
        for locus in range(self.loci):
            offsets = self.by_locus.indptr[14 * locus:14 * (locus + 1) + 1]
            rows = self.by_locus.indices[offsets[0]:offsets[-1]]
            categories = np.repeat(np.arange(14), np.diff(offsets))
            similarity[rows[:, None], rows] += local[locus, categories[:, None], categories]
        np.fill_diagonal(similarity, -np.inf)
        return similarity

    def fit_deficit(self, post, score):
        relative = np.einsum("lgk,lgc->lck", post, self.relative)
        likelihood = self.background[:, :, None] * relative * COMBINATION[None, :, None]
        log_ratio = np.log(relative)
        mean = np.add.reduceat(likelihood * log_ratio, [0, 2, 5, 9], axis=1)
        second = np.add.reduceat(likelihood * log_ratio**2, [0, 2, 5, 9], axis=1)
        indices = self.features.indices
        column = 4 * (indices // 14) + DEPTH[indices % 14] - 1
        coverage = sparse.csr_matrix((self.features.data, column, self.features.indptr),
                                     shape=(self.n, 4 * self.loci))
        expected = coverage @ mean.reshape(4 * self.loci, -1)
        variance = coverage @ (second - mean**2).reshape(4 * self.loci, -1)
        winner = score.argmax(1)
        row = np.arange(self.n)
        return ((expected[row, winner] - score[row, winner]) /
                np.sqrt(np.maximum(1, variance[row, winner])))

    def doublet_scores(self, post, return_conditionals=False):
        first, second = np.triu_indices(post.shape[2], 1)
        post = post.transpose(2, 0, 1).astype(np.float32)
        conditional = np.einsum("lcgh,klh->klcg", self.pair_likelihood, post)
        scores = np.empty((self.n, len(first)), dtype=np.float32)
        for left in range(0, len(first), 64):
            right = min(left + 64, len(first))
            a, b = first[left:right], second[left:right]
            predict = np.einsum("plcg,plg->plc", conditional[b], post[a])
            np.log(predict, out=predict)
            logs = np.ascontiguousarray(predict.reshape(len(a), -1).T)
            scores[:, left:right] = self.features @ logs
        return (scores, conditional) if return_conditionals else scores

    def doublet_evidence(self, responsibility, conditional):
        k = conditional.shape[0]
        first, second = np.triu_indices(k, 1)
        row, pair = np.nonzero(responsibility > .009)
        active = sparse.csr_matrix((responsibility[row, pair], (pair, row)),
                                   shape=(len(first), self.n))
        tally = (active @ self.features).tocoo()
        locus, category = np.divmod(tally.col, 14)
        a, b = first[tally.row], second[tally.row]
        result = np.zeros((k, self.loci, 3), np.float32)
        log_conditional = np.log(conditional)
        for donor, partner in ((a, b), (b, a)):
            index = donor * self.loci + locus
            terms = log_conditional[partner, locus, category] * tally.data[:, None]
            for genotype in range(3):
                result[:, :, genotype] += np.bincount(
                    index, weights=terms[:, genotype], minlength=k * self.loci
                ).reshape(k, self.loci)
        return result.transpose(1, 2, 0)


def _projection(assay, start, reliability, lock):
    profiles = start.copy()
    for step in range(3):
        scores = (assay.alt @ np.log(profiles).T
                  + assay.ref @ np.log1p(-profiles).T)
        if step < 2:
            scale = np.maximum(1, assay.size / (.5 * 2**step))
        else:
            scale = np.ones(assay.n)
        weights = softmax(scores * (27 / scale[:, None]), axis=1)
        a, r = assay.evidence((weights * reliability[:, None]).astype(np.float32))
        empirical = np.clip((a.T + 1) / (a.T + r.T + 2), .01, .99)
        profiles = np.where(lock[:, None], start, empirical)
    return scores, weights


def _retention(scores, expected, sizes):
    winner = scores.argmax(1)
    support = expected[np.arange(len(winner)), winner]
    return np.bincount(winner, weights=support, minlength=len(sizes)) / sizes


def _retention_value(retention):
    return np.minimum(retention, .985).mean() - .6 * np.maximum(.91 - retention, 0).mean()


def _locks(assay, start, reliability, expected, k):
    lock = np.zeros(k, dtype=bool)
    scores, _ = _projection(assay, start, reliability, lock)
    sizes = np.maximum(expected.sum(0), 1e-6)
    retention = _retention(scores, expected, sizes)
    while lock.sum() < k // 2:
        vulnerable = np.argsort(np.where(lock, np.inf, retention))[:min(4, k - lock.sum())]
        candidates = [(group,) for group in vulnerable]
        if lock.sum() + 2 <= k // 2:
            winners = scores.argmax(1)
            for group in vulnerable[:3]:
                if retention[group] >= .9:
                    continue
                lost = np.bincount(winners, weights=expected[:, group], minlength=k)
                lost[lock] = 0
                lost[group] = 0
                competitor = lost.argmax()
                if lost[competitor] > .04 * sizes[group]:
                    candidates.append((group, competitor))
        best = _retention_value(retention)
        choice = None
        for groups in candidates:
            trial = lock.copy()
            trial[list(groups)] = True
            trial_scores, _ = _projection(assay, start, reliability, trial)
            retained = _retention(trial_scores, expected, sizes)
            value = _retention_value(retained) - .0003 * (len(groups) - 1)
            if value > best + .00005:
                best, choice = value, groups
                next_retention, next_scores = retained, trial_scores
        if choice is None:
            break
        lock[list(choice)] = True
        retention, scores = next_retention, next_scores
    return lock


def _remove_self(assay, scores, post, weights, strength, rows=None):
    row, group = np.nonzero(weights > .05)
    profile = post.transpose(0, 2, 1).astype(np.float32)
    for left in range(0, len(row), 4096):
        selected = slice(left, left + 4096)
        r, g = row[selected], group[selected]
        indices = assay.packed[r if rows is None else rows[r]]
        state = profile[(indices - 1) // 14, g[:, None]]
        likelihood = assay.packed_likelihood[indices]
        if strength == 1:
            adjusted = state / likelihood
        else:
            power = (weights[r, g] * strength).astype(np.float32)
            adjusted = state / likelihood**power[:, None, None]
        update = (np.log((adjusted * likelihood).sum(2))
                  - np.log(adjusted.sum(2)) - np.log((state * likelihood).sum(2)))
        scores[r, g] += update.sum(1)


def _proposals(assay, similarity, eligible, seeds, k, baseline=None):
    n = assay.n
    size = min(9, len(eligible))
    if not size:
        return np.empty((n, 0), np.float32), np.empty(0)
    edge = similarity[np.ix_(eligible, seeds)]
    nearest = np.argpartition(edge, -size, axis=0)[-size:]
    weights = np.zeros((n, len(seeds)), dtype=np.float32)
    weights[eligible[nearest], np.arange(len(seeds))] = 1.
    weights[seeds, np.arange(len(seeds))] = 1.
    floor = np.log(max(k, 2)) + 1.5
    if baseline is None:
        baseline = np.full(n, floor)
    for step in range(9):
        post = assay.posterior(weights)
        score = assay.scores(post)
        _remove_self(assay, score, post, weights, 1.)
        local = score[eligible] - baseline[eligible, None]
        accept = local > 0
        minimum = min(7, len(eligible))
        nearest = np.argpartition(local, -minimum, axis=0)[-minimum:]
        accept[nearest, np.arange(weights.shape[1])] = True
        updated = np.zeros_like(weights)
        updated[eligible] = accept
        if np.array_equal(weights, updated) and step >= 2:
            break
        if step in (2, 5):
            # Drop weak and duplicate proposals as their memberships stabilize.
            order = np.argsort(np.maximum(local, 0).sum(0))[::-1]
            support = updated.sum(0)
            retained = []
            for j in order:
                if retained:
                    overlap = updated[:, j] @ updated[:, retained]
                    if np.any(overlap > .65 * np.minimum(support[j], support[retained])):
                        continue
                retained.append(j)
            updated = updated[:, retained]
            if updated.shape[1] == weights.shape[1]:
                weights = updated
                continue
        weights = updated
    post = assay.posterior(weights)
    score = assay.scores(post)
    _remove_self(assay, score, post, weights, 1.)
    return weights, score


def _discover(assay, similarity, k, rate, rng):
    available = np.flatnonzero(assay.size)
    if not len(available):
        return np.full((assay.n, k), 1 / k, np.float32)
    members = np.empty((assay.n, 0), dtype=np.float32)
    floor = np.log(max(k, 2)) + 1.5
    eligible = available
    for attempt in range(14):
        if not len(eligible) or members.shape[1] == k:
            break
        size = min(256, len(eligible))
        # A mix of random and well-covered seeds covers small as well as large
        # donors. Each seed is grown using likelihoods that omit its own reads.
        uniform = rng.choice(eligible, size=size, replace=False)
        rich = eligible[np.argsort(assay.size[eligible])[-max(1, size // 3):]]
        seeds = np.union1d(uniform, rich)
        proposals, score = _proposals(assay, similarity, eligible, seeds, k)
        local = score[eligible]
        value = np.maximum(local - floor, 0).sum(0)
        strength = (local > floor).sum(0)
        order = np.argsort(-value, kind="stable")
        accepted = []
        target = max(7., value.max() * .22)
        limit = 7 if attempt < 3 else 5
        for j in order:
            if accepted:
                overlap = proposals[:, j] @ proposals[:, accepted]
                if np.any(overlap > .35 * proposals[:, j].sum()):
                    continue
            if (strength[j] >= 5 and value[j] >= target) or not accepted:
                accepted.append(j)
            if len(accepted) == min(limit, k - members.shape[1]):
                break
        if not accepted:
            break
        members = np.column_stack((members, proposals[:, accepted]))
        post = assay.posterior(members)
        singlet = assay.scores(post).max(1)
        explained = singlet > floor - .6
        if members.shape[1] > 1 and rate > 0:
            doublet = assay.doublet_scores(post).max(1)
            explained |= doublet > floor + 2.
        eligible = available[~explained[available]]
    while members.shape[1] < k:
        # Very small or uninformative inputs may have fewer supported groups.
        post = assay.posterior(members)
        if members.shape[1]:
            best = assay.scores(post).max(1)
            seed = available[np.argmin(best[available])]
        else:
            seed = available[0]
        extra = np.zeros(assay.n, dtype=np.float32)
        extra[seed] = 1.
        members = np.column_stack((members, extra))
    return members


def _mixture_embedding(assay, rows, confidence):
    first, second = np.triu_indices(3)
    prior = (assay.log_prior[:, first] + assay.log_prior[:, second] +
             np.log(assay.sibling[:, first, second]) + np.log(1 + (first != second)))
    a, b = assay.relative[:, first, :], assay.relative[:, second, :]
    mixture = (a + b) * .5
    frequency = (assay.features[rows].T @ confidence.astype(np.float32)).reshape(
        assay.loci, 14
    )
    posterior = softmax(prior + (frequency[:, None, :] * np.log(mixture)).sum(2), axis=1)
    # A locus contributes when its counts support two different genotypes.
    contrast = np.einsum("lg,lgc->lc", posterior, (b - a) / (a + b))
    packed = assay.packed[rows]
    i, j = np.nonzero(packed)
    locus, category = np.divmod(packed[i, j] - 1, 14)
    entries = contrast[locus, category]
    coverage = np.bincount(locus, minlength=assay.loci)
    mean = np.bincount(locus, weights=entries, minlength=assay.loci) / np.maximum(coverage, 1)
    embedding = np.zeros((len(rows), assay.loci), dtype=np.float32)
    embedding[i, locus] = entries - mean[locus]
    embedding /= np.sqrt(np.maximum(1, np.count_nonzero(packed, axis=1)))[:, None]
    covariance = embedding @ embedding.T
    np.fill_diagonal(covariance, 0.)
    _, axis = linalg.eigh(covariance, subset_by_index=(len(rows) - 2, len(rows) - 1))
    single = logsumexp(assay.log_prior + (frequency[:, None, :] *
                                        np.log(assay.relative)).sum(2), axis=1)
    mixed = logsumexp(prior + (frequency[:, None, :] * np.log(mixture)).sum(2), axis=1)
    return axis, (mixed - single).sum()


def _partition(assay, rows, initial, confidence, rng):
    # A collapsed two-donor model integrates both genotypes at each locus.
    # The state of a cell is updated against counts from all the other cells.
    n, trials = initial.shape
    groups = initial.copy()
    a, r = assay.alt[rows], assay.ref[rows]
    weight = (.92 * confidence).astype(np.float32)
    effective = weight[:, None] * groups
    logs_a = assay.log_p.astype(np.float32)
    logs_r = assay.log_q.astype(np.float32)
    lp = assay.log_prior.astype(np.float32)
    pair_prior = lp[:, :, None] + lp[:, None, :] + np.log(assay.sibling).astype(np.float32)
    pooled = ((a.T @ weight)[:, None] * logs_a + (r.T @ weight)[:, None] * logs_r)
    one = (a.T @ effective)[:, :, None] * logs_a[:, None, :]
    one += (r.T @ effective)[:, :, None] * logs_r[:, None, :]
    separate = pair_prior[:, None] + (pooled[:, None] - one)[..., :, None] + one[..., None, :]
    counts = groups.sum(0)
    packed = assay.packed[rows]
    best_value = -np.inf
    best = None
    base = logsumexp(lp + pooled, axis=1).sum()
    emissions = []
    for i in range(n):
        category = packed[i, packed[i] > 0] - 1
        loci, pattern = np.divmod(category, 14)
        p = assay.p[loci].astype(np.float32)
        alt = ALT[pattern, None]
        ref = DEPTH[pattern, None] - alt
        evidence = weight[i] * (alt * np.log(p) + ref * np.log1p(-p))
        emissions.append((loci, evidence.astype(np.float32)))
    for step in range(12):
        for i in rng.permutation(n):
            locus, event = emissions[i]
            add_zero = event[:, None, :, None]
            add_one = event[:, None, None, :]
            old = groups[i, :, None, None]
            updated = separate[locus] - np.where(old, add_one, add_zero)
            score_zero = logsumexp(updated + add_zero, axis=(2, 3)).sum(0)
            score_one = logsumexp(updated + add_one, axis=(2, 3)).sum(0)
            counts -= groups[i]
            odds = score_one - score_zero + .45 * (np.log(counts + 4) - np.log(n - 1 - counts + 4))
            if step < 8:
                groups[i] = rng.random(trials) < expit(odds / (1.6 - .09 * step))
            else:
                groups[i] = odds > 0
            counts += groups[i]
            separate[locus] = updated + np.where(groups[i, :, None, None], add_one, add_zero)
        marginal = logsumexp(separate, axis=(2, 3)).sum(0)
        mixing = gammaln(counts + 1) + gammaln(n - counts + 1) - gammaln(n + 2)
        value = np.where(np.minimum(counts, n - counts) >= 7, marginal - base + mixing, -np.inf)
        trial = np.argmax(value)
        if value[trial] > best_value:
            best_value = value[trial]
            best = groups[:, trial].copy()
    return best_value, best


def _split_proposals(assay, weighted, score, limit, rng):
    groups = score.argmax(1)
    proposals = []
    candidates = []
    for group in range(weighted.shape[1]):
        rows = np.flatnonzero((groups == group) & (score[:, group] > 1.))
        if len(rows):
            core = weighted[rows, group] > .08
            rows = rows[core | (score[rows, group] > 4.)]
        if len(rows) >= 19:
            confidence = .55 + .45 * weighted[rows, group]
            axis, mixture_gain = _mixture_embedding(assay, rows, confidence)
            candidates.append((mixture_gain / np.sqrt(len(rows)), group, rows, confidence, axis))
    candidates.sort(key=lambda candidate: -candidate[0])
    for _, group, rows, confidence, axis in candidates[:limit]:
        a, r = assay.alt[rows], assay.ref[rows]
        reads = (a + r).toarray()
        p = (np.asarray(a.sum(0)) + 1) / (reads.sum(0) + 2)
        residual = (a.toarray() - reads * p) / np.sqrt(.10 + p * (1 - p))
        residual /= np.maximum(np.sqrt(reads.sum(1, keepdims=True)), 1)
        covariance = residual @ residual.T
        np.fill_diagonal(covariance, 0.)
        n = len(rows)
        _, basis = linalg.eigh(covariance, subset_by_index=(n - 2, n - 1))
        basis = np.column_stack((basis, axis))
        levels = np.quantile(basis, [.24, .50, .76], axis=0)
        initial = np.column_stack([(basis > level) for level in levels])
        value, partition = _partition(assay, rows, initial, confidence, rng)
        if value > -25:
            result = np.zeros((assay.n, 2), np.float32)
            result[rows, partition.astype(int)] = 1
            proposals.append((value, group, result))
    return sorted(proposals, key=lambda proposal: -proposal[0])


def _distinct_support(weights, quality, score, pair_best):
    expected = weights * quality[:, None]
    k = score.shape[1]
    winner = score.argmax(1)
    ordered = np.partition(score, -2, axis=1)
    runner_up = np.where(np.arange(k) == winner[:, None], ordered[:, -2, None],
                         ordered[:, -1, None])
    alternative = np.maximum(runner_up, pair_best[:, None])
    margin = score - alternative
    return (expected * expit(margin - 1.) * expit(score - 3.)).sum(0)


def _panel_score(weights, quality, score, pair_best):
    support = _distinct_support(weights, quality, score, pair_best)
    distinct = np.log(4 + np.minimum(support, 28)).sum()
    weakest = np.log(4 + support.min())
    return np.maximum(score.max(1), pair_best).sum() + 40 * distinct + 50 * weakest


def _repair(assay, similarity, weights, quality, score, pair_best, k, rng, split_groups):
    expected = weights * quality[:, None]
    support = _distinct_support(weights, quality, score, pair_best)
    weak = np.argsort(support)
    weak = weak[support[weak] < 13.]
    if not len(weak):
        return None
    result = expected.copy()
    used = set()
    links = []
    split = (_split_proposals(assay, expected, score, 2 * len(weak) + 5, rng)
             if split_groups else [])
    for gain, group, membership in split:
        available = [candidate for candidate in weak
                     if candidate not in used and candidate != group]
        if not available or group in used:
            continue
        replacement = available[0]
        if gain < 9. and support[replacement] > 8.:
            continue
        larger = np.argmax(membership.sum(0))
        result[:, group] = membership[:, larger]
        result[:, replacement] = membership[:, 1 - larger]
        used.update((replacement, group))
        links.append((replacement, group))

    if links:
        return result, links
    known = np.setdiff1d(np.arange(k), weak)
    if len(known) < 2:
        return None
    post = assay.posterior(result[:, known], .9)
    known_score = assay.scores(post)
    _remove_self(assay, known_score, post, result[:, known], .9)
    baseline = np.maximum(np.log(k) + .8, known_score.max(1) + .8)
    if np.any(np.isfinite(pair_best)):
        pair = assay.doublet_scores(post)
        baseline = np.maximum(baseline, pair.max(1) - 2.5)

    # Prioritize droplets which are still poorly explained. High-scoring rows
    # remain available to a proposal if it predicts them better.
    deficit = assay.fit_deficit(post, known_score)
    seed_pool = np.flatnonzero(((baseline < np.log(k) + 5.) | (deficit > .85))
                               & (assay.size > 0))
    if not len(seed_pool):
        return None
    nseeds = min(165, len(seed_pool))
    random_seeds = rng.choice(seed_pool, size=nseeds, replace=False)
    rich = seed_pool[np.argsort(deficit[seed_pool], kind="stable")[-max(1, nseeds // 3):]]
    seeds = np.union1d(random_seeds, rich)
    eligible = np.flatnonzero((assay.size > 0) & ((baseline < np.log(k) + 12) | (deficit > -.6)))
    proposals, predicted = _proposals(assay, similarity, eligible, seeds, k, baseline)
    gains = np.maximum(predicted - baseline[:, None], 0).sum(0)
    selected = []
    for proposal in np.argsort(-gains, kind="stable"):
        if gains[proposal] < 12 or len(selected) == len(weak):
            break
        membership = proposals[:, proposal]
        if selected and (membership @ proposals[:, selected]).max() > .35 * membership.sum():
            continue
        if (predicted[:, proposal] > baseline).sum() < 7:
            continue
        result[:, weak[len(selected)]] = membership
        selected.append(proposal)
    return (result, links) if selected else None


def _related_profiles(assay, post, links):
    for a, b in links:
        pa, pb = post[:, :, a].copy(), post[:, :, b].copy()
        post[:, :, a] *= np.einsum("lgh,lh->lg", assay.sibling, pb)
        post[:, :, b] *= np.einsum("lgh,lg->lh", assay.sibling, pa)
        post[:, :, a] /= post[:, :, a].sum(1, keepdims=True)
        post[:, :, b] /= post[:, :, b].sum(1, keepdims=True)
    return post


def _fit(assay, weights, quality, k, rate, iterations, links=()):
    extra = 0.
    anchor = np.zeros_like(weights)
    for a, b in links:
        anchor[:, [a, b]] = weights[:, [a, b]]
    anchor_mass = np.minimum(1., anchor.sum(1, keepdims=True))
    first, second = np.triu_indices(k, 1)
    for iteration in range(iterations):
        expected = weights * quality[:, None]
        post = _related_profiles(assay, assay.posterior(expected, .9, extra), links)
        score = assay.scores(post)
        _remove_self(assay, score, post, expected, .9)
        weights = softmax(score / max(1., 1.45 - .10 * iteration), axis=1)
        if links and iteration < 4:
            keep = (.32 - .07 * iteration)
            weights = weights * (1 - keep * anchor_mass) + keep * anchor
        if rate > 0:
            pair, conditional = assay.doublet_scores(post, return_conditionals=True)
            abundance = np.sqrt(5 + expected.sum(0))
            mixing = abundance[first] * abundance[second]
            pair += np.log(rate * mixing / mixing.sum())
            single_prior = np.log(max(1-rate, 1e-6)/k)
            single_log = np.logaddexp.reduce(score, axis=1) + single_prior
            pair_log = np.logaddexp.reduce(pair, axis=1)
            quality = expit(single_log - pair_log).astype(np.float32)
            pair_best = pair.max(1) - single_prior
            if iteration >= 3:
                pair_weights = softmax(pair, axis=1) * (1 - quality[:, None])
                extra = .55 * assay.doublet_evidence(pair_weights, conditional)
        else:
            pair_best = np.full(assay.n, -np.inf)
    return weights, quality, score, pair_best, extra


def _infer_links(assay, post, support, links):
    first, second = np.triu_indices(post.shape[2], 1)
    value = np.einsum("lgp,lhp,lgh->lp", post[:, :, first], post[:, :, second],
                      assay.sibling)
    evidence = np.log(value).sum(0)
    used = {donor for pair in links for donor in pair}
    inferred = []
    for pair in np.argsort(-evidence, kind="stable"):
        if evidence[pair] < 10.:
            break
        a, b = first[pair], second[pair]
        if a in used or b in used or min(support[a], support[b]) > 28:
            continue
        inferred.append((a, b))
        used.update((a, b))
    return inferred


def initialize(alt, ref, k, freq, het, ambient, rho, rate):
    assay = Discovery(alt, ref, freq, het, ambient, rho)
    if k == 1:
        post = assay.posterior(np.ones((len(alt), 1)))
        return (post * assay.p[:, :, None]).sum(1).T, np.ones(len(alt)), np.zeros(k, bool)

    rng = np.random.default_rng(7213)
    similarity = assay.graph()
    weights = _discover(assay, similarity, k, rate, rng)
    quality = np.ones(len(alt), np.float32)
    weights, quality, score, pair_best, extra = _fit(assay, weights, quality, k, rate, 9)
    links = []
    for _ in range(3):
        old_value = _panel_score(weights, quality, score, pair_best)
        accepted = None
        for split_groups in (True, False):
            repaired = _repair(assay, similarity, weights, quality, score, pair_best, k, rng,
                               split_groups)
            if repaired is None:
                break
            memberships, new_links = repaired
            changed = np.max(np.abs(memberships - weights * quality[:, None]), axis=0) > .01
            trial_links = new_links + [(a, b) for a, b in links
                                       if not changed[a] and not changed[b]]
            proposal = _fit(assay, memberships, np.ones_like(quality), k, rate, 6, trial_links)
            if _panel_score(*proposal[:4]) > old_value:
                accepted = proposal
                links = trial_links
                break
            if not new_links:
                break
        if accepted is None:
            break
        weights, quality, score, pair_best, extra = accepted
    membership = weights * quality[:, None]
    independent = assay.posterior(membership, .9, extra)
    inferred = _infer_links(assay, independent, membership.sum(0), links)
    if inferred:
        experiment = _fit(assay, weights, quality, k, rate, 6, links + inferred)
        before = _panel_score(weights, quality, score, pair_best)
        after = _panel_score(*experiment[:4])
        if after > before:
            weights, quality, score, pair_best, extra = experiment
            links = links + inferred

    # Slight shrinkage keeps locked and updated profiles comparable.
    post = _related_profiles(assay, assay.posterior(weights * quality[:, None], .9, extra), links)
    allele_probability = (post * assay.p[:, :, None]).sum(1).T
    a, r = assay.evidence((weights * quality[:, None]).astype(np.float32))
    depth = (a + r).T
    start = (allele_probability * (depth + 2.5) + .6) / (depth + 3.7)
    expected = quality[:, None]**1.5 * weights**1.6
    support = expected.sum(0)
    abundance = weights @ support
    median = max(1., np.median(support))
    reliability = quality**2 * weights.max(1)**.5 * expit(score.max(1) + .7)
    starts = np.clip(start, .001, .999)
    lock = _locks(assay, starts, reliability, expected, k)
    sizes = np.maximum(support, 1e-6)
    scores, _ = _projection(assay, starts, reliability, lock)
    retention = _retention(scores, expected, sizes)
    best_value = _retention_value(retention)

    # If calibrated donor contrasts are getting lost, test a weaker
    # shrinkage toward one half on the same estimated singlets.
    if k >= 4 and retention.min() < .88:
        less_shrunk = np.clip((allele_probability * (depth + 2.5) + .22) /
                              (depth + 2.94), .001, .999)
        alternative_lock = _locks(assay, less_shrunk, reliability, expected, k)
        alternative_scores, _ = _projection(assay, less_shrunk, reliability, alternative_lock)
        value = _retention_value(_retention(alternative_scores, expected, sizes))
        if value > best_value + .002:
            starts, lock, best_value = less_shrunk, alternative_lock, value

    # Balancing the evidence can prevent larger groups from pulling the first
    # update away from a small donor. Compare it using the supplied update rule.
    if k >= 4 and support.max() > 1.6 * median:
        balanced = reliability * np.minimum(1., (median / np.maximum(abundance, 1.))**.55)
        balanced_lock = _locks(assay, starts, balanced, expected, k)
        balanced_scores, _ = _projection(assay, starts, balanced, balanced_lock)
        adjusted_value = _retention_value(_retention(balanced_scores, expected, sizes))
        if adjusted_value > best_value + .002:
            reliability, lock = balanced, balanced_lock
    return starts, np.clip(reliability, 0, 1), lock
