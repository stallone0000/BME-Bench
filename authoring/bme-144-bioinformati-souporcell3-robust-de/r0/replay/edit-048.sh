python3 - <<'PY'
p='cluster.py'
s=open(p).read().replace('from scipy.cluster.vq import kmeans2\n','')
s=s.replace('    def graph(self, k):','    def graph(self):')
left=s.index('        # An edge estimates')
right=s.index('    def doublet_scores',left)
s=s[:left]+'        return similarity\n\n'+s[right:]
left=s.index('    def refine(')
right=s.index('def _projection',left)
s=s[:left]+s[right:]
s=s.replace('def _proposals(assay, similarity, eligible, seeds, k):','def _proposals(assay, similarity, eligible, seeds, k, baseline=None):')
s=s.replace('    floor = np.log(max(k, 2)) + 1.5\n    for step', '''    floor = np.log(max(k, 2)) + 1.5
    if baseline is None:
        baseline = np.full(n, floor)
    for step''')
s=s.replace('        local = score[eligible]\n        accept = local > floor','        local = score[eligible] - baseline[eligible, None]\n        accept = local > 0')
s=s.replace('np.maximum(local - floor, 0).sum(0))[::-1]', 'np.maximum(local, 0).sum(0))[::-1]')
s=s.replace('    similarity, _ = assay.graph(k)','    similarity = assay.graph()')
idx=s.index('def initialize(')
s=s[:idx]+'''def _split_proposals(assay, weighted, score, pair_best):
    alt = assay.alt
    ref = assay.ref
    groups = weighted.argmax(1)
    proposals = []
    for group in range(weighted.shape[1]):
        rows = np.flatnonzero((groups == group) & (weighted[:, group] > .48)
                              & (score[:, group] > 1.5))
        if len(rows) < 24:
            continue
        a, r = alt[rows].toarray(), ref[rows].toarray()
        reads = a + r
        p = (a.sum(0) + 1) / (reads.sum(0) + 2)
        residual = (a - reads * p) / np.sqrt(.1 + p * (1 - p))
        residual /= np.maximum(np.sqrt(reads.sum(1, keepdims=True)), 1)
        similarity = residual @ residual.T
        np.fill_diagonal(similarity, 0.)
        # An informative split has a reproducible direction in the off-diagonal
        # residual covariance of cells assigned to a single profile.
        eigenvalues, vectors = np.linalg.eigh(similarity)
        if eigenvalues[-1] < 1.4 * np.sqrt(np.mean(similarity**2) * len(rows)):
            continue
        for quantile in (.32, .68):
            order = vectors[:, -1]
            split = order > np.quantile(order, quantile)
            membership = np.zeros((assay.n, 2), dtype=np.float32)
            membership[rows, split.astype(int)] = 1
            for step in range(5):
                post = assay.posterior(membership, .9)
                local = assay.scores(post)
                _remove_self(assay, local, post, membership, .9)
                membership[rows] = softmax(local[rows] / (1.3 if step < 3 else 1.), axis=1)
            gain = np.logaddexp(local[rows, 0], local[rows, 1]) - np.log(2)
            gain = np.maximum(gain, pair_best[rows]) - np.maximum(
                score[rows, group], pair_best[rows])
            if membership.sum(0).min() >= 7 and gain.sum() > 5:
                proposals.append((gain.sum(), group, membership))
                break
    return sorted(proposals, key=lambda proposal: -proposal[0])


def _repair(assay, similarity, weights, quality, score, pair_best, k, rng):
    expected = weights * quality[:, None]
    winner = score.argmax(1)
    ordered = np.partition(score, -2, axis=1)
    runner_up = np.where(np.arange(k) == winner[:, None], ordered[:, -2, None],
                         ordered[:, -1, None])
    alternative = np.maximum(runner_up, pair_best[:, None])
    margin = score - alternative
    support = (expected * expit(margin - 1.) * expit(score - 3.)).sum(0)
    weak = np.argsort(support)
    weak = weak[support[weak] < 13.]
    if not len(weak):
        return None
    result = expected.copy()
    used = set()
    split = _split_proposals(assay, expected, score, pair_best)
    for gain, group, membership in split:
        available = [candidate for candidate in weak
                     if candidate not in used and candidate != group]
        if gain > 9. and available and group not in used:
            replacement = available[0]
            larger = np.argmax(membership.sum(0))
            result[:, group] = membership[:, larger]
            result[:, replacement] = membership[:, 1 - larger]
            used.update((replacement, group))

    missing = [candidate for candidate in weak if candidate not in used]
    if not missing:
        return result
    known = np.setdiff1d(np.arange(k), missing)
    if len(known) < 2:
        return result if used else None
    post = assay.posterior(result[:, known], .9)
    known_score = assay.scores(post)
    _remove_self(assay, known_score, post, result[:, known], .9)
    baseline = np.maximum(np.log(k) + .8, known_score.max(1) + .8)
    if np.any(np.isfinite(pair_best)):
        pair = assay.doublet_scores(post)
        baseline = np.maximum(baseline, pair.max(1) - 2.5)

    # Prioritize droplets which are still poorly explained. High-scoring rows
    # remain available to a proposal if it predicts them better.
    seed_pool = np.flatnonzero((baseline < np.log(k) + 5.) & (assay.size > 0))
    if not len(seed_pool):
        return result if used else None
    nseeds = min(230, len(seed_pool))
    seeds = rng.choice(seed_pool, size=nseeds, replace=False)
    eligible = np.flatnonzero(assay.size)
    proposals, predicted = _proposals(assay, similarity, eligible, seeds, k, baseline)
    gains = np.maximum(predicted - baseline[:, None], 0).sum(0)
    selected = []
    for proposal in np.argsort(-gains, kind="stable"):
        if gains[proposal] < 12 or len(selected) == len(missing):
            break
        membership = proposals[:, proposal]
        if selected and (membership @ proposals[:, selected]).max() > .35 * membership.sum():
            continue
        if (predicted[:, proposal] > baseline).sum() < 7:
            continue
        result[:, missing[len(selected)]] = membership
        selected.append(proposal)
    return result if selected or used else None


def _fit(assay, weights, quality, k, rate, iterations):
    for iteration in range(iterations):
        expected = weights * quality[:, None]
        post = assay.posterior(expected, .9)
        score = assay.scores(post)
        _remove_self(assay, score, post, expected, .9)
        weights = softmax(score / max(1., 1.45 - .10 * iteration), axis=1)
        if rate > 0:
            pair = assay.doublet_scores(post)
            single_log = np.logaddexp.reduce(score, axis=1) + np.log(max(1-rate, 1e-6)/k)
            pair_log = np.logaddexp.reduce(pair, axis=1) + np.log(rate / pair.shape[1])
            quality = expit(single_log - pair_log).astype(np.float32)
            pair_best = pair.max(1) + np.log(rate * k / (max(1-rate, 1e-6) * pair.shape[1]))
        else:
            pair_best = np.full(assay.n, -np.inf)
    return weights, quality, score, pair_best


'''+s[idx:]
left=s.index('    quality = np.ones(len(alt), np.float32)',s.index('def initialize('))
right=s.index('    # Slight shrinkage',left)
s=s[:left]+'''    quality = np.ones(len(alt), np.float32)
    weights, quality, score, pair_best = _fit(assay, weights, quality, k, rate, 9)
    for _ in range(2):
        repaired = _repair(assay, similarity, weights, quality, score, pair_best, k, rng)
        if repaired is None:
            break
        proposal = _fit(assay, repaired, np.ones_like(quality), k, rate, 6)
        trial_score, trial_pair = proposal[2:]
        old_value = np.maximum(score.max(1), pair_best).sum()
        new_value = np.maximum(trial_score.max(1), trial_pair).sum()
        if new_value <= old_value:
            break
        weights, quality, score, pair_best = proposal
'''+s[right:]
open(p,'w').write(s)
PY
