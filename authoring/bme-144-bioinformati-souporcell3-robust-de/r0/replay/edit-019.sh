python3 - <<'PY'
p='cluster.py'
s=open(p).read()
s=s.replace('        self.by_locus = self.features.tocsc()','''        self.by_locus = self.features.tocsc()
        sizes = np.bincount(row, minlength=self.n)
        slot = np.arange(len(row)) - (np.cumsum(sizes) - sizes)[row]
        packed_shape = (self.n, sizes.max(initial=0))
        self.packed = np.zeros(packed_shape, np.int32)
        self.packed[row, slot] = 1 + locus * 14 + category
        self.packed_likelihood = np.vstack((
            np.ones((1, 3), np.float32),
            self.relative.transpose(0, 2, 1).reshape(-1, 3).astype(np.float32)
        ))''')
start=s.index('def initialize(')
s=s[:start]+'''def _remove_self(assay, scores, post, weights, strength):
    row, group = np.nonzero(weights > .05)
    profile = post.transpose(0, 2, 1).astype(np.float32)
    for left in range(0, len(row), 4096):
        selected = slice(left, left + 4096)
        r, g = row[selected], group[selected]
        indices = assay.packed[r]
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


def _proposals(assay, similarity, eligible, seeds, k):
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
    for step in range(9):
        post = assay.posterior(weights)
        score = assay.scores(post)
        _remove_self(assay, score, post, weights, 1.)
        local = score[eligible]
        accept = local > floor
        minimum = min(7, len(eligible))
        nearest = np.argpartition(local, -minimum, axis=0)[-minimum:]
        accept[nearest, np.arange(len(seeds))] = True
        updated = np.zeros_like(weights)
        updated[eligible] = accept
        if np.array_equal(weights, updated) and step >= 2:
            break
        if step in (2, 5):
            # Drop weak and duplicate proposals as their memberships stabilize.
            order = np.argsort(np.maximum(local - floor, 0).sum(0))[::-1]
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
    for _ in range(7):
        if not len(eligible) or members.shape[1] == k:
            break
        size = min(220, len(eligible))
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
        for j in order:
            if accepted:
                overlap = proposals[:, j] @ proposals[:, accepted]
                if np.any(overlap > .35 * proposals[:, j].sum()):
                    continue
            if strength[j] >= 5 and value[j] >= 10 or not accepted:
                accepted.append(j)
            if len(accepted) + members.shape[1] == k:
                break
        if not accepted:
            break
        members = np.column_stack((members, proposals[:, accepted]))
        post = assay.posterior(members)
        singlet = assay.scores(post).max(1)
        explained = singlet > floor
        if members.shape[1] > 1 and rate > 0:
            doublet = assay.doublet_scores(post).max(1)
            explained |= doublet > floor + 3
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


def initialize(alt, ref, k, freq, het, ambient, rho, rate):
    assay = Discovery(alt, ref, freq, het, ambient, rho)
    if k == 1:
        post = assay.posterior(np.ones((len(alt), 1)))
        return (post * assay.p[:, :, None]).sum(1).T, np.ones(len(alt)), np.zeros(k, bool)

    rng = np.random.default_rng(7213)
    similarity, _ = assay.graph(k)
    weights = _discover(assay, similarity, k, rate, rng)
    quality = np.ones(len(alt), np.float32)
    for iteration in range(11):
        post = assay.posterior(weights * quality[:, None], .85)
        score = assay.scores(post)
        _remove_self(assay, score, post, weights * quality[:, None], .85)
        weights = softmax(score / max(1., 1.7 - .1 * iteration), axis=1)
        if rate > 0:
            pair = assay.doublet_scores(post)
            single_log = np.logaddexp.reduce(score, axis=1) + np.log(max(1-rate, 1e-6)/k)
            pair_log = np.logaddexp.reduce(pair, axis=1) + np.log(rate / pair.shape[1])
            quality = expit(single_log - pair_log).astype(np.float32)
    # Slight shrinkage keeps locked and updated profiles comparable.
    post = assay.posterior(weights * quality[:, None], .9)
    start = (post * assay.p[:, :, None]).sum(1).T
    a, r = assay.evidence((weights * quality[:, None]).astype(np.float32))
    depth = (a + r).T
    start = (start * (depth + 2.5) + .6) / (depth + 3.7)
    reliability = quality**2 * weights.max(1)**.5
    expected = weights * quality[:, None]
    lock = _locks(assay, start, reliability, expected, k)
    return np.clip(start, .001, .999), np.clip(reliability, 0, 1), lock
'''
open(p,'w').write(s)
PY
