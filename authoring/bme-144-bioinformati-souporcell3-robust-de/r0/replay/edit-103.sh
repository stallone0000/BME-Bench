python3 - <<'PY'
p='cluster.py'
s=open(p).read().replace('from scipy.special import expit, logsumexp, softmax, xlogy','from scipy.special import expit, gammaln, logsumexp, softmax')
idx=s.index('def _split_proposals')
s=s[:idx]+'''def _partition(assay, rows, initial, confidence, rng):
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
    for step in range(10):
        for i in rng.permutation(n):
            locus, event = emissions[i]
            add_zero = event[:, None, :, None]
            add_one = event[:, None, None, :]
            old = groups[i, :, None, None]
            updated = separate[locus] - np.where(old, add_one, add_zero)
            score_zero = logsumexp(updated + add_zero, axis=(2, 3)).sum(0)
            score_one = logsumexp(updated + add_one, axis=(2, 3)).sum(0)
            counts -= groups[i]
            odds = score_one - score_zero + np.log(counts + 4) - np.log(n - 1 - counts + 4)
            if step < 6:
                groups[i] = rng.random(trials) < expit(odds / (1.25 - .06 * step))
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


'''+s[idx:]
l=s.index('        levels = np.quantile(basis',s.index('def _split_proposals'))
r=s.index('    return sorted(proposals',l)
s=s[:l]+'''        levels = np.quantile(basis, [.24, .50, .76], axis=0)
        initial = np.column_stack([(basis > level) for level in levels])
        value, partition = _partition(assay, rows, initial, confidence, rng)
        if value > 6:
            result = np.zeros((assay.n, 2), np.float32)
            result[rows, partition.astype(int)] = 1
            proposals.append((value, group, result))
'''+s[r:]
s=s.replace('def _split_proposals(assay, weighted, score, pair_best, similarity, limit):','def _split_proposals(assay, weighted, score, limit, rng):')
s=s.replace('_split_proposals(assay, expected, score, pair_best, similarity, 2 * len(weak) + 5)','_split_proposals(assay, expected, score, 2 * len(weak) + 5, rng)')
open(p,'w').write(s)
PY
