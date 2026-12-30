python3 - <<'PY'
p='cluster.py'
s=open(p).read()
s=s.replace('from scipy import sparse','from scipy import linalg, sparse')
s=s.replace('def _remove_self(assay, scores, post, weights, strength):','def _remove_self(assay, scores, post, weights, strength, rows=None):')
s=s.replace('        indices = assay.packed[r]','        indices = assay.packed[r if rows is None else rows[r]]')
l=s.index('def _split_proposals')
r=s.index('def _repair',l)
s=s[:l]+'''def _split_proposals(assay, weighted, score, pair_best, similarity):
    groups = score.argmax(1)
    proposals = []
    for group in range(weighted.shape[1]):
        rows = np.flatnonzero((groups == group) & (weighted[:, group] > .17)
                              & (score[:, group] > 1.))
        if len(rows) < 19:
            continue
        a, r = assay.alt[rows], assay.ref[rows]
        reads = (a + r).toarray()
        p = (np.asarray(a.sum(0)) + 1) / (reads.sum(0) + 2)
        residual = (a.toarray() - reads * p) / np.sqrt(.10 + p * (1 - p))
        residual /= np.maximum(np.sqrt(reads.sum(1, keepdims=True)), 1)
        covariance = residual @ residual.T
        np.fill_diagonal(covariance, 0.)
        n = len(rows)
        _, basis = linalg.eigh(covariance, subset_by_index=(n - 3, n - 1))
        levels = np.quantile(basis, [.25, .5, .75], axis=0)
        initial = [(basis > level) for level in levels]
        edges = similarity[np.ix_(rows, rows)]
        for seed in np.argsort(assay.size[rows], kind="stable")[-5:]:
            relation = edges[:, seed].copy()
            relation[seed] = np.inf
            initial.append((relation[:, None] > np.quantile(relation, .7)))
        mixture = np.column_stack(initial)
        membership = np.stack((mixture, ~mixture), axis=2).reshape(n, -1).astype(np.float32)
        features = assay.features[rows]
        confidence = np.clip(weighted[rows, group], .40, 1.)
        relative = assay.relative
        for step in range(9):
            effective = membership * confidence[:, None]
            log_like = (a.T @ effective)[:, None, :] * assay.log_p[:, :, None]
            log_like += (r.T @ effective)[:, None, :] * assay.log_q[:, :, None]
            post = softmax(assay.log_prior[:, :, None] + .91 * log_like, axis=1)
            predict = np.einsum("lgk,lgc->lck", post, relative)
            local = features @ np.log(predict).reshape(14 * assay.loci, -1).astype(np.float32)
            _remove_self(assay, local, post, effective, .91, rows)
            local = local.reshape(n, -1, 2)
            proportion = (membership.reshape(n, -1, 2).sum(0) + 7) / (n + 14)
            logits = local + np.log(proportion)[None]
            membership = softmax(logits / (1.35 if step < 3 else 1.), axis=2).reshape(n, -1)
        base = np.maximum(score[rows, group], pair_best[rows])
        gain = np.maximum(np.logaddexp.reduce(logits, axis=2), pair_best[rows, None]) - base[:, None]
        value = gain.sum(0)
        size = membership.reshape(n, -1, 2).sum(0).min(1)
        candidate = np.argmax(np.where(size >= 7, value, -np.inf))
        if size[candidate] >= 7 and value[candidate] > 6:
            result = np.zeros((assay.n, 2), np.float32)
            result[rows] = membership[:, 2 * candidate:2 * candidate + 2]
            proposals.append((value[candidate], group, result))
    return sorted(proposals, key=lambda proposal: -proposal[0])


'''+s[r:]
s=s.replace('_split_proposals(assay, expected, score, pair_best)','_split_proposals(assay, expected, score, pair_best, similarity)')
s=s.replace('    for _ in range(2):\n        repaired','    for _ in range(3):\n        repaired')
open(p,'w').write(s)
PY
