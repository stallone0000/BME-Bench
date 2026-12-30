python3 - <<'PY'
p='cluster.py'
s=open(p).read()
idx=s.index('def initialize(')
s=s[:idx]+'''def _infer_links(assay, post, support, links):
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


'''+s[idx:]
idx=s.index('    # Slight shrinkage',s.index('def initialize'))
s=s[:idx]+'''    membership = weights * quality[:, None]
    independent = assay.posterior(membership, .9, extra)
    inferred = _infer_links(assay, independent, membership.sum(0), links)
    if inferred:
        experiment = _fit(assay, weights, quality, k, rate, 6, links + inferred)
        trial_score, trial_pair = experiment[2:4]
        before = np.maximum(score.max(1), pair_best).sum()
        after = np.maximum(trial_score.max(1), trial_pair).sum()
        if after > before:
            weights, quality, score, pair_best, extra = experiment
            links = links + inferred

'''+s[idx:]
open(p,'w').write(s)
PY
