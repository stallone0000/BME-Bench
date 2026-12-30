python3 - <<'PY'
p='cluster.py'
s=open(p).read()
s=s.replace('    return np.maximum(score.max(1), pair_best).sum() + 40 * distinct','''    weakest = np.log(4 + support.min())
    return np.maximum(score.max(1), pair_best).sum() + 40 * distinct + 50 * weakest''')
s=s.replace('def _repair(assay, similarity, weights, quality, score, pair_best, k, rng):','def _repair(assay, similarity, weights, quality, score, pair_best, k, rng, split_groups):')
s=s.replace('    split = _split_proposals(assay, expected, score, 2 * len(weak) + 5, rng)','''    split = (_split_proposals(assay, expected, score, 2 * len(weak) + 5, rng)
             if split_groups else [])''')
l=s.index('    for _ in range(3):\n        repaired',s.index('def initialize'))
r=s.index('    membership = weights * quality',l)
s=s[:l]+'''    for _ in range(3):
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
'''+s[r:]
open(p,'w').write(s)
PY
