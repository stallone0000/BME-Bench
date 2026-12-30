python3 - <<'PY'
p='cluster.py'
s=open(p).read()
s=s.replace('    used = set()\n    split =','    used = set()\n    links = []\n    split =')
s=s.replace('            used.update((replacement, group))','            used.update((replacement, group))\n            links.append((replacement, group))')
s=s.replace('        return result\n    known', '        return result, links\n    known')
s=s.replace('return result if used else None','return (result, links) if used else None')
s=s.replace('return result if selected or used else None','return (result, links) if selected or used else None')
s=s.replace('def _fit(assay, weights, quality, k, rate, iterations):','''def _related_profiles(assay, post, links):
    for a, b in links:
        pa, pb = post[:, :, a].copy(), post[:, :, b].copy()
        post[:, :, a] *= np.einsum("lgh,lh->lg", assay.sibling, pb)
        post[:, :, b] *= np.einsum("lgh,lg->lh", assay.sibling, pa)
        post[:, :, a] /= post[:, :, a].sum(1, keepdims=True)
        post[:, :, b] /= post[:, :, b].sum(1, keepdims=True)
    return post


def _fit(assay, weights, quality, k, rate, iterations, links=()):''')
s=s.replace('        post = assay.posterior(expected, .9, extra)\n        score','        post = _related_profiles(assay, assay.posterior(expected, .9, extra), links)\n        score')
s=s.replace('    for _ in range(3):\n        repaired','    links = []\n    for _ in range(3):\n        repaired')
s=s.replace('        proposal = _fit(assay, repaired, np.ones_like(quality), k, rate, 6)','''        memberships, trial_links = repaired
        changed = np.max(np.abs(memberships - weights * quality[:, None]), axis=0) > .01
        trial_links = trial_links + [(a, b) for a, b in links
                                     if not changed[a] and not changed[b]]
        proposal = _fit(assay, memberships, np.ones_like(quality), k, rate, 6, trial_links)''')
s=s.replace('        weights, quality, score, pair_best, extra = proposal','        weights, quality, score, pair_best, extra = proposal\n        links = trial_links')
s=s.replace('    post = assay.posterior(weights * quality[:, None], .9, extra)','    post = _related_profiles(assay, assay.posterior(weights * quality[:, None], .9, extra), links)')
open(p,'w').write(s)
PY
