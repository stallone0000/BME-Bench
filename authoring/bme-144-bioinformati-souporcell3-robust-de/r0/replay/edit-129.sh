python3 - <<'PY'
p='cluster.py'
s=open(p).read().replace('    for step in range(10):\n        for i in rng.permutation(n):','    for step in range(12):\n        for i in rng.permutation(n):')
s=s.replace('            odds = score_one - score_zero + np.log(counts + 4) - np.log(n - 1 - counts + 4)','            odds = score_one - score_zero + .45 * (np.log(counts + 4) - np.log(n - 1 - counts + 4))')
s=s.replace('            if step < 6:\n                groups[i] = rng.random(trials) < expit(odds / (1.25 - .06 * step))','            if step < 8:\n                groups[i] = rng.random(trials) < expit(odds / (1.6 - .09 * step))')
s=s.replace('        if value > 6:\n            result','        if value > -25:\n            result')
s=s.replace('def _panel_score(weights, quality, score, pair_best, extra):','def _panel_score(weights, quality, score, pair_best):')
s=s.replace('_panel_score(weights, quality, score, pair_best, extra)','_panel_score(weights, quality, score, pair_best)')
s=s.replace('_panel_score(*proposal)','_panel_score(*proposal[:4])').replace('_panel_score(*experiment)','_panel_score(*experiment[:4])')
l=s.index('        if gain > 9. and available',s.index('def _repair'))
r=s.index('    post = assay.posterior(result[:, known]',l)
s=s[:l]+'''        if not available or group in used:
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
'''+s[r:]
s=s.replace('        return (result, links) if used else None','        return None')
s=s.replace('len(selected) == len(missing)','len(selected) == len(weak)')
s=s.replace('result[:, missing[len(selected)]]','result[:, weak[len(selected)]]')
s=s.replace('    return (result, links) if selected or used else None','    return (result, links) if selected else None')
open(p,'w').write(s)
PY
