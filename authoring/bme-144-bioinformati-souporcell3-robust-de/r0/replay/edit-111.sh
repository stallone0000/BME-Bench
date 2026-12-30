python3 - <<'PY'
p='cluster.py'
s=open(p).read().replace('            candidates.append((mixture_gain, group, rows, confidence, axis))','            candidates.append((mixture_gain / np.sqrt(len(rows)), group, rows, confidence, axis))')
s=s.replace('    if not missing:\n        return result, links','    if not missing or used:\n        return result, links')
s=s.replace('    extra = 0.\n    first, second = np.triu_indices(k, 1)','''    extra = 0.
    anchor = np.zeros_like(weights)
    for a, b in links:
        anchor[:, [a, b]] = weights[:, [a, b]]
    anchor_mass = np.minimum(1., anchor.sum(1, keepdims=True))
    first, second = np.triu_indices(k, 1)''')
s=s.replace('        weights = softmax(score / max(1., 1.45 - .10 * iteration), axis=1)','''        weights = softmax(score / max(1., 1.45 - .10 * iteration), axis=1)
        if links and iteration < 4:
            keep = (.32 - .07 * iteration)
            weights = weights * (1 - keep * anchor_mass) + keep * anchor''')
# The log score comparison includes the same class alternatives for each fit.
open(p,'w').write(s)
PY
