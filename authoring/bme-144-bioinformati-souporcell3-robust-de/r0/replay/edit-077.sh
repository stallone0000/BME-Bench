python3 - <<'PY'
p='cluster.py'
s=open(p).read()
l=s.index('def _locks(')
r=s.index('def _remove_self',l)
s=s[:l]+'''def _retention(scores, expected, sizes):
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
    for _ in range(k // 2):
        vulnerable = np.argsort(np.where(lock, np.inf, retention))[:min(4, k - lock.sum())]
        best = _retention_value(retention)
        choice = None
        for group in vulnerable:
            trial = lock.copy()
            trial[group] = True
            trial_scores, _ = _projection(assay, start, reliability, trial)
            retained = _retention(trial_scores, expected, sizes)
            value = _retention_value(retained)
            if value > best + .00005:
                best, choice, next_retention = value, group, retained
        if choice is None:
            break
        lock[choice] = True
        retention = next_retention
    return lock


'''+s[r:]
l=s.index('    reliability = quality**2')
s=s[:l]+'''    expected = quality[:, None]**1.5 * weights**1.6
    support = expected.sum(0)
    abundance = weights @ support
    median = max(1., np.median(support))
    reliability = quality**2 * weights.max(1)**.5 * expit(score.max(1) + .7)
    starts = np.clip(start, .001, .999)
    lock = _locks(assay, starts, reliability, expected, k)
    # Balancing the evidence can prevent larger groups from pulling the first
    # update away from a small donor. Compare it using the supplied update rule.
    if k >= 4 and support.max() > 1.6 * median:
        balanced = reliability * np.minimum(1., (median / np.maximum(abundance, 1.))**.55)
        balanced_lock = _locks(assay, starts, balanced, expected, k)
        base_scores, _ = _projection(assay, starts, reliability, lock)
        balanced_scores, _ = _projection(assay, starts, balanced, balanced_lock)
        sizes = np.maximum(support, 1e-6)
        base_value = _retention_value(_retention(base_scores, expected, sizes))
        adjusted_value = _retention_value(_retention(balanced_scores, expected, sizes))
        if adjusted_value > base_value + .002:
            reliability, lock = balanced, balanced_lock
    return starts, np.clip(reliability, 0, 1), lock
'''
open(p,'w').write(s)
PY
