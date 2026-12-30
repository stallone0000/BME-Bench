python3 - <<'PY'
p='cluster.py'
s=open(p).read()
l=s.index('    for _ in range(k // 2):',s.index('def _locks'))
r=s.index('    return lock',l)
s=s[:l]+'''    while lock.sum() < k // 2:
        vulnerable = np.argsort(np.where(lock, np.inf, retention))[:min(4, k - lock.sum())]
        candidates = [(group,) for group in vulnerable]
        if lock.sum() + 2 <= k // 2:
            winners = scores.argmax(1)
            for group in vulnerable[:3]:
                if retention[group] >= .9:
                    continue
                lost = np.bincount(winners, weights=expected[:, group], minlength=k)
                lost[lock] = 0
                lost[group] = 0
                competitor = lost.argmax()
                if lost[competitor] > .04 * sizes[group]:
                    candidates.append((group, competitor))
        best = _retention_value(retention)
        choice = None
        for groups in candidates:
            trial = lock.copy()
            trial[list(groups)] = True
            trial_scores, _ = _projection(assay, start, reliability, trial)
            retained = _retention(trial_scores, expected, sizes)
            value = _retention_value(retained) - .0003 * (len(groups) - 1)
            if value > best + .00005:
                best, choice = value, groups
                next_retention, next_scores = retained, trial_scores
        if choice is None:
            break
        lock[list(choice)] = True
        retention, scores = next_retention, next_scores
'''+s[r:]
open(p,'w').write(s)
PY
