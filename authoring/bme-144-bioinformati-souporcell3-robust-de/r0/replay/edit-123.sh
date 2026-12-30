python3 - <<'PY'
p='cluster.py'
s=open(p).read()
idx=s.index('def _repair')
s=s[:idx]+'''def _distinct_support(weights, quality, score, pair_best):
    expected = weights * quality[:, None]
    k = score.shape[1]
    winner = score.argmax(1)
    ordered = np.partition(score, -2, axis=1)
    runner_up = np.where(np.arange(k) == winner[:, None], ordered[:, -2, None],
                         ordered[:, -1, None])
    alternative = np.maximum(runner_up, pair_best[:, None])
    margin = score - alternative
    return (expected * expit(margin - 1.) * expit(score - 3.)).sum(0)


def _panel_score(weights, quality, score, pair_best, extra):
    support = _distinct_support(weights, quality, score, pair_best)
    distinct = np.log(4 + np.minimum(support, 28)).sum()
    return np.maximum(score.max(1), pair_best).sum() + 40 * distinct


'''+s[idx:]
l=s.index('    winner = score.argmax(1)',s.index('def _repair'))
r=s.index('    weak = np.argsort',l)
s=s[:l]+'    support = _distinct_support(weights, quality, score, pair_best)\n'+s[r:]
s=s.replace('''        trial_score, trial_pair = proposal[2:4]
        old_value = np.maximum(score.max(1), pair_best).sum()
        new_value = np.maximum(trial_score.max(1), trial_pair).sum()''','''        old_value = _panel_score(weights, quality, score, pair_best, extra)
        new_value = _panel_score(*proposal)''')
s=s.replace('''        trial_score, trial_pair = experiment[2:4]
        before = np.maximum(score.max(1), pair_best).sum()
        after = np.maximum(trial_score.max(1), trial_pair).sum()''','''        before = _panel_score(weights, quality, score, pair_best, extra)
        after = _panel_score(*experiment)''')
open(p,'w').write(s)
PY
