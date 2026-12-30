python3 - <<'PY'
p='cluster.py'
s=open(p).read()
s=s.replace('    return axis\n\n\ndef _split_proposals(assay, weighted, score, pair_best, similarity):','''    single = logsumexp(assay.log_prior + (frequency[:, None, :] *
                                        np.log(assay.relative)).sum(2), axis=1)
    mixed = logsumexp(prior + (frequency[:, None, :] * np.log(mixture)).sum(2), axis=1)
    return axis, (mixed - single).sum()


def _split_proposals(assay, weighted, score, pair_best, similarity, limit):''')
l=s.index('    proposals = []\n',s.index('def _split_proposals'))
r=s.index('        a, r = assay.alt',l)
s=s[:l]+'''    proposals = []
    candidates = []
    for group in range(weighted.shape[1]):
        rows = np.flatnonzero((groups == group) & (score[:, group] > 1.))
        if len(rows):
            core = weighted[rows, group] > .08
            rows = rows[core | (score[rows, group] > 4.)]
        if len(rows) >= 19:
            confidence = .55 + .45 * weighted[rows, group]
            axis, mixture_gain = _mixture_embedding(assay, rows, confidence)
            candidates.append((mixture_gain, group, rows, confidence, axis))
    candidates.sort(key=lambda candidate: -candidate[0])
    for _, group, rows, confidence, axis in candidates[:limit]:
'''+s[r:]
s=s.replace('        confidence = .55 + .45 * weighted[rows, group]\n        basis = np.column_stack((basis, _mixture_embedding(assay, rows, confidence)))','        basis = np.column_stack((basis, axis))')
s=s.replace('''        independent = mixture.shape[1]
        mixture = np.column_stack((mixture, mixture))''','''        independent = mixture.shape[1]
        linked_candidates = np.column_stack((initial[1], initial[0][:, -1],
                                               initial[2][:, -1]))
        linked_count = linked_candidates.shape[1]
        mixture = np.column_stack((mixture, linked_candidates))''')
s=s.replace('        for step in range(7):\n            effective','        for step in range(7):\n            effective')
s=s.replace('            _remove_self(assay, local, post, effective, .91, rows)','''            columns = slice(0, 2 * independent)
            _remove_self(assay, local[:, columns], post[:, :, columns], effective[:, columns],
                         .91, rows)''')
s=s.replace('            for j in range(independent):','            for j in range(linked_count):')
s=s.replace('_split_proposals(assay, expected, score, pair_best, similarity)','_split_proposals(assay, expected, score, pair_best, similarity, 2 * len(weak) + 5)')
s=s.replace('    nseeds = min(230, len(seed_pool))','    nseeds = min(165, len(seed_pool))')
s=s.replace('    eligible = np.flatnonzero(assay.size)\n    proposals','    eligible = np.flatnonzero((assay.size > 0) & (baseline < np.log(k) + 12))\n    proposals')
open(p,'w').write(s)
PY
