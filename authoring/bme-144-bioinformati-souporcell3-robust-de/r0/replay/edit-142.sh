python3 - <<'PY'
p='cluster.py'
s=open(p).read()
s=s.replace('    start = (post * assay.p[:, :, None]).sum(1).T\n    a, r','    allele_probability = (post * assay.p[:, :, None]).sum(1).T\n    a, r')
s=s.replace('    start = (start * (depth + 2.5) + .6) / (depth + 3.7)','    start = (allele_probability * (depth + 2.5) + .6) / (depth + 3.7)')
s=s.replace('    lock = _locks(assay, starts, reliability, expected, k)\n    # Balancing','''    lock = _locks(assay, starts, reliability, expected, k)
    sizes = np.maximum(support, 1e-6)
    scores, _ = _projection(assay, starts, reliability, lock)
    retention = _retention(scores, expected, sizes)
    best_value = _retention_value(retention)

    # If calibrated donor contrasts are getting lost, test a weaker
    # shrinkage toward one half on the same estimated singlets.
    if k >= 4 and retention.min() < .88:
        less_shrunk = np.clip((allele_probability * (depth + 2.5) + .22) /
                              (depth + 2.94), .001, .999)
        alternative_lock = _locks(assay, less_shrunk, reliability, expected, k)
        alternative_scores, _ = _projection(assay, less_shrunk, reliability, alternative_lock)
        value = _retention_value(_retention(alternative_scores, expected, sizes))
        if value > best_value + .002:
            starts, lock, best_value = less_shrunk, alternative_lock, value

    # Balancing''')
s=s.replace('''        base_scores, _ = _projection(assay, starts, reliability, lock)
        balanced_scores, _ = _projection(assay, starts, balanced, balanced_lock)
        sizes = np.maximum(support, 1e-6)
        base_value = _retention_value(_retention(base_scores, expected, sizes))
        adjusted_value''','''        balanced_scores, _ = _projection(assay, starts, balanced, balanced_lock)
        adjusted_value''')
s=s.replace('if adjusted_value > base_value + .002:','if adjusted_value > best_value + .002:')
open(p,'w').write(s)
PY
