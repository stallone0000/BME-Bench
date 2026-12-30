python3 - <<'PY'
p='cluster.py'
s=open(p).read()
idx=s.index('def _split_proposals')
s=s[:idx]+'''def _mixture_embedding(assay, rows, confidence):
    first, second = np.triu_indices(3)
    prior = (assay.log_prior[:, first] + assay.log_prior[:, second] +
             np.log(assay.sibling[:, first, second]) + np.log(1 + (first != second)))
    a, b = assay.relative[:, first, :], assay.relative[:, second, :]
    mixture = (a + b) * .5
    frequency = (assay.features[rows].T @ confidence.astype(np.float32)).reshape(
        assay.loci, 14
    )
    posterior = softmax(prior + (frequency[:, None, :] * np.log(mixture)).sum(2), axis=1)
    # A locus contributes when its counts support two different genotypes.
    contrast = np.einsum("lg,lgc->lc", posterior, (b - a) / (a + b))
    packed = assay.packed[rows]
    i, j = np.nonzero(packed)
    locus, category = np.divmod(packed[i, j] - 1, 14)
    entries = contrast[locus, category]
    coverage = np.bincount(locus, minlength=assay.loci)
    mean = np.bincount(locus, weights=entries, minlength=assay.loci) / np.maximum(coverage, 1)
    embedding = np.zeros((len(rows), assay.loci), dtype=np.float32)
    embedding[i, locus] = entries - mean[locus]
    embedding /= np.sqrt(np.maximum(1, np.count_nonzero(packed, axis=1)))[:, None]
    covariance = embedding @ embedding.T
    np.fill_diagonal(covariance, 0.)
    _, axis = linalg.eigh(covariance, subset_by_index=(len(rows) - 2, len(rows) - 1))
    return axis


'''+s[idx:]
s=s.replace('        _, basis = linalg.eigh(covariance, subset_by_index=(n - 3, n - 1))\n        levels', '''        _, basis = linalg.eigh(covariance, subset_by_index=(n - 2, n - 1))
        confidence = .55 + .45 * weighted[rows, group]
        basis = np.column_stack((basis, _mixture_embedding(assay, rows, confidence)))
        levels''')
s=s.replace('for seed in np.argsort(assay.size[rows], kind="stable")[-5:]', 'for seed in np.argsort(assay.size[rows], kind="stable")[-2:]')
s=s.replace('        confidence = .55 + .45 * weighted[rows, group]\n        pooled_likelihood','        pooled_likelihood')
s=s.replace('        for step in range(9):\n            effective','''        packed = assay.packed[rows]
        coordinates = (packed - 1) // 14
        likelihood = assay.packed_likelihood[packed]
        relation = assay.sibling[coordinates]
        for step in range(7):
            effective''')
s=s.replace('''            packed = assay.packed[rows]
            coordinates = (packed - 1) // 14
            likelihood = assay.packed_likelihood[packed]
''','')
s=s.replace('                relation = assay.sibling[coordinates]\n','')
open(p,'w').write(s)
PY
