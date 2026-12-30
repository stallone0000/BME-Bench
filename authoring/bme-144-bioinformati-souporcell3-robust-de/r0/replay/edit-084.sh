python3 - <<'PY'
p='cluster.py'
s=open(p).read()
s=s.replace('    def posterior(self, weights, strength=1.0):','    def posterior(self, weights, strength=1.0, extra=0.):')
s=s.replace('        return softmax(self.log_prior[:, :, None] + strength * (','        return softmax(self.log_prior[:, :, None] + extra + strength * (')
s=s.replace('    def doublet_scores(self, post):','    def doublet_scores(self, post, return_conditionals=False):')
s=s.replace('        return scores\n\n\ndef _projection','''        return (scores, conditional) if return_conditionals else scores

    def doublet_evidence(self, responsibility, conditional):
        k = conditional.shape[0]
        first, second = np.triu_indices(k, 1)
        row, pair = np.nonzero(responsibility > .009)
        active = sparse.csr_matrix((responsibility[row, pair], (pair, row)),
                                   shape=(len(first), self.n))
        tally = (active @ self.features).tocoo()
        locus, category = np.divmod(tally.col, 14)
        a, b = first[tally.row], second[tally.row]
        result = np.zeros((k, self.loci, 3), np.float32)
        log_conditional = np.log(conditional)
        for donor, partner in ((a, b), (b, a)):
            index = donor * self.loci + locus
            terms = log_conditional[partner, locus, category] * tally.data[:, None]
            for genotype in range(3):
                result[:, :, genotype] += np.bincount(
                    index, weights=terms[:, genotype], minlength=k * self.loci
                ).reshape(k, self.loci)
        return result.transpose(1, 2, 0)


def _projection''')
s=s.replace('    for iteration in range(iterations):\n        expected','    extra = 0.\n    first, second = np.triu_indices(k, 1)\n    for iteration in range(iterations):\n        expected')
s=s.replace('        post = assay.posterior(expected, .9)\n        score = assay.scores(post)','        post = assay.posterior(expected, .9, extra)\n        score = assay.scores(post)')
s=s.replace('''            pair = assay.doublet_scores(post)
            single_log = np.logaddexp.reduce(score, axis=1) + np.log(max(1-rate, 1e-6)/k)
            pair_log = np.logaddexp.reduce(pair, axis=1) + np.log(rate / pair.shape[1])
            quality = expit(single_log - pair_log).astype(np.float32)
            pair_best = pair.max(1) + np.log(rate * k / (max(1-rate, 1e-6) * pair.shape[1]))''','''            pair, conditional = assay.doublet_scores(post, return_conditionals=True)
            abundance = np.sqrt(5 + expected.sum(0))
            mixing = abundance[first] * abundance[second]
            pair += np.log(rate * mixing / mixing.sum())
            single_prior = np.log(max(1-rate, 1e-6)/k)
            single_log = np.logaddexp.reduce(score, axis=1) + single_prior
            pair_log = np.logaddexp.reduce(pair, axis=1)
            quality = expit(single_log - pair_log).astype(np.float32)
            pair_best = pair.max(1) - single_prior
            if iteration >= 3:
                pair_weights = softmax(pair, axis=1) * (1 - quality[:, None])
                extra = .55 * assay.doublet_evidence(pair_weights, conditional)''')
s=s.replace('    return weights, quality, score, pair_best','    return weights, quality, score, pair_best, extra')
s=s.replace('weights, quality, score, pair_best = _fit','weights, quality, score, pair_best, extra = _fit')
s=s.replace('trial_score, trial_pair = proposal[2:]','trial_score, trial_pair = proposal[2:4]')
s=s.replace('weights, quality, score, pair_best = proposal','weights, quality, score, pair_best, extra = proposal')
s=s.replace('post = assay.posterior(weights * quality[:, None], .9)\n    start','post = assay.posterior(weights * quality[:, None], .9, extra)\n    start')
open(p,'w').write(s)
PY
