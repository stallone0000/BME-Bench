python3 - <<'PY'
p='cluster.py'
s=open(p).read().replace('DEPTH = np.repeat','COMBINATION = np.array([1, 1, 1, 2, 1, 1, 3, 3, 1, 1, 4, 6, 4, 1])\nDEPTH = np.repeat')
s=s.replace('        self.relative = self.likelihood / background[:, None, :]','        self.background = background\n        self.relative = self.likelihood / background[:, None, :]')
idx=s.index('    def doublet_scores')
s=s[:idx]+'''    def fit_deficit(self, post, score):
        relative = np.einsum("lgk,lgc->lck", post, self.relative)
        likelihood = self.background[:, :, None] * relative * COMBINATION[None, :, None]
        log_ratio = np.log(relative)
        mean = np.add.reduceat(likelihood * log_ratio, [0, 2, 5, 9], axis=1)
        second = np.add.reduceat(likelihood * log_ratio**2, [0, 2, 5, 9], axis=1)
        indices = self.features.indices
        column = 4 * (indices // 14) + DEPTH[indices % 14] - 1
        coverage = sparse.csr_matrix((self.features.data, column, self.features.indptr),
                                     shape=(self.n, 4 * self.loci))
        expected = coverage @ mean.reshape(4 * self.loci, -1)
        variance = coverage @ (second - mean**2).reshape(4 * self.loci, -1)
        winner = score.argmax(1)
        row = np.arange(self.n)
        return ((expected[row, winner] - score[row, winner]) /
                np.sqrt(np.maximum(1, variance[row, winner])))

'''+s[idx:]
l=s.index('    seed_pool = np.flatnonzero((baseline')
r=s.index('    proposals, predicted',l)
s=s[:l]+'''    deficit = assay.fit_deficit(post, known_score)
    seed_pool = np.flatnonzero(((baseline < np.log(k) + 5.) | (deficit > .85))
                               & (assay.size > 0))
    if not len(seed_pool):
        return (result, links) if used else None
    nseeds = min(165, len(seed_pool))
    random_seeds = rng.choice(seed_pool, size=nseeds, replace=False)
    rich = seed_pool[np.argsort(deficit[seed_pool], kind="stable")[-max(1, nseeds // 3):]]
    seeds = np.union1d(random_seeds, rich)
    eligible = np.flatnonzero((assay.size > 0) & ((baseline < np.log(k) + 12) | (deficit > -.6)))
'''+s[r:]
open(p,'w').write(s)
PY
