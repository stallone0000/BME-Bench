python3 - <<'PY'
p='consensus.py'
s=open(p).read()
s=s.replace('self.pair = _likelihood(mixed, burst).transpose(0, 3, 1, 2).copy()','self.pair = _likelihood(mixed, burst).transpose(0, 3, 1, 2).astype(np.float32)')
s=s.replace('        major = np.einsum("lcfh,klh->klcf", self.pair, post)','        post = post.astype(np.float32, copy=False)\n        major = np.einsum("lcfh,klh->klcf", self.pair, post)')
s=s.replace('        major, _ = conditionals\n        for orientation', '        major, _ = conditionals\n        post = post.astype(np.float32, copy=False)\n        for orientation')
s=s.replace('                predict = np.einsum("plcg,plg->lcp", major[b], post[a])\n                log_predict = np.log(predict).reshape(14 * self.loci, -1)','''                predict = np.einsum("plcg,plg->plc", major[b], post[a])
                np.log(predict, out=predict)
                log_predict = np.ascontiguousarray(predict.reshape(len(a), -1).T)''')
s=s.replace('logs[:, start:start + len(a)] = (features @ log_predict.astype(\n                    np.float32)) + self.d_prior','logs[:, start:start + len(a)] = (features @ log_predict) + self.d_prior')
left=s.index('        major, minor = (np.log')
right=s.index('        return result',left)
s=s[:left]+'''        major, minor = (np.log(x) for x in conditionals)
        for orientation in range(self.orientations):
            first, second = ((self.first, self.second) if orientation == 0
                             else (self.second, self.first))
            start = self.k + orientation * self.pairs
            responsibility = weights[:, start:start + self.pairs]
            row, pair = np.nonzero(responsibility > .003)
            active = sparse.csr_matrix((responsibility[row, pair], (pair, row)),
                                       shape=(self.pairs, features.shape[0]))
            tally = (active @ features).tocoo()
            locus, category = np.divmod(tally.col, 14)
            a, b = first[tally.row], second[tally.row]
            for donor, partner, conditional in ((a, b, major), (b, a, minor)):
                index = donor * self.loci + locus
                terms = conditional[partner, locus, category] * (tally.data * pair_strength)[:, None]
                for genotype in range(3):
                    result[:, :, genotype] += np.bincount(
                        index, weights=terms[:, genotype], minlength=self.k * self.loci
                    ).reshape(self.k, self.loci)
'''+s[right:]
open(p,'w').write(s)
PY
