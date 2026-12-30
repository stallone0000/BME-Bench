python3 - <<'PY'
p='cluster.py'
s=open(p).read()
s=s.replace('        self.relative = self.likelihood / background[:, None, :]','''        self.relative = self.likelihood / background[:, None, :]
        p_pair = (self.p[:, :, None] + self.p[:, None, :]) * .5
        pair = p_pair[..., None]**ALT * (1 - p_pair[..., None])**(DEPTH - ALT)
        self.pair_likelihood = (pair.transpose(0, 3, 1, 2) /
                                background[:, :, None, None]).astype(np.float32)
        dosage = np.array([0., .5, 1.])
        ibd_one = (np.outer(dosage, dosage)[None] / frequency[:, None, None]
                   + np.outer(1 - dosage, 1 - dosage)[None] / (1 - frequency[:, None, None]))
        ibd_two = np.eye(3)[None] / np.exp(self.log_prior[:, :, None])
        self.sibling = .25 + .45 * ibd_one + .30 * ibd_two''')
l=s.index('    def doublet_scores')
r=s.index('def _projection',l)
s=s[:l]+'''    def doublet_scores(self, post):
        first, second = np.triu_indices(post.shape[2], 1)
        post = post.transpose(2, 0, 1).astype(np.float32)
        conditional = np.einsum("lcgh,klh->klcg", self.pair_likelihood, post)
        scores = np.empty((self.n, len(first)), dtype=np.float32)
        for left in range(0, len(first), 64):
            right = min(left + 64, len(first))
            a, b = first[left:right], second[left:right]
            predict = np.einsum("plcg,plg->plc", conditional[b], post[a])
            np.log(predict, out=predict)
            logs = np.ascontiguousarray(predict.reshape(len(a), -1).T)
            scores[:, left:right] = self.features @ logs
        return scores


'''+s[r:]
s=s.replace('        mixture = np.column_stack(initial)\n        membership','''        mixture = np.column_stack(initial)
        independent = mixture.shape[1]
        mixture = np.column_stack((mixture, mixture))
        membership''')
s=s.replace('            predict = np.einsum("lgk,lgc->lck", post, relative)','''            linked = post[:, :, 2 * independent:].reshape(assay.loci, 3, -1, 2)
            first, second = linked[..., 0].copy(), linked[..., 1].copy()
            linked[..., 0] = first * np.einsum("lgh,lhk->lgk", assay.sibling, second)
            linked[..., 1] = second * np.einsum("lgh,lhk->lgk", assay.sibling, first)
            linked /= linked.sum(1, keepdims=True)
            predict = np.einsum("lgk,lgc->lck", post, relative)''')
open(p,'w').write(s)
PY
