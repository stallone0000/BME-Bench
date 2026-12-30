python3 - <<'PY'
p='cluster.py'
s=open(p).read().replace('from scipy.special import expit, softmax','from scipy.special import expit, logsumexp, softmax, xlogy')
s=s.replace('        rows = np.flatnonzero((groups == group) & (weighted[:, group] > .17)\n                              & (score[:, group] > 1.))','''        rows = np.flatnonzero((groups == group) & (score[:, group] > 1.))
        if len(rows):
            core = weighted[rows, group] > .08
            rows = rows[core | (score[rows, group] > 4.)]''')
s=s.replace('        confidence = np.clip(weighted[rows, group], .40, 1.)','''        confidence = .55 + .45 * weighted[rows, group]
        pooled_likelihood = (
            (a.T @ confidence)[:, None] * assay.log_p +
            (r.T @ confidence)[:, None] * assay.log_q
        )
        pooled = logsumexp(assay.log_prior + .91 * pooled_likelihood, axis=1).sum()''')
left=s.index('            post = softmax(assay.log_prior',s.index('def _split_proposals'))
right=s.index('            local = local.reshape',left)
s=s[:left]+'''            state = assay.log_prior[:, :, None] + .91 * log_like
            post = softmax(state, axis=1)
            linked = post[:, :, 2 * independent:].reshape(assay.loci, 3, -1, 2)
            first, second = linked[..., 0].copy(), linked[..., 1].copy()
            linked[..., 0] = first * np.einsum("lgh,lhk->lgk", assay.sibling, second)
            linked[..., 1] = second * np.einsum("lgh,lhk->lgk", assay.sibling, first)
            shared = linked[..., 0].sum(1)
            linked /= shared[:, None, :, None]
            predict = np.einsum("lgk,lgc->lck", post, relative)
            local = features @ np.log(predict).reshape(14 * assay.loci, -1).astype(np.float32)
            _remove_self(assay, local, post, effective, .91, rows)
            # Renormalize the linked prediction after removing a cell from
            # both members of the proposed split.
            packed = assay.packed[rows]
            coordinates = (packed - 1) // 14
            likelihood = assay.packed_likelihood[packed]
            linked_weights = effective[:, 2 * independent:].reshape(n, -1, 2)
            linked_profile = post[:, :, 2 * independent:].transpose(0, 2, 1)
            for j in range(independent):
                g = first[coordinates, :, j]
                h = second[coordinates, :, j]
                power = .91 * linked_weights[:, j]
                g_adjusted = g / likelihood**power[:, None, :1]
                h_adjusted = h / likelihood**power[:, None, 1:]
                relation = assay.sibling[coordinates]
                agg_g = g_adjusted * np.einsum("nlgh,nlh->nlg", relation, h_adjusted)
                agg_h = h_adjusted * np.einsum("nlgh,nlg->nlh", relation, g_adjusted)
                # The other likelihood removal was absent from the generic
                # adjustment above. Replace both linked predictive scores.
                first_score = np.log((agg_g * likelihood).sum(2) / agg_g.sum(2)).sum(1)
                second_score = np.log((agg_h * likelihood).sum(2) / agg_h.sum(2)).sum(1)
                local[:, 2 * (independent + j)] = first_score
                local[:, 2 * (independent + j) + 1] = second_score
'''+s[right:]
s=s.replace('''            linked_profile = post[:, :, 2 * independent:].transpose(0, 2, 1)
''','')
left=s.index('        base = np.maximum(score[rows, group]',s.index('def _split_proposals'))
right=s.index('        candidate = ',left)
s=s[:left]+'''        membership_groups = membership.reshape(n, -1, 2)
        log_marginal = logsumexp(state, axis=1).sum(0).reshape(-1, 2).sum(1)
        log_marginal[independent:] += np.log(shared).sum(0)
        mixing = (membership_groups * np.log(proportion)[None]
                  - xlogy(membership_groups, membership_groups)).sum((0, 2))
        size = membership_groups.sum(0).min(1)
        value = log_marginal - pooled + mixing
'''+s[right:]
open(p,'w').write(s)
PY
