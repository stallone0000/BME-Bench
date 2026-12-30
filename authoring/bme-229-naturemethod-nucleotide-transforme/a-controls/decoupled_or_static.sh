#!/bin/bash
set -eu
cd /workspace
python3 - <<'INSTALL'
from pathlib import Path
p = Path('layers.py')
s = p.read_text()
a = s.index('        # BEGIN COMPILER\n') + len('        # BEGIN COMPILER\n')
b = s.index('        # END COMPILER\n', a)
p.write_text(s[:a] + r"""
        p = panel
        tok, m, h = p.tokens, p.model, p.history
        n, k = tok.size(1), p.capacity
        if k < 30:
            return torch.arange(k), torch.zeros(2,3,k,dtype=torch.double)
        length = torch.where((tok[0] >= 3) & (tok[0] < 4099), 6, 1)
        length[0] = 0
        end = length.cumsum(0)[:, None]
        a, b = torch.tensor(p.intervals).T
        f = ((end > a) & (end - length[:,None] < b)).double()
        dense = m(tok)
        att = torch.stack([dense[f'attention_map_{i}'] for i in (1,2)])
        tracks = att @ f
        z = dense['embeddings']
        mask = tok == 2
        x0 = m.table[tok] + m.pos[:n]
        x1 = norm(dense['embeddings_1'])
        W = m.head._final_fc
        gram = W @ W.T / W.size(1)
        idx = torch.arange(n)
        bank = idx % 5
        cached = torch.zeros_like(mask)
        stale = torch.zeros_like(x0)
        legal = idx != 0
        if h is not None:
            cached[:,h.ids] = tok[:,h.ids] == h.tokens[:,h.ids]
            stale[:,h.ids] = norm(h.rows)
            legal[h.retired] = False
            valid = (~mask[1:]) & (h.tokens[1:] != 2)

        def read(z):
            return norm(F.gelu(z[mask] @ m.head._fc1))
        y = read(z)

        # Fit the value and feature numerators and the denominator together.
        cols = []
        rhs = []
        for i, u in enumerate((norm(x0), x1)):
            sa = m.layers[i].sa_layer
            def features(q):
                v = sa._linear_projection(q, sa.v).transpose(1,2)
                return torch.cat((v, 3.5*f.expand(4,3,-1,-1), torch.ones_like(v[...,:1])), -1)
            target = att[i] @ features(u)
            kv = u if i == 0 else torch.where(cached[...,None], stale, u)
            prob = sa.attention_weights(u, kv)
            basis = (prob.unsqueeze(-1) * features(kv).unsqueeze(2)).permute(1,0,2,4,3).flatten(1,3)
            cols.append(basis.mT @ basis)
            rhs.append((basis.mT @ target.transpose(0,1).reshape(3,-1,1)).squeeze(-1))
        G = torch.cat(cols)
        r = torch.cat(rhs)
        G += torch.diag_embed(.025*G.diagonal(dim1=1,dim2=2))
        diag = G.diagonal(dim1=1,dim2=2)

        def solve(ids):
            M = G[:,ids][:,:,ids]
            inv = torch.linalg.inv(M)
            beta = (inv @ r[:,ids,None]).squeeze(-1)
            residual = r - (G[:,:,ids] @ beta[...,None]).squeeze(-1)
            return beta, residual, inv

        # Two bank-disjoint paths to the masked keys of each view.
        hit = (mask[1:].T[:,:,None] & (bank[:,None,None] == torch.arange(5))).long()
        def deficit(counts):
            return (2 - (counts>0).sum(-1)).relu().sum(-1)
        if h is None:
            ids = torch.tensor([0])
            for j in range(1,k):
                beta, res, _ = solve(ids)
                score = (res.clamp_min(0).square()/diag.pow(.86)).sum(0)
                uncovered = (f[ids].sum(0)==0)
                if uncovered.any():
                    score[(f[:,uncovered].sum(1)==0)] = -torch.inf
                score[torch.bincount(bank[ids],minlength=5)[bank]>=6] = -torch.inf
                if not uncovered.any():
                    remaining = deficit(hit[ids].sum(0)+hit)
                    score[remaining > remaining[score.isfinite()].min()] = -torch.inf
                score[ids] = -torch.inf
                ids = torch.cat([ids,score.argmax().view(1)])
        else:
            ids = h.ids.clone()
        ids = ids.sort().values
        initial = solve(ids)[0].clamp_min(.1).log().reshape(2,3,k)
        return ids, (initial-initial.mean(-1,keepdim=True)).clamp(-5,5)
""" + s[b:])
INSTALL
