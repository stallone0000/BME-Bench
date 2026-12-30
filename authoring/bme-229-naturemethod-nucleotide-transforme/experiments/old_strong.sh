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
        def problem(p):
            model = p.model
            tok = p.tokens
            dense = model(tok)
            n = tok.size(1)
            length = torch.where((tok[0] >= 3) & (tok[0] < 4099), 6, 1)
            length[0] = 0
            end = length.cumsum(0)[:,None]
            a, b = torch.tensor(p.intervals).T
            f = ((end > a) & (end - length[:,None] < b)).double()
            att = torch.stack([dense[f'attention_map_{i}'] for i in (1,2)])
            tracks = att @ f
            z = dense['embeddings']
            mask = tok == 2
            x0 = model.table[tok] + model.pos[:n]
            W = model.head._final_fc
            gram = W @ W.T / W.size(1)

            def read(z):
                return norm(F.gelu(z[mask] @ model.head._fc1))
            y = read(z)

            def energy(ids, bias, penalty=1.):
                x = x0
                mass = []
                for i, layer in enumerate(model.layers):
                    u = norm(x)
                    m = layer.sa_layer
                    q = m._linear_projection(u, m.q).transpose(1, 2)
                    k = m._linear_projection(u[:,ids], m.k).transpose(1, 2)
                    v = m._linear_projection(u[:,ids], m.v).transpose(1, 2)
                    prob = ((q @ k.transpose(-1,-2)) / 6**.5 + bias[i,:,None,:]).softmax(-1)
                    mass.append(prob @ f[ids])
                    x = x + (prob @ v).transpose(1,2).reshape_as(x) @ m.out
                    x = x + layer.mlp(x)
                u = norm(x)
                e = u-z
                d = (e[1:] - e[:1])[~mask[1:]]
                r = read(u)-y
                res = torch.stack(mass)-tracks
                if penalty is None:
                    return torch.cat([e.mean((0,1)),res.mean((1,3)).flatten()])
                return (penalty*((e.mean((0,1))/.0004).square().mean()
                              +(res.mean((1,3))/.0004).square().mean())
                        + e.square().mean() / .122**2 + d.square().mean() / .082**2
                        + (torch.stack(mass)-tracks).square().mean() / .047**2
                        + (r @ gram * r).sum(1).mean() / .074**2)

            return att, f, x0, energy
        def compile_cache(p):
            att, f, x, energy = problem(p)
            def fit(ids, initial, scale, steps):
                b = initial.clone().requires_grad_()
                opt = torch.optim.LBFGS([b], max_iter=steps, history_size=24,
                    line_search_fn='strong_wolfe', tolerance_change=1.e-12)
                def closure():
                    opt.zero_grad()
                    loss = energy(ids, b.clamp(-5,5), scale)
                    loss.backward()
                    return loss
                opt.step(closure)
                return b.detach().clamp(-5,5)

            grams = []
            # Each column encodes key contributions to attention output and
            # feature occupancy. Include a partition target for softmax stability.
            for i, layer in enumerate(p.model.layers):
                m = layer.sa_layer
                v = m._linear_projection(norm(x), m.v).transpose(1,2)
                v = torch.cat((v, 4*f.expand(4,3,-1,-1), torch.ones_like(v[...,:1])), -1)
                cols = (att[i].unsqueeze(-1) * v.unsqueeze(2)).permute(1,0,2,4,3).flatten(1,3)
                grams.append(cols.mT @ cols)
                x = layer(x, None, None)['embeddings']
            G = torch.cat(grams)
            rhs = G.sum(-1)
            diag = G.diagonal(dim1=1,dim2=2)
            best = None
            for exponent in (.5, .8, 1.):
                ids = torch.tensor([0])
                for k in range(1,p.capacity+1):
                    M = G[:,ids][:,:,ids]
                    beta = torch.linalg.solve(M + 1e-5*torch.eye(k), rhs[:,ids,None]).squeeze(-1).clamp_min(.02)
                    if k < p.capacity:
                        res = rhs - (G[:,:,ids] @ beta[...,None]).squeeze(-1)
                        score = (res.clamp_min(0).square()/diag.pow(exponent)).sum(0)
                        score[ids] = -torch.inf
                        ids = torch.cat([ids, score.argmax().reshape(1)])
                ids, order = ids.sort()
                initial = beta[:,order].log().reshape(2,3,-1)
                bias = fit(ids, initial-initial.mean(-1,keepdim=True), .0002, 40)
                val = energy(ids,bias,.0002).item()
                if best is None or val < best[0]:
                    best = val, ids, bias
            _, ids, bias = best
            for scale, steps in [(.01,45), (.5,55), (20.,65), (3000.,90)]:
                bias = fit(ids,bias,scale,steps)
            return ids,bias

        return compile_cache(panel)
""" + s[b:])
INSTALL
