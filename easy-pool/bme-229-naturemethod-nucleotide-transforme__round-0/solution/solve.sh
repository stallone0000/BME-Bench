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
                ce = torch.stack([e[0].mean(0), e[1:].mean((0,1))])
                ca = torch.stack([res[:,0].mean((1,2)), res[:,1:].mean((1,2,3))])
                if penalty is None:
                    return torch.cat([ce.flatten(),ca.flatten()])
                return (penalty*((ce/.0004).square().mean()
                              +(ca/.0004).square().mean())
                        + e.square().mean() / .1**2 + d.square().mean() / .08**2
                        + (torch.stack(mass)-tracks).square().mean() / .055**2
                        + (r @ gram * r).sum(1).mean() / .08**2)

            return att, f, x0, energy
        def compile_cache(p):
            att, f, x, energy = problem(p)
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
            ids = torch.tensor([0])
            for k in range(1,p.capacity+1):
                M = G[:,ids][:,:,ids]
                beta = torch.linalg.solve(M + 1e-5*torch.eye(k), rhs[:,ids,None]).squeeze(-1).clamp_min(.02)
                if k < p.capacity:
                    res = rhs - (G[:,:,ids] @ beta[...,None]).squeeze(-1)
                    score = (res.clamp_min(0).square()/diag.pow(.85)).sum(0)
                    score[ids] = -torch.inf
                    ids = torch.cat([ids, score.argmax().reshape(1)])
            ids, order = ids.sort()
            initial = beta[:,order].log().reshape(2,3,-1)
            bias = refine(ids, initial-initial.mean(-1,keepdim=True), energy)
            return ids, conserve(ids,bias,energy)

        def refine(ids, bias, energy):
            def fg(x,pen):
                x = x.detach().requires_grad_()
                val = energy(ids,x.reshape_as(bias).clamp(-5,5), pen)
                return val.item(),torch.autograd.grad(val,x)[0]
            x = bias.flatten()
            h = 1.6*torch.eye(x.numel(),dtype=x.dtype)
            for pen,count in [(.001,38),(.05,44),(2.,60)]:
                val, g = fg(x,pen)
                for _ in range(count):
                    d = -(h@g)
                    a = min(1.,1./d.abs().max().item())
                    slope = float(g@d)
                    for trial in range(16):
                        new, grad = fg(x+a*d,pen)
                        if new < val + .0001*a*slope:
                            break
                        a *= max(.1, min(.5, -.5*slope*a/(new-val-a*slope+1.e-30)))
                    else:
                        break
                    s = a*d
                    y = grad-g
                    x, val, g = x+s, new, grad
                    c = s@y
                    if c>1.e-15:
                        z = h@y
                        b = s/c
                        h += torch.outer(b*(c+z@y)-z,b) - torch.outer(b,z)
            return x.reshape_as(bias).clamp(-5,5)

        def conserve(ids,b,energy):
            # Enforce aggregate conservation with small corrections in the
            # free log weights. Reuse the linearization until it stops helping.
            target = 2.e-7
            def err(x):
                return energy(ids, x, None)
            def rms(x):
                return x.square().mean().sqrt()
            def excess(r):
                return r * (1.-target/rms(r).clamp_min(target))
            for refresh in range(5):
                J = torch.func.jacrev(err)(b).flatten(1)
                J[:,b.abs().flatten() >= 4.99] = 0.
                inv = torch.linalg.pinv(J, rtol=1.e-9)
                for step in range(9):
                    r = err(b)
                    if max(rms(r[:36]),rms(r[36:])) < target*1.001:
                        return b
                    delta = inv @ torch.cat([excess(r[:36]),excess(r[36:])])
                    b = (b-.94*delta.view_as(b)).clamp(-5,5)
            return b

        return compile_cache(panel)
""" + s[b:])
INSTALL
