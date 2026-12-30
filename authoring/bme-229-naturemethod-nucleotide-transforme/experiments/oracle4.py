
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

    def energy(ids, bias):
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
        r = (read(u)-y).reshape(3,-1,18).mean(1)
        return (e.mean(1).square().mean() / .03**2 + d.reshape(3,-1,18).mean(1).square().mean() / .02**2
                + (torch.stack(mass)-tracks).mean(-2).square().mean() / .025**2
                + (r @ gram * r).sum(1).mean() / .04**2)


    def fit(ids, initial, steps):
        import scipy.optimize as so
        def obj(w):
            w = torch.from_numpy(w).requires_grad_()
            val = energy(ids, w.reshape_as(initial).log())
            val.backward()
            return val.item(), w.grad.numpy()
        out = so.minimize(obj, initial.exp().numpy().ravel(), jac=True,
            method="L-BFGS-B", bounds=[(.008,15)]*initial.numel(),
            options=dict(maxiter=steps, maxcor=18, ftol=1.e-11))
        return torch.from_numpy(out.x).reshape_as(initial).log()

    return att, f, x0, energy, fit
def compile_cache(p):
    att, f, x, energy, fit = problem(p)
    n = len(f)
    ids = torch.arange(n)
    bias = att.new_zeros(2,3,n)
    cost = []
    for i, layer in enumerate(p.model.layers):
        m = layer.sa_layer
        v = m._linear_projection(norm(x), m.v).transpose(1,2)
        avg = att[i] @ v
        # Aggregate squared sensitivity of all queries to each retained site.
        a = att[i].square()
        g = (a.sum(2)*v.square().sum(-1) + (a * avg.square().sum(-1,keepdim=True)).sum(2)
             - 2 * ((a.transpose(-1,-2) @ avg)*v).sum(-1))
        cost.append(g.mean(0))
        x = layer(x, None, None)['embeddings']
    cost = torch.stack(cost)
    while len(ids) > p.capacity:
        rank = (cost[:,:,ids] * (2*bias).exp()).sum((0,1))
        rank[0] = torch.inf
        size = max(p.capacity, len(ids) - max(1, int(.28*(len(ids)-p.capacity))))
        take = rank.topk(size).indices.sort().values
        ids = ids[take]
        bias = bias[...,take]
        bias = fit(ids, bias - bias.exp().mean(-1,keepdim=True).log(), 4 if size>p.capacity else 40)
    best = (energy(ids,bias).item(), ids, bias)
    used = set()
    for t in range(10):
        # Compare all candidate insertions via directional derivatives
        ext = bias.new_full((2,3,n), -13.)
        ext[...,ids] = bias
        ext.requires_grad_()
        energy(torch.arange(n),ext).backward()
        grad = ext.grad / ext.detach().exp()
        gain = (grad.clamp_max(0).square()/(cost+1.e-9)**.55).sum((0,1))
        gain[ids] = 0
        gain[list(used)] = 0
        add = gain.topk(4).indices
        used.update(add.tolist())
        sel = torch.cat([ids,add])
        init = torch.cat([bias.exp(), bias.new_full((2,3,len(add)), .16)],-1)
        init = (init/init.mean(-1,keepdim=True)).log()
        b = fit(sel, init, 20)
        rank = (cost[:,:,sel]**.45 * (2*b).exp()).sum((0,1))
        rank[0] = torch.inf
        keep = rank.topk(p.capacity).indices
        newids, order = sel[keep].sort()
        newbias = fit(newids, b[...,keep[order]], 28)
        loss = energy(newids,newbias).item()
        if loss < best[0]:
            best = loss,newids,newbias
            ids,bias = newids,newbias
    return ids,fit(ids,bias,80)
