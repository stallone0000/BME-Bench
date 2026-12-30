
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

    def fit(ids, initial, steps):
        bias = initial.clone().requires_grad_()
        opt = torch.optim.LBFGS([bias], max_iter=steps, history_size=12,
                               line_search_fn='strong_wolfe', tolerance_change=1e-10)
        def closure():
            opt.zero_grad()
            l = energy(ids, bias.clamp(-5,5))
            l.backward()
            return l
        opt.step(closure)
        return bias.detach().clamp(-5,5)

    return att, f, x0, energy, fit
