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
        size = max(p.capacity, len(ids) - max(1, int(.16*(len(ids)-p.capacity))))
        take = rank.topk(size).indices.sort().values
        ids = ids[take]
        bias = bias[...,take]
        bias = fit(ids, bias-bias.mean(-1,keepdim=True), 7 if size>p.capacity else 230)
    return ids, bias
