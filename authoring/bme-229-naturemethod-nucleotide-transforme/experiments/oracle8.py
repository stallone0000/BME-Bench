def compile_cache(p):
    att, f, x, energy, fit = problem(p)
    n = len(f)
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
    for exponent in (.85,):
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
        bias = refine(ids, initial-initial.mean(-1,keepdim=True), energy)
        val = energy(ids,bias).item()
        if best is None or val < best[0]:
            best = val, ids, bias
    return best[1:]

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
