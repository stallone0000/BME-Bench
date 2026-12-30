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
    # Full inverse Hessian carried through continuation
    import scipy.optimize as so
    import numpy as np
    H = np.eye(bias.numel())
    w = bias.numpy().flatten()
    for penalty,steps in [(0.001,38),(.05,34),(1,65)]:
        def fun(w):
            v = torch.from_numpy(w).requires_grad_()
            loss = energy(ids,v.reshape_as(bias).clamp(-5,5),penalty)
            loss.backward()
            return loss.item(),v.grad.numpy()
        result = so.minimize(fun, w, method='BFGS', jac=True,
            options=dict(maxiter=steps,hess_inv0=H))
        w = result.x
        H = (result.hess_inv+result.hess_inv.T)*.5
    return torch.from_numpy(w).reshape_as(bias).clamp(-5,5)
