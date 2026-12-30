def _posterior_design(q, attr, p):
    def route(x):
        x = x - p @ x
        return .1 + .8 * expit(2*x/max(np.sqrt(p @ (x*x)), 1e-5))

    a = route(q[:, MALIGNANT_IDX].sum(1))
    b = route(attr[:, :6].sum(1) - attr[:, 6:].sum(1))
    likelihood = np.stack([np.ones_like(p), a, 1-a, a*b, a*(1-b), (1-a)*b, (1-a)*(1-b)])
    ratio = likelihood / (likelihood @ p)[:, None]
    # The affine hull is determined by four terminal probabilities.
    U, s, _ = np.linalg.svd((likelihood[3:] - (likelihood[3:] @ p)[:,None]).T,
                            full_matrices=False)
    constraints = np.column_stack((np.ones(len(p)), U[:,s>1e-10]*np.sqrt(len(p))))
    nodes = [build_audit_blocks(q, attr, p*r) for r in ratio]
    # For a fixed routing distribution, raw moment residuals are linear.
    parts = [np.stack([node["B_lin"][j] for node in nodes])*ratio[:,:,None]
             for j in range(5)]
    means = np.stack([np.column_stack([d[key] for key in ("Qs","Rs","Ss","Cs","rs")])
                      for d in nodes])*ratio[:,:,None]
    return constraints, parts, means


def _exchange(G, A, idx, cap, steps):
    """Schur complement prediction of a removal and insertion with conserved totals."""
    k = len(idx)
    m = A.shape[1]
    K = np.zeros((k+m,k+m))
    for _ in range(steps):
        K[:k,:k] = G[np.ix_(idx,idx)]
        K[:k,k:] = A[idx]
        K[k:,:k] = A[idx].T
        inv = np.linalg.inv(K)
        w = inv[:k,k]
        D = np.vstack([G[idx], A.T])
        V = inv @ D
        curv = np.maximum(1e-12, G.diagonal() - (D*V).sum(0))
        piv = np.maximum(inv.diagonal()[:k,None], 1e-12)
        base = w[:,None] / piv
        slope = V[k] - base*V[:k]
        quad = curv + V[:k]**2/piv
        alpha = np.clip(-slope/quad, .005, cap)
        diff = base*w[:,None] + alpha*(2*slope+alpha*quad)
        diff[:,idx] = np.inf
        # Rerank candidates with penalties for out-of-box compensating masses.
        top = np.argpartition(diff.ravel(), 64)[:64]
        i, j = np.unravel_index(top, diff.shape)
        x = alpha[i,j]
        updated = w[:,None] - V[:k,j]*x - inv[:k,i]*((w[i]-V[i,j]*x)/piv[i,0])
        def pen(y):
            return 6*np.sum((y-np.clip(y,0,cap))**2, axis=0)
        costs = diff[i,j] + pen(updated)
        best = costs.argmin()
        if costs[best] >= pen(w)-1e-10:
            break
        idx[i[best]] = j[best]
    return idx


def _polish(A, parts, means, idx, G, cap):
    """Exact minimax over posterior nodes and channels via smooth epigraph constraints."""
    k = len(idx)
    C = A[idx].T
    H = G[np.ix_(idx,idx)]
    w = np.full(k, 1/k)
    rhs = np.eye(len(C))[0]
    eq = dict(type="eq",fun=lambda x:C@x-rhs,jac=lambda x:C)
    fit = minimize(lambda x:(x@H@x,2*H@x), w, jac=True, bounds=[(0,cap)]*k,
                   constraints=eq, method="SLSQP", options={"ftol":1e-10,"maxiter":50})
    if np.max(abs(C@fit.x-rhs)) > 2e-11:
        return None
    linear = np.concatenate([z[:,idx] for z in parts],axis=2)
    # Each residual is linear or linear minus a product of two posterior means.
    first = []
    second = []
    scale = []
    for offset,d in ((0,6),(6,5),(11,6),(17,8)):
        block = [-1]*d+list(range(offset,offset+d))
        first.extend(block)
        second.extend(block)
        scale.extend([1/np.sqrt(2*d)]*(2*d))
    first.extend(np.repeat(np.arange(11,17),8))
    second.extend(np.tile(np.arange(17,25),6))
    first.extend([25]*14)
    second.extend(range(11,25))
    scale.extend([1/np.sqrt(62)]*62)
    M = np.pad(means[:,idx], ((0,0),(0,0),(0,1)))
    L = M[:,:,first].copy()
    R = M[:,:,second]*np.array(scale)
    splits = [0,12,22,34,50]
    importance = np.array([1., 1.02, 1., 1., 1.65])
    def errors(w, grad=False):
        l = np.einsum("nkd,k->nd",L,w)
        r = np.einsum("nkd,k->nd",R,w)
        residual = np.einsum("nkd,k->nd",linear,w) - l*r
        e = np.add.reduceat(residual**2,splits,axis=1)
        if not grad:
            return e*importance
        J = linear - L*r[:,None] - R*l[:,None]
        return 2*importance[None,:,None]*np.add.reduceat(J*residual[:,None],splits,axis=2).transpose(0,2,1)
    initial = errors(fit.x).max()
    CC = np.pad(C,((0,0),(0,1)))
    result = minimize(lambda x:x[-1], np.r_[fit.x,initial],
        method='SLSQP', jac=lambda x:np.eye(1,k+1,k)[0],
        constraints=[dict(type="eq",fun=lambda x:CC@x-rhs, jac=lambda x:CC),
                     dict(type="ineq",fun=lambda x:x[-1]-errors(x[:-1]).ravel(),
                          jac=lambda x:np.column_stack((-errors(x[:-1],True).reshape(-1,k),np.ones(35))))],
        bounds=[(0,cap)]*k+[(0,None)],options={"ftol":2e-10,"maxiter":45})
    best = fit.x
    candidate = result.x[:-1]
    if np.max(abs(C@candidate-rhs)) < 2e-11 and errors(candidate).max() < initial:
        best = candidate
    return errors(best).max(), best


def reduce_panel(probability, attribution, mass, k, max_weight):
    n = len(mass)
    if k < 12 or n <= k:
        v = np.zeros(n)
        v[np.argsort(-mass)[:k]] = 1/min(n,k)
        return v
    A, parts, means = _posterior_design(probability, attribution, mass)
    blocks = np.array([z @ z.transpose(0,2,1) for z in parts])
    Gs = blocks[:,3:].mean(1)
    rng = np.random.default_rng(194)
    base = np.array([1.,1.,1.,1.,4.])
    keep = []
    best = None
    for start in range(36):
        weights = base * rng.uniform(.65,1.4,5)
        G = np.einsum('i,ijk->jk',weights,Gs)
        G.flat[::n+1] += 1e-9
        if start < 16:
            idx = rng.choice(n,k,replace=False)
        else:
            idx = keep[start % 4][1].copy()
            rng.shuffle(idx)
            idx[:4] = rng.choice(np.setdiff1d(np.arange(n),idx),4,replace=False)
            rng.shuffle(idx)
        idx = _exchange(G,A,idx,max_weight,35)
        # Score the feasible quadratic approximation on each terminal branch.
        C = A[idx]
        mat = np.block([[G[np.ix_(idx,idx)], C],[C.T,np.zeros((C.shape[1],C.shape[1]))]])
        w = np.linalg.inv(mat)[:k,k]
        errs = np.einsum("i,abij,j->ab",w,blocks[:,:,idx][:,:,:,idx],w)
        score = (errs*np.array([1,1.02,1,1,1.65])[:,None]).max() + 4*np.sum((w-np.clip(w,0,max_weight))**2)
        keep.append((score,idx.copy()))
        keep.sort(key=lambda x:x[0])
    G = np.einsum('i,ijk->jk',base,Gs)
    for score,idx in keep:
        result = _polish(A,parts,means,idx,G,max_weight)
        if result is not None and (best is None or result[0] < best[0]):
            best = result[0], idx, result[1]
        if best is not None and score >= keep[10][0]:
            break
    v = np.zeros(n)
    v[best[1]] = best[2]
    return v
