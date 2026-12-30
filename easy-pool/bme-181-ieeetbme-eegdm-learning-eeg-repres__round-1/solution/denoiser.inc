    def condition(self, spec, code, x, t):
        q = self.alphas_cumprod[t]
        F = spec['B'].reshape(160,12)
        J, h, transform = _information(spec, code, x, q, F)
        blocks = _episodes(spec, J, h, transform)
        mu, S, L, H = _combine(spec, blocks, len(x))
        eps = (x - np.sqrt(q)*(mu @ F.T).reshape(x.shape))/np.sqrt(1-q)
        return eps, (S,L,H)


def _T(a):
    return a.swapaxes(-2,-1)


def _information(spec, code, x, q, F):
    from model import designs
    gram = np.zeros((len(x),4,16,16))
    for rows, _, X, _ in designs(spec):
        gram[rows] = _T(X) @ X
    # One state per (neural, contact, polarity). Physical source scaling
    # is separate from the sign applied by the acquisition relay.
    a,b,e = np.indices((4,4,2)).reshape(3,-1)
    T = np.tile(np.eye(16),(32,1,1))
    T[:,:12,:12] = np.linalg.cholesky(spec["prior"])[a]
    U = T.copy()
    U[:,:12] *= (1-2*e)[:,None,None]
    J = _T(U) @ gram[:,b] @ U
    h = _T(U) @ code[:,:64].reshape(len(x),4,16,1)[:,b]
    J += (q/(1-q))*(_T(T[:,:12]) @ T[:,:12])
    obs = x.reshape(len(x),-1) @ F * (np.sqrt(q)/(1-q))
    h += _T(T[:,:12]) @ obs[:,None,:,None]
    return J, h, T[:,:12]


def _episodes(spec, J, h, T):
    # For each possible start in parallel, extend a Gaussian filter by
    # a patch. Smooth back to its start for each possible stopping time.
    p = len(J)
    I = np.eye(16)
    pred = I
    eta = 0.
    offset = 0.
    blocks, links = [], []
    for k in range(min(p,5)):
        n = p-k
        post = pred + J[k:]
        V = np.linalg.inv(post)
        v = eta + h[k:]
        m = V @ v
        logp = offset + 0.5*((_T(v) @ m)[...,0,0] - np.linalg.slogdet(post)[1])
        means = [m]
        covs = [V]
        lags = []
        for old, gain, var in reversed(links):
            lags.append(gain[:n] @ covs[-1])
            covs.append(var[:n] + lags[-1] @ _T(gain[:n]))
            means.append(old[:n] + gain[:n] @ means[-1])
        blocks.append((logp, [(T @ z)[...,0] for z in means[::-1]],
                       [T @ z @ _T(T) for z in covs[::-1]],
                       [T @ z @ _T(T) for z in lags[::-1]]))
        if k+1 == min(p,5):
            break
        A = spec['drift'][:,:,k].reshape(16,16,16).repeat(2,axis=0)
        cross = V[:-1] @ _T(A)
        P = I + A @ (cross-_T(A))
        pred = np.linalg.inv(P)
        f = A @ m[:-1]
        eta = pred @ f
        offset = logp[:-1] + .5*(np.linalg.slogdet(pred)[1] - (_T(f) @ eta)[...,0,0])
        gain = cross @ pred
        links.append((m[:-1]-gain@f, gain, V[:-1]-gain@_T(cross)))
    return blocks


def _chain(spec):
    # Edges skip to the next reset. Length indices are zero based.
    a,b,e,i,j = np.indices((4,4,2,5,5)).reshape(5,-1)
    k = np.minimum(i,j)
    dur = spec['duration']
    def clock(s,x,y,r):
        change = spec['jump'][s,x,y,:,None]*dur[s,:,y,:]
        keep = np.zeros_like(change)
        keep[np.arange(len(x)),x,r-1] = 1
        return np.where((r==0)[:,None,None],change,keep)
    A = clock(0,a,b,i-k)
    B = clock(1,b,a,j-k)
    flip = np.where((j==k)[:,None],spec['flip'][a,b],0.)
    pol = np.where(e[:,None,None]==np.arange(2),1-flip[:,:,None],flip[:,:,None])
    tr = A[:,:,None,None,:,None]*B[:,None,:,None,None,:]*pol[:,None,:,:,None,None]
    tr = tr.reshape(len(k),-1)
    old,new = np.nonzero(tr)
    init = spec['start'][a,b]*dur[0,a,b,i]*dur[1,b,a,j]*spec['relay'][a,b,e]
    loginit = np.log(init,where=init>0,out=np.full_like(init,-np.inf))
    return k,i,j,np.arange(len(k))//25,loginit,old,new,np.log(tr[old,new])


def _combine(spec, blocks, p):
    from scipy.special import logsumexp
    k,i,j,g,init,old,new,logtr = _chain(spec)
    ns = len(k)
    table = np.zeros((p,5,32))
    first = np.zeros((p,5,32,12))
    for l,(z,M,_,_) in enumerate(blocks):
        table[:p-l,l] = z
        first[:p-l,l] = M[0]
    # A clipped terminal episode has exactly the evidence of its prefix.
    ll = np.minimum(k, np.arange(p-1,-1,-1)[:,None])
    value = table[np.arange(p)[:,None],ll,g]
    # Backward values and conditional transition distributions at each cut.
    edges = [None]*p
    for r in range(p-1,0,-1):
        w = logtr + value[r,new]
        mx = np.full(ns,-np.inf)
        np.maximum.at(mx,old,w)
        w = np.exp(w-mx[old])
        den = np.bincount(old,weights=w,minlength=ns)
        edges[r] = w/den[old]
        row = r-1-k
        valid = row>=0
        value[row[valid],valid] += (mx+np.log(den))[valid]
    w0 = init+value[0]
    mass = np.zeros_like(value)
    mass[0] = np.exp(w0-logsumexp(w0))
    H = np.zeros((p,5,5))
    weights = np.zeros((p,5,32))
    cross = np.zeros((p-1,12,12))
    from scipy.sparse import csr_matrix
    for r in range(p):
        if r:
            # Joint, unnormalized mass of previous and next episode states.
            at = r-1-k
            prev = np.where(at>=0,mass[at.clip(0),np.arange(ns)],0.)
            pair = csr_matrix((prev[old]*edges[r], (old,new)),shape=(ns,ns))
            mass[r] = np.asarray(pair.sum(axis=0)).ravel()
            end = np.zeros((5,32,12))
            for l in range(min(5,r)):
                end[l] = blocks[l][1][-1][r-1-l]
            cross[r-1] = end[k,g].T @ (pair @ first[r,ll[r],g])
        np.add.at(weights[r],(ll[r],g),mass[r])
        for u in range(min(5,p-r)):
            idx = k>=u
            np.add.at(H[r+u],(i[idx]-u,j[idx]-u),mass[r,idx])
    mean = np.zeros((p,12))
    second = np.zeros((p,12,12))
    for l,(_,M,S,L) in enumerate(blocks):
        w = weights[:p-l,l]
        for u,mu in enumerate(M):
            sl = slice(u,p-l+u)
            mean[sl] += np.einsum('ng,ngd->nd',w,mu)
            second[sl] += np.einsum('ng,ngij->nij',w,S[u]+mu[...,None]*mu[...,None,:])
            if u<l:
                cross[sl] += np.einsum('ng,ngij->nij',w,L[u]+mu[...,None]*M[u+1][...,None,:])
    S = second-mean[...,None]*mean[:,None,:]
    L = cross-mean[:-1,:,None]*mean[1:,None,:]
    return mean,S,L,H
