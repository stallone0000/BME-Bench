    def condition(self, spec, code, x, t):
        q = self.alphas_cumprod[t]
        F = spec['B'].reshape(160,12)
        blocks = _episodes(spec, code, x, q, F)
        mu, S, L, H = _combine(spec, blocks, len(x))
        eps = (x - np.sqrt(q)*(mu @ F.T).reshape(x.shape))/np.sqrt(1-q)
        return eps, (S,L,H)


def _T(a):
    return a.swapaxes(-2,-1)


def _quadrants(mean, V):
    """Mass and first two mean derivatives for the four comparator outcomes."""
    from scipy.special import ndtr
    # Integrate the bivariate normal correlation derivative in angle coordinates.
    sd = np.sqrt(V.diagonal(axis1=-2,axis2=-1))
    x,y = np.moveaxis(mean/sd,-1,0)
    r = V[...,0,1]/sd.prod(-1)
    den = np.sqrt(1-r*r)
    z,w = np.polynomial.legendre.leggauss(24)
    half = np.arcsin(r)*.5
    ang = half[...,None]*(1+z)
    t = (x[...,None]-np.sin(ang)*y[...,None])/np.cos(ang)
    corr = half/(2*np.pi)*(np.exp(-.5*(t*t+y[...,None]**2))@w)
    px,py=ndtr(x),ndtr(y)
    joint = px*py+corr
    mass = np.stack([1-px-py+joint,py-joint,px-joint,joint],-1)
    def pdf(u):
        return np.exp(-.5*u*u)/np.sqrt(2*np.pi)
    dx = pdf(x)*ndtr((y-r*x)/den)
    dy = pdf(y)*ndtr((x-r*y)/den)
    xy = pdf(x)*pdf((y-r*x)/den)/den
    def split(both,one,two):
        return np.stack([both-one-two,two-both,one-both,both],-1)
    grad = np.stack([split(dx,pdf(x),0.),split(dy,0.,pdf(y))],-1)
    hess = np.stack([split(-x*dx-r*xy,-x*pdf(x),0.),split(xy,0.,0.),
                     split(xy,0.,0.),split(-y*dy-r*xy,0.,-y*pdf(y))],-1)
    hess = hess.reshape(mass.shape+(2,2))
    # A digital read error replaces both bits together.
    mass = .98*mass+.005
    grad = .98*grad/sd[...,None,:]
    hess = .98*hess/(sd[...,None,:,None]*sd[...,None,None,:])
    return mass, grad/mass[...,None], hess/mass[...,None,None]


def _episodes(spec, code, x, q, F):
    from model import designs
    p = len(x)
    a,b,e,d = np.indices((4,4,2,2)).reshape(4,-1)
    bank = 4*d+b
    gram = np.zeros((p,3,8,16,16))
    for rows,v,X,_ in designs(spec):
        gram[rows,v] = _T(X) @ X
    linear = code[:,:384].reshape(p,3,8,16,1)
    T = np.tile(np.eye(16),(64,1,1))
    T[:,:12,:12] = np.linalg.cholesky(spec['prior'])[a]
    T = T[:,:12]
    target = q/(1-q)*(_T(T)@T)
    obs = x.reshape(p,-1) @ F * (np.sqrt(q)/(1-q))
    drive = _T(T) @ obs[:,None,:,None]
    I = np.eye(16)
    pred, eta, offset = I, 0., 0.
    blocks, links, sensors = [], [], []
    for k in range(min(p,5)):
        n = p-k
        J = pred + target
        v = eta + drive[k:]
        for view in range(3):
            U = np.tile(I,(64,1,1))
            gain = (1-2*e)*spec['settle'][d,b,k,view]
            U[:,:12] = gain[:,None,None]*T
            J = J + _T(U) @ gram[k:,view][:,bank] @ U
            v += _T(U) @ linear[k:,view][:,bank]
        V = np.linalg.inv(J)
        m = V @ v
        logp = offset + 0.5*((_T(v) @ m)[...,0,0] - np.linalg.slogdet(J)[1])

        # Recover smoothed state blocks and covariance with the integrated probes.
        means = [m]
        covs = [V]
        lags = []
        sensors.append(spec['monitor'][a,b,k])
        C = [V @ _T(sensors[k])]
        for i in range(k-1,-1,-1):
            old, gain, var = (u[:n] for u in links[i])
            lags.append(gain @ covs[-1])
            covs.append(var + lags[-1] @ _T(gain))
            means.append(old + gain @ means[-1])
            C.append(covs[-1] @ _T(sensors[i]))
        means.reverse()
        covs.reverse()
        lags.reverse()
        C.reverse()
        for j in range(1,k+1):
            z = covs[j]
            for i in range(j-1,-1,-1):
                z = links[i][1][:n] @ z
                C[i] += z @ _T(sensors[j])
                C[j] += _T(z) @ _T(sensors[i])
        W = np.stack(sensors,axis=1)/np.sqrt(k+1)
        M = np.stack(means,axis=2)
        R = np.stack(C,axis=2)/np.sqrt(k+1)
        center = (W @ M).sum(2)[...,0]-spec['threshold'][a,b]
        noise = (W @ R).sum(2)+spec['jitter'][a,b]
        prob, g, H = _quadrants(center,noise)
        source = (T[:,None] @ M)[...,0]
        D = T[:,None] @ R
        second = T[:,None] @ np.stack(covs,axis=2) @ _T(T[:,None])
        lag = T[:,None] @ np.stack(lags,axis=2) @ _T(T[:,None]) if k else None
        blocks.append((logp,source,second,lag,D,prob,g,H))
        if k+1==min(5,p):
            break
        A = spec['drift'][a,b,k]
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
    # Collapse expiring countdown pairs after applying the comparator bits.
    a,b,e,d,i,j = np.indices((4,4,2,2,5,5)).reshape(6,-1)
    g = np.arange(len(i))//25
    k = np.minimum(i,j)
    dur = spec['duration']
    init = spec['start'][a,b]*dur[0,a,b,i]*dur[1,b,a,j]*spec['relay'][a,b,e]*(d==0)
    init = np.log(init,where=init>0,out=np.full_like(init,-np.inf))
    bits = np.arange(4)
    post = ((g[:,None]//4*4 + (e[:,None]^(bits//2))*2 +
             (d[:,None]|(bits%2)))*9 + (i-j+4)[:,None])
    def clock(s,x,y,r):
        change = spec['jump'][s,x,y,:,None]*dur[s,:,y,:]
        keep = np.zeros_like(change)
        keep[np.arange(len(x)),x,r-1] = 1
        return np.where((r==0)[:,None,None],change,keep)
    a,b,e,d,r = np.indices((4,4,2,2,9)).reshape(5,-1)
    A = clock(0,a,b,np.maximum(r-4,0))
    B = clock(1,b,a,np.maximum(4-r,0))
    flip = np.where((r>=4)[:,None],spec['flip'][a,b],0.)
    pol = np.where(e[:,None,None]==np.arange(2),1-flip[:,:,None],flip[:,:,None])
    choices = (A[:,:,None,None,:,None]*B[:,None,:,None,None,:]*pol[:,None,:,:,None,None])
    old,new = np.nonzero(choices.reshape(len(r),-1))
    new_id = (new//25*2+d[old])*25+new%25
    return k,i,j,g,init,post,old,new_id,np.log(choices.reshape(len(r),-1)[old,new])


def _combine(spec, blocks, p):
    from scipy.special import logsumexp, softmax
    from scipy.sparse import csr_matrix
    k,i,j,g,init,post,old,new,logtr = _chain(spec)
    ns = len(k)
    ne = 64*9
    table = np.empty((p,5,64,4))
    first = np.empty((p,5,64,4,12))
    last = np.empty_like(first)
    for l,(z,M,_,_,D,prob,grad,_) in enumerate(blocks):
        table[:p-l,l] = z[...,None]+np.log(prob)
        first[:p-l,l] = M[:,:,0,None] + grad @ _T(D[:,:,0])
        last[:p-l,l] = M[:,:,-1,None] + grad @ _T(D[:,:,-1])
    # Integrate suffix likelihoods, retaining the conditional boundary kernels.
    ll = np.minimum(k, np.arange(p-1,-1,-1)[:,None])
    edges = [None]*p
    bit = [None]*p
    suffix = np.zeros((p+1,ne))
    for r in reversed(range(p)):
        score = table[r,ll[r],g] + suffix[r+1+ll[r,:,None],post]
        bit[r] = softmax(score,axis=1)
        value = logsumexp(score,axis=1)
        if r:
            w = logtr + value[new]
            mx = np.full(ne,-np.inf)
            np.maximum.at(mx,old,w)
            w = np.exp(w-mx[old])
            den = np.bincount(old,weights=w,minlength=ne)
            edges[r] = csr_matrix((w/den[old],(old,new)),shape=(ne,ns))
            suffix[r] = mx+np.log(den)
    initial = softmax(init+value)
    H = np.zeros((p,5,5))
    weights = np.zeros((p,5,64,4))
    cross = np.zeros((p-1,12,12))
    inflow = np.zeros((p+1,ne))
    end = np.zeros((p+1,ne,12))
    for r in range(p):
        if r:
            mass = edges[r].T @ inflow[r]
            start = np.einsum('nb,nbd->nd',bit[r],first[r,ll[r],g])
            cross[r-1] = end[r].T @ (edges[r] @ start)
        else:
            mass = initial
        joint = mass[:,None]*bit[r]
        cut = r+1+ll[r,:,None]
        np.add.at(inflow,(cut,post),joint)
        np.add.at(end,(cut,post),joint[...,None]*last[r,ll[r],g])
        np.add.at(weights[r],(ll[r],g),joint)
        for u in range(min(5,p-r)):
            idx = k>=u
            np.add.at(H[r+u],(i[idx]-u,j[idx]-u),mass[idx])
    mean = np.zeros((p,12))
    second = np.zeros((p,12,12))
    for l,(_,M,S,L,D,_,grad,hess) in enumerate(blocks):
        w = weights[:p-l,l]
        norm = w.sum(-1)[...,None,None,None]
        grad = np.einsum('ngb,ngbi->ngi',w,grad)
        hess = np.einsum('ngb,ngbij->ngij',w,hess)
        change = D @ grad[:,:,None,:,None]
        m = M[...,None]
        def raw(cov,u,v):
            return (norm*(cov + m[:,:,u] @ _T(m[:,:,v]))
                    + change[:,:,u] @ _T(m[:,:,v]) + m[:,:,u] @ _T(change[:,:,v])
                    + D[:,:,u] @ hess[:,:,None] @ _T(D[:,:,v])).sum(1)
        mu = (norm*m + change).sum(1)[...,0]
        sec = raw(S,slice(None),slice(None))
        if l:
            lag = raw(L,slice(None,-1),slice(1,None))
        for u in range(l+1):
            sl = slice(u,p-l+u)
            mean[sl] += mu[:,u]
            second[sl] += sec[:,u]
            if u<l:
                cross[sl] += lag[:,u]
    S = second-mean[...,None]*mean[:,None,:]
    L = cross-mean[:-1,:,None]*mean[1:,None,:]
    return mean,S,L,H
