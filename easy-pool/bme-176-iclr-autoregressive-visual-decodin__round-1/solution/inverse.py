"""Joint target and foil inference with a bounded list of association histories."""
import numpy as np
from scipy.special import softmax

PAIR = np.argwhere(~np.eye(6, dtype=bool))


def terms(p, r):
    # Unit-covariance reference prior for the six drives and the nuisance.
    keep = p['live'][r]
    samples = p['eeg'].shape[-1]
    slots = len(p['initial'])
    d, c, width = p['h'].shape
    count = slots*d
    stim = np.zeros((slots, d+1, c, samples))
    for j in range(slots):
        t = 40 + j*p['isi']
        stim[j,:d,:,t:t+width] = p['h']
        stim[j,d,:,t:t+width] = p['attention']
    stim *= p['gain'][r,:,None]
    for j in range(slots):
        for k in range(j+1,slots):
            stim[j,:d] -= p['depth']*p['decay']**(k-j-1)*stim[k,:d]
        stim[j,:d] *= p['polarity'][r,j]
    chol = np.linalg.cholesky(p['cov'][keep][:,keep])

    def white(a):
        x = np.linalg.inv(chol) @ a[:,keep].astype(float)
        x[...,1:] -= p['rho']*x[...,:-1]
        x[...,0] *= np.sqrt(1-p['rho']**2)
        return x.reshape(len(a),-1)

    X = white(np.concatenate((stim[:,:d].reshape(count,c,samples), p['nuisance'][r])))
    cue = white(stim[:,d])
    obs = white(p['eeg'][r])
    post = np.linalg.inv(np.eye(len(X)) + X @ X.T)
    proj = X.T @ post[:,:count]
    # The attention component moves the reference density as well as the mean.
    filtered = cue - ((cue @ X.T) @ post) @ X
    evidence = obs @ filtered.T - .5*(filtered*cue).sum(1)
    a, b = PAIR.T
    ix = (PAIR[:,:,None]*d + np.arange(d)).reshape(len(PAIR),2*d)
    mu = (obs @ proj)[:,ix] - (cue @ proj)[a[:,None],ix]
    cov = post[ix[:,:,None],ix[:,None,:]]
    s2 = p['scatter']**2
    mu *= np.sqrt(1-s2)
    eye = np.eye(2*d)
    precision = np.linalg.inv((1-s2)*cov+s2*eye)
    h = np.einsum('nsi,sij->nsj',mu,precision)
    norm = evidence[:,a] + .5*(np.linalg.slogdet(precision)[1] - (mu*h).sum(-1))
    return precision-eye, h, norm, evidence[:,a]


def interaction(left, right):
    # Exact two-run log evidence net of single-run factors.
    q,h,c,u = left
    v,g,f,w = right
    n,s,d = h.shape
    P = (q[:,None]+v+np.eye(d)).reshape(-1,d,d)
    det = np.linalg.slogdet(P)[1]
    inv = np.linalg.inv(P)
    out = np.empty((n,s,s))
    for a in range(0,n,64):
        z = slice(a,a+64)
        x = (h[z,:,None]+g[z,None]).reshape(-1,s*s,d).transpose(1,0,2).copy()
        value = np.einsum('bni,bni->nb',x @ inv,x)
        out[z] = (.5*(value-det)).reshape(-1,s,s)
    return out + (c-u)[:,:,None] + (f-w)[:,None]


def candidates(p, factors, width=128):
    # Rank extensions using all pairwise Bayes factors, tempering repeated
    # evidence. Keep full paths for the final correlated Gaussian calculation.
    n,s = factors[0][-1].shape
    rows = np.arange(n)[:,None]
    paths = np.broadcast_to(np.arange(s)[None,:,None],(n,s,1))
    with np.errstate(divide='ignore'):
        base = np.log(p['initial'][PAIR[:,0]]/5) + factors[0][-1]
        logtr = np.log(p['pair_transition'])
    links = np.zeros_like(base)
    for t in range(1,len(factors)):
        unary = base[...,None] + logtr[t-1,paths[:,:,-1]] + factors[t][-1][:,None]
        cross = links[...,None] + interaction(factors[0],factors[t])[rows,paths[:,:,0]]
        for j in range(1,t):
            cross += interaction(factors[j],factors[t])[rows,paths[:,:,j]]
        key = (unary + (2/(t+1))*cross).reshape(n,-1)
        choice = np.argpartition(key,-width,axis=1)[:,-width:]
        src,dst = divmod(choice,s)
        paths = np.concatenate((paths[rows,src],dst[...,None]),axis=2)
        base = unary[rows,src,dst]
        links = cross[rows,src,dst]
    return paths,base


def integrate(factors, paths, base):
    # Evaluate full joint likelihoods for the retained histories. Each
    # 16-dimensional solve includes target/foil cross-covariances.
    n,k,r = paths.shape
    dim = factors[0][0].shape[-1]
    mean = np.empty((n,k,dim))
    ll = base.copy()
    for a in range(0,n,32):
        z = slice(a,a+32)
        rows = np.arange(a,min(a+32,n))[:,None]
        prec = np.broadcast_to(np.eye(dim),(*paths[z].shape[:2],dim,dim)).copy()
        h = np.zeros_like(mean[z])
        for j,(q,g,c,u) in enumerate(factors):
            state = paths[z,:,j]
            prec += q[state]
            h += g[rows,state]
            ll[z] += (c-u)[rows,state]
        L = np.linalg.cholesky(prec)
        sol = np.linalg.solve(prec,h[...,None])[...,0]
        ll[z] += .5*(h*sol).sum(-1)-np.log(L.diagonal(axis1=-2,axis2=-1)).sum(-1)
        mean[z] = sol
    return ll,mean[...,:dim//2]


def infer(p):
    r = p['seen']
    n = p['eeg'].shape[1]
    factors = [terms(p,j) for j in range(r)]
    paths,base = candidates(p,factors)
    ll,mean = integrate(factors,paths,base)
    mass = softmax(ll,axis=1)
    indicator = np.eye(6)[PAIR[paths,0]]
    P = np.einsum('nk,nkrj->nrj',mass,indicator)
    M = np.einsum('nk,nkj,nkd->njd',mass,indicator[:,:,0],mean)
    M /= np.maximum(P[:,0,:,None],1.e-50)
    # Small tail reserve for associations outside the list.
    P = .98*P + .02/6
    for i in range(r,6):
        P = np.concatenate((P,(P[:,-1] @ p['transition'][i-1])[:,None]),axis=1)
    return P,M.clip(-12,12)
