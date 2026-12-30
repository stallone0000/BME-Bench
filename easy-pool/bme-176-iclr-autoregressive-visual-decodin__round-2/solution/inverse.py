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
    U = white(p['pickup'][r])
    W = U - ((U @ X.T) @ post) @ X
    # Reference posterior on common interference before assigning repeats.
    ref_q = W @ U.T
    ref_h = obs @ W.T
    cue_h = cue @ W.T
    idx = (PAIR[:,:,None]*d + np.arange(d)).reshape(len(PAIR),2*d)
    a = PAIR[:,0]
    mu = (obs @ proj)[:,idx] - (cue @ proj)[a[:,None],idx]
    cov = post[idx[:,:,None],idx[:,None,:]]
    s2 = p['scatter']**2
    mu *= np.sqrt(1-s2)
    shift = np.sqrt(1-s2)*(U @ proj)[:,idx].transpose(1,2,0)
    eye = np.eye(2*d)
    prec = np.linalg.inv((1-s2)*cov+s2*eye)
    lin = np.einsum('nsi,sij->nsj',mu,prec)
    norm = evidence[:,a] + .5*(np.linalg.slogdet(prec)[1] - (mu*lin).sum(-1))

    # Canonical factors on (target, foil, common). Conditional on common z,
    # the local repeated code has mean mu - shift @ z in display phase.
    qs,hs,cs = [],[],[]
    for sign in (1.,-1.):
        design = np.concatenate((np.broadcast_to(sign*eye,prec.shape),shift),axis=2)
        q = design.transpose(0,2,1) @ prec @ design
        q[:,:16,:16] -= eye
        g = np.einsum('nsi,sij->nsj',lin,design)
        m = p['mixing'][r]
        res = p['diode'][r]-sign
        invvar = 1/p['sigma']**2
        q[:,16:,16:] += ref_q + invvar*np.outer(m,m)
        g[:,:,16:] += (ref_h + invvar*res[:,None]*m)[:,None] - cue_h[a]
        qs.append(q)
        hs.append(g)
        cs.append(norm - .5*invvar*res[:,None]**2)
    return (np.concatenate(qs),np.concatenate(hs,1),np.concatenate(cs,1),
            ref_q,ref_h,cue_h,evidence,mu,shift,cov)


def proposal(p,factors):
    # Estimate common pickup with the independent-flash reference, then
    # update for the likely location of the attention ERP.
    inv = np.linalg.inv(np.eye(4)+sum(f[3] for f in factors))
    h = sum(f[4] for f in factors)
    center = h @ inv
    for _ in range(2):
        center = (h-sum(softmax(f[6]-center@f[5].T,axis=1)@f[5] for f in factors))@inv
    out = []
    for r,f in enumerate(factors):
        _,_,_,_,_,cue_h,ev,mu,shift,cov = f
        evidence = (ev-center@cue_h.T)[:,PAIR[:,0]]
        level = p['diode'][r] - center @ p['mixing'][r]
        score = np.concatenate([evidence-.5*((level[:,None]-sign)/p['sigma'])**2
                                for sign in (1.,-1.)],1)
        val = mu - np.einsum('nk,sik->nsi',center,shift)
        s2 = p['scatter']**2
        var = (1-s2)*cov+s2*np.eye(16)+shift @ inv @ shift.transpose(0,2,1)
        out.append((val,var,score))
    return out


def interaction(left,right):
    # Rank candidate paths with the two-run Gaussian integrals. Only
    # relative phase matters in this step, so share the two inverses.
    u,a,_ = left
    v,b,_ = right
    n,s,d = u.shape
    A,B = np.linalg.inv(a),np.linalg.inv(b)
    x = np.einsum('nsi,sij->nsj',u,A)
    y = np.einsum('nsi,sij->nsj',v,B)
    prec = (A[:,None]+B-np.eye(d)).reshape(-1,d,d)
    det = np.linalg.slogdet(prec)[1].reshape(s,s)
    inv = np.linalg.inv(prec)
    base = (np.linalg.slogdet(A)[1]-(u*x).sum(-1))[:,:,None]
    base = base + (np.linalg.slogdet(B)[1]-(v*y).sum(-1))[:,None] - det
    # Pack observations in state-major order and keep the working set
    # small enough for the two passes over each sum/difference.
    X,Y = (np.ascontiguousarray(z.transpose(1,0,2)) for z in (x,y))
    both = []
    for sign in (1.,-1.):
        out = np.empty((n,s,s))
        for i in range(0,n,64):
            z = slice(i,i+64)
            t = (X[:,None,z]+sign*Y[None,:,z]).reshape(s*s,-1,d)
            out[z] = np.einsum('bni,bni->nb',t @ inv,t).reshape(-1,s,s)
        both.append(.5*(out+base))
    return both


def schedule(p):
    flip = p['flip']
    a,b = p['pair_transition']*(1-flip),p['pair_transition']*flip
    with np.errstate(divide='ignore'):
        return np.log(np.r_[p['initial'][PAIR[:,0]]/5,np.zeros(30)]), np.log(
            np.concatenate((np.concatenate((a,b),2),np.concatenate((b,a),2)),1))


def candidates(p, factors, width=96):
    n,s = factors[0][-1].shape
    paths = np.broadcast_to(np.arange(s//2)[None,:,None],(n,s//2,1))
    start,logtr = schedule(p)
    prior = np.broadcast_to(start[:30],(n,30))
    unary = prior+factors[0][-1][:,:30]
    links = np.zeros_like(unary)
    for t in range(1,len(factors)):
        tables = []
        for j in range(t):
            same,opp = interaction(factors[j],factors[t])
            tables.append(np.concatenate((same,opp),1))
        new_paths = np.empty((n,width,t+1),dtype=int)
        new_prior,new_unary,new_links = np.empty((3,n,width))
        for i in range(0,n,64):
            z = slice(i,i+64)
            row = np.arange(len(paths[z]))[:,None]
            tr = logtr[t-1,paths[z,:,-1]]
            score = unary[z,:,None] + tr + factors[t][-1][z,None]
            cross = np.broadcast_to(links[z,:,None],score.shape).copy()
            for j,table in enumerate(tables):
                pair = paths[z,:,j]
                cross[:,:,:30] += table[z][row,pair]
                cross[:,:,30:] += table[z][row,(pair+30)%60]
            key = (score + (2/(t+1))*cross).reshape(len(row),-1)
            choice = np.argpartition(key,-width,axis=1)[:,-width:]
            src,dst = divmod(choice,s)
            new_paths[z,:,:t] = paths[z][row,src]
            new_paths[z,:,t] = dst
            new_prior[z] = prior[z][row,src]+tr[row,src,dst]
            new_unary[z] = score[row,src,dst]
            new_links[z] = cross[row,src,dst]
        paths,prior,unary,links = new_paths,new_prior,new_unary,new_links
    return paths,prior


def integrate(factors, paths, prior):
    # Integrate the complete path including common pickup uncertainty.
    n,k,r = paths.shape
    dim = factors[0][0].shape[-1]
    mean = np.empty((n,k,dim))
    ll = prior.copy()
    for a in range(0,n,32):
        z = slice(a,a+32)
        rows = np.arange(a,min(a+32,n))[:,None]
        prec = np.broadcast_to(np.eye(dim),(*paths[z].shape[:2],dim,dim)).copy()
        h = np.zeros_like(mean[z])
        for j,f in enumerate(factors):
            state = paths[z,:,j]
            prec += f[0][state]
            h += f[1][rows,state]
            ll[z] += f[2][rows,state]
        L = np.linalg.cholesky(prec)
        sol = np.linalg.solve(prec,h[...,None])[...,0]
        ll[z] += .5*(h*sol).sum(-1)-np.log(L.diagonal(axis1=-2,axis2=-1)).sum(-1)
        mean[z] = sol
    return ll,mean[...,:8]


def infer(p):
    r = p['seen']
    factors = [terms(p,j) for j in range(r)]
    paths,prior = candidates(p,proposal(p,factors))
    ll,mean = integrate(factors,paths,prior)
    mass = softmax(ll,axis=1)
    indicator = np.eye(6)[PAIR[paths%30,0]]
    P = np.einsum('nk,nkrj->nrj',mass,indicator)
    M = np.einsum('nk,nkj,nkd->njd',mass,indicator[:,:,0],mean)
    M /= np.maximum(P[:,0,:,None],1.e-50)
    # Keep a small tail reserve for associations outside the list.
    support = p['initial'] > 0
    for i in range(r):
        if i:
            support = (p['transition'][i-1,support] > 0).any(axis=0)
        P[:,i] = .96*P[:,i] + .04*support/support.sum()
    for i in range(r,6):
        P = np.concatenate((P,(P[:,-1] @ p['transition'][i-1])[:,None]),axis=1)
    return P,M.clip(-12,12)
