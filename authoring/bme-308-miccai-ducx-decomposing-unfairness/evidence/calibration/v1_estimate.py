import numpy as np
from scipy.special import expit

def get_views(d):
    return [d[k].astype(float).reshape(-1,400) for k in ('archive','preview')]

def evidence(pilot, target):
    # Matched differences eliminate shared anatomy. Estimate a nuisance subspace
    # from both the pilot residuals and permutation-invariant batch totals.
    x0,y0 = get_views(pilot)
    x,y = get_views(target)
    b,n = target["answer"].shape[:2]
    pooled = (y-x).reshape(b,n,-1).sum(1)/np.sqrt(n)
    diff = np.vstack((y0-x0, pooled))
    lam, modes = np.linalg.eigh(diff.T @ diff / len(diff))
    keep = lam > 5*np.mean(lam[:360])
    modes = modes[:,keep]
    def deflate(a):
        return a - (a @ modes) @ modes.T
    x,y = deflate(x),deflate(y)
    # Local noise from the component outside the main anatomical modes.
    x -= x.mean(axis=0)
    y -= y.mean(axis=0)
    _,U = np.linalg.eigh(x.T @ x)
    U = U[:,:355]
    var = ((y@U)**2).mean(1)-((x@U)**2).mean()
    x,y = [a.reshape(b,n,-1) for a in (x,y)]
    cost = (x*x).sum(2)[:,None,:]-2*y@x.transpose(0,2,1)
    return -.5*cost/np.maximum(.015,var.reshape(b,n,1))


def marker(d):
    e = d["edges"]
    return np.concatenate([d["words"].sum(2),e.sum(2).reshape(*e.shape[:2],-1),
                           e.sum((2,3)), (e.sum(3)>0).sum(2)],-1).astype(float)

def features(d):
    e = d['edges']
    one = np.ones_like(e[...,0,:1])
    q = one*np.eye(5,dtype=float)
    return np.concatenate([one,q,d["words"],e[...,0,:],e.sum(3),
                           np.broadcast_to(d["group"][:,:,None,:],(*q.shape[:-1],2))],-1)

def regression(x,y,prior):
    x = x.reshape(-1,x.shape[-1])
    y = y.reshape(len(x),-1)
    beta = np.zeros((x.shape[1],y.shape[1]))
    for j in range(y.shape[1]):
        for _ in range(7):
            p = expit(x@beta[:,j])
            h = (x.T*(p*(1-p)))@x + prior*np.eye(x.shape[1])
            beta[:,j] += np.linalg.solve(h,x.T@(y[:,j]-p)-prior*beta[:,j])
    return beta

def clinical(p,t):
    # Estimate conditional response accuracy on linked QA. A wrong option
    # has five possible destinations. Evaluate each possible chart join.
    z = features(p)
    beta = regression(z,p["answer"]==p["prediction"],5).ravel()
    base = features(t)[...,:-2]@beta[:-2]
    odds = base[:,:,None,:]+(t["group"]@beta[-2:])[:,None,:,None]
    same = t["prediction"][:,:,None,:]==t["answer"][:,None,:,:]
    score = np.where(same,odds+np.log(5),0)-np.logaddexp(0,odds)
    # Subgroup signal in observed use, repeated calls and language.
    g0,g = marker(p),marker(t)
    center = g0.mean((0,1))
    coef = regression(g0-center,p["group"],35)
    return score.sum(-1) + ((g-center)@coef)@t["group"].transpose(0,2,1)

def marginals(score):
    # Sum the complete bijection likelihood over subsets in both directions.
    b,n,_ = score.shape
    w = np.exp(np.clip(score-score.max(-1,keepdims=True),-45,0))
    masks = np.arange(1<<n)
    k = np.array([int(i).bit_count() for i in masks])
    levels = [masks[k==i] for i in range(n+1)]
    bits = 1<<np.arange(n)
    f = np.zeros((b,1<<n))
    g = np.zeros_like(f)
    f[:,0] = g[:,-1] = 1
    prob = np.zeros_like(w)
    for i in range(n):
        s = levels[i+1]
        r,c = np.nonzero(s[:,None]&bits)
        prev = (s[r]^bits[c]).reshape(len(s),-1)
        f[:,s] = (f[:,prev]*w[:,i,c.reshape(len(s),-1)]).sum(2)
    for i in reversed(range(n)):
        s = levels[i]
        r,c = np.nonzero((s[:,None]&bits)==0)
        nxt = (s[r]|bits[c]).reshape(len(s),-1)
        g[:,s] = (g[:,nxt]*w[:,i,c.reshape(len(s),-1)]).sum(2)
        for j,bit in enumerate(bits):
            pre = s[(s&bit)==0]
            prob[:,i,j] = w[:,i,j]*(f[:,pre]*g[:,pre|bit]).sum(1)
    return prob/f[:,-1,None,None]

def link(pilot,target):
    if len(pilot['archive'])<2:
        n = target['archive'].shape[1]
        return np.full((len(target['archive']),n,n),1./n)
    return marginals(.94*evidence(pilot,target)+.92*clinical(pilot,target))
