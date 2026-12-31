"""Cross-validated Gaussian discriminant fusion with balanced, soft assignment."""
import numpy as np
from scipy.optimize import minimize
from scipy.special import logsumexp

def fields(d):
    e = d["edges"]
    return np.concatenate([d["words"].sum(2),e.sum(2).reshape(*e.shape[:2],-1),
                           (e.sum(3)>0).sum(2)],-1).astype(float)

def logit(x,y):
    from scipy.special import expit
    x = x.reshape(-1,x.shape[-1])
    y = y.reshape(len(x),-1)
    coef = np.zeros((x.shape[1],y.shape[1]))
    for j in range(y.shape[1]):
        for _ in range(9):
            p = expit(x@coef[:,j])
            H = (x.T*(p*(1-p)))@x + 10*np.eye(x.shape[1])
            coef[:,j] += np.linalg.solve(H,x.T@(y[:,j]-p)-10*coef[:,j])
    return coef

def signals(p,t):
    def imgs(d):
        return [d[k].astype(float).reshape(-1,400) for k in ('archive','preview')]
    a,c = imgs(p)
    x,y = imgs(t)
    b,n = t['group'].shape[:2]
    residual = c-a
    center = a.mean(0)
    x,y = x-center,y-center-residual.mean(0)
    eig,U = np.linalg.eigh(np.cov(residual.T))
    features = []
    for ridge in (.2,1.,5.):
        V = U/np.sqrt(eig+ridge*np.median(eig))
        X,Y = [(v@V).reshape(b,n,-1) for v in (x,y)]
        dot = Y@X.transpose(0,2,1)
        dist = (X*X).sum(-1)[:,None,:]-2*dot
        features += [-.5*dist, dot/np.sqrt((Y*Y).mean(-1)[:,:,None]+1e-6)]
    def design(d):
        e = d['edges']
        return np.concatenate([np.broadcast_to(np.eye(5),(*e.shape[:3],5)),
                               d["words"],e[...,0,:],e.sum(3),
                               np.repeat(d["group"][:,:,None,:],5,axis=2)],-1)
    beta = logit(design(p),p["answer"]==p["prediction"]).ravel()
    pred = design(t)[...,:-2]@beta[:-2]
    odds = pred[:,:,None,:]+(t["group"]@beta[-2:])[:,None,:,None]
    same = t["prediction"][:,:,None,:]==t["answer"][:,None,:,:]
    features += [(np.where(same,odds+np.log(5),0)-np.logaddexp(0,odds)).sum(-1),
                 same.sum(-1)]
    f = fields(p)
    z = f.mean((0,1))
    features += [((fields(t)-z)@logit(f-z,p["group"]))@t["group"].transpose(0,2,1)]
    return np.stack(features,axis=-1)

def balance(s):
    P = np.exp(np.clip(s-s.max(2,keepdims=True),-25,0))
    for _ in range(250):
        P /= P.sum(2,keepdims=True)
        P /= P.sum(1,keepdims=True)
        if abs(P.sum(2)-1).max()<1e-9:
            break
    # distribute residual underfill to conserve both margins
    P /= np.maximum(P.sum(2,keepdims=True),1)
    P /= np.maximum(P.sum(1,keepdims=True),1)
    v = np.maximum(0,1-P.sum(2,keepdims=True))
    w = np.maximum(0,1-P.sum(1,keepdims=True))
    return P + v*w/np.maximum(1e-14,w.sum(2,keepdims=True))

def link(pilot,target):
    b,n = target["answer"].shape[:2]
    if len(pilot['answer'])<3:
        return np.full((b,n,n),1/n)
    rows = np.arange(len(pilot['answer']))
    def subset(mask):
        return {k:v[mask] for k,v in pilot.items()}
    data = np.concatenate([signals(subset(rows%3!=i), subset(rows%3==i)) for i in range(3)])
    data -= data.mean(2,keepdims=True)
    def fun(beta):
        s = data@beta
        z = logsumexp(s,2,keepdims=True)
        return (z.sum()-np.trace(s,axis1=1,axis2=2).sum()+2*(beta@beta),
                np.einsum('bij,bijk->k',np.exp(s-z)-np.eye(n),data)+4*beta)
    beta = minimize(fun,np.zeros(data.shape[-1]),jac=True,method='BFGS').x
    z = data@beta
    temps = np.linspace(.55,1.75,13)
    temp = min(temps,key=lambda t: ((balance(t*z)-np.eye(n))**2).mean())
    return balance(temp*(signals(pilot,target)@beta))
