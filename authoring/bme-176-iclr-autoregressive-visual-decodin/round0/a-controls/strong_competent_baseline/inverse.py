import numpy as np
from scipy.special import softmax

def factors(p):
    # Each run considered alone has i.i.d. unit-normal stimulus codes.
    # Find their joint conditional law in the observed sensor subspace.
    eeg=p["eeg"]
    r,n,_,t=eeg.shape
    j=len(p['initial'])
    d=len(p['h'])
    a=np.sqrt(1-p['scatter']**2)
    prec,info,logc=[],[],[]
    for i in range(r):
        live=p["live"][i]
        chol=np.linalg.cholesky(p["cov"][live][:,live])
        def whiten(y):
            x=np.linalg.inv(chol)@np.asarray(y[:,live],float)
            x[:,:,1:]-=p["rho"]*x[:,:,:-1]
            x[:,:,0]*=np.sqrt(1-p["rho"]**2)
            return x.reshape(len(x),-1)
        design=np.zeros((j,d,len(live),t))
        for z in range(j):
            start=40+z*p["isi"]
            design[z,:,:,start:start+200]=p["gain"][i,:,None]*p["h"]
        w=whiten(np.concatenate([design.reshape(j*d,len(live),t),p["nuisance"][i]]))
        post=np.linalg.inv(np.eye(len(w))+w@w.T)
        mean=whiten(eeg[i])@(w.T@post[:,:j*d])
        # Marginal of shared code given a particular target position.
        blocks=np.stack([post[k:k+d,k:k+d] for k in range(0,j*d,d)])
        q=np.linalg.inv(a*a*blocks+p['scatter']**2*np.eye(d))
        m=a*mean.reshape(n,j,d)
        b=np.einsum('jkl,njl->njk',q,m)
        prec.append(q-np.eye(d))
        info.append(b)
        logc.append(.5*(np.linalg.slogdet(q)[1]-(b*m).sum(-1)))
    return np.array(prec),np.array(info),np.array(logc)

def infer(p):
    # Structured variational inference. Preserve all chain dependencies.
    # Start from each run/slot Gaussian mode and the uninformative prior.
    q,b,c=factors(p)
    r,n,j,d=b.shape
    I=np.eye(d)
    cov=np.linalg.inv(q+I)
    mu=np.einsum('rjkl,rnjl->nrjk',cov,b).reshape(n,r*j,d)
    mu=np.concatenate([mu,np.zeros((n,1,d))],axis=1)
    V=np.broadcast_to(I,(n,r*j+1,d,d))
    def chain(mu,V):
        second=V+mu[...,None]*mu[...,None,:]
        score=(np.einsum('nak,rnjk->rnaj',mu,b,optimize=True)+c[:,:,None,:]
               -.5*np.einsum('nakl,rjkl->rnaj',second,q,optimize=True))
        offset=score.max(-1,keepdims=True)
        w=np.exp(score-offset)
        f=[w[0]*p['initial']]
        for t in range(r-1):
            f.append((f[-1]@p['transition'][t])*w[t+1])
        logZ=np.log(f[-1].sum(-1))+offset.sum(0)[...,0]
        back=1.
        pr=[]
        for t in range(r-1,-1,-1):
            mass=f[t]*back
            pr.append(mass/mass.sum(-1,keepdims=True))
            if t: back=(w[t]*back)@p['transition'][t-1].T
        return np.array(pr[::-1]),logZ
    for _ in range(24):
        pr,_=chain(mu,V)
        P=I+np.einsum('rnaj,rjkl->nakl',pr,q,optimize=True)
        h=np.einsum('rnaj,rnjk->nak',pr,b,optimize=True)
        V=np.linalg.inv(P)
        mu=(V@h[...,None])[...,0]
    pr,logZ=chain(mu,V)
    kl=.5*((mu*mu).sum(-1)+np.trace(V,axis1=-2,axis2=-1)-d-np.linalg.slogdet(V)[1])
    ix=(np.arange(n),np.argmax(logZ-kl,axis=1))
    best=pr[:,ix[0],ix[1]].transpose(1,0,2)
    # Condition the continuous estimate on each possible first-run event.
    weights=best[:,1:]
    PP=I+np.einsum('nrj,rjkl->nkl',weights,q[1:])
    hh=np.einsum('nrj,rnjk->nk',weights,b[1:])
    m=np.linalg.solve(PP[:,None]+q[0],(hh[:,None]+b[0])[...,None])[...,0]
    return best,m
