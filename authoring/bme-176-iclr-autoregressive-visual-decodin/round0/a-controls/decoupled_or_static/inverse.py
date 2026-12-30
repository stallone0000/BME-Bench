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
    q,b,c=factors(p)
    r,n,j,d=b.shape
    weights=[p['initial']]
    for T in p['transition']: weights.append(weights[-1]@T)
    pr=np.broadcast_to(weights,(n,r,j)).copy()
    P=np.eye(d)+np.einsum('nrj,rjkl->nkl',pr,q)
    h=np.einsum('nrj,rnjk->nk',pr,b)
    mu=np.linalg.solve(P,h[...,None])[...,0]
    return pr,np.repeat(mu[:,None],j,axis=1)
