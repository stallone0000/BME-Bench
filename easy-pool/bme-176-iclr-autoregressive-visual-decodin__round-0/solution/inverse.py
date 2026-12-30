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
    # Integrated path likelihood. Precision and normalization are shared
    # across the batch, but the linear and constant terms are epoch specific.
    z=np.indices((j,)*r).reshape(r,-1)
    prior=np.log(p['initial'][z[0]])
    P=np.broadcast_to(np.eye(d),(z.shape[1],d,d)).copy()
    for i in range(r):
        if i: prior+=np.log(p["transition"][i-1,z[i-1],z[i]])
        P+=q[i,z[i]]
    prior-=.5*np.linalg.slogdet(P)[1]
    V=np.linalg.inv(P)
    prob=np.zeros((n,r,j))
    means=np.zeros((n,j,d))
    onehot=np.eye(j)[z].transpose(1,0,2).reshape(z.shape[1],-1)
    count=z.shape[1]//j
    for start in range(0,n,12):
        s=slice(start,start+12)
        h=b[0,s][:,z[0]].copy(order='C')
        ll=c[0,s][:,z[0]]+prior
        for i in range(1,r):
            h+=b[i,s][:,z[i]]
            ll+=c[i,s][:,z[i]]
        m=np.einsum('pij,npj->npi',V,h)
        ll+=.5*np.einsum('npi,npi->np',h,m)
        prob[s]=(softmax(ll,axis=1)@onehot).reshape(-1,r,j)
        local=softmax(ll.reshape(-1,j,count),axis=2)
        means[s]=np.einsum('njk,njkd->njd',local,m.reshape(-1,j,count,d))
    return prob,means
