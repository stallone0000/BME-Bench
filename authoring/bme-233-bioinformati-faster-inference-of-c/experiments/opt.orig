import numpy as np
from scipy.optimize import minimize
from scipy.special import logsumexp

def panels(ns):
    a,b = np.indices(np.add(ns,1)).reshape(2,-1)[:,1:-1]/np.array(ns)[:,None]
    def focus(i,j):
        return np.sqrt(.01+np.exp(-24*((a-i)**2+(b-j)**2)))
    common=[focus(0,0),focus(.5,0),focus(0,.5)]
    l=np.array(common+[focus(.9,.25),focus(.25,.9)])
    r=np.array(common+[focus(1,0),focus(0,1)])
    return l,r

def transpose(x):
    return x.swapaxes(-1,-2)

def setup(ns,x,r):
    l,h=panels(ns)
    a=x*l[:,:,None]*h[:,None,:]
    norm=np.linalg.norm(a,axis=(1,2))
    a=a/norm[:,None,None]
    s=(np.linalg.svdvals(a)[:,:r]**2).sum(1)
    return l,h,a,s,norm

def fit(x,r,ns,verbose=False):
    l,h,a,s,norm=setup(ns,x,r)
    def basis(x):
        return np.linalg.eigh((x@transpose(x)).sum(0))[1][:,-r:]
    size=(2,x.shape[1],r)
    z=np.stack([basis(a),basis(transpose(a))]).ravel()
    def fun(z,alpha):
        u,v=z.reshape(size)
        p=l[:,:,None]*u
        q=h[:,:,None]*v
        b=transpose(p)@a@q
        c=transpose(np.linalg.solve(transpose(q)@q,transpose(np.linalg.solve(transpose(p)@p,b))))
        e=(s-(b*c).sum((1,2)))/s
        logit=e*alpha
        f=logsumexp(logit)/alpha
        w=(-2*np.exp(logit-f*alpha)/s)[:,None,None]
        res=(a-p@c@transpose(q))*w
        du=(l[:,:,None]*(res@q@transpose(c))).sum(0)
        dv=(h[:,:,None]*(transpose(res)@p@c)).sum(0)
        return f,np.stack([du,dv]).ravel(),e,c
    for alpha,steps in [(0.1,45),(80,40),(600,55)]:
        opt=minimize(lambda z:fun(z,alpha)[:2],z,jac=True,method='L-BFGS-B',options=dict(maxiter=steps,maxcor=14,ftol=1e-12))
        z=np.linalg.qr(opt.x.reshape(size))[0].ravel()
        if verbose: print(fun(z,alpha)[2],end=' ')
    return fun(z,1)[2]

if __name__=='__main__':
    from histories import suites
    import time,sfs
    np.set_printoptions(precision=3)
    start=time.time()
    for ns,e,r,p in suites(202701):
        aux=sfs.lift_cm_aux(dict(zip('AB',np.add(ns,1))),['AB','BA'])
        x,f=sfs.lift_cm(aux,e)
        print(ns, end=' ')
        fit(x,r,ns,True)
        print('time',round(time.time()-start,2),flush=True)
