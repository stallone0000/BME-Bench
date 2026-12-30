from opt import *

def prepare(ns,x,r):
    l,h,a,s,norm=setup(ns,x,r)
    s[1:]=(np.linalg.svdvals(a[1:])[:,:2*r]**2).sum(1)
    return l,h,a,s,norm

def evaluate(z,data):
    l,h,a,s,norm=data
    u,v=z
    p=l[:,:,None]*u
    q=h[:,:,None]*v
    pa=np.linalg.solve(transpose(p)@p,transpose(p)@a)
    aq=transpose(np.linalg.solve(transpose(q)@q,transpose(q)@transpose(a)))
    core=pa[0]@q[0]@np.linalg.inv(q[0].T@q[0])
    t=pa@q@np.linalg.inv(transpose(q)@q)
    b=pa-t@transpose(q)
    d=aq-p@t
    residual=a-p@pa-d@transpose(q)
    residual[0]=a[0]-p[0]@core@q[0].T
    b[0]=core@q[0].T
    d[0]=p[0]@core
    e=(np.sum(residual**2,(1,2))+s-1)/s
    du=-2*l[:,:,None]*(residual@transpose(b))/s[:,None,None]
    dv=-2*h[:,:,None]*(transpose(residual)@d)/s[:,None,None]
    return e,du,dv

def basis(x,r):
    return np.linalg.eigh((x@transpose(x)).sum(0))[1][:,-r:]

def fit2(x,r,ns,verbose=False):
    data=prepare(ns,x,r)
    l,h,a,s,norm=data
    size=(2,x.shape[1],r)
    z=np.stack([basis(a,r),basis(transpose(a),r)]).ravel()
    def fun(z,alpha):
        e,du,dv=evaluate(z.reshape(size),data)
        logit=e*alpha
        f=logsumexp(logit)/alpha
        w=np.exp(logit-f*alpha)[:,None,None]
        return f,np.stack([(du*w).sum(0),(dv*w).sum(0)]).ravel(),e
    for alpha,steps in [(.01,50),(90,45),(800,75)]:
        opt=minimize(lambda z:fun(z,alpha)[:2],z,jac=True,method='L-BFGS-B',options=dict(maxiter=steps,maxcor=14,ftol=1e-12))
        z=np.linalg.qr(opt.x.reshape(size))[0].ravel()
        if verbose: print(r*fun(z,alpha)[2],end=' ')
    return fun(z,1)[2]

def als2(x,r,ns,nit=60):
    data=prepare(ns,x,r)
    l,h,a,s,norm=data
    def update(a,k,l):
        gram=k@transpose(k)
        g=np.einsum('bi,bjk->ijk',l*l,gram)
        d=(l[:,:,None]*(a@transpose(k))).sum(0)
        return np.linalg.qr(np.linalg.solve(g,d[:,:,None])[:,:,0])[0]
    def step(a,l,h,u,v,w):
        q=h[:,:,None]*v
        p=l[:,:,None]*u
        b=a-a@q@np.linalg.solve(transpose(q)@q,transpose(q))
        b[0]=a[0]-b[0]
        k=np.linalg.solve(transpose(p)@p,transpose(p)@b)
        adj=np.sqrt(w/s)[:,None]
        return update(b*adj[:,:,None],k,l*adj)
    best=np.inf
    for start in [a,a[:1]]:
        u,v=basis(start,r),basis(transpose(start),r)
        w=np.ones(5)
        for j in range(nit):
            from worst import comp,score
            e=score(comp([u,v],data)[0])
            if max(e)<best:
                best=max(e)
                result=e,np.stack([u,v])
            if j>4:
                w*=(e/np.mean(e))**(.4/(1+j/20))
                w/=np.mean(w)
            u=step(a,l,h,u,v,w)
            v=step(transpose(a),h,l,v,u,w)
    return result
