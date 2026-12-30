from opt import *
def als(x,r,ns,nit=40):
    l,h,a,s,norm=setup(ns,x,r)
    def basis(x):
        return np.linalg.eigh((x@transpose(x)).sum(0))[1][:,-r:]
    def update(a,k,l):
        gram=k@transpose(k)
        g=np.einsum('bi,bjk->ijk',l*l,gram)
        d=(l[:,:,None]*(a@transpose(k))).sum(0)
        return np.linalg.qr(np.linalg.solve(g,d[:,:,None])[:,:,0])[0]
    def project(u,v):
        p=l[:,:,None]*u
        q=h[:,:,None]*v
        b=transpose(p)@a@q
        c=transpose(np.linalg.solve(transpose(q)@q,transpose(np.linalg.solve(transpose(p)@p,b))))
        e=(s-(b*c).sum((1,2)))/s
        return p,q,c,e
    best=np.inf
    for start in [a,x/norm[:,None,None]]:
        u,v=basis(start),basis(transpose(start))
        w=np.ones(5)
        for j in range(nit):
            p,q,c,e=project(u,v)
            if max(e)<best:
                best=max(e)
                result=e
            if j>4:
                w*=(e/np.mean(e))**(.4/(1+j/20))
                w/=np.mean(w)
            adj=np.sqrt(w/s)[:,None]
            u=update(a*adj[:,:,None],c@transpose(q),l*adj)
            p,q,c,e=project(u,v)
            v=update(transpose(a)*adj[:,:,None],transpose(c)@transpose(p),h*adj)
    return result
