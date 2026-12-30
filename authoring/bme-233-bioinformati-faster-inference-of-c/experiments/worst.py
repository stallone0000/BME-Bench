from tangent import *
def comp(z,data):
    l,h,a,s,norm=data
    u,v=z
    p=l[:,:,None]*u
    q=h[:,:,None]*v
    lp=np.linalg.solve(transpose(p)@p,transpose(p))
    rp=np.linalg.solve(transpose(q)@q,transpose(q))
    pa=lp@a
    aq=a@transpose(rp)
    core=pa@transpose(rp)
    b=pa-core@transpose(q)
    d=aq-p@core
    res=a-p@pa-d@transpose(q)
    res[0]=a[0]-p[0]@core[0]@q[0].T
    b[0]=core[0]@q[0].T
    d[0]=p[0]@core[0]
    def grad(g):
        gl=g-p@(lp@g)
        gr=g-(g@q)@rp
        rr=res.copy()
        rr[0]=a[0]@q[0]@rp[0]-p[0]@b[0]
        du=gl@transpose(b)+rr@(transpose(g)@transpose(lp))
        rr[0]=p[0]@pa[0]-p[0]@b[0]
        dv=transpose(gr)@d+transpose(rr)@(g@transpose(rp))
        return -np.stack([(l[:,:,None]*du).sum(0),(h[:,:,None]*dv).sum(0)]).ravel()
    return res,grad
def score(res):
    m=res.reshape(5,-1)**2
    return np.sqrt(m.max(1))

def best(x,r,ns):
    data=prepare(ns,x,r)
    l,h,a,s,norm=data
    size=(2,x.shape[1],r)
    base,z=als2(x,r,ns)
    def pre(z):
        u,v=z
        p=l[:,:,None]*u
        q=h[:,:,None]*v
        lp=np.linalg.solve(transpose(p)@p,transpose(p))
        rp=np.linalg.solve(transpose(q)@q,transpose(q))
        pa=lp@a
        aq=a@transpose(rp)
        core=pa@transpose(rp)
        b=pa-core@transpose(q)
        d=aq-p@core
        b[0]=core[0]@q[0].T
        d[0]=p[0]@core[0]
        def jac(k,w):
            g=np.einsum('bi,bjk->ijk',w*w,k@transpose(k))
            return np.linalg.inv(np.linalg.cholesky(g+1e-7*np.eye(r)))
        return np.stack([jac(b,l),jac(transpose(d),h)])
    def fun(delta,power):
        res,grad=comp(delta.reshape(size),data)
        m=np.abs(res)
        top=m.max()
        s=(m/top)**(power-2)
        val=np.sum(res**2*s)/top**2
        return top*top*val**(2/power),grad(2*res*s*val**(2/power-1))
    for power,steps in [(4,100),(8,100),(16,100),(32,120),(64,120)]:
        opt=minimize(lambda delta:fun(delta,power),z.ravel(),jac=True,method='L-BFGS-B',options=dict(maxiter=steps,maxcor=14,ftol=1e-13,gtol=1e-12))
        z=np.linalg.qr(opt.x.reshape(size))[0]
    return np.array([score(comp(z,data)[0]),base])*x.shape[1]
