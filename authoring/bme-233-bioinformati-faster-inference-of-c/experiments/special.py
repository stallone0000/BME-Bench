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

def oracle(x,r,ns):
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
        res,grad=comp(z+np.einsum('abi,abij->abj',delta.reshape(size),M),data)
        scale=(r*100)**2
        y=res**2*scale/power
        top=y.max()
        w=np.exp(y-top)
        s=w.sum()
        g=grad(2*scale*res*w/s)
        return (np.log(s)+top)*power,np.einsum('abj,abij->abi',g.reshape(size),M).ravel()
    for power,steps in [(.7,150),(.12,230),(.03,250),(.005,280)]:
        M=pre(z)
        opt=minimize(lambda delta:fun(delta,power),np.zeros(z.size),jac=True,method='L-BFGS-B',options=dict(maxiter=steps,maxcor=14,ftol=1e-13))
        z=np.linalg.qr(z+np.einsum('abi,abij->abj',opt.x.reshape(size),M))[0]
    return np.array([score(comp(z,data)[0]),base])*x.shape[1]
