from numba import njit

@njit
def landscapes(H,g,init,book):
    n,restarts,k=init.shape
    modes=np.empty((n,restarts,k))
    for p in range(n):
        for r in range(restarts):
            state=modes[p,r]
            for j in range(0,k,4):
                state[j:j+4]=book[np.argmax(book@init[p,r,j:j+4])]
            field=g[p]-H[p]@state
            for sweep in range(25):
                any_change=False
                for ix in np.random.permutation(k//4):
                    j=ix*4
                    best=-1
                    improvement=-1e300
                    for code in range(6):
                        value=0.
                        for a in range(4):
                            u=field[j+a]
                            for b in range(4):
                                u-=.5*H[p,j+a,j+b]*(book[code,b]-state[j+b])
                            value+=u*(book[code,a]-state[j+a])
                        if value>improvement:
                            improvement=value
                            best=code
                    if improvement>1.e-10:
                        any_change=True
                        for a in range(4):
                            diff=book[best,a]-state[j+a]
                            for i in range(k):
                                field[i]-=H[p,i,j+a]*diff
                            state[j+a]=book[best,a]
                if not any_change:
                    break
    return modes

@njit
def seeded(H,g,init,book):
    np.random.seed(41017)
    return landscapes(H,g,init,book)

def decode(H,g):
    n,k=g.shape
    # Covariance of a uniform balanced quartet is 4/3 on its zero-sum space.
    C=np.kron(np.eye(k//4),BASIS.T/2)
    center=np.linalg.solve(C.T@H@C+.75*np.eye(3*k//4),C.T@g[...,None])
    ref=(C@center)[...,0]
    rng=np.random.default_rng(3190)
    init=ref[:,None]+np.linspace(0,1.3,24)[None,:,None]*rng.normal(size=(n,24,k))
    states=seeded(np.ascontiguousarray(H),g,init,BOOK)
    res=[]
    for p in range(n):
        x=np.unique(states[p],axis=0)
        energy=np.sum((.5*x@H[p]-g[p])*x,axis=1)
        w=np.exp(energy.min()-energy)
        res.append(w@x/w.sum())
    return np.array(res)
