def calibrate(c,S,H,W,residual):
    A = S.toarray()+H@W+residual
    rows,cols = S.nonzero()
    b,h,w = c['shape']
    y,x = np.mgrid[-1:1:complex(h),-1:1:complex(w)]
    p = np.stack([np.ones_like(x),np.exp(-1.8*(x*x+y*y)),x,y],2).reshape(-1,4)
    P = np.kron(np.eye(b),p/np.linalg.norm(p,axis=0))
    G = []
    for j in range(4):
        v = (c['region']==j)*c['cc']
        G.extend([v,*((c['xyz']-v@c['xyz']/v.sum()).T*v)])
    G = np.array(G).T
    G /= np.linalg.norm(G,axis=0)
    for _ in range(32):
        M = A.copy()
        M[rows,cols] = (H@W)[rows,cols]
        H = np.linalg.qr(M@W.T)[0]
        W = H.T@M
    # Weighted least squares on factors and supported entries, scaled by block.
    import scipy.optimize as opt
    m,n = A.shape
    rank = c['rank']
    H,s,V = np.linalg.svd(H@W,full_matrices=False)
    scale = np.sqrt(s[:rank])
    H,W = H[:,:rank]*scale,scale[:,None]*V[:rank]
    D = np.maximum(0,S.data-(H@W)[rows,cols])
    def unpack(v):
        return (v[:H.size].reshape(H.shape)/scale,
                v[H.size:H.size+W.size].reshape(W.shape)/scale[:,None],v[H.size+W.size:])
    def cost(v):
        L,R,d = unpack(v)
        E = L@R-A
        E[rows,cols] += d
        grad = E+30*(E@P)@P.T+50*G@(G.T@E)
        return .5*(E*grad).sum(),np.r_[((grad@R.T)/scale).ravel(),((L.T@grad)/scale[:,None]).ravel(),grad[rows,cols]]
    v = np.r_[(H*scale).ravel(),(W*scale[:,None]).ravel(),D]
    result = opt.fmin_l_bfgs_b(cost,v,maxiter=90,m=6,factr=100,pgtol=1e-9)
    L,R,d = unpack(result[0])
    return np.maximum(0,d),L,R
