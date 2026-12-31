def disk(d, degree):
    x,y = d.uv.T
    b = np.maximum(0,1-x*x-y*y)
    b[d.wall] = 0
    vals,dx,dy = [],[],[]
    for k in range(degree+1):
        for j in range(k+1):
            i = k-j
            m = x**i*y**j
            vals.append(b*m)
            dx.append(-2*x*m+b*i*x**max(i-1,0)*y**j)
            dy.append(-2*y*m+b*j*x**i*y**max(j-1,0))
    A = np.stack(vals,1)
    # triangular whitening preserves the order by polynomial degree
    n = len(x)
    L = np.linalg.cholesky(A.T@A/n+np.eye(A.shape[1])*1e-7)
    P = np.linalg.inv(L.T)
    return A@P,np.stack(dx,1)@P,np.stack(dy,1)@P


def reconstruct(data, corrected):
    from scipy.linalg import solveh_banded
    d = data
    B,X,Y = disk(d,4)
    p = B.shape[1]
    K = len(d.z)
    j = d.section
    ref = .0032
    r = d.radius[j]/ref
    q = d.flux/(np.pi*ref**2)
    # Pull back the flux density to a reference tube.
    M = np.zeros((len(j),3,3))
    M[:,0,0] = M[:,1,1] = r
    M[:,:2,2] = d.slope
    M[:,2,2] = 1
    M = (d.axes@M)/r[:,None,None]**2
    inv = np.linalg.inv(M)
    A = np.zeros((K*p*3,K*p*3))
    idx = np.arange(3*p)
    # Axial regularity and suppression of unresolved angular orders
    deg = np.repeat(np.arange(5),np.arange(1,6))
    damp = np.tile(.04+.002*deg**6,3)
    D = np.diff(np.eye(K),2,axis=0)
    A += np.kron(D.T@D,np.diag(np.tile(42+3*deg**2,3))) + np.diag(np.tile(damp,K))
    rhs = np.zeros(K*3*p)
    dz = np.gradient(np.eye(K),d.z,axis=0,edge_order=2)*ref
    groups = []
    for k in range(K):
        sel = np.flatnonzero(j==k)
        groups.append(sel)
        ii = k*3*p+idx
        nz = np.flatnonzero(abs(dz[k])>1e-8)
        Dk = np.column_stack([X[sel],Y[sel],*(B[sel]*dz[k,l] for l in nz)])
        ids = np.r_[ii[:2*p],*(l*3*p+idx[2*p:] for l in nz)]
        A[np.ix_(ids,ids)] += 3.0*Dk.T@Dk
        g = d.area[sel]@B[sel]/(np.pi*d.radius[k]**2)
        A[np.ix_(ii[2*p:],ii[2*p:])] += 1e5*np.outer(g,g)
        rhs[ii[2*p:]] = 1e5*q*g
    # The continuity stencil spans at most three successive sections.
    row,col = np.nonzero(np.tril(A))
    ab = np.zeros(((row-col).max()+1,len(A)))
    ab[row-col,col] = A[row,col]
    loc = np.tril_indices(p)
    col = np.arange(K*3)[:,None]*p+loc[1]
    order = np.array(groups)
    features = B[order]
    valid = np.isfinite(corrected[:,:,0])
    obs = np.nan_to_num(corrected)
    sigma = d.sigma[:,None]*[1,2.1]
    alpha = valid*(.04*d.gain[:,None]/(sigma*r[:,None]**1.6))**2
    b = 1-(d.uv**2).sum(1)
    pred = M[:,:,2]*(2*q*b[:,None])
    for it in range(9):
        delta = obs - (d.gain[:,None]*pred)[:,None,:]
        delta[:,0] -= 2*d.venc*np.rint(delta[:,0]/(2*d.venc))
        scale = np.hypot(sigma,[.10,.063,.035,.02,.01,0,0,0,0][it])
        e = np.linalg.norm(delta,axis=2)/scale
        wt = alpha/(1+(e/3.6)**4)
        if it < 2:
            wt[:,1] *= 3
        mass = wt.sum(1)
        target = pred*mass[:,None]+(wt[:,:,None]*delta).sum(1)/d.gain[:,None]
        y = np.einsum('nij,nj->ni',inv,target)
        right = rhs+(y[order].transpose(0,2,1)@features).ravel()
        gram = features.transpose(0,2,1)@(mass[order,None]*features)
        bands = ab.copy()
        bands[loc[0]-loc[1],col] += gram[:,loc[0],loc[1]].repeat(3,axis=0)
        coeff = solveh_banded(bands,right,lower=True,overwrite_ab=True,check_finite=False).reshape(K,3,p)
        field = np.einsum('nip,np->ni',coeff[j],B)
        pred = np.einsum('nij,nj->ni',M,field)
    flow = np.bincount(j,d.area*(pred@d.axes[:,2]))
    pred *= (d.flux/flow)[j,None]
    pred[d.wall] = 0
    return pred
