import numpy as np
from scipy.linalg import solve
from scipy.ndimage import median_filter, gaussian_filter1d


def blade(c):
    n = len(c['tip'])
    i, y, x = np.where((c['mask']==1) & (c['depth']>0))
    vec = c['shaft']-c['tip']
    direction = vec/np.sum(vec**2, axis=1, keepdims=True)
    s = np.sum((np.stack([x,y],1)-c['tip'][i])*direction[i], axis=1)
    z = c['depth'][i,y,x].astype(float)
    def basis(s, width):
        return np.stack([np.ones_like(s),s,s*s,1-np.exp(-s/width)],1)
    # Penalize changes in blade shape much more than axial translation.
    eye = np.eye(n)
    D = np.diff(eye, n=3, axis=0)
    prior = np.kron(D.T@D, np.diag([0, 500, 1200, 1600]))
    prior += np.kron(eye, np.diag([0, .07, .2, .12]))
    def fit(width, weights):
        A = basis(s, width)
        W = weights[:, None]*A
        mat = prior.copy()
        rhs = np.zeros((n,4))
        for j in range(4):
            rhs[:,j] = np.bincount(i,W[:,j]*z)
            for k in range(j+1):
                v = np.bincount(i,W[:,j]*A[:,k])
                mat[4*np.arange(n)+j,4*np.arange(n)+k] += v
        rhs[:,1] -= .42
        beta = solve(mat,rhs.ravel(),lower=True,assume_a='pos').reshape(n,4)
        return beta, z-np.sum(A*beta[i],1)
    w = np.ones(len(s))
    for _ in range(4):
        _, r = fit(.12,w)
        w = np.minimum(1., .34/np.maximum(.001,abs(r)))**2
    best = np.inf
    for width in np.linspace(.09,.15,7):
        b, r = fit(width,w)
        score = w@(r*r)+b.ravel()@prior@b.ravel()+.84*b[:,1].sum()
        if score < best:
            best = score
            shape = b@basis(np.array([0.,.08,.2,.4,.7,1.]),width).T
    return shape


from threadpoolctl import threadpool_limits

@threadpool_limits.wrap(limits=1, user_api="blas")
def profile(c, coeff, ranges, rows):
    raw = blade(c)
    n = len(rows)
    base = np.array([r['intercept'] for r in rows])
    factor = np.array([r['projection'] for r in rows])
    ray = np.column_stack([(c['tip']-[47.5,39.5])/170,np.ones(n)])
    uv = c['anchors']
    u,v = np.moveaxis((uv-c['tip'][:,None])/16,2,0)
    za = np.sum(np.stack([u*0+1,u,v,u*u,u*v,v*v],2)*coeff[:,None,:],2)
    pts = np.dstack([za[:,:,None]*(uv-[47.5,39.5])/170,za])
    # Distance as a function of signed displacement, retaining both branches.
    delta = pts-(base[:,None]*ray)[:,None,:]
    h = ray / factor[:,None]
    q = np.sum(h*h,1)[:,None]
    a = np.sum(delta*h[:,None,:],2)
    b = np.sum(delta**2,2)
    valid = ranges>0
    grid = np.linspace(0,5.,101)[:,None,None]
    resid = np.sqrt(q*grid**2+2*a*grid+b)-ranges
    cost = (np.log1p((resid/.16)**2)*valid).sum(2)
    candidate = np.array([r["d_perp_frame"] or 0. for r in rows])
    support = np.array([r["n_used"] for r in rows])
    cost += (support>=3)*.28*np.minimum(((grid[:,:,0]-candidate)/.34)**2, 1.)
    side = grid[cost.argmin(0),0,0]
    t = np.arange(n)
    ok = valid.sum(1)>=3
    offset = raw[:,0]-base
    shift = np.interp(t,t[ok],(offset+side/factor)[ok])
    shift = gaussian_filter1d(median_filter(shift,5),1.25)
    gap = np.where(ok,side,(shift-offset)*factor).clip(0,5)
    # Jointly eliminate low-frequency stereo bias and residual side calibration.
    I = np.eye(n)
    D = np.diff(I,2,axis=0)
    D3 = np.diff(D,axis=0)
    def precision(std, dd, ddd):
        return I/std**2 + D.T@D/dd**2 + D3.T@D3/ddd**2
    B = precision(1.4,.045,.013)
    R = precision(.012,.009,.016)
    invB = solve(B+I/.112**2,I/.112**2,assume_a='pos')
    W = (I-invB)/.112**2
    C = W / factor[:,None] / factor[None,:]
    f = -(W@offset)/factor
    corr = np.zeros(n)
    motion = np.sqrt(np.mean(np.diff(gaussian_filter1d(gap, .8))**2))
    acceleration = np.clip(.08*(motion/.24)**2,.052,.235)
    for it in range(10):
        g = gap[:,None]
        d = np.sqrt(q*g*g+2*a*g+b)
        j = (q*g+a)/d
        e = d-ranges*(1+corr[:,None])
        w = valid/(.107**2*(1+(e/(.29 if it<3 else .21))**2))
        F = R+np.diag((w*ranges**2).sum(1))
        cross = -(w*ranges*j).sum(1)
        rhs = ranges-d+j*g
        r = -(w*ranges*rhs).sum(1)
        A = C+np.diag((w*j*j).sum(1))
        y = f+(w*j*rhs).sum(1)
        # Locally relax acceleration at impact and release.
        scale = acceleration+np.maximum(.22-gap[1:-1],0)*1.55
        A += D.T@(D/scale[:,None]**2)
        if it>=3:
            A += np.diag(np.where(gap<.069,1/.020**2,0.))
        system = np.block([[A,np.diag(cross)],[np.diag(cross),F]])
        result = solve(system,np.r_[y,r],assume_a='pos')
        gap, corr = result[:n].clip(0,5), result[n:]
    return raw-raw[:,:1]+(base-gap/factor)[:,None]
