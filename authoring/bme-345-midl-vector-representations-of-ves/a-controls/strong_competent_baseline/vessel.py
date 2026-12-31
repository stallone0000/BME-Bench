import numpy as np

t = np.linspace(0,1,17)
wave = np.sin(np.pi*t[1:-1,None]*np.arange(1,7))


def back(A,y,w,extra=0):
    lhs = np.einsum('ev,vki,vkj->eij',w,A,A)
    rhs = np.einsum('ev,vki,evk->ei',w,A,y)
    return np.linalg.solve(lhs+extra*np.eye(3),rhs[...,None])[...,0]


def centers(scan,pool):
    A = scan['proj']
    ids = np.flatnonzero(scan['degree'])[1:]-1
    start = scan['start']
    shift = start[0] - A@scan['root'][:3]
    # Joint camera offsets constrained by common sources and ostial calibration.
    inv = np.linalg.pinv(A.reshape(-1,3))
    y = start.reshape(len(start),-1)
    bias = shift.ravel()
    residual = y.mean(0)-bias
    bias = bias+residual-residual@inv.T@A.reshape(-1,3).T
    y = pool['xy']-bias.reshape(5,2)
    x0 = start[1:]-bias.reshape(5,2)
    mass = pool['mass']
    confidence = 1/(.008+.16/mass)
    fixed = np.zeros_like(confidence)
    fixed[ids] = 90
    starts = np.zeros_like(y)
    starts[ids] = x0
    w = confidence
    for scale in [.47,.30,.24,.21,.21,.21]:
        z = w+fixed
        x = back(A,(w[...,None]*y+fixed[...,None]*starts)/z[...,None],z)
        err2 = ((x[:,None,None,:]@A.transpose(0,2,1)).squeeze(2)-y)**2
        robust = 1/(1+(err2.sum(-1)/(scale**2+2/confidence))**2)
        w = confidence*robust
    return x,robust


def smooth_bend(scan,pool,robust):
    # Cubic smoothing spline in a discrete curvature basis, Dirichlet ends.
    A = scan['proj']
    y = np.einsum('evtk,tm->emvk', pool['bend'],wave)/8
    var = .32**2/pool['mass']/8
    basis = []
    for j in range(6):
        weights = (robust+.04)/(var+(.045**2 if j==0 else 0))
        penalty = 1.85*(j+1)**4
        for _ in range(3):
            x = back(A,y[:,j],weights,penalty)
            err = np.linalg.norm(np.einsum('ei,vki->evk',x,A)-y[:,j],axis=-1)
            weights = np.minimum(1,.095/np.maximum(err,1.e-8))*(robust+.04)/(var+(.045**2 if j==0 else 0))
        basis.append(x)
    return np.einsum('tm,mek->etk',wave,np.array(basis))


def deconvolve(scan,pool,robust):
    start = scan['start_r']
    gain = start.mean(0)-start.mean()+start[0].mean()-np.log(scan['root'][3])
    H = scan['psf']
    obs = pool['logr']-gain[None,:,None]
    W = pool['mass']*(.1+robust)
    for _ in range(4):
        level = obs.mean(-1)
        err = np.abs(level-np.average(level,weights=W,axis=1)[:,None])
        W = np.minimum(1,.028/(err+1.e-8))*pool['mass']*(.1+robust)
    W /= W.sum(1,keepdims=True)
    M = np.einsum('ev,vij,vik->ejk',W,H,H)
    rhs = np.einsum('ev,vij,evi->ej',W,H,obs)
    D = np.diff(np.eye(17),2,axis=0)
    penalty = np.full((len(obs),15),.20)
    ids = np.flatnonzero(scan['degree'])[1:]-1
    M[ids,-1,-1] += 2
    rhs[ids,-1] += 2*(start[1:]-gain).mean(-1)
    for _ in range(5):
        log = np.linalg.solve(M+D.T@(penalty[...,None]*D),rhs[...,None])[...,0]
        penalty = .004/np.hypot(log@D.T,.016)
    return np.exp(log.clip(-2.3,1.2))


def restore(scan,parents,pooled):
    tips,robust = centers(scan,pooled)
    x = np.vstack((scan['root'][:3],tips))
    residual = smooth_bend(scan,pooled,robust)
    r = deconvolve(scan,pooled,robust)
    nodes = np.column_stack([x,np.r_[scan['root'][3],r[:,-1]]])
    a = nodes[parents[1:]]
    line = a[:,None]+t[None,1:-1,None]*(nodes[1:]-a)[:,None]
    long = np.linalg.norm(nodes[1:,:3]-a[:,:3],axis=1)>=2.65
    line[long,:,3] = r[long,1:-1]
    line[long,:,:3] += residual[long]
    return nodes,line
