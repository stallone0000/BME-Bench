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


def shape(scan,pool,robust,x,p):
    A = scan['proj']
    y = np.einsum('evtk,tm->emvk',pool['bend'],wave)/8
    noise = .32**2/pool['mass']/8
    prior = np.array([.50,.18,.071,.027,.015,.010])
    result = []
    for i,sd in enumerate(prior):
        var = noise + (.045**2 if i==0 else 0)
        w = (.04+.96*robust if i==0 else 1)/var
        for _ in range(3 if not i else 1):
            coef = back(A,y[:,i],w,1/sd**2)
            error = np.einsum('ej,vkj->evk',coef,A)-y[:,i]
            w = (.09+.91*robust)/var/(1+(error**2).sum(-1)/(7*var))
        result.append(coef)
    bend = np.einsum('tm,mek->etk',wave,np.array(result))
    bend[np.linalg.norm(x[1:]-x[p[1:]],axis=1)<2.65]=0
    return bend


def lumen(scan,pool,robust):
    # Estimate relative gains from all proximal log measurements.
    y = scan['start_r']
    delta = (y-y.mean(1,keepdims=True)).mean(0)
    gain = delta+y[0].mean()-np.log(scan['root'][3])
    val = pool['logr']-gain[None,:,None]
    mass = pool['mass']
    base = 1/(.012**2+.09**2/mass/17)
    weights = base*(.045+.955*robust)
    for _ in range(3):
        level = val.mean(-1)
        diff = level-np.average(level,axis=1,weights=weights)[:,None]
        weights = base*(.065+.935*robust)/(1+(diff/.041)**2)
    # Separate smoothly tapering background and a localized narrowing
    # using penalized fits in measured space with profiling of the background.
    H = scan['psf']
    X = np.stack([np.ones_like(t),t-.5,*np.sin(np.pi*np.arange(1,4)[:,None]*t)],axis=1)
    m,s = np.meshgrid(np.linspace(.19,.81,41),np.geomspace(.038,.13,11))
    G = -np.exp(-.5*((t[:,None]-m.ravel())/s.ravel())**2)
    G -= (1-t[:,None])*G[0]+t[:,None]*G[-1]
    W = weights/weights.sum(1,keepdims=True)
    blur = np.einsum('ev,vij->eij',W,H)
    obs = np.einsum('ev,evt->et',W,val)
    D = blur@X
    pinv = np.linalg.solve(D.transpose(0,2,1)@D+np.diag([0,.003,.14,.24,.35]),D.transpose(0,2,1))
    P = np.eye(17)-D@pinv
    B = blur@G
    r = (P@obs[...,None])[...,0]
    numerator = np.einsum('eti,et->ei',B,r).clip(min=0)
    denom = np.einsum('eti,eti->ei',B,P@B)+.001
    index = np.argmax(numerator**2/denom,axis=1)
    ix = np.arange(len(obs)),index
    amp = (numerator[ix]/denom[ix]).clip(max=1.12)
    amp[numerator[ix]*amp<.004]=0
    signal = amp[:,None]*G[:,index].T
    baseline = X@pinv@(obs[...,None]-blur@signal[...,None])
    rad = baseline[...,0]+signal
    ids = np.flatnonzero(scan['degree'])[1:]-1
    rad[ids,-1] = .25*rad[ids,-1]+.75*(y[1:]-gain).mean(1)
    return np.exp(rad).clip(.1,3.5)


def restore(scan,parents,pooled):
    tips,robust = centers(scan,pooled)
    x = np.vstack((scan['root'][:3],tips))
    residual = shape(scan,pooled,robust,x,parents)
    r = lumen(scan,pooled,robust)
    nodes = np.column_stack([x,np.r_[scan['root'][3],r[:,-1]]])
    a = nodes[parents[1:]]
    line = a[:,None]+t[None,1:-1,None]*(nodes[1:]-a)[:,None]
    long = np.linalg.norm(nodes[1:,:3]-a[:,:3],axis=1)>=2.65
    line[long,:,3] = r[long,1:-1]
    line[:,:,:3] += residual
    return nodes,line
