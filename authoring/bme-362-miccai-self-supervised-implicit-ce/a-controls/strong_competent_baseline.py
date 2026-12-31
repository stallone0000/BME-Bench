import numpy as np


def initialize(raw, valid, m0, nav):
    # Bilinear registration has different derivatives on either side of a
    # pixel boundary. Score candidates on both sides before local refinement.
    from scipy.ndimage import shift
    pose = nav.copy()
    for i, (image, v) in enumerate(zip(raw, valid)):
        best = float('inf')
        for dy in (-.23, 0, .23):
            for dx in (-.23, 0, .23):
                candidate = nav[i]+[dy,dx]
                template = shift(m0, candidate, order=1, mode='nearest') * v
                scale = (template*image).sum() / max(1e-8,(template**2).sum())
                score = np.sum((template*scale-image)**2)
                if score < best:
                    best = score
                    pose[i] = candidate
    return pose


def register(raw, valid, m0, navigator):
    # Robust translation alignment with an unknown mean saturation for each shot.
    n, h, w = raw.shape
    rows, cols = np.mgrid[:h,:w]
    pose = navigator.copy()
    for step in range(9):
        dy, dx = (-pose).T
        iy = np.floor(dy).astype(int)
        ix = np.floor(dx).astype(int)
        v = (dy-iy)[:,None,None]
        u = (dx-ix)[:,None,None]
        r = (rows + iy[:,None,None]).clip(0,h-2)
        c = (cols + ix[:,None,None]).clip(0,w-2)
        a,b,d,e = m0[r,c],m0[r,c+1],m0[r+1,c],m0[r+1,c+1]
        top, bottom = a+(b-a)*u, d+(e-d)*u
        model = top + (bottom-top)*v
        avg = (raw*model).sum((1,2),keepdims=True)/(1e-9+(valid*model**2).sum((1,2),keepdims=True))
        residual = raw - avg*model
        weight = valid/(1+(residual/max(.064,.3*.62**step))**2)
        jac = np.stack([avg*(top-bottom),avg*((a-b)*(1-v)+(d-e)*v),model],1).reshape(n,3,-1)
        jw = jac * weight.reshape(n,1,-1)
        stepdir = np.linalg.solve(jw @ jac.transpose(0,2,1)+np.eye(3)*.001,
                                  jw @ residual.reshape(n,-1,1))
        pose += stepdir[:,:2,0].clip(-.25,.25)
    return np.clip(pose, navigator-.32, navigator+.32)


def deghost(raw, valid, m0, poses):
    from scipy.ndimage import shift
    # Detect replicas using support violations, then undo the small mixing.
    out = raw.copy()
    h = raw.shape[1]
    for i, v in enumerate(valid):
        ref = shift(m0, poses[i], mode='nearest', order=1)
        bg = (ref == 0) & v
        image = raw[i]
        den = np.sum(v*ref**2)
        model = image if den == 0 else np.where(v, image, ref*np.sum(image*ref)/den)
        candidates = np.arange(h//5, h-h//5+1)
        templates = np.stack([np.roll(model,k,axis=0)[bg] for k in candidates])
        dot = templates @ image[bg]
        norm = (templates**2).sum(1) + 1e-10
        best = np.argmax(dot**2/norm)
        if dot[best]**2/norm[best] > .003:
            amp = np.clip(dot[best]/norm[best],-.11,.11)
            lag = candidates[best]
            replica = np.roll(model,lag,axis=0)
            out[i] = v*(image - amp*replica + amp**2*np.roll(replica,lag,axis=0))
    return out


from scipy.sparse import csr_matrix, diags
from scipy.sparse.linalg import spsolve


def restore(raw, valid, m0, pose, sd):
    # Graph-regularized, masked subpixel deconvolution per saturation image.
    h,w = m0.shape
    r,c = np.mgrid[:h,:w]
    mask = m0 > 0
    k = mask.sum()
    idx = np.full_like(r,-1)
    idx[mask] = np.arange(k)
    links = []
    for axis in (0,1):
        neighbor = np.roll(idx,1,axis)
        ok = mask & (neighbor>=0)
        links.extend(zip(idx[ok],neighbor[ok]))
    a,b = np.array(links).T
    grad = csr_matrix((np.tile([1.,-1.],len(a)),(np.arange(len(a)).repeat(2),
                      np.ravel(np.column_stack((a,b))))), shape=(len(a),k))
    edge = .12+.88/(1+((m0[mask][a]-m0[mask][b])/.08)**2)
    lap = grad.T@diags(edge)@grad
    out,confidence = [],[]
    for frame,v,(dy,dx) in zip(raw,valid,pose):
        yy,xx = r-dy,c-dx
        z = np.floor(yy).astype(int)
        u = np.floor(xx).astype(int)
        pairs = []
        for i,j in [(z,u),(z+1,u),(z,u+1),(z+1,u+1)]:
            rows = np.arange(h*w).reshape(h,w)
            col = idx[i.clip(0,h-1),j.clip(0,w-1)]
            ok = v & (col>=0)
            weight = (1-abs(i-yy))*(1-abs(j-xx))
            pairs.append((rows[ok],col[ok],weight[ok]*m0[mask][col[ok]]))
        a,b,f = map(np.concatenate,zip(*pairs))
        op = csr_matrix((f,(a,b)),shape=(h*w,k))
        gram = op.T@op
        y = op.T@frame.ravel()
        avg = y.sum()/gram.sum()
        lam = (sd/(.012+.028*(1-avg)))**2
        mat = gram+lam*lap+diags(np.full(k,.0002))
        out.append(spsolve(mat.tocsc(),y+.0002*avg))
        confidence.append(gram.diagonal())
    return np.array(out).T,np.array(confidence).T


def estimate(raw, valid, m0, offsets, navigator, calibration, sigma):
    start = register(raw,valid,m0,initialize(raw,valid,m0,navigator))
    raw = deghost(raw,valid,m0,start)
    pose = register(raw,valid,m0,start).clip(navigator-.32,navigator+.32).clip(-1.8,1.8)
    obs,precision = restore(raw,valid,m0,pose,sigma)
    mask = m0>0
    prior = np.array([.64,.034,.053,.12,0,1.44])
    scale = np.array([.085,.026,.032,.065,.19,.27])
    p = np.tile(prior,(len(obs),1))
    mu = np.r_[0.,calibration[:,0]]
    precision = np.clip(2.2*precision,.04,1.25)
    for it in range(11):
        width = np.column_stack((p[:,5],np.tile(calibration[:,1],(len(p),1))))
        d = offsets[None,:,None]-mu-p[:,None,4:5]
        q = 2*d/width[:,None,:]
        basis = 1/(1+q**2)
        err = 1-obs - (basis*p[:,None,:4]).sum(2)
        deriv = 2*basis**2*q*p[:,None,:4]/width[:,None,:]
        jac = np.concatenate((basis,2*deriv.sum(2,keepdims=True),deriv[:,:,:1]*q[:,:,:1]),2)
        weights = precision/np.sqrt(1+(err/max(2.4*sigma,.08*.56**it))**2)
        jt = (weights[:,:,None]*jac).transpose(0,2,1)
        ridge = (sigma/scale)**2
        lhs = jt@jac + np.diag(ridge+.0001)
        rhs = jt@err[...,None] + (ridge*(prior-p))[...,None]
        p += np.linalg.solve(lhs,rhs)[...,0]
        p = p.clip([.5,0,0,0,-.32,1],[.85,.15,.15,.25,.32,2])
    # Bilateral shrinkage using estimated field and M0 as anatomical guides.
    maps = np.zeros((*mask.shape,6))
    maps[mask] = p
    num = np.zeros_like(maps)
    den = np.zeros_like(m0)
    for i in range(-2,3):
        for j in range(-2,3):
            def near(v):
                return np.roll(v,(i,j),(0,1))
            adj = near(maps)
            cost = ((near(m0)-m0)/.088)**2+((adj[...,0]-maps[...,0])/.047)**2
            weight = np.exp(-.5*cost-.4*(i*i+j*j))*near(mask)
            num += weight[...,None]*adj
            den += weight
    maps[mask] = .25*p+.75*num[mask]/den[mask,None]
    x = maps[mask]
    x[:,1:4] *= np.minimum(1,(1-x[:,0])/(1e-10+x[:,1:4].sum(1)))[:,None]
    maps[mask] = x
    return maps,pose
