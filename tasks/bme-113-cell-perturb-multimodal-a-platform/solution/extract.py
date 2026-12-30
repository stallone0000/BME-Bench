import numpy as np
from scipy.ndimage import gaussian_filter, maximum_filter
from scipy.spatial import cKDTree


def calibrate(stack,gains,mixing):
    z,_,h,w = stack.shape
    # Robust smooth pedestal from the low side of the noise distribution.
    def blur(a):
        return gaussian_filter(a,(0,0,4.,4.),truncate=2.5)
    base = blur(stack.mean(0,keepdims=True))
    for _ in range(6):
        dev = np.sqrt(np.maximum(base,0)+9)
        base += blur(np.minimum(stack-base,.75*dev).mean(0,keepdims=True)) + .104*dev
    demix = np.linalg.inv(mixing).astype('f')
    a = np.einsum('ij,zrjhw->zrihw',demix,(stack-base).reshape(z,7,3,h,w))
    return (a.reshape(stack.shape)/gains[None,:,None,None].astype('f')).transpose(1,0,2,3).copy()


def seeds(cube,codes,psf,noise):
    smooth = gaussian_filter(cube,(0,.32,.78,.78))
    peaks = (smooth == maximum_filter(smooth,(1,3,3,3))) & (smooth > noise[:,None,None,None]*1.9)
    q = np.unique(np.argwhere(peaks)[:,1:],axis=0)
    q = q[((q[:,1:]>=6)&(q[:,1:]<np.array(cube.shape[-2:])-6)).all(1)]
    traces = smooth[:,*q.T].T
    # Limit the influence of an isolated bright contaminant.
    cap = np.partition(traces,-3)[:,-3]
    ok = cap>5
    q, traces, cap = q[ok],traces[ok],cap[ok]
    scores = np.minimum(traces,cap[:,None]*1.35)@codes.T
    j = scores.argmax(1)
    best = scores[np.arange(len(j)),j]
    sel = (best>np.maximum(3*cap,26))
    q,j,best = q[sel],j[sel],best[sel]
    if not len(j):
        return q,j
    tree = cKDTree(np.c_[q* [2,1,1],10*j])
    keep = np.ones(len(j),bool)
    for i in best.argsort()[::-1]:
        if keep[i]:
            keep[tree.query_ball_point(tree.data[i],2.7)] = False
            keep[i] = True
    return q[keep],j[keep]


def patch_index(q,shape):
    # Flatten a spatial stencil so batches can use dense linear algebra.
    z,h,w = shape
    off = np.indices((z,7,7)).reshape(3,-1).T-[0,3,3]
    grid = np.rint(q).astype(int)
    grid[:,0] = 0
    pix = grid[:,None]+off
    return pix, pix@np.array([h*w,w,1])


def fit(cube,q,j,psf,codes,noise,steps,restore=None):
    pix,idx = patch_index(q,cube.shape[1:])
    data = cube.reshape(21,-1)[:,idx].transpose(1,0,2).copy()
    if restore is not None:
        d = (pix-q[:,None])/psf
        data += restore[:,:,None]*np.exp(-.5*(d*d).sum(-1))[:,None,:]
    q = q.astype(float)
    bits = codes[j].copy()
    # Alternating trace projection and damped position updates.
    for it in range(steps+1):
        d = (pix-q[:,None])/psf
        g = np.exp(-.5*np.sum(d*d,axis=-1)).astype('f')
        den = (g*g).sum(1)
        a = (data@g[:,:,None])[:,:,0]/den[:,None]
        on = (a*bits).clip(0)
        mid = np.partition(on,-3)[:,-3:-1].mean(1).clip(1)
        if it == steps:
            return q,a,mid,den
        weight = np.minimum(on/(mid[:,None]+1),mid[:,None]/on.clip(1))**1.6
        weight *= bits / (noise[None,:]**1.2)
        obs = (weight[:,None]@data)[:,0,:]
        scale = np.sum(weight*a,axis=1).clip(.01)
        err = obs/scale[:,None]-g
        d = d.astype('f')
        deriv = g[:,:,None]*d
        deriv -= g[:,:,None]*((g[:,None]@deriv)/den[:,None,None])
        J = deriv.transpose(0,2,1)
        step = np.linalg.solve(J@deriv+.04*np.eye(3),J@err[:,:,None])[:,:,0]
        q += .84*step.clip(-.72,.72)*psf
        q = q.clip([0,5,5],np.array(cube.shape[1:])-[1,6,6])


def quality(a,j,mid,den,codes,noise):
    # Evidence for independent on channels relative to local noise and fitted intensity.
    bits = codes[j]
    se = noise[None,:]/np.sqrt(den[:,None])
    sig = a/se
    supported = (sig>3.35)&(a>.36*mid[:,None])&(a<2.28*mid[:,None])&(bits>0)
    on = np.where(bits>0,a,0)
    lower = np.partition(on,-3)[:,-3]
    coherent = (supported.sum(1)>=3) & (lower>.47*mid)
    return coherent, supported


def subtract(cube,q,j,values,psf,codes):
    pix,idx = patch_index(q,cube.shape[1:])
    d = (pix-q[:,None])/psf
    g = np.exp(-.5*(d*d).sum(-1))
    for b,img in enumerate(cube):
        select = codes[j,b]>0
        np.add.at(img.reshape(-1),idx[select],-g[select]*values[select,b,None])


def extract_spot_traces(stack,codes,n_active,psf,gains,mixing,read_noise,mask):
    cube = calibrate(stack,gains,mixing)
    noise = (np.sqrt(np.median(stack,axis=(0,2,3)).clip(0)+read_noise**2)/gains).astype('f')
    residual = cube.copy()
    locations,labels = [],[]
    for stage in range(3):
        q,j = seeds(residual,codes,psf,noise)
        if not len(q):
            break
        q,a,mid,den = fit(residual,q,j,psf,codes,noise,5)
        ok,support = quality(a,j,mid,den,codes,noise)
        ok &= j<n_active
        if not ok.any():
            break
        # Defer competing codes that explain the same peaks.
        rank = (np.minimum(a,mid[:,None])*support).sum(1)
        tree = cKDTree(q*[2,1,1])
        for k in rank.argsort()[::-1]:
            if not ok[k]:
                continue
            near = np.array(tree.query_ball_point(tree.data[k],2.45))
            shared = (support[near]&support[k]).sum(1)
            ok[near[shared>=1]] = False
            ok[k] = True
        values = np.minimum(a.clip(0),1.34*mid[:,None])*support
        subtract(residual,q[ok],j[ok],values[ok],psf,codes)
        locations.append(q[ok])
        labels.append(j[ok])
    q,j = np.vstack(locations),np.concatenate(labels)
    tree = cKDTree(np.c_[q*[2,1,1],10*j])
    keep = np.ones(len(j),bool)
    for k in range(len(j)):
        if keep[k]:
            keep[tree.query_ball_point(tree.data[k],2.1)] = False
            keep[k] = True
    q,j = q[keep],j[keep]
    q,a,mid,den = fit(cube,q,j,psf,codes,noise,0)
    vals = codes[j]*np.minimum(a.clip(0),1.26*mid[:,None])
    # Joint deblending. Update each source against a volume with all its
    # neighbors subtracted. Penalize sharing a readout with a brighter peak.
    for iteration in range(6):
        residual = cube.copy()
        subtract(residual,q,j,vals,psf,codes)
        q,a,mid,den = fit(residual,q,j,psf,codes,noise,2,vals)
        ok,support = quality(a,j,mid,den,codes,noise)
        proposal = codes[j]*np.minimum(a.clip(0),1.33*mid[:,None])
        vals = .75*proposal+.25*vals
        if iteration in (1,3):
            rank = (np.minimum(a,mid[:,None])*support).sum(1)
            tree = cKDTree(q*[2,1,1])
            for k in rank.argsort()[::-1]:
                if not ok[k]:
                    continue
                near = np.array(tree.query_ball_point(tree.data[k],2.0))
                shared = (support[near]&support[k]).sum(1)
                ok[near[shared>=2]] = False
                ok[k] = True
            q,j,vals = q[ok],j[ok],vals[ok]
    vals = np.where(support,np.clip(a,.6*mid[:,None],1.35*mid[:,None]),0)
    est = (vals.sum(1)/support.sum(1).clip(1))*1.09
    # Check co-location independently of total brightness.
    pix,idx = patch_index(q,cube.shape[1:])
    g = np.exp(-.5*(((pix-q[:,None])/psf)**2).sum(-1))
    gradient = g[:,:,None]*(pix-q[:,None])/psf
    gradient -= g[:,:,None]*((g[:,None]@gradient)/(g*g).sum(1)[:,None,None])
    off = (residual.reshape(21,-1)[:,idx].transpose(1,0,2)@gradient)
    off /= ((gradient**2).sum(1)[:,None,:]+.01)*a.clip(10)[:,:,None]
    error = np.linalg.norm(off,axis=2)
    aligned = ((error<.60)&support).sum(1)>=3
    valid = aligned & ok & (mask[tuple(np.floor(q+.5).astype(int).T)]>0)
    return np.c_[q[valid],codes[j[valid]]*est[valid,None]]
