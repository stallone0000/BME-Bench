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


def extract_spot_traces(stack,codes,n_active,psf,gains,mixing,read_noise,mask):
    cube = calibrate(stack,gains,mixing)
    noise = (np.sqrt(np.median(stack,axis=(0,2,3)).clip(0)+read_noise**2)/gains).astype('f')
    # Local spectral matching followed by independent robust 3D PSF fits.
    q,j = seeds(cube,codes,psf,noise)
    q,a,mid,den = fit(cube,q,j,psf,codes,noise,7)
    ok,support = quality(a,j,mid,den,codes,noise)
    ok &= (j<n_active) & (mask[tuple(np.floor(q+.5).astype(int).T)]>0)
    # Confidence-ordered suppression only for competing explanations.
    rank = (np.minimum(a,mid[:,None])*support).sum(1)
    tree = cKDTree(q*[2,1,1])
    for k in rank.argsort()[::-1]:
        if not ok[k]:
            continue
        near = np.array(tree.query_ball_point(tree.data[k],2.15))
        shared = (support[near]&support[k]).sum(1)
        ok[near[shared>=2]] = False
        ok[k] = True
    vals = np.where(support,np.clip(a,.6*mid[:,None],1.35*mid[:,None]),0)
    est = (vals.sum(1)/support.sum(1).clip(1))*1.05
    return np.c_[q[ok],codes[j[ok]]*est[ok,None]]
