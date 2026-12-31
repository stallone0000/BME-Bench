import numpy as np
from scipy import ndimage as nd
from scipy.special import expit


def residual(ct, spacing):
    # Estimate a slowly varying background using redescending weights.
    z,y,x = [i.astype('f') for i in np.ogrid[tuple(slice(-1,1,complex(0,n)) for n in ct.shape)]]
    X = np.stack(np.broadcast_arrays(1+0*x,x,y,z,x*y,x*x,y*y,x**3,y**3,x*x*y,x*y*y),-1).reshape(ct.size,-1)
    sm = nd.gaussian_filter(ct, .95)
    b = np.full(ct.size, np.median(sm), 'f')
    for scale in (17,12,10,9,9,9):
        w = 1/(1+((sm.ravel()-b)/scale)**4)
        wx = X.T*w
        b = X @ np.linalg.solve(wx@X,wx@ct.ravel())
    r = ct-b.reshape(ct.shape)
    # Suppress the halo of high-contrast tissue.
    metal = np.abs(nd.gaussian_filter(r,.48))>86
    r[nd.maximum_filter(metal,size=3)] = 0
    return r


def signal(ct,marks,spacing):
    residuals = residual(ct,spacing)
    noise = np.median(np.abs(np.diff(residuals,axis=2)))/.954
    sig = np.array([1.45,1.45,1.45])/spacing * np.clip(noise/12,.83,1.24)
    low = nd.gaussian_filter(residuals,sig)
    fine = nd.gaussian_filter(residuals,.55*sig)
    return low + .20*(fine-low), sig


def region(s, marks, k, sig, spacing):
    seed = marks==k
    s = s if k==1 else -s
    peak = np.percentile(s[seed],65)
    if k==2:
        peak *= 1.09
    peak = np.clip(peak,30,55)
    # Estimate plateaus from local seed-connected interiors
    for _ in range(2):
        m = nd.binary_propagation(seed,mask=s>.43*peak)
        core = m & (nd.gaussian_filter(m.astype('f'),sig*1.6)>.78)
        if core.sum()>10:
            peak = np.clip(.5*peak+.5*np.median(s[core])*(1.06 if k==1 else 1.13),30,55)
    # Reject disconnected mimics. Retain narrow curved tracks.
    t = s/peak
    high = nd.binary_propagation(seed,mask=t>.49,structure=nd.generate_binary_structure(3,2))
    if k==2:
        ids = np.where(seed.any((1,2)))[0]
        pos = np.array([np.argwhere(seed[j]).mean(0) for j in ids])
        z,y,x = np.indices(m.shape)
        dist = np.hypot(y-np.interp(z,ids,pos[:,0]), x-np.interp(z,ids,pos[:,1]))
        high |= (dist<3.1)&(t>.42)
    adjacent = nd.maximum_filter(high,size=3)
    s1 = np.where(adjacent, t, -.25)
    soft = expit(11*(s1-.43))
    context = nd.gaussian_filter(soft,sig*1.48)
    f = .72*(s1-.435)+.53*(context-.435)
    return np.where(adjacent, f, -.65)


def encode(ct, marks, spacing, boundary):
    s,sig = signal(ct,marks,spacing)
    a,b = [region(s,marks,k,sig,spacing) for k in (1,2)]
    vals = np.stack([a,b,-np.maximum(a,b)])
    # Express signed margins as normalized affinities
    p = expit(10*vals)
    for i in range(3):
        p[:,marks==i+1] = np.eye(3,dtype='f')[:,i,None]
    return p.astype('f')


def refine(ct, marks, spacing, boundary, logits, edge):
    # Sharpen the semantic field with a geometric confidence correction
    d = logits[:2]-logits[2]
    p = expit(2.6*d)
    reg = nd.gaussian_filter(p,(0,.65,.85,.85))
    delta = 1.5*d + (1.3-.5*boundary)*(reg-.43)*2 + .12*edge
    out = np.concatenate([delta, -delta.max(0,keepdims=True)])
    return out.clip(-4,4).astype('f')
