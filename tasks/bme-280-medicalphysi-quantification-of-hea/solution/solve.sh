#!/bin/bash
set -eu
cat >> /workspace/helpers.py <<'PY'

from scipy.ndimage import gaussian_filter, median_filter
from scipy.special import ndtr


def register(c, edge):
    # Robust translation, followed by inverse mapping of the polar contour.
    b = c['bone']
    shift = np.median(b, axis=1)
    for _ in range(4):
        d2 = ((b-shift[:,None])**2).sum(-1)
        w = np.minimum(1., .64/np.maximum(d2,1.e-8))
        shift = (w[...,None]*b).sum(1)/w.sum(1)[:,None]
    a = edge.shape[-1]
    angle = np.arange(a)*2*np.pi/a
    dx, dy = shift.T[:,:,None,None]
    co, si = np.cos(angle), np.sin(angle)
    radius = c['plan']+edge
    x, y = radius*co-dx, radius*si-dy
    # Subtract planning radius at each displaced angle before resampling.
    q = np.arctan2(y*co-x*si,x*co+y*si)*a/(2*np.pi)
    i = np.floor(q).astype(int)
    j = (i+np.arange(a))%a
    p = c['plan']
    def take(k):
        return np.take_along_axis(p[None],(j+k)%a,-1)
    t = q-i
    interp = take(0) + .5*t*((take(1)-take(-1)) + t*(
        2*take(-1)-5*take(0)+4*take(1)-take(2) +
        t*(-take(-1)+3*take(0)-3*take(1)+take(2))))
    value = np.hypot(x,y)-interp
    near = np.roll(value,-1,-1)
    return value + abs(q)*(np.where(q>0,np.roll(value,1,-1),near)-value)


def blur(x, scale):
    return gaussian_filter(x,(0,scale,scale),mode=('nearest','reflect','wrap'))


def smooth_fill(c, raw, ok, scale):
    # Spatial estimates, then fill through time relative to the planning contour.
    wt = blur(ok.astype(float), scale)
    base = blur(raw*ok,scale)/wt.clip(.001)
    for s in [1.7,3.,5.]:
        den = blur(ok.astype(float),s)
        base = np.where(wt>.1,base,blur(raw*ok,s)/den.clip(.001))
        wt = np.maximum(wt,den)
    error = raw-base
    good = ok/(1+(error/.65)**4)
    den = blur(good,scale)
    est = blur(raw*good,scale)/den.clip(.001)
    base = np.where(den>.12,est,base)
    t = c['fx'][:,None,None]
    confid = np.minimum(den*2,1.)
    slope = (confid*t*base).sum(0)/(confid*t*t).sum(0).clip(.01)
    residual = base - slope*t
    loc = blur(confid*residual,3.)/blur(confid,3.).clip(.01)
    blend = np.clip(den*3,0,1)
    return blend*base+(1-blend)*(slope*t+loc)


def prepare(c):
    v = 1.+np.nan_to_num(c['hu'],nan=-1000.)/1000
    ok = np.isfinite(c['hu'][...,0])
    lo = blur(v[...,-7:].mean(-1),1.45)/blur(ok.astype(float),1.45).clip(.01)
    hi = blur(v[...,:5].mean(-1),1.45)/blur(ok.astype(float),1.45).clip(.01)
    v = (v-lo[...,None])/(hi-lo).clip(.75,1.25)[...,None]
    s = c['sigma'][:,None,None,None]
    m = (c['mask']-c['plan'])[None,...,None]
    a = c['plastic'][None,...,None]
    r = c['offset']
    shell = a*(ndtr((m+c['thickness']-r)/s)-ndtr((m-r)/s))
    clean = v-shell
    k = np.argmax(np.cumsum(clean-.5,-1),-1).clip(0,len(r)-2)
    h = np.take_along_axis(clean,k[...,None]+np.arange(2),-1)
    initial = r[k]+((h[...,0]-.5)/(h[...,0]-h[...,1]).clip(.01)).clip(0,1)
    return v,ok,s,m,a,r,np.where(ok,initial,0.)
def correct(c):
    # Identify coherent radial modes from data away from the interfaces.
    # Regress sine/cosine coefficients on each row, with axial regularity.
    from scipy.ndimage import gaussian_filter1d
    r = c['plan'][...,None] + c['offset']
    Z,A,N = r.shape
    sel = np.r_[0:7,26:33]
    x = r[...,sel].reshape(Z,-1)
    out = np.empty_like(c['hu'])
    def center(u):
        v = u.reshape(Z,A,2,7,-1)
        return (v-v.mean(axis=3,keepdims=True)).reshape(Z,A*14,-1)
    def design(x, w):
        t = x[...,None]*np.array(w)
        return np.concatenate((np.cos(t),np.sin(t)),axis=-1)
    # The residual has zero sum within each side of each profile.
    # A gridded spectrum gives its correlation with centred harmonics.
    index = np.rint(10*(x.ravel()-x.min())).astype(int)
    length = 16384
    freq = np.fft.rfftfreq(length,.1)*2*np.pi
    norm = (1.-np.sinc(3.5*freq/np.pi)**2 / np.sinc(.5*freq/np.pi).clip(.01)**2)
    norm = np.where((freq>.45)&(freq<1.92),norm.clip(.2),np.inf)
    for k,h in enumerate(c['hu']):
        weight = np.repeat(np.isfinite(h[...,0]),14,axis=1)[...,None]
        y = center(np.nan_to_num(h[...,sel]))
        residual = y
        w = []
        for _ in range(5):
            grid = np.bincount(index,weights=residual.ravel())
            power = abs(np.fft.rfft(grid,length)/x.size)**2/norm
            if power.max()<80:
                break
            w.append(freq[power.argmax()])
            b = center(design(x,w))
            bt = (b*weight).transpose(0,2,1)
            gram = gaussian_filter1d(bt@b,1.25,axis=0)
            obs = gaussian_filter1d(bt@y,1.25,axis=0)
            coef = np.linalg.solve(gram+1.1*np.eye(len(w)*2),obs)
            residual = y-weight*(b@coef)
        out[k] = h
        if w:
            out[k] -= (design(r.reshape(Z,-1),w)@coef).reshape(r.shape)
    return dict(c,hu=out)


def deblend(c):
    v, ok, s, m, a, r, edge = prepare(c)
    v,s,m,a,r,edge = (q.astype(np.float32) for q in (v,s,m,a,r,edge))
    # Two constrained fits. One has a gap and an uncertain nominal shell
    # position. In contact the shell moves with the external contour.
    best = np.inf
    result = edge.copy()
    for contact in [False,True]:
        skin = edge[...,None].copy()
        if contact:
            skin = np.maximum(skin,m-.1)
        shift = np.zeros_like(skin)
        gain = np.zeros_like(skin)
        for i in range(5):
            inner = skin+.1 if contact else m+shift
            x = (skin-r)/s
            y = (inner-r)/s
            z = y+float(c['thickness'])/s
            sheet = ndtr(z)-ndtr(y)
            tissue = ndtr(x)
            res = v-tissue-(a+gain)*sheet
            if i == 4:
                cost = (res**2).sum(-1)+(
                    .37*shift**2 + 2.4*gain**2 +
                    .36*(np.minimum(0,skin-m+.12)**2 if contact else
                         np.maximum(0,skin-inner)**2))[...,0]
                result = np.where(cost<best,skin[...,0],result)
                best = np.minimum(cost,best)
                break
            grad = .39894228/s*np.exp(-.5*x*x)
            wall = .39894228/s*(a+gain)*(np.exp(-.5*z*z)-np.exp(-.5*y*y))
            if contact:
                grad += wall
            else:
                shift += ((res*wall).sum(-1,keepdims=True)-.37*shift)/(
                    .37+(wall**2).sum(-1,keepdims=True))
            # Schur complement for skin location and uncertain material fill.
            g = (grad*sheet).sum(-1,keepdims=True)
            b = (sheet*sheet).sum(-1,keepdims=True)+2.4
            d = (res*sheet).sum(-1,keepdims=True)-2.4*gain
            step = ((grad*res).sum(-1,keepdims=True)-g*d/b)/(
                .002+(grad*grad).sum(-1,keepdims=True)-g*g/b)
            gain += (d-g*step)/b
            skin += np.clip(step,-1.,1.)
    return np.where(ok,result,0.),ok


def regularize(c, raw, ok):
    base = smooth_fill(c,raw,ok,1.)
    # Thin-plate penalty on the change field. Free axial endpoints and
    # periodic angular coordinates. Borrow local motion from other fractions
    # through a trend plus smooth scan residual.
    t = c['fx'][:,None,None]
    y = base
    for outer in range(3):
        conf = ok/(1+((raw-y)/.63)**4)
        slope = (conf*t*y).sum(0)/(conf*t*t).sum(0).clip(.01)
        pred = t*slope
        pred += blur(conf*(y-pred),2.7)/blur(conf,2.7).clip(.01)
        for _ in range(24):
            d = np.roll(y,1,2)+np.roll(y,-1,2)-2*y
            grad = np.roll(d,1,2)+np.roll(d,-1,2)-2*d
            e = np.diff(y,n=2,axis=1)
            grad[:,:-2] += .8*e
            grad[:,1:-1] -= 1.6*e
            grad[:,2:] += .8*e
            y = y+.080*(conf*(raw-y)+.125*(pred-y)-.66*grad)
    return y


def recover(case):
    case = correct(case)
    edge, ok = deblend(case)
    rough = smooth_fill(case,edge,ok,.9)
    raw = register(case,np.where(ok,edge,rough))
    return case['plan'] + regularize(case,raw,ok)
PY
