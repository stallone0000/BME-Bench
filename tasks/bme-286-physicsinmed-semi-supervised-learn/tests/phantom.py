"""Coronal ray lengths, tracer kinetics and two count protocols."""
import numpy as np
from scipy.ndimage import gaussian_filter

# widths in pixels, count scale, respiratory range, focus probability,
# calibration amplitude, overlap, binding shift, renal shift
SITES = [
    (1.15,1.30,5,1,.20,.18,0, .05, .10),
    (1.55,1.18,4,2,.32,.23,1,-.10, .12),
    (1.32,1.60,5,2,.55,.20,0, .12,-.20),
    (1.10,1.25,3,2,.50,.16,1, .15, .22),
    (1.60,1.48,6,1,.40,.28,1,-.18, .05),
    (1.40,1.16,4,2,.68,.25,0, .18,-.10),
    (1.24,1.32,3,1,.65,.24,1,-.15,-.20),
    (1.42,1.52,5,2,.25,.22,0, .10, .27),
    (1.55,1.35,4,2,.50,.26,1, .00,-.24),
    (1.16,1.50,4,1,.60,.19,0,-.20, .18),
    (1.48,1.26,3,2,.35,.21,1, .22, .00),
    (1.28,1.43,6,2,.60,.29,0,-.12, .24),
]
L,U,Q = 48,48,80
V = 3


def anatomy(rng, n, overlap):
    r,c = np.ogrid[:56,:40]
    r,c = r[None], c[None]
    def jitter(s):
        return rng.normal(0,s,(n,1,1)).clip(-2*s,2*s)
    scale = 1+jitter(.044)
    def length(y,x,h,w,d):
        return 2*d*np.sqrt(np.maximum(0,1-((r-y)/h)**2-((c-x)/w)**2))
    body = length(31,19.5,24,17*scale,11*scale)
    body = np.maximum(body,length(8,19.5,6,7,7))
    def organ(y,x,h,w,d):
        s = scale+jitter(.07)
        return length(y+jitter(.63),x+jitter(.65),h*s,w*s,d*s)
    liver = organ(22+overlap,13,6,7,7)
    kidneys = organ(28,12,4.3,2.1,3)+organ(28,27,4.3,2.1,3)
    spleen = organ(22+overlap,28,4,2.8,4)
    pancreas = organ(25-overlap,20,1.6,5.7,2.3)
    salivary = organ(9,15,1.8,1.25,1.7)+organ(9,24,1.8,1.25,1.7)
    bladder = organ(44,20,3,3.2,4.2)
    m = np.stack([liver,kidneys,spleen,pancreas,salivary,bladder],1)
    body = np.maximum(body,m.sum(1)+.35*(m.sum(1)>0))
    return body, m


def kinetics(rng,n,binding,renal):
    # Blood to tissue transfer and washout. Concentrations are percent ID/L.
    b = rng.normal(binding,.24,(n,1))
    k = rng.normal(renal,.34,(n,1))
    blood = .72*np.exp(.38*k)
    avidity = np.exp(b + rng.normal(0,[.26,.32,.30,.34,.35,.44],(n,6)))
    avidity *= np.exp(k*np.array([-.2,.7,-.1,-.2,-.2,.9]))
    transfer = np.array([5,11,7,3.8,12,18])*avidity
    bio = np.array([.025,.039,.031,.05,.038,.14])
    wash = bio*np.exp(.40*k-.26*np.log(avidity))
    def uptake(a,d,t):
        return (np.exp(-d*t)-np.exp(-a*t))/(a-d)
    ga = np.log(2)/1.13
    pet = transfer*uptake(blood+ga,wash+ga,2)
    rest = .48*np.exp(-2*(blood-.72)+rng.normal(0,.025,(n,1)))
    # Integrated activity up to 480 hours including therapy physical decay.
    lu = np.log(2)/159.5
    a = blood*.93+lu
    d = wash*np.array([.9,1.07,.93,1.1,.92,.84])+lu
    integral = ((-np.expm1(-480*d))/d-(-np.expm1(-480*a))/a)/(a-d)
    # 7.4 GBq, 0.133 MeV local energy per decay, unit tissue density.
    dose = transfer*integral*7.4e9*.01*3600*.133*1.60218e-13
    dose *= np.exp(rng.normal(0,.035,dose.shape))
    return np.column_stack((pet,rest)),dose


def shift(x,dy,dx):
    n,h,w = x.shape
    y = np.arange(h)[None,:,None]-dy[:,None,None]
    z = np.arange(w)[None,None,:]-dx[:,None,None]
    ok = (y>=0)&(y<h)&(z>=0)&(z<w)
    return x[np.arange(n)[:,None,None],y.clip(0,h-1),z.clip(0,w-1)]*ok


def case(seed, site):
    rng = np.random.default_rng([seed,site])
    sy,sx,counts,motion,prob,drift,overlap,binding,renal = SITES[site]
    n = L+U+Q
    ct,mask = anatomy(rng,n,overlap)
    activity,truth = kinetics(rng,n,binding,renal)
    u = np.arange(L,L+U)
    q = np.arange(L+U,n)
    idx = np.r_[np.arange(L),np.tile(u,V),u,q,q]
    cut = L+U*V
    ct,mask = ct[idx],mask[idx]
    act = activity[idx]
    # Stable site-dependent recovery curve, outside the known count scaling.
    gain = np.exp(drift*np.cos(site*1.7+np.arange(7)*2.2))
    power = .12*np.sin(site+np.arange(7)*1.35)
    act[cut:] *= gain*(act[cut:]/[1.5,3,2,1,3,4,.48])**power
    n = len(idx)
    pet = np.empty_like(ct)
    sigma = np.empty((n,2))
    exposure = np.empty(n)
    floor = rng.uniform(.5,1.5,n)
    for sl,blur,ex,r,p in [(slice(0,cut),(.85,.85),18,1,.08),
                              (slice(cut,n),(sy,sx),counts,motion,prob)]:
        m = mask[sl]
        a = act[sl]
        size = len(a)
        kidney = m[:,1]*a[:,1,None,None]
        inner = np.maximum(0, np.einsum("noij,no->nij",m[:,:4],a[:,:4])-kidney)
        fixed = np.einsum("noij,no->nij",m[:,4:],a[:,4:6])
        fixed += (ct[sl]-m.sum(1))*a[:,6,None,None]
        dy,dx = rng.integers(-2,3,(2,size))
        breath = rng.integers(-r,r+1,size)
        renal_motion = rng.integers(-r,r+1,size)
        field = shift(inner,dy+breath,dx)+shift(fixed,dy,dx)+shift(kidney,dy+renal_motion,dx)
        hot = np.where(rng.random(size)<p)[0]
        field[hot,rng.integers(21,37,len(hot)),rng.integers(10,30,len(hot))] += rng.uniform(85,260,len(hot))
        field = gaussian_filter(field,(0,*blur),mode='constant',truncate=4.)
        exposure[sl] = 2*ex*rng.uniform(.85,1.15,size)
        sigma[sl] = blur
        pet[sl] = rng.poisson(exposure[sl,None,None]*(field+floor[sl,None,None]))
    # Put each subject's views in different mini-batches.
    views = np.arange(L,L+(V+1)*U).reshape(V+1,U)
    blocks = rng.permuted(views,axis=0)
    extra = np.column_stack([np.arange(L).reshape(4,-1),
                             np.arange(cut+U,n).reshape(4,-1)])
    order = rng.permuted(np.column_stack([blocks,extra]),axis=1).ravel()
    data = dict(ct=ct,pet=pet,mask=mask,exposure=exposure,sigma=sigma,floor=floor)
    return {k:v[order].astype('f') for k,v in data.items()},np.argsort(order),truth[:L],truth[L+U:]
