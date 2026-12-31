from functools import lru_cache
from scipy.ndimage import gaussian_filter1d, median_filter, maximum_filter1d
from shadow import correct

_T = np.arange(32)
_C, _R, _S = [v.ravel()[:,None] for v in np.meshgrid(
    np.arange(.5,31,.5), np.arange(1.5,8.1,.5), [.32,.58,.82,1.])]
_B = np.clip((1-abs(_T-_C)/_R)/_S,0.,1.)
_B /= _B.max(1,keepdims=True)


@lru_cache(maxsize=24)
def blurred(s):
    phi = gaussian_filter1d(_B,s,axis=1,mode='constant')
    return phi / np.linalg.norm(phi,axis=1,keepdims=True)


def recover(case, shifts):
    blood = case['blood']
    y = (correct(case)-45)/blood[...,None]
    sig = np.sqrt(case['noise']**2+6**2)/blood
    ok = np.isfinite(y)
    y = np.where(ok,y,1.)
    x = (_T-15.5)/16
    m = np.ones_like(y)
    for _ in range(5):
        z = (m-y)/sig[...,None]
        w = ok/(1+(z/2.15)**2)*np.where(z>2,.13,1.)
        a = w.sum(2)+2
        b = w@x
        c = w@(x*x)+6
        rhs = (y-1)*w
        r0 = rhs.sum(2)
        r1 = rhs@x
        det = a*c-b*b
        m = 1+((r0*c-r1*b)/det)[...,None]+((r1*a-b*r0)/det)[...,None]*x
    v = (1-y/m).clip(-.32,1.2)
    typical = median_filter(v,size=(1,1,3))
    good = ok & (abs(v-typical) < np.maximum(.32,4*sig[...,None]))
    filt = lambda a: gaussian_filter1d(a,.9,axis=2)
    smooth = filt(v*good)/np.maximum(filt(good.astype(float)),.01)
    v = np.where(good,v,smooth)
    spread = case['psf']
    common = np.stack([gaussian_filter1d(v[:,p],np.sqrt(.5+spread.max()**2-spread[p]**2),axis=1)
                       for p in range(2)],axis=1)
    sd = np.linalg.norm(sig,axis=1)[:,None]
    excess = np.maximum(common-common[:,::-1],0)
    suspect = maximum_filter1d(excess,3,axis=2)/(1.22*sd[:,None])
    w = (sig[...,None]**-2)/(1+suspect**5)
    phi = blurred(round(float(spread.mean()),1))
    out = np.zeros_like(v[:,0])
    active = np.arange(len(out))
    for step in range(2):
        # Search for a bilateral residual defect outside the existing cast.
        h,s,ww = v[active],sd[active],w[active]
        obs = (ww*h).sum(1)/ww.sum(1)+.05*s
        obs = np.where(maximum_filter1d(out[active],3,axis=1)>.04,0.,obs)
        response = np.einsum('ij,kj->ik',obs,phi)
        idx = np.argpartition(-response,16,axis=1)[:,:16]
        shapes = _B[idx]
        kernels = np.stack([gaussian_filter1d(shapes,p,axis=-1,mode='constant') for p in spread],axis=2)
        k2 = kernels**2
        precision = ww[:,None]*(.24+.76*good[active,None])
        height = np.ones(idx.shape)*.5
        for t in range(3):
            diff = (h[:,None]-height[...,None,None]*kernels)/sig[active,None,:,None]
            weights = precision if t==0 else precision/(1+(diff/3.5)**2)
            height = (weights*kernels*(h[:,None]+.035*s[:,None,None])).sum((2,3))/np.maximum(
                (weights*k2).sum((2,3)),1e-8)
        fit = kernels*height.clip(0,1)[...,None,None]
        gain = (weights*fit*(2*h[:,None]-fit)).sum((2,3))
        bilateral = ((kernels*h[:,None]).sum(3)/np.sqrt(k2.sum(3))/sig[active,None]).min(2)
        rank = gain - 4*np.maximum(3.-bilateral,0)**2
        best = rank.argmax(1)
        pick = np.arange(len(best)),best
        keep = (height[pick]>.13)&(bilateral[pick]>2.65)&(gain[pick] > 24.+step*4)
        if not keep.any():
            break
        vote = np.exp(.24*(rank-rank.max(1,keepdims=True)))
        vote /= vote.sum(1,keepdims=True)
        mix = vote*height.clip(0,1)
        est = (mix[...,None]*shapes).sum(1)
        est[est<.031] = 0.
        est[est>.966] = 1.
        active = active[keep]
        out[active] = np.maximum(out[active],est[keep])
        v[active] -= (kernels*mix[...,None,None]).sum(1)[keep]
    return out.clip(0,1)
