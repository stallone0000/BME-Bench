from functools import lru_cache
from scipy.ndimage import gaussian_filter1d

_T = np.arange(32)
_C, _R, _S = [v.ravel()[:, None] for v in np.meshgrid(
    np.arange(1.5, 30, .5), np.arange(1.5, 8.1, .75), [.30, .60, .82, 1.])]
_B = np.clip((1 - abs(_T-_C)/_R)/_S, 0., 1.)
_B /= _B.max(axis=1, keepdims=True)


@lru_cache(maxsize=24)
def blurred(s):
    return gaussian_filter1d(_B, s, axis=1, mode='constant')


def recover(case, shifts):
    hu = case["hu"]
    y = (hu-45) / case["blood"][:, :, None]
    sigma = case["noise"]/case["blood"]
    ok = np.isfinite(y)
    y = np.where(ok, y, 1.)
    # Recover the local enhancement trend despite transient low-contrast segments.
    x = (_T-15.5)/16
    m = np.ones_like(y)
    for _ in range(4):
        z = (m-y)/sigma[:, :, None]
        w = ok * np.exp(-.5*(np.maximum(z, -4)/1.8)**2)
        a = w.sum(2) + 2
        b = w@x
        c = w@(x*x) + 10
        rhs = (y-1)*w
        r0 = rhs.sum(2)
        r1 = rhs@x
        det = a*c-b*b
        m = 1+((r0*c-r1*b)/det)[:, :, None]+((r1*a-b*r0)/det)[:, :, None]*x
    v = np.clip(1-y/m, -.22, 1.12)
    # Replace isolated spikes and fill gaps locally for the difference image.
    from scipy.ndimage import median_filter
    typical = median_filter(v, size=(1,1,3))
    good = ok & (abs(v-typical) < np.maximum(.28, 4*sigma[:,:,None]))
    filt = lambda a: gaussian_filter1d(a, .9, axis=2)
    smooth = filt(v*good)/np.maximum(filt(good.astype(float)), .01)
    v = np.where(good, v, smooth)
    prec = sigma[:,:,None]**-2
    # Balance different axial resolutions before testing for transient deficits.
    spread = case["psf"]
    common = np.stack([gaussian_filter1d(v[:,i], np.sqrt(.55 + spread.max()**2-spread[i]**2), axis=1)
                       for i in range(2)],axis=1)
    sd = np.linalg.norm(sigma, axis=1)[:, None]
    excess = np.maximum(common-common[:,::-1],0)
    suspect = excess/(.92*sd[:,None])
    w = prec/(1+suspect**4)
    obs = (w*v).sum(1)/w.sum(1)
    # Correct selection bias in the absence of unilateral flow deficits.
    obs += .092*sd
    phi = blurred(round(float(spread.mean()), 1))
    norm = np.sqrt((phi*phi).sum(1))
    response = obs @ phi.T / norm
    best = response.argmax(1)
    ii = np.arange(len(best))
    scale = response[ii, best]/norm[best]
    kernels = np.stack([blurred(round(float(s), 1))[best] for s in spread], axis=1)
    # Joint nonlinear refit of amplitude with uncertain background and partial observations.
    k2 = kernels**2
    for _ in range(3):
        diff = (v - scale[:,None,None]*kernels)/sigma[:,:,None]
        robust = w*(.25+.75*good)/(1+(diff/3.0)**2)
        scale = (robust*(v+.094*sd[:,None])*kernels).sum((1,2))/np.maximum((robust*k2).sum((1,2)), 1e-8)
    bilateral = ((v*kernels).sum(2)/np.sqrt(k2.sum(2))/sigma).min(1)
    strength = scale*norm[best]/(.5*sd[:,0])
    keep = (bilateral > 3.05) & (strength > 4.85) & (scale > .134)
    scale = np.where(keep, np.minimum(1., scale), 0)
    return scale[:, None]*_B[best]
