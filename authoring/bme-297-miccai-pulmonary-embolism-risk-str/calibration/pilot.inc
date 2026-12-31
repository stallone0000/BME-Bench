from functools import lru_cache
from scipy.ndimage import gaussian_filter1d

_T = np.arange(32)
_C, _R, _S = [v.ravel()[:, None] for v in np.meshgrid(
    np.arange(1.5, 30, .5), np.arange(1.5, 8.1, .75), [.43, .78, 1.])]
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
    v = np.clip(1-y/m, -.21, 1.1)
    sd = np.linalg.norm(sigma, axis=1)[:, None]
    prec = ok / sigma[:, :, None]**2
    # Evidence from both views, asymmetrically limiting transient dark artifacts.
    weight = prec/np.maximum(prec.sum(1, keepdims=True), 1)
    avg = (weight*v).sum(1)
    small = np.where(ok, v, np.inf).min(1)
    large = np.where(ok, v, -np.inf).max(1)
    offset = np.maximum(0., large-small-.9*sd)
    obs = np.maximum(small, avg-.6*offset) + .085*sd
    obs = np.where(ok.all(1), obs, .90*avg)
    obs = np.where(ok.any(1), obs, 0.)
    # Shared support search on the acquisition scale.
    phi = blurred(round(float(case["psf"].mean()), 1))
    norm = np.sqrt((phi*phi).sum(1))
    response = obs @ phi.T / norm
    best = response.argmax(1)
    ii = np.arange(len(best))
    scale = response[ii, best]/norm[best]
    # Robust two-view amplitude refinement with localized background subtraction.
    kernels = np.stack([blurred(round(float(s), 1))[best] for s in case["psf"]], axis=1)
    for _ in range(3):
        diff = (v - scale[:, None, None]*kernels)/sigma[:, :, None]
        w = prec / (1 + (diff/np.where(diff>0, 1.9, 2.8))**2)
        scale = (w*v*kernels).sum((1,2))/np.maximum((w*kernels*kernels).sum((1,2)), 1e-8)
    matched = (prec*v*kernels).sum(2)/np.sqrt(np.maximum((prec*kernels**2).sum(2), 1e-8))
    strength = (scale*norm[best])/(.5*sd[:, 0])
    keep = (matched.min(1) > 2.2) & (strength > 4.4) & (scale > .115)
    scale = np.where(keep, np.minimum(1., scale), 0)
    return scale[:, None]*_B[best]
