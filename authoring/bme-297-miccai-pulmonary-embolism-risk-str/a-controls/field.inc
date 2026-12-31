
from scipy.ndimage import gaussian_filter1d, median_filter, maximum_filter1d
def recover(case, shifts):
    # Robust trend and precision-weighted cross-pass consensus.
    y = (case["hu"]-45)/case["blood"][:,:,None]
    sigma = case["noise"]/case["blood"]
    ok = np.isfinite(y)
    y = np.nan_to_num(y, nan=1.)
    x = np.linspace(-1, 1, 32)
    trend = np.ones_like(y)
    for _ in range(5):
        z = (y-trend)/sigma[:,:,None]
        w = ok/(1+(z/2.2)**2)
        a = w.sum(2) + 3
        b = w@x
        c = w@(x*x)+7
        h = (y-1)*w
        det = a*c-b*b
        t = (c*h.sum(2)-b*(h@x))/det
        m = (a*(h@x)-b*h.sum(2))/det
        trend = 1+t[:,:,None]+m[:,:,None]*x
    v = np.clip(1-y/trend,-.20,1.10)
    med = median_filter(v,size=(1,1,3))
    v = np.where((np.abs(v-med)>4*sigma[:,:,None]) & ok, med, v)
    # Downweight persistent disagreement in the darker acquisition.
    prec = ok / sigma[:,:,None]**2
    delta = gaussian_filter1d((v[:,0]-v[:,1])*ok.all(1), 1., axis=1)
    err = np.stack([delta,-delta],axis=1)
    s = np.linalg.norm(sigma, axis=1)[:,None,None]
    prec /= 1 + (np.maximum(err,0)/(.95*s))**4
    weights = prec/np.maximum(prec.sum(1,keepdims=True),1e-9)
    field = (weights*v).sum(1).clip(0,1)
    # Joint projected robust deconvolution with sparsity and roughness penalties.
    kernels = np.stack([gaussian_filter1d(np.eye(32), p, axis=1, mode='constant')
                        for p in case["psf"]])
    for _ in range(18):
        diff = field[None]@kernels - v.transpose(1,0,2)
        grad = (np.clip(diff,-.18,.18)*weights.transpose(1,0,2)@kernels).sum(0)
        roughness = field-gaussian_filter1d(field, 1.1, axis=1)
        field = (field-.85*(grad + .15*roughness + .006)).clip(0,1)
    # Hysteresis with bilateral evidence for weak lesions.
    peak = maximum_filter1d(field, 9, axis=1)
    corroboration = gaussian_filter1d(v*ok, 1.25, axis=2).min(1)
    keep = ((peak > np.maximum(.122, 1.39*s[:,0])) &
            (maximum_filter1d(corroboration,9,axis=1) > .85*s[:,0]))
    return np.where(keep & (field > .036), np.minimum(1.,field*1.093), 0.)
