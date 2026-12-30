

def fit_scan(data, arterial):
    y, psf = _spatial(data)
    sd = float(data['sigma'])
    center,dev = _anchors(data)
    def refine(x, scales):
        for scale in scales:
            pred,J = _response(x,arterial,data)
            e = y-_project(pred,psf)
            r = np.nan_to_num(e)
            w = np.isfinite(e)/np.maximum(1,abs(r)/(1.345*sd*scale))
            reg = (sd/dev)**2
            step = _linear(J,*_normal(w,r,psf),center-x,reg,.005*(scale-1))
            x = _bounds(x+step)
        return x
    def quality(x):
        r = abs(np.nan_to_num(y-_project(_response(x,arterial,data)[0],psf)))/sd
        return (np.where(r<=1.345,r*r,1.345*(2*r-1.345)).sum((1,2))
                + ((x-center)**2/dev**2).sum((1,2)))
    estimates=[]
    for offset in [0,-.55,.55]:
        x = center.copy()
        x[:,:,3] += offset
        x[:,:,4] -= offset*.15
        x = refine(_bounds(x), [6,4,3,2,1.5,1,1,1,1])
        estimates.append(x)
    sel = np.argmin([quality(x) for x in estimates],axis=0)
    x = np.stack(estimates)[sel,np.arange(len(sel))]
    from scipy.ndimage import gaussian_filter1d
    for width in [.021,.011,.008]:
        center[...,5] = gaussian_filter1d(x[...,5],2.,axis=1)
        dev[5] = width
        x = refine(x, [1]*4)
    return _unpack(x,data)
