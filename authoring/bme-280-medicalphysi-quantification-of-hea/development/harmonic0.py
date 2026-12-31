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

