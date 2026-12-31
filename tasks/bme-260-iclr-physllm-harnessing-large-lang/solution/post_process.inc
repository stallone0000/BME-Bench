def track(z):
    from scipy.ndimage import gaussian_filter1d
    from scipy.signal import hilbert
    n = len(z)
    x = _detrend(z,120)
    c = np.arange(90,n-89,15)
    frames = np.lib.stride_tricks.sliding_window_view(x,121)[c-60]
    p = abs(np.fft.rfft(frames*np.hanning(121),1800))**2
    bins = np.arange(41,176)
    score = p[:,bins]+.38*p[:,bins*2]
    score /= score.max(1,keepdims=True)+1e-10
    cost = ((bins[:,None]-bins)/15)**2
    path = []
    v = score[0]
    for s in score[1:]:
        a = v[:,None]-cost
        path.append(a.argmax(0))
        v = a.max(0)+s
    ids = [v.argmax()]
    for a in path[::-1]:
        ids.append(a[ids[-1]])
    ref = np.interp(np.arange(n),c,bins[ids[::-1]])
    phase = np.cumsum(ref)*np.pi/900
    d = hilbert(x)*np.exp(-1j*phase)
    theta = phase+np.unwrap(np.angle(gaussian_filter1d(d,7)))
    # Correct harmonic leakage with a local phase-sensitive fit.
    for _ in range(2):
        offsets = np.arange(-25,26)
        ix = c[:,None]+np.array([-15,15])
        idx = ix[...,None]+offsets
        local = theta[idx]
        columns = [np.ones_like(local)]
        for k in (1,2,3):
            columns += [np.cos(k*local),np.sin(k*local)]
        a = np.stack(columns,axis=-2)
        window = np.exp(-.5*(offsets/6.5)**2)
        lhs = (a*window)@a.swapaxes(-1,-2)
        b = np.linalg.solve(lhs+np.eye(7)*.01,(a*window)@x[idx][...,None])[...,0]
        correction = np.arctan2(-b[...,2],b[...,1])
        # A boundary shared by consecutive one-second intervals has one phase.
        new = np.r_[correction[:,0],correction[-2:,1]]
        theta += np.interp(np.arange(n),np.r_[ix[:,0],ix[-2:,1]],new.clip(-.22,.22))
    est = (theta[c+15]-theta[c-15])*30/np.pi
    h = np.clip(est,ref[c]-6,ref[c]+6).clip(40,180)
    for i in range(1,len(h)):
        h[i] = np.clip(h[i],h[i-1]-23,h[i-1]+23)
    return h
