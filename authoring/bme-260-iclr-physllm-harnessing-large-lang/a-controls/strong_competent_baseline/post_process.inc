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
    est = (theta[c+15]-theta[c-15])*30/np.pi
    h = np.clip(est,ref[c]-6,ref[c]+6).clip(40,180)
    for i in range(1,len(h)):
        h[i] = np.clip(h[i],h[i-1]-23,h[i-1]+23)
    return h
