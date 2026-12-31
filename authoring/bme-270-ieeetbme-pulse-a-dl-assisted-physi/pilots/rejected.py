def condition(A, y, reference, points):
    # Estimate electrode offsets and slow slopes from the quiet ends.
    t = np.arange(y.shape[1])
    line = ((t-2.5)/(len(t)-6))[None,:]
    v = y - (1-line)*y[:,:6].mean(1,keepdims=True)-line*y[:,-6:].mean(1,keepdims=True)
    U,s,_ = np.linalg.svd(A,full_matrices=False)
    H = (U*(s*s/(s*s+3e-6)))@U.T
    noise = np.median(np.abs(np.diff(v,axis=1)))*1.05
    from scipy.ndimage import gaussian_filter1d
    # Estimate burst residuals on a longer clock and correct for leverage.
    smoothed = gaussian_filter1d(v,1.45,axis=1)
    burst = np.zeros_like(v)
    scale = noise*np.sqrt(np.maximum(.03,1-H.diagonal()))[:,None]
    for radius in (4,2,1.6,1.5,1.5,1.5,1.5,1.5):
        residual = smoothed - H@(smoothed-burst)
        burst = residual*(1-np.exp(-(residual/(radius*scale+1e-12))**4))
    corrected = v-burst
    corrected[:,:6] = corrected[:,-6:] = 0
    return gaussian_filter1d(H@corrected,.92,axis=1)
