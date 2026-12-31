def condition(A, y, reference, points):
    # Estimate electrode offsets and slow slopes from the quiet ends.
    t = np.arange(y.shape[1])
    line = ((t-2.5)/(len(t)-6))[None,:]
    v = y - (1-line)*y[:,:6].mean(1,keepdims=True)-line*y[:,-6:].mean(1,keepdims=True)
    U,s,_ = np.linalg.svd(A,full_matrices=False)
    H = (U*(s*s/(s*s+3e-6)))@U.T
    noise = np.median(np.abs(np.diff(v,axis=1)))*1.05
    w = v.copy()
    for threshold in [7,4,3,2.5,2.5,2.5]:
        pred = H@w
        w = pred+np.clip(v-pred,-threshold*noise,threshold*noise)
    w[:,:6] = w[:,-6:] = 0
    from scipy.ndimage import gaussian_filter1d
    return gaussian_filter1d(H@w, .92,axis=1)
