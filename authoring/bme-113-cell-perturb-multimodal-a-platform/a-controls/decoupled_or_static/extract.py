from scipy.ndimage import gaussian_filter, maximum_filter

def extract_spot_traces(stack,codes,n_active,psf,gains,mixing,read_noise,mask):
    cube = (stack-gaussian_filter(stack,(0,0,4,4)))/gains[None,:,None,None]
    cube = gaussian_filter(cube,(0,0,.75,.75)).clip(0)
    power = np.linalg.norm(cube,axis=1)
    q = np.argwhere((power==maximum_filter(power,3)) & (power>32) & (mask>0))
    signal = cube[q[:,0],:,q[:,1],q[:,2]]
    score = signal@codes.T / (2*np.linalg.norm(signal,axis=1)[:,None])
    ids = score.argmax(1)
    keep = (ids<n_active)&(score.max(1)>.80)
    return np.c_[q[keep],signal[keep]]
