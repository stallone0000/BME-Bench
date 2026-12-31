def encode(beats):
    # Conventional time and frequency descriptors without spatial polarity
    x = beats.mean(1)[:,:,42:81]
    spectrum = np.abs(np.fft.rfft(x,axis=-1))
    energy = np.sqrt((x*x).sum(-1))
    bands = [np.linalg.norm(spectrum[:,:,a:b],axis=2) for a,b in [(0,2),(2,5),(5,9),(9,20)]]
    features = np.hstack([energy,np.ptp(x,axis=-1),*bands])
    features -= features.mean(0)
    features /= features.std(0)+1e-6
    return features[:,:24],features
