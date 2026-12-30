

def recover(wave):
    # Scalar speed model fitted to both known beats. Choose the source by
    # robust alignment, then take the closest believable deflection.
    c = wave.c
    t = wave.obs(np.ones(6), c['probes']) - 6
    s = np.clip(np.median((c['picks'][:,1:,1]-6)/t.clip(min=3)),.708,3.16)
    times = wave.obs(np.full(6,s),c['foci'])
    score = np.median(abs(times-c['picks'][:,0,1,None]),axis=0)
    f = c['foci'][score.argmin()]
    r = c['picks'] - wave.obs(np.full(6,s),np.r_[f,c['probes']])[:,:,None]
    r = abs(r-np.median(r[:,:,1],axis=1)[:,None,None])
    return f, np.full(6,1/s**2), np.where(r.min(2)<6,r.argmin(2),-1)
