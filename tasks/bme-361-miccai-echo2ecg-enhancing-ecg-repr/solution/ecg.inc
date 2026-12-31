    # Physiology calibration in native diastolic volume and fractional shortening of volume.
    x = features(np.concatenate([cal, query]), np.vstack([rr, query_rr]))
    d,s = study.T
    target = np.c_[d, 1-s/d]
    result = []
    for cols, y in zip(([0,1], [2,3,0]),target.T):
        f = x[:,cols]
        f = (f-f[:len(y)].mean(0))/f[:len(y)].std(0).clip(1e-6)
        f = np.c_[np.ones(len(f)),f.clip(-4,4)]
        a = f[:len(y)]
        w = np.ones(len(y))
        for _ in range(6):
            at = a.T*w
            b = np.linalg.solve(at@a+np.diag([0]+[.4]*len(cols)),at@y)
            error = abs(a@b-y)
            w = np.minimum(1,2.3*max(np.median(error),1e-8)/error.clip(1e-8))
        result.append(f[len(y):]@b)
    d = result[0].clip(52,271)
    return np.c_[d,d*(1-result[1].clip(.15,.84))]


def features(x, rr):
    from scipy.ndimage import gaussian_filter1d
    n = len(x)
    k = rr.shape[1]
    x = x.transpose(0,2,1,3).reshape(n*k,12,-1)
    # Reject conspicuous transients by cross-beat energy.
    x = x/np.maximum(np.std(x[:,:,30:82],axis=2,keepdims=True),.55)
    smooth = gaussian_filter1d(x,1,axis=-1)
    power = np.mean((smooth[:,:,46:67]-.5*(smooth[:,:,24:25]+smooth[:,:,88:89]))**2,axis=1)
    ix = power.argmax(1).clip(1,19)
    row = np.arange(len(ix))
    left,mid,right = (power[row,ix+i] for i in (-1,0,1))
    r = 46+ix+(.5*(right-left)/(2*mid-left-right).clip(1e-6)).clip(-.5,.5)
    # Jointly fit a dilated depolarization complex with arbitrary lead axes.
    t = (np.arange(55)-27)*.004
    a = np.take_along_axis(x,(np.rint(r).astype(int)[:,None,None]+np.arange(-27,28)),2)
    u = np.linspace(.50,1.65,40)
    banks = []
    for shift in np.arange(-3,4)*.00125:
        s = (t[None,:]-shift)/u[:,None]
        bank = np.stack([np.ones_like(s),np.broadcast_to(t,s.shape),
                         np.exp(-.5*((s+.03)/.010)**2),np.exp(-.5*(s/.012)**2),
                         np.exp(-.5*((s-.035)/.014)**2)],axis=2)
        banks.append(np.linalg.qr(bank)[0][:,:,2:])
    bases = np.concatenate(banks,axis=0).transpose(1,0,2).reshape(len(t),-1).astype('f')
    def fit(z):
        p = (z@bases).reshape(len(z),12,len(banks),len(u),3)
        return np.sum(p*p,axis=(1,4)).max(1)
    scores = np.vstack([fit(z) for z in np.array_split(a,20)])
    j = scores.argmax(1).clip(1,len(u)-2)
    left,mid,right = (scores[row,j+i] for i in (-1,0,1))
    width = (u[j]+(u[1]-u[0])*(.5*(right-left)/(2*mid-left-right).clip(1e-7)).clip(-1,1)).reshape(n,k)
    # Repolarization timing from a bank of baseline-orthogonal matched filters.
    t = (np.arange(192)[89:]-56)*.004
    centers = np.arange(.14,.466,.003)
    b = np.stack([np.ones_like(t),t,t**2],axis=1)
    q = np.linalg.qr(b)[0]
    f = np.exp(-.5*((t[:,None]-centers)/.05)**2)
    f -= q@(q.T@f)
    f /= np.linalg.norm(f,axis=0)
    p = (x[:,:,89:]@f.astype('f'))**2
    # Suppress isolated lead bursts, keep coherent signals of either sign.
    p = np.sort(p,axis=1)[:,2:10].sum(axis=1)
    peak = (centers[p.argmax(1)]-.004*(r-56)).reshape(n,k)
    # Estimate within-study rate correction using robust pair differences.
    diff = peak[:,:,None]-peak[:,None,:]
    interval = rr[:,:,None]-rr[:,None,:]
    select = (abs(interval)>.025)&(abs(diff)<.035)
    slope = np.median(diff[select]/interval[select]) if select.any() else 0.
    # Isolated premature beats prolong both intervals. Estimate sinus cluster.
    peak -= slope*(rr-1)
    width0 = np.median(width,axis=1,keepdims=True)
    peak0 = np.median(peak,axis=1,keepdims=True)
    normal = (abs(width-width0)<.085)&(abs(peak-peak0)<.023)
    normal |= normal.sum(1,keepdims=True)<2
    # Also handle repeated premature depolarizations if two clusters are present.
    for i in np.flatnonzero(np.ptp(width,axis=1)>.19):
        group = (width[i] < width0[i]-.15)&(peak[i]<peak0[i]-.023)
        if group.sum()>=2 and np.ptp(width[i,group])<.085:
            normal[i] = group
    def center(y):
        return np.sum(y*normal,axis=1)/normal.sum(1)
    median = lambda y: np.median(y,axis=1)
    return np.c_[center(width),median(width),
                 center(peak),median(rr)]
