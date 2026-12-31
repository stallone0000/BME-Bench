from scipy.linalg import solveh_banded

SCALE = np.array([1.,1.,1.6,.05,.05,.05,.05,.05,.05])


def synchronize(pixels, enc, f, baseline):
    # Relative screen flow is much less sensitive to calibration than position.
    n = len(pixels)
    pred = stereo(enc,f,baseline)
    flow = np.diff(pred,axis=0)
    obs = np.diff(pixels,axis=0)
    scores = []
    for i in range(7):
        d = flow[i:i+n-1]-obs
        scores.append(np.nanmean(np.log1p(np.sum(d*d,axis=-1)/4)))
    i = np.argmin(scores)
    return enc[i:i+n].copy()


def derivatives(n,k):
    return np.diff(np.eye(n),n=k,axis=0)


def add_prior(A, g, k, residual, weights):
    # Each diagonal strip is one temporal separation, nine state components.
    stencil = np.diff(np.eye(k+1),n=k,axis=0)[0]
    m = len(residual)
    for i,a in enumerate(stencil):
        g[i:i+m] -= a * weights * residual
        for j in range(i,k+1):
            A[9*(j-i),i:i+m] += (a*stencil[j])*weights


def reconstruct(pixels, enc, f, baseline, sigma):
    n = len(pixels)
    e = synchronize(pixels,enc,f,baseline)
    q = e.copy()
    step = np.diff(e,axis=0)
    valid = np.isfinite(pixels[...,0])
    obs = np.nan_to_num(pixels)
    perturb = np.vstack([np.zeros(9),np.diag(SCALE*1.e-5)])
    order = 4
    D = derivatives(n,order)
    smooth_sd = np.array([.010,.009,.006,.010,.009,.010,.009,.019,.019])
    # Encoder discontinuities have broad common support across coordinates.
    h = step / SCALE
    shock = h[1:-1] - .5*(h[2:] + h[:-2])
    rms = np.sqrt((shock**2).mean(1))
    slip = np.r_[False, (rms>.09)&(rms>np.r_[0,rms[:-1]])&(rms>np.r_[rms[1:],0]),False]
    for it in range(10):
        trial = stereo(q[:,None,:]+perturb,f,baseline)
        pred = trial[:,0]
        J = ((trial[:,1:]-pred[:,None])/1.e-5).reshape(n,9,-1)
        # A label flip acts on both optical heads. Compare complete distal pairs.
        v = valid.copy()
        y = obs.copy()
        cost = np.sum(np.minimum(((pred[:,:,3:5]-y[:,:,3:5])**2).sum(-1),900)
                      *v[:,:,3:5],axis=(1,2))
        alt = np.sum(np.minimum(((pred[:,:,4:2:-1]-y[:,:,3:5])**2).sum(-1),900)
                     *v[:,:,3:5],axis=(1,2))
        flip = alt+8<cost
        y[flip,:,3:5] = obs[flip,:,4:2:-1]
        v[flip,:,3:5] = valid[flip,:,4:2:-1]
        diff = y-pred
        radius = max(2.7*sigma, 10*.5**it)
        w = v / (1+(diff**2).sum(-1)/radius**2) / sigma**2
        JW = J * np.repeat(w.reshape(n,1,-1),2,axis=-1)
        H = JW @ J.swapaxes(-2,-1)
        g = (JW @ diff.reshape(n,-1,1))[...,0]
        A = np.zeros((9*order+1,n,9))
        for k in range(9):
            A[k,:,:9-k] = H.diagonal(-k,axis1=1,axis2=2)
        A[0] += .01
        error = (np.diff(q,axis=0)-step)/SCALE
        weight = np.where(slip[:,None], 1/.53**2, 1/.030**2)
        add_prior(A,g,1,error,weight)
        add_prior(A,g,order,D@(q/SCALE),1/(smooth_sd*max(1,8-2*it))**2)
        delta = solveh_banded(A.reshape(len(A),-1),g.ravel(),lower=True)
        q += delta.reshape(n,9)*SCALE
    q[:,7:] = np.clip(q[:,7:],0,.8)
    return q
