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
    return i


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
    valid = np.isfinite(pixels[...,0])
    obs = np.nan_to_num(pixels)
    perturb = np.vstack([np.zeros(9),np.diag(SCALE*1.e-5)])
    order = 4
    D = derivatives(n,order)
    smooth_sd = np.array([.019,.016,.011,.014,.013,.014,.013,.023,.023])
    # Encoder discontinuities have broad common support across coordinates.
    h = np.diff(enc,axis=0) / SCALE
    D2 = derivatives(len(h),2)
    gram = D2.T @ D2
    shock = np.zeros(len(h),dtype=bool)
    # Compare each step to a smooth leave-one-out prediction. Downweight
    # shared discontinuities, refit and recheck adjacent frames.
    precision = np.full(len(h),1/.034**2)
    matrix = gram/.019**2 + np.diag(precision)
    C = np.linalg.inv(matrix)
    for _ in range(15):
        residual = h - C @ (precision[:,None]*h)
        correction = np.maximum(1-np.diag(C)*precision,1.e-6)
        var = .034**2 + np.diag(C)/correction
        dev = np.mean(residual**2,axis=1)/correction**2/var
        dev[shock] = 0
        j = np.argmax(dev)
        if dev[j] < 7:
            break
        shock[j] = True
        # Rank-one downdate of the information matrix.
        dw = precision[j] - 1/.53**2
        C += np.outer(C[:,j], C[:,j]) * (dw/(1-dw*C[j,j]))
        precision[j] -= dw
    deglitched = enc.copy()
    deglitched[1:] -= np.cumsum(residual * shock[:,None] * SCALE,axis=0)
    start = synchronize(pixels,deglitched,f,baseline)
    q = deglitched[start:start+n].copy()
    step = np.diff(enc[start:start+n],axis=0)
    slip = shock[start:start+n-1]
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
        d2 = np.sum(diff**2,axis=-1)
        if it < 4:
            w = v / (1+d2/radius**2) / sigma**2
        else:
            w = v / (1+(d2/(3.5*sigma)**2)**3) / sigma**2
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
