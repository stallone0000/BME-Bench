def synchronize(x, stamps, lab, forces):
    from scipy.linalg import solveh_banded
    t = np.arange(len(x))
    # Robust smoothing of packet times. Penalize clock curvature.
    def smooth(obs):
        ok = np.isfinite(obs)
        y = np.where(ok, obs-t, 0.)
        band = np.zeros((3,len(t)))
        band[0] = 6
        band[0,[0,1,-2,-1]] = [1,5,5,1]
        band[1] = -4
        band[1,[0,-2]] = -2
        band[2] = 1
        w = ok.astype(float)
        for width in [8,5,3,2.6,2.6,2.6]:
            lhs = band*540000
            lhs[0] += w
            z = solveh_banded(lhs,w*y,lower=True)
            w = ok/(1+((z-y)/width)**4)
        # Bound the slope even near extrapolated ends.
        drift = np.r_[0,np.cumsum(np.clip(np.diff(z),-.2,.2))]
        return t + (drift+(z-drift).mean()).clip(-24,24)
    return np.stack([smooth(col) for col in stamps.T],axis=1)


def reconstruct(aligned, prior, lab, forces, lab_prior):
    from scipy.ndimage import gaussian_filter1d, median_filter

    def body(x):
        v = x[:,0]
        m = median_filter(v,size=(5,1))
        return m + np.clip(v-m,-np.array([.55,.3,.71,.15,.14,.16]),
                           np.array([.55,.3,.71,.15,.14,.16]))

    # Learn a separate noncausal transfer function for each force mode.
    def identify(cols, width, lags, y, penalty):
        def design(v):
            v = gaussian_filter1d(v[:,cols],width,axis=0)
            return np.column_stack([v[(np.arange(len(v))+d).clip(0,len(v)-1)] for d in lags])
        a = design(body(lab))[24:-24]
        b = design(body(aligned))
        y = y[24:-24]
        u,s = a.mean(0), a.std(0).clip(.03)
        a = (a-u)/s
        w = np.linalg.solve(a.T@a+penalty*np.eye(a.shape[1]),a.T@(y-y.mean()))
        return (b-u)/s@w+y.mean()
    total = identify([0,2,4],1.35,range(-12,13,2),forces.sum(1),2).clip(.57,1.5)
    share = identify([1,3,5],1.4,range(-12,13,2),forces[:,0]/forces.sum(1),1.8)
    p = prior[:,0]/prior.sum(1).clip(.5)
    # Locate high-confidence support changes from both sensing paths.
    approx = gaussian_filter1d(.78*share+.22*p,1)
    centers = np.where(np.diff(approx>.5))[0]
    result = approx.clip(0,1)
    # Fit monotone transfers with variable duration and left/right timing.
    # Smooth shoulders impose zero loading rates at contact boundaries.
    grid = np.arange(-16,18)
    if centers.size:
        ids = centers[:,None]+grid
        valid = (ids>=0)&(ids<len(p))
        idx = ids.clip(0,len(p)-1)
        sign = np.where(approx[centers]>.5,-1.,1.)[:,None]
        data = .5+sign*(share[idx]-.5)
        hint = .5+sign*(p[idx]-.5)
        def crossing(level):
            return ((level-data)*13+.5).clip(0,1).sum(1,keepdims=True)-16.5
        mid = crossing(.5)
        dur = ((crossing(.8)-crossing(.2))*2.35).clip(8,27)
        for _ in range(4):
            u = ((grid-mid)/dur+.5).clip(0,1)
            est = u*u*(3-2*u)
            jac = -6*u*(1-u)/dur
            J = np.stack([jac,jac*(u-.5)],axis=-1)
            residual = data-est
            conf = .18/(1+((hint-est)/.15)**2)
            A = J.transpose(0,2,1) * valid[:,None,:]
            step = np.linalg.solve(A@J + np.diag([.0002,.00008]),
                                   A@((residual*(1-conf)+conf*(hint-est))[...,None]))
            mid = (mid+step[:,0]).clip(-4,5)
            dur = (dur+step[:,1]).clip(8,28)
        u = ((grid-mid)/dur+.5).clip(0,1)
        fit = .5+sign*(u*u*(3-2*u)-.5)
        result[idx[valid]] = fit[valid]
    result = ((result-.023)/.954).clip(0,1)
    return total[:,None]*np.column_stack([result,1-result])-prior
