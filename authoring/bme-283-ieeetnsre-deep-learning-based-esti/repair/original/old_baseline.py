def synchronize(x, stamps, lab, forces):
    from scipy.sparse import diags
    from scipy.linalg import solveh_banded
    n = len(x)
    t = np.arange(n)
    D = diags([1., -2., 1.], [0,1,2], shape=(n-2,n))
    matrix = 1200000 * (D.T @ D)
    penalty = np.array([np.pad(matrix.diagonal(-i),(0,i)) for i in range(3)])
    out = []
    for obs in stamps.T:
        ok = np.isfinite(obs)
        a = np.where(ok, obs-t, 0.)
        w = ok.astype(float)
        for i in range(9):
            system = penalty.copy()
            system[0] += w
            fit = solveh_banded(system, w*a, lower=True)
            w = ok / (1 + ((a-fit)/3.)**2)
        z = np.r_[0, np.cumsum(np.diff(fit).clip(-.21,.21))]
        out.append(t + (z+(fit-z).mean()).clip(-24,24))
    return np.stack(out,1)


def reconstruct(aligned, prior, lab, forces, lab_prior):
    from scipy.ndimage import gaussian_filter1d, median_filter
    def design(x,p):
        body = x[:,0].copy()
        m = median_filter(body, size=(5,1))
        lim = np.array([.8,.45,1.15,.18,.18,.18])
        body = m+np.clip(body-m,-lim,lim)
        a = gaussian_filter1d(body,1.,axis=0)
        share = p[:,0] / p.sum(1).clip(.55)
        z = np.c_[a,p,share,share*(1-share)]
        z = np.pad(z, ((10,10),(0,0)),mode='edge')
        return np.column_stack([z[10+d:10+d+len(p)] for d in [-10,-6,-3,0,3,6,10]])
    a = design(lab,lab_prior)
    b = design(aligned,prior)
    def ridge(y):
        u = a.mean(0)
        scale = a.std(0).clip(.03)
        f = (a-u)/scale
        w = np.linalg.solve(f.T@f + 15*np.eye(f.shape[1]), f.T@(y-y.mean()))
        return y.mean()+(b-u)/scale@w
    total = ridge(forces.sum(1)).clip(.6,1.5)
    from scipy.signal import butter, sosfiltfilt
    total = sosfiltfilt(butter(4,6.0,fs=100,output="sos"),total).clip(.6,1.5)
    frac = ridge(forces[:,0]/forces.sum(1)).clip(0,1)
    neural = prior[:,0]/prior.sum(1).clip(.5)
    frac = gaussian_filter1d(.65*frac+.35*neural,1.05)
    frac = np.clip((frac-.009)/.982,0,1)
    return total[:,None]*np.stack([frac,1-frac],1) - prior
