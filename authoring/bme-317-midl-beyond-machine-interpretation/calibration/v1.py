from scipy.ndimage import gaussian_filter1d as smooth
from scipy.interpolate import PchipInterpolator

L = np.array([[1,0],[0,1],[-1,1],[-.5,-.5],[1,-.5],[-.5,1.]])
projection = L @ np.linalg.pinv(L)


def fit_bank(x, basis, prior, valid, noise):
    # Regularized robust simultaneous fit across leads, one coefficient
    # vector per heartbeat. Missing observations carry no information.
    A = np.stack(basis,-1).reshape(-1,len(basis))
    Y = x.reshape(len(x),-1)
    ok = valid.reshape(Y.shape)
    residual = Y - A[:,0]
    reg = np.diag((noise/np.array(prior))**2)
    for it in range(3):
        w = ok / (1+(residual/(noise*(5 if it==0 else 2.8)))**2)
        gram = A.T @ (w[...,None]*A)
        rhs = (w*(Y-A[:,0])) @ A
        beta = np.linalg.solve(gram+reg,rhs[...,None])[...,0]
        estimate = beta @ A.T + A[:,0]
        residual = Y-estimate
    return estimate.reshape(x.shape)


def restore(raw, standardized, marks):
    t = np.arange(-60,96)
    idx = marks[:,None]+t
    # Recover the amplitude scale of the cleaned channels.
    z = _hpf(raw.astype(float))
    for hz in _NOTCHES:
        z = _notch(z,hz)
    z = standardized*z.std(1,keepdims=True)
    absent = raw == 0
    z[absent] = np.nan
    # Diastolic anchors spanning adjacent beats, including both end gaps
    anchors = np.r_[marks-72,marks[-1]+110]
    samples = z[:,anchors[:,None]+np.arange(-9,9)]
    import warnings
    with warnings.catch_warnings():
        warnings.simplefilter('ignore', RuntimeWarning)
        offsets = np.nanmedian(samples,axis=2)
    offsets = np.nan_to_num(offsets).clip(-.19,.19)
    base = PchipInterpolator(anchors, offsets, axis=-1)(idx)
    cubes = (z[:,idx]-base).transpose(1,0,2)
    valid = np.isfinite(cubes)
    with warnings.catch_warnings():
        warnings.simplefilter('ignore', RuntimeWarning)
        median = np.nanmedian(cubes,axis=0)
    median = np.nan_to_num(median)
    x = np.where(valid,cubes,median)
    noise = np.clip(np.median(abs(x[:,:,3:33]-median[:,3:33]))*1.58,.03,.12)
    out = np.empty_like(x)
    for start,stop,sigma in [(0,40,2.55),(40,82,.74),(82,156,2.9)]:
        sl = slice(start,stop)
        obs = x[:,:,sl]
        m = median[:,sl]
        # Winsorized template followed by lead geometry constraint
        tol = 1.75*noise+.14*abs(m)
        m = m+np.clip(obs-m,-tol,tol).mean(0)
        m = smooth(m,sigma,axis=1)
        m[:6] = projection @ m[:6]
        dm = np.gradient(m,axis=1)
        if start==40:
            # Correct high-frequency shrinkage and estimate within-beat dilation.
            m -= .25*np.gradient(dm,axis=1)
            turn = np.zeros_like(m)
            turn[:6] = L @ np.array([-(m[1]-.5*m[0])/.866,
                                          (m[0]-.5*m[1])/.866])
            design = [m, -dm*t[sl],turn]
            prior = [.125,.038,.05]
        else:
            # Atrial and repolarization waves move independently
            design = [m,-dm]
            prior = [.045,1.6] if start==0 else [.11,2.3]
        out[:,:,sl] = fit_bank(obs,design,prior,valid[:,:,sl],noise)
    out[:,:6] = projection @ out[:,:6]
    return out
