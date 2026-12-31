from itertools import combinations
import warnings

from scipy.ndimage import gaussian_filter1d as smooth

L = np.array([[1,0],[0,1],[-1,1],[-.5,-.5],[1,-.5],[-.5,1.]])
projection = L @ np.linalg.pinv(L)


# The six singleton and fifteen pair hypotheses leave at least four
# calibrated channels. Each mask selects free inverse gain corrections.
_faults = np.array([np.isin(np.arange(6), ids)
                    for n in range(3) for ids in combinations(range(6), n)])


def limb_calibration(template):
    # Remove slow offsets from a robust beat before measuring inconsistency.
    # For inverse gains h, ||(I-P) diag(h) Y||_F^2 = h.T @ gram @ h.
    y = smooth(template[:6], 1.2, axis=1) - smooth(template[:6], 9., axis=1)
    gram = (np.eye(6) - projection) * (y @ y.T)
    # Regularize weak leads, and charge each departure from the unit gauge
    # to avoid fitting noise in otherwise calibrated records.
    active = _faults[:, :, None] & _faults[:, None, :]
    lhs = gram * active + .01 * np.eye(6)
    rhs = -_faults.astype(float) * gram.sum(axis=1)
    delta = np.linalg.solve(lhs, rhs[..., None])[..., 0].clip(-.5, 1.)
    h = 1. + delta
    cost = ((h @ gram) * h).sum(1) + .01 * (delta**2).sum(1)
    cost += .006 * _faults.sum(1)
    return h[cost.argmin()]


def shrink(y):
    # Optimal bulk-edge shrinker on robustly centered beat residuals
    n = len(y)
    a = y.reshape(n,-1)
    d = a.shape[1]
    eig, vec = np.linalg.eigh((a@a.T)/d)
    floor = np.median(eig)
    val = np.maximum(eig/(floor+1e-12),1)
    beta = n/d
    weight = np.sqrt(np.maximum((val-1-beta)**2-4*beta,0))/val
    return ((vec * weight) @ (vec.T@a)).reshape(y.shape)


def restore(raw, standardized, marks):
    z = _hpf(raw.astype(float))
    for f in _NOTCHES:
        z = _notch(z,f)
    x = standardized*z.std(1,keepdims=True)
    x[raw==0] = np.nan
    with warnings.catch_warnings():
        warnings.simplefilter('ignore',RuntimeWarning)
        # Robust local baseline from gaps between complexes
        anchors = np.r_[marks-71, marks[-1]+108]
        levels = np.nanmedian(x[:,anchors[:,None]+np.arange(-9,10)],axis=2)
        for i,row in enumerate(x):
            good = np.isfinite(levels[i])
            if good.any():
                row -= np.interp(np.arange(len(row)),anchors[good],levels[i,good])
        beats = x[:,marks[:,None]+np.arange(-60,96)].transpose(1,0,2)
        center = np.nan_to_num(np.nanmedian(beats,axis=0))
    # Give the spectral estimator the full sparse calibration stage.
    correction = limb_calibration(center)
    beats[:, :6] *= correction[:, None]
    center[:6] *= correction[:, None]
    y = np.where(np.isfinite(beats),beats,center)
    noise = 1.5*np.median(abs(y[:,:,:36]-center[:,:36]))
    radius = 2.2*noise+.22*abs(center)
    for _ in range(3):
        err = np.clip(y-center,-radius,radius)
        center += err.mean(0)
    resid = np.clip(y-center,-radius,radius)
    for sl,sigma in [(slice(0,41),2.),(slice(41,81),.65),(slice(81,None),2.4)]:
        lowrank = shrink(resid[:,:,sl])
        y[:,:,sl] = smooth(center[:,sl]+lowrank, sigma)
    y[:,:6] = projection@y[:,:6]
    y[:, :6] /= np.maximum(1., abs(y[:, :6]).max(axis=1,keepdims=True) / 5.)
    return np.clip(y, -5., 5.)
