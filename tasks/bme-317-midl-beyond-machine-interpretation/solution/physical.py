from itertools import combinations
import warnings

from scipy.ndimage import gaussian_filter1d as smooth
from scipy.interpolate import PchipInterpolator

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


def compress(m, noise, ventricular):
    # Frontal and transverse leads share a low-dimensional time course.
    e, U = np.linalg.eigh(m @ m.T)
    if ventricular:
        bulk = 0.11*noise**2*m.shape[1]
        shrink = np.maximum(0,1-bulk/np.maximum(e,1e-10))
        return (U * shrink) @ (U.T @ m)
    # Outside the complex suppress residual baseline and spatial noise.
    return np.outer(U[:,-1], U[:,-1]@m)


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
    correction = limb_calibration(median)
    cubes[:, :6] *= correction[:, None]
    median[:6] *= correction[:, None]
    x = np.where(valid,cubes,median)
    noise = np.clip(np.median(abs(x[:,:,3:33]-median[:,3:33]))*1.58,.03,.12)
    out = np.empty_like(x)
    for start,stop,sigma in [(0,40,2.55),(40,82,1.04),(82,156,2.9)]:
        sl = slice(start,stop)
        obs = x[:,:,sl]
        m = median[:,sl]
        # Winsorized template followed by lead geometry constraint
        tol = 1.75*noise+.14*abs(m)
        m = m+np.clip(obs-m,-tol,tol).mean(0)
        m = smooth(m,sigma,axis=1)
        m[:6] = projection @ m[:6]
        m = compress(m,noise,start==40)
        dm = np.gradient(m,axis=1)
        if start==40:
            # Correct high-frequency shrinkage and estimate within-beat dilation.
            m -= .55*np.gradient(dm,axis=1)
            dm = np.gradient(m,axis=1)
            turn = np.zeros_like(m)
            turn[:6] = L @ np.array([-(m[1]-.5*m[0])/.866,
                                          (m[0]-.5*m[1])/.866])
            design = [m, -dm*t[sl],turn]
            prior = [.125,.056,.10]
        else:
            # Atrial and repolarization waves move independently
            design = [m,-dm]
            prior = [.045,1.6] if start==0 else [.11,3.]
        out[:,:,sl] = fit_bank(obs,design,prior,valid[:,:,sl],noise)
    # Radial limiting keeps all six limb potentials in the physical
    # subspace, even if a derived lead is the first one to saturate.
    limb = projection @ out[:, :6]
    limb /= np.maximum(1., np.abs(limb).max(axis=1, keepdims=True) / 5.)
    out[:, :6] = L @ limb[:, :2]
    return np.clip(out, -5., 5.)
