"""Functional reserve reconstruction and common-fluence elective planning."""
import numpy as np
import warnings
from scipy.optimize import linprog, OptimizeWarning
from scipy.sparse import csr_matrix
from threadpoolctl import ThreadpoolController

bits = np.arange(256)[:, None] >> np.arange(7, -1, -1) & 1
sizes = bits.sum(1)


# These small systems do not benefit from a second BLAS worker.
@ThreadpoolController().wrap(limits=1, user_api="blas")
def reconstruct(c):
    # Fit both compartments and each frame's affine response concurrently.
    t, j = np.nonzero(c['live'])
    y = c['signal'][t, j]
    a = c['view'][t, j]
    h = np.c_[a, a * c['wash'][t,None]]
    frames = np.eye(len(c['wash']))[t]
    n = frames.shape[1]
    x = np.ones(72)
    gain, bias = np.ones(n), np.zeros(n)
    # Resolve intercept and scale drift via the within-structure totals.
    constraints = np.kron(np.eye(6), np.ones((1,12)))
    ridge = np.diag(np.r_[np.full(72, .0002), np.full(2*n, .0001)])
    ridge[:72,:72] += constraints.T @ constraints
    prior = np.r_[x, gain, bias]
    for scale in (1., .55, .3, .15, .08, .05, .03, .02, .016, .016):
        projection = h @ x
        error = y - gain[t]*projection - bias[t]
        jac = np.c_[gain[t,None]*h, frames*projection[:,None], frames]
        lhs = jac.T / (1 + (error/scale)**2)
        step = np.linalg.solve(lhs @ jac + ridge, lhs @ error + ridge @ (prior-np.r_[x,gain,bias]))
        x += step[:72]
        gain += step[72:72+n]
        bias += step[72+n:]
    return x[:36].reshape(3,12).clip(.01,3.)


def options(c, miss):
    detected = (c['scans'] == 1).any(axis=0)
    credible = np.quantile(miss, .975, axis=0) < c['tau']
    valid = np.flatnonzero(credible & (bits >= detected).all(axis=1))
    p = miss[:, 255 ^ (128 >> np.arange(8))].mean(axis=0)
    burden = (1 - bits) @ p
    valid = valid[np.lexsort((burden[valid], sizes[valid]))]
    return valid, p, max(1.e-10, burden[valid[0]])


def delivery(c, valid, p, reference, reserve):
    # Columns are fluences, envelope doses, guaranteed level minima, and
    # epigraphs of the residual fraction at those minima.
    k = max(1,sizes[valid[0]])
    n = len(c['bath'])
    t = c['target'].reshape(72,n)
    organ = c['organ'].reshape(108,n)
    levels = np.tile(np.repeat(np.eye(8),3,axis=0), (3,1))
    # Upper piecewise-linear approximation of the squared deficit.
    knots = np.linspace(0,1,15)
    slopes = knots[1:]+knots[:-1]-2
    intercept = 1-knots[1:]*knots[:-1]
    lines = np.repeat(np.eye(8),len(slopes),axis=0)
    rows = np.zeros((72+72+12+108+len(lines)+1, n+52))
    rows[:72,:n] = t
    rows[72:144,:n] = -t
    rows[72:144,n+36:n+44] = levels
    rows[144:156,:n] = c['cord'].reshape(12,n)
    rows[156:264,:n] = organ
    rows[156:264,n:n+36] = -np.tile(np.eye(36),(3,1))
    rows[264:-1,n+36:n+44] = lines * np.tile(slopes,8)[:,None]
    rows[264:-1,-8:] = -lines
    rows[-1,-8:] = p/reference
    rhs = np.r_[np.full(72,1.32),np.zeros(72),np.full(12,.65),np.zeros(108),
                -np.tile(intercept,8), .43]
    matrix = csr_matrix(rows)
    cost = np.r_[c['bath']*.24, reserve.ravel(), np.zeros(16)]
    # Order by functional cost. If an inferred volume blocks coverage,
    # test high-dose footprints of the available apertures.
    hot = np.argsort(reserve,axis=1)[:,:4]
    patterns = np.argsort(c['organ'].max(0),axis=1)[:,-4:,:].transpose(2,0,1)
    patterns = np.unique(np.sort(patterns,axis=2),axis=0)
    estimate = reserve[np.arange(3)[:,None],patterns].sum((1,2))
    for group in [*patterns[estimate.argsort()], hot]:
        cap = np.full((3,12), c['volume'])
        np.put_along_axis(cap, group, .95, axis=1)
        upper = np.r_[np.full(n,1.5), cap.ravel(),np.ones(16)]
        best = None
        for field in valid[:3]:
            if sizes[field] > k and best is not None:
                break
            lower = np.zeros(n+52)
            lower[n+36:n+44] = bits[field]
            # SciPy forwards the native HiGHS worker limit.
            with warnings.catch_warnings():
                warnings.filterwarnings("ignore", "Unrecognized options.*threads", OptimizeWarning)
                result = linprog(cost, matrix, rhs, bounds=np.c_[lower,upper], method='highs-ds',
                             options={'primal_feasibility_tolerance':1.e-9, "threads": 1})
            if result.success and (best is None or result.fun < best[0]):
                best = result.fun, int(field), result.x[:n].copy()
        if best is not None:
            return best[1:]
    raise ValueError('no deliverable aperture combination')


def optimize(c, miss):
    valid, p, ref = options(c, miss)
    if valid[0] == 0:
        return 0, np.zeros_like(c['bath'])
    return delivery(c, valid, p, ref, reconstruct(c))
