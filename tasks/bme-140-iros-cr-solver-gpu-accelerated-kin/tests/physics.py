"""Independent reference physics for the moving access phantom contract."""
import numpy as np

DT = .1
SEG = 35.
RAD = 2.4
DISK = 3.5
ROUTE = RAD*np.array([[1., -.5, -.5], [0., np.sqrt(.75), -np.sqrt(.75)]])


def response(u, c):
    """Convex mix of current/previous command, then gain @ mix + bias."""
    prev = u[np.r_[0, 0:len(u)-1]]
    w = c['lag'][..., None]
    mix = (1.-w)*u + w*prev
    return np.einsum('...ab,...b->...a', c['gain'], mix) + c['bias']


def poses(q):
    """Disk poses (...,37,4,4) via the closed-form exponential of each arc."""
    x, y = np.moveaxis(q, -1, 0)
    z = np.zeros_like(x)
    K = np.stack([z, z, x, z, z, y, -x, -y, z], -1).reshape(x.shape+(1, 3, 3))
    f = np.arange(1, 10)/9.
    s = f*np.hypot(x, y)[..., None]/np.pi
    a = (f*np.sinc(s))[..., None, None]
    b = (.5*f*f*np.sinc(s/2)**2)[..., None, None]
    T = np.broadcast_to(np.eye(4), x.shape+(9, 4, 4)).copy()
    T[..., :3, :3] += a*K + b*(K@K)
    T[..., :3, 3] = SEG*(a*np.eye(3) + b*K)[..., :, 2]
    out = [np.broadcast_to(np.eye(4), x.shape[:-1]+(1, 4, 4))]
    for i in range(4):
        out.append(out[-1][..., -1:, :, :] @ T[..., i, :, :, :])
    return np.concatenate(out, -3)


def lengths(u):
    return np.cumsum(SEG - u @ ROUTE, axis=-2)


def norm(x):
    return np.linalg.norm(x, axis=-1)


def swept(r):
    """Minimum norm over each interval of a piecewise-linear relative vector, time axis 1."""
    v = np.diff(r, axis=1)
    a = r[:, :-1]
    b = r[:, 1:]
    vv = (v*v).sum(-1)
    t = np.clip(-(a*v).sum(-1)/np.where(vv == 0, 1., vv), 0., 1.)
    t = np.where(vv == 0, 0., t)
    d_mid = norm(a + t[..., None]*v)
    return np.minimum(d_mid, np.minimum(norm(a), norm(b)))


def rot_angle(Ra, Rb):
    """Unsigned principal angle (deg) of Ra^T Rb, robust near 0 and 180."""
    E = np.swapaxes(Ra, -1, -2) @ Rb
    tr = np.trace(E, axis1=-2, axis2=-1)
    w = np.stack([E[..., 2, 1]-E[..., 1, 2], E[..., 0, 2]-E[..., 2, 0], E[..., 1, 0]-E[..., 0, 1]], -1)
    return np.degrees(np.arctan2(.5*norm(w), .5*(tr-1.)))


PAIRS = np.triu_indices(37, 3)
NAMES = ['P', 'R', 'V', 'A', 'J']
ORDERS = np.array([4., 4., 2., 2., 2.])
LOCAL = np.array([1.12, .88, 1.42, 4.84, 25.3])
POOL = np.array([.795, .67, 1.13, 2.95, 12.85])
CEIL = dict(command=1.78, realized=1.78, speed=3.83, accel=13.95, position=1.96, rotation=1.59)
FLOOR = dict(obstacle=.54, selfgap=3.80)


def arrays(c, u):
    q = response(u, c)
    T = poses(q)
    X = T[..., :3, 3]
    P = norm(X[:, :, -1] - c['position'])
    R = rot_angle(c['rotation'], T[:, :, -1, :3, :3])
    V = np.diff(lengths(u), axis=0)/DT
    A = np.diff(V, axis=0)/DT
    J = np.diff(A, axis=0)/DT
    return q, T, X, P, R, V, A, J


def clearances(c, X):
    obs = swept(X[:, :, :, None] - c['centers'][None, :, None]) - DISK - c['radii']
    i, j = PAIRS
    slf = swept(X[:, :, i] - X[:, :, j]) - 2*DISK
    return obs.min(), slf.min()


def score(c, u):
    q, T, X, P, R, V, A, J = arrays(c, u)
    obs, slf = clearances(c, X)
    vals = [norm(u), norm(q), abs(V), abs(A), P, R]
    m = {k: float(v.max()) for k, v in zip(CEIL, vals)}
    m.update(obstacle=float(obs), selfgap=float(slf))
    powers = np.array([np.mean(abs(v)**p) for v, p in zip([P, R, V, A, J], ORDERS)])
    m.update(zip(NAMES, (powers**(1/ORDERS)).tolist()))
    return m, powers


def failures(m):
    errs = [k for k, v in CEIL.items() if not m[k] <= v]
    errs += [k for k, v in FLOOR.items() if not m[k] >= v]
    errs += ['scan_'+k for k, v in zip(NAMES, LOCAL) if not m[k] <= v]
    return errs
