from scipy.linalg import solve


def smooth(y, order, scale):
    d = np.diff(np.eye(len(y)), n=order, axis=0)
    return solve(np.eye(len(y)) + scale * d.T @ d, y, assume_a='pos')


def restore(c):
    y, x = np.indices((80, 96))
    estimates = []
    for (tx, ty), mask, z in zip(c['tip'], c['mask'], c['depth']):
        u, v = (x-tx)/16, (y-ty)/16
        valid = (mask == 0) & (z > 0) & (u*u+v*v < 2.4**2)
        u, v = u[valid], v[valid]
        A = np.stack([np.ones_like(u), u, v, u*u, u*v, v*v], axis=1)
        yobs = z[valid]
        weights = np.ones(len(yobs))
        for cutoff in (1., .66, .47, .43, .42, .42):
            W = A.T * weights
            beta = np.linalg.solve(W@A, W@yobs)
            res = (A@beta-yobs)/cutoff
            weights = 1/(1+res**4)
        estimates.append(beta)
    b = np.array(estimates)
    b[:, 1:3] = smooth(b[:, 1:3], 4, 170)
    b[:, 3:] = smooth(b[:, 3:], 3, 14)
    b[:, 0] = smooth(b[:, 0], 4, 2.5)
    gauge = c['gauge']
    t = np.arange(len(b))
    ok = gauge > 0
    scale = smooth(np.interp(t, t[ok], gauge[ok])/9.2, 3, 4)
    return b, c['ranges']/scale[:, None]
