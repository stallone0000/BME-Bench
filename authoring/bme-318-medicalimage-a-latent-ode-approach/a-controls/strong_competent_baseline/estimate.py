import numpy as np
from modules import R, A, N, P, sample


def recover(case):
    times, xyz, ed, bank, fields, mean, scale = (
        case[k] for k in ('times', 'xyz', 'ed', 'bank', 'fields', 'mean', 'scale'))
    T = len(times)
    base = ed[:, :N].reshape(2, R, A, 3).transpose(1, 0, 2, 3)
    y = xyz.reshape(T, 2, R, A, 3).transpose(2, 0, 1, 3, 4) - base[:, None]
    seen = np.isfinite(y[..., 0])
    y = np.nan_to_num(y)
    f = fields[:N].reshape(R, A, 3, 8)
    h = np.stack([np.ones(T), np.sin(times*2*np.pi), np.cos(times*2*np.pi)], 1)
    spatial = np.empty((*base.shape, 4))
    spatial[..., :3] = np.eye(3)
    spatial[..., 3] = np.stack([-base[..., 1], base[..., 0], 0*base[..., 0]], -1)/32
    # Allow two harmonics for spatially coherent breath-hold drift.
    h = np.column_stack([h, np.sin(4*np.pi*times), np.cos(4*np.pi*times)])
    pose = (spatial[:, None, ..., None, :]*h[None, :, None, None, None, :, None])
    pose = pose.reshape(R, T, 2, A, 3, -1)
    L = pose.shape[-1]+2
    D = 48+R*L
    ids = np.hstack([np.tile(np.arange(48), (R, 1)),
                     48+np.arange(R*L).reshape(R, L)])
    J = np.zeros((R, T, 2, A, 3, 48+L))
    J[..., 48:-2] = pose
    # Repeated slice blocks share the same motion coefficients.
    p = np.zeros(D)
    p[:48] = mean.ravel()
    prior = p.copy()
    precision = np.r_[1/np.broadcast_to(scale, mean.shape).ravel()**2,
                      np.tile([.45, .45, .45, 1.3]*3+[3., 3., 3., 7.]*2+[920., 1580.], R)]
    reg = np.diag(precision*.56**2)
    C = np.zeros((2, D))
    C[0, ids[:, -2]] = 1
    C[1, ids[:, -1]] = 1
    reg += C.T@C*1e8
    for it in range(14):
        pars = p[ids]
        tau = times + pars[:, -2:]@h[:, :2].T
        q = sample(bank, tau)
        dq = (sample(bank, tau+.004)-sample(bank, tau-.004))/.008
        for b in range(2):
            J[:, :, b, ..., 24*b:24*(b+1)] = (
                f[:, None, :, :, :, None]*q[:, :, None, None, None, :]
            ).reshape(R, T, A, 3, 24)
        r = y - np.einsum('rtbacd,rd->rtbac', J[..., :-2], pars[:, :-2])
        speed = np.einsum('rack,bkp,rtp->rtbac', f, p[:48].reshape(2, 8, 3), dq,
                          optimize=True)
        J[..., -2:] = speed[..., None]*h[None, :, None, None, None, :2]
        # Vector Huber IRLS, continuation from a wide capture radius.
        distance = np.linalg.norm(r, axis=-1)
        width = max(1.22, 3.0*.65**it)
        w = seen*np.minimum(1., width/np.maximum(distance, 1e-10))
        adj = J*w[..., None, None]
        jt = adj.reshape(R, -1, 48+L).transpose(0, 2, 1)
        normal = jt@J.reshape(R, -1, 48+L)
        rhs = jt@r.reshape(R, -1, 1)
        mat = reg.copy()
        vec = reg@(prior-p)
        for i, ix in enumerate(ids):
            mat[np.ix_(ix, ix)] += normal[i]
            vec[ix] += rhs[i, :, 0]
        step = np.linalg.solve(mat, vec)
        p += step
        if it >= 6 and np.max(abs(step)) < .0005:
            break
    return p[:48].reshape(2, 8, 3), p[ids[:, -2:]]
