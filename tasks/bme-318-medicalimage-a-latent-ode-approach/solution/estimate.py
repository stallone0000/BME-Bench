import numpy as np
from modules import R, A, N, sample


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
                      np.tile([.45, .45, .45, 1.3]*3+[920., 1580.], R)]
    reg = np.diag(precision*.56**2)
    C = np.zeros((2, D))
    C[0, ids[:, -2]] = 1
    C[1, ids[:, -1]] = 1
    reg += C.T@C*1e8
    for it in range(9):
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
        # Marginalize a random radial offset for each visible contour.
        radial = f[:, None, None, ..., 0]
        rr = (radial*r).sum(-1)
        strength = (radial**2).sum(-1)
        bias = ((rr*seen).sum(-1)/((strength*seen).sum(-1)+1.65))
        norm2 = ((r-bias[..., None, None]*radial)**2).sum(-1)
        width = [4., 2.5, 2., 1.8][min(it, 3)]
        w = seen/(1+(norm2/width**2)**2)
        proj = (w[..., None]*radial).reshape(R, T*2, 3*A)
        Jb = J.reshape(R, T*2, 3*A, -1)
        u = np.einsum('rij,rijk->rik', proj, Jb)
        denom = ((strength*w).sum(-1)+1.65).reshape(R, -1)
        adj = Jb*w.reshape(R, T*2, A, 1, 1).repeat(3, axis=3).reshape(R, T*2, 3*A, 1)
        adj -= proj[..., None]*(u/denom[..., None])[:, :, None]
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
        if it >= 4 and np.max(abs(step)) < .0005:
            break
    return p[:48].reshape(2, 8, 3), p[ids[:, -2:]]
