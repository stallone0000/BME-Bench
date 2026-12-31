import numpy as np
from modules import R, A, N, sample


def contour_fit(case):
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
    for it in range(6):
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


def packet_fit(res, period, good):
    # Circular profile likelihood for each split and either subtraction order.
    # res: slice, frame, point, axis, polarity
    n = res.shape[1]
    phasor = good[..., None]*np.exp((2j*np.pi/period[:, None, None, :, None])*res)
    c = phasor.sum(axis=2).cumsum(axis=1)
    blocks = np.stack((c[:, 2:n-3], c[:, -1:] - c[:, 2:n-3]), 2)
    score = abs(blocks).sum(axis=3)
    idx = score.max(axis=-1).sum(axis=-1).argmax(axis=-1)
    win = blocks[np.arange(R), idx]
    pol = score[np.arange(R), idx].argmax(axis=-1)
    bias = np.angle(np.take_along_axis(win, pol[:, :, None, None], -1)[..., 0])
    packet = (np.arange(n) >= 3+idx[:, None]).astype(int)
    return packet, 1.-2.*pol[np.arange(R)[:, None], packet], bias*period[:, None]/(2*np.pi)


def refine(case, z, clocks):
    t, bank = case['times'], case['bank']
    T = len(t)
    h = np.column_stack([np.ones(T), np.sin(2*np.pi*t)])
    period = case['period']
    phase = case['phase'].reshape(T, 2, R, A, 3).transpose(2, 0, 1, 3, 4).reshape(R, T, 24, 3)
    valid = np.isfinite(phase)
    y = np.nan_to_num(phase)*period[:, None, None]/(2*np.pi)
    # Local spatial design for projected motion, packet references and scanner ramp.
    f = np.einsum('sik,sakl->sail', case['axes'], case['fields'][:N].reshape(R,A,3,8))
    spatial = np.zeros((R,2,A,3,25))
    spatial[:,0,...,:8] = f
    spatial[:,1,...,8:16] = f
    spatial[...,16:19] = np.eye(3)
    xy = case['ed'][:,:N].reshape(2,R,A,3).transpose(1,0,2,3)[...,:2]/[50.,28.]
    spatial[...,19:] = (xy[...,None,:,None]*np.eye(3)[:,None,:]).reshape(R,2,A,3,6)
    S = spatial.reshape(R,72,25)
    # First 48 global parameters, then local offsets, gradients and clocks.
    ids = np.column_stack([np.tile(np.arange(48),(R,1)),48+np.arange(R*14).reshape(R,14)])
    center = np.r_[case['mean'].ravel(), np.zeros(84)]
    x = center.copy()
    x[:48] = z.ravel()
    x[ids[:,-2:]] = clocks
    sd = np.r_[np.tile(case['scale'].ravel(),2),
               np.tile([10.]*6+[.44]*6+[.045,.034],R)]
    prior = np.diag((.17/sd)**2)
    C = np.zeros((2,132))
    C[0, ids[:,-2]] = 1
    C[1, ids[:,-1]] = 1
    prior += 1e7*C.T@C
    J = np.zeros((R,T,25,62))
    J[:,:,19:,54:60] = np.eye(6)
    for it in range(12):
        tau = t + x[ids[:,-2:]]@h.T
        q = sample(bank, tau)
        dq = (sample(bank, tau+.0008)-sample(bank, tau-.0008))/.0016
        code = x[:48].reshape(16,3).T
        m = q@code
        if it in (0, 3, 6):
            prediction = (m @ S[:,:,:16].transpose(0,2,1)).reshape(R,T,24,3)
            ramp = (S[:,:,19:] @ x[ids[:,54:60]][...,None]).reshape(R,1,24,3)
            packet, sign, bias = packet_fit((y-ramp)[...,None]-prediction[...,None]*[1,-1],
                                             period, valid)
            x[ids[:,48:54]] = bias.reshape(R,6)
            J[:,:,16:19,48:54] = np.eye(6).reshape(2,3,6)[packet]
        J[:,:,np.arange(16)[:,None],np.arange(48).reshape(16,3)] = (q*sign[...,None])[:,:,None]
        J[:,:,:16,-2:] = (dq@code*sign[...,None])[...,None]*h[:,None,:]
        model = (J @ x[ids][:,None,:,None])[:,:,:,0]
        model[:,:,:16] = m*sign[...,None]
        residual = y - (model@S.transpose(0,2,1)).reshape(R,T,24,3)
        residual -= period[:,None,None]*np.rint(residual/period[:,None,None])
        width = max(.51,1.35*.67**it)
        w = valid/(1+(residual/width)**4)
        # Coherent ghost frames have shifted background in several channels.
        if it >= 3:
            support = w.sum((2,3))/np.maximum(valid.sum((2,3)),1)
            w *= np.minimum(1.,support/.82)[:,:,None,None]**6
        adj = S[:,None].transpose(0,1,3,2)*w.reshape(R,T,1,72)
        jt = J.swapaxes(-1,-2)
        H = (jt @ ((adj @ S[:,None]) @ J)).sum(axis=1)
        g = (jt @ (adj @ residual.reshape(R,T,72,1))).sum(axis=1)[...,0]
        mat = prior.copy()
        rhs = prior@(center-x)
        for s, ix in enumerate(ids):
            mat[np.ix_(ix,ix)] += H[s]
            rhs[ix] += g[s]
        step = np.linalg.solve(mat,rhs)
        x += step
        if it >= 7 and abs(step).max() < .0002:
            break
    return x[:48].reshape(2,8,3), x[ids[:,-2:]]


def recover(case):
    from threadpoolctl import threadpool_limits
    with threadpool_limits(limits=1, user_api='blas'):
        z, clocks = contour_fit(case)
        if not np.isfinite(case['phase']).any():
            return z, clocks
        return refine(case, z, clocks)
