"""Space-time linearizations and damped trajectory refinement."""
import numpy as np
from scipy.linalg import cho_factor, cho_solve
from .tdcr_robot import TDCRRobot as Arm


def differential(q, poses, indices):
    """Position and frame derivatives at selected disks, with respect to local bends."""
    # Each distal pose has a prefix, one affected local transform and a
    # relative suffix. Differentiate the middle block only.
    idx = np.asarray(indices)
    j = np.minimum(np.arange(4)*9 + 9, idx[:,None])
    base = np.arange(4)*9
    frac = np.maximum(0, j-base) / 9.
    past = poses[:,base]
    end = poses[np.arange(len(q))[:,None],j]
    tail = poses[np.arange(len(q)),idx]
    rel = tail[:,None,:3,:] - end[:,:,:3,:]
    rel = end[...,:3,:3].swapaxes(-1,-2) @ rel
    rel[...,:3] += np.eye(3)
    eps = 2.e-6
    offsets = np.array([[eps,0],[0,eps],[-eps,0],[0,-eps]])
    local = Arm.build_transform(q[:,:,None,:]+offsets, frac[:,:,None,None])[...,0,:,:]
    d = (local[:,:,:2] - local[:,:,2:])/(2*eps)
    left = past[:,:,None,:3,:3] @ d[...,:3,:]
    result = left[...,:3] @ rel[:,:,None,:,:]
    result[...,3] += left[...,3]
    return result.reshape(len(q),8,3,4)


def difference_matrix(n, dim):
    return np.diff(np.eye(n), n=dim, axis=0) * 10**dim


def routing(n):
    route = np.kron(np.tril(np.ones((4,4))), -Arm.tendon_positions.T)
    return [np.kron(difference_matrix(n,d),route) for d in (1,2,3)]


def squared(a):
    return float(np.sum(a*a))


class Linearization:
    """Dense normal equations, assembled using only local nonzero blocks."""
    def __init__(self, case):
        self.case = case
        n = self.n = len(case['position'])
        self.sc = len(case['lag'])
        self.m = (n-2)*8
        self.routes = routing(n)
        self.dynamic = np.zeros((self.m,self.m+16))
        for op, scale in zip(self.routes, (1.6,4.,18.)):
            self.dynamic += (op[:,8:-8].T @ op)/(12*scale**2)
        # Calibration mixes two successive command knots.
        self.gain = case['gain']
        self.lag = case['lag']
        self.times = np.tile(np.arange(n),self.sc)

    def scatter(self, jac, s, t):
        # jac [rows,8] in realized coordinates
        mat = np.zeros((len(t),self.m+16))
        mix = (jac.reshape(-1,4,1,2) @ self.gain[s,t]).reshape(-1,8)
        alpha = np.repeat(self.lag[s,t],2,axis=1)
        row = np.arange(len(t))[:,None]
        col = t[:,None]*8 + np.arange(8)
        mat[row,col] = mix*(1-alpha)
        mat[row,col-8] += mix*alpha
        # At time zero both taps address the fixed boundary.
        mat[t==0,-8:] = 0
        return mat[:,8:-8]

    def system(self, x, penalty, robust, guides=None, with_jac=True):
        c, n = self.case, self.n
        q = Arm.respond(x,c)
        poses = Arm.forward_kinematics(q)
        p = poses[...,:3,3]
        flat = x.ravel()
        if with_jac:
            h = self.dynamic[:,8:-8].copy()
            grad = self.dynamic @ flat
        energy = 0.
        for op, scale, limit in zip(self.routes,(1.6,4.,18.),(3.15,11.15,np.inf)):
            value = op @ flat
            energy += squared(value)/(12*scale**2)
            active = np.abs(value)>limit
            if active.any():
                e = value[active] - np.sign(value[active])*limit
                weight = penalty/limit**2
                energy += weight*squared(e)
                if with_jac:
                    j = op[active,8:-8]
                    h += weight*(j.T@j)
                    grad += weight*(e@j)
        for state in (x[None],q):
            theta = np.linalg.norm(state,axis=-1)
            s,t,k = np.nonzero(theta>1.42)
            if len(t):
                e = theta[s,t,k] - 1.42
                weight = min(penalty*30, 120.)
                energy += weight*squared(e)
                if with_jac:
                    j = np.zeros((len(t),4,2))
                    j[np.arange(len(t)),k] = state[s,t,k]/theta[s,t,k,None]
                    if state is q:
                        j = self.scatter(j,s,t)
                    else:
                        a = np.zeros((len(t),n*8))
                        a[np.arange(len(t))[:,None],8*t[:,None]+np.arange(8)] = j.reshape(-1,8)
                        j = a[:,8:-8]
                    h += weight*(j.T@j)
                    grad += weight*(e@j)
        # Chordal rotation error is smooth at identity.
        err = poses[:,:,-1,:3,:].copy()
        err[...,:3] -= c['rotation']
        err[...,3] -= c['position']
        scales = np.array([180/np.pi/np.sqrt(2)/.70]*3 + [1/.71])
        err *= scales
        en = (err**2).sum(-2)
        en[...,:3] = en[...,:3].sum(-1,keepdims=True)
        w = ((1-robust)+robust*en)/self.sc
        energy += np.sum(((1-robust)+.5*robust*en)*np.sum(err**2,axis=-2))/self.sc
        if with_jac:
            flat_pose = poses.reshape(-1,37,4,4)
            flat_q = q.reshape(-1,4,2)
            jac = differential(flat_q,flat_pose,np.full(len(flat_q),36))
            jac *= scales
            rr = err.reshape(-1,12)
            jj = jac.reshape(-1,8,12).swapaxes(1,2)
            ww = np.broadcast_to(w[...,None,:],err.shape).reshape(-1,12)
            s,t = np.indices(q.shape[:2])
            # Band storage per observation for pose normal blocks
            g = self.gain.reshape(-1,4,2,2)
            mix = np.einsum('ntki,nkij->ntkj',jj.reshape(-1,12,4,2),g).reshape(-1,12,8)
            lag = np.repeat(self.lag.reshape(-1,4),2,axis=1)[:,None]
            J = np.concatenate([mix*lag,mix*(1-lag)],axis=-1)
            J = J.reshape(self.sc,n,12,16)[:,1:]
            JW = J * ww.reshape(self.sc,n,12,1)[:,1:]
            blocks = (J.swapaxes(-1,-2) @ JW).sum(0)
            vec = (JW.swapaxes(-1,-2) @ rr.reshape(self.sc,n,12,1)[:,1:]).sum(0)[...,0]
            for t0 in range(1,n):
                lo = 8 if t0==1 else 0
                hi = 8 if t0==n-1 else 16
                sl = slice(8*(t0-2)+lo,8*(t0-2)+hi)
                h[sl,sl] += blocks[t0-1,lo:hi,lo:hi]
                grad[sl] += vec[t0-1,lo:hi]
        if guides is not None:
            # A coarse corridor fit before applying repulsive constraints.
            disks, centers, weight = guides
            residual = p[self.sc//2][:,disks] - centers
            energy += weight*squared(residual)
            if with_jac:
                for col,k in enumerate(disks):
                    s = np.full(n,self.sc//2)
                    t = np.arange(n)
                    d = differential(q[s,t],poses[s,t],np.full(n,k))[...,3]
                    j = self.scatter(d.transpose(0,2,1).reshape(-1,8),s.repeat(3),t.repeat(3))
                    h += weight*(j.T@j)
                    grad += weight*(residual[:,col].ravel()@j)
        elif penalty:
            # Relative closest approach between successive disk centers
            # and moving obstacles. The minimizer's time derivative drops out.
            rel = p[...,None,:] - c['centers'][:,None,:,:]
            a = rel[:,:-1]
            d = rel[:,1:] - a
            dot = np.einsum('...i,...i->...',d,d)
            tau = np.clip(-np.einsum('...i,...i->...',a,d)/np.maximum(dot,1e-24),0,1)
            v = a + tau[...,None]*d
            norm = np.sqrt(np.einsum('...i,...i->...',v,v))
            gap = norm - (3.5 + .66 + c['radii'])
            s,t,k,o = np.nonzero(gap<0)
            if len(s):
                ix = (s,t,k,o)
                e = gap[ix]
                energy += penalty*squared(e)
                if with_jac:
                    normal = v[ix]/np.maximum(norm[ix][:,None],1.e-12)
                    j = 0.
                    for step,alpha in enumerate((1-tau[ix],tau[ix])):
                        u = t+step
                        d = differential(q[s,u],poses[s,u],k)[...,3]
                        proj = np.einsum('nki,ni->nk',d,normal)
                        j += self.scatter(proj*alpha[:,None],s,u)
                    h += penalty*(j.T@j)
                    grad += penalty*(e@j)
        if with_jac:
            return energy,h,grad
        return energy

    def refine(self, x, stages):
        for steps, penalty, robust, guides, damping in stages:
            for _ in range(steps):
                prev,h,g = self.system(x,penalty,robust,guides)
                h.flat[::len(g)+1] += damping
                delta = cho_solve(cho_factor(h,check_finite=False),-g,check_finite=False)
                delta = delta.reshape(-1,4,2)
                size = np.abs(delta).max()
                if size<1.e-6:
                    break
                alpha = min(.38/size,1.)
                for _ in range(8):
                    new = x.copy()
                    new[1:-1] += alpha*delta
                    now = self.system(new,penalty,robust,guides,False)
                    if now < prev:
                        x = new
                        damping = max(.2, damping*(.45 if alpha>=.9 else 1.4))
                        break
                    alpha *= .5
                else:
                    damping *= 12.
                    if damping>1.e5:
                        break
        return x
