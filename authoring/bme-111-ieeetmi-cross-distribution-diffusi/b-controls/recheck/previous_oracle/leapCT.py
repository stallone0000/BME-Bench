import numpy as np
from detector import Response


class CTReconstructor:
    """Paired fan-beam reconstruction using a calibrated response."""
    def __init__(self, data):
        self.data = data
        self.sino_img = data['y']
        self.response = Response(data)
        self.gamma = 1.
        self.eps = 1e-8

    def A(self, f):
        return self.response.project(f)

    def AT(self, g):
        return self.response.backproject(g)

    def apply_data_consistency(self, x, stage):
        """Return updated volume, shifts, offsets, token and guidance."""
        return recover(self, x, stage)

    def A_cg(self, x):
        """CG system operator: (A^T A + gamma*I)."""
        return self.AT(self.A(x)) + self.gamma * x

    def CG(self, A_fn, b_cg, x, n_inner=10):
        """Conjugate Gradient solver."""
        r = b_cg - A_fn(x)
        p = r
        rs_old = np.vdot(r, r)
        for i in range(n_inner):
            Ap = A_fn(p)
            a = rs_old / np.vdot(p, Ap)
            x += a * p
            r -= a * Ap
            rs_new = np.vdot(r, r)
            if np.sqrt(rs_new) < self.eps:
                break
            p = r + (rs_new / rs_old) * p
            rs_old = rs_new
        return x

from scipy.optimize import minimize
from scipy.ndimage import convolve1d


def smooth(z, h):
    k = [h,1-2*h,h]
    return convolve1d(convolve1d(z,k,axis=1),k,axis=2)


def invert(x, h):
    n = x.shape[1]
    mat = convolve1d(np.eye(n),[h,1-2*h,h],axis=0)
    inv = np.linalg.inv(mat)
    return inv @ x @ inv


def regularize(a, grad, weight, eps, power):
    # Coupled sparse jumps with a separate penalty on through-plane changes
    loss = 0.
    for ax,coeff in enumerate((.62,1.,1.)):
        left = [slice(None)]*3
        right = left.copy()
        left[ax], right[ax] = slice(None,-1), slice(1,None)
        i,j = tuple(left),tuple(right)
        diff = a[i]-a[j]
        u = 1+(diff/eps)**2
        base = np.sqrt(u) if power==1 else u**(power/2)
        w = weight*coeff
        loss += w*eps/power*(base-1).sum()
        g = w/eps*diff*(base/u)
        grad[i] += g
        grad[j] -= g
    return loss


def recover(self, x, stage):
    dat, det = self.data, self.response
    mask, y = dat['mask'], dat['y']
    enc, valid = dat['encoder'], dat['valid']
    h = float(dat['spread'])
    # Robust loss scales follow the estimated dose.
    sigma = dat['sigma']
    level = np.median(sigma[valid])
    wt = valid*np.clip((level/sigma)**2,.28,2.8)
    scale = np.maximum(sigma,.5*level)*[9,4,2.6,2][stage]
    roughness = [3.,2.,1.6,1.3][stage]*level
    eps = [.03,.016,.008,.004][stage]
    power = [1.,.55,.23,.12][stage]
    target = x.copy()
    follow = int(dat['epoch'])
    if follow:
        x0 = dat['reference']
        if stage == 0:
            x = x0
    elif stage == 0:
        # Warm start with the shifted normal equations.
        self.gamma = .7
        x = self.CG(lambda v:self.AT(valid*self.A(v))+self.gamma*v,
                    self.AT(y),x.copy(),n_inner=22)
        x = x.clip(0,2.5)*mask
    # Retain material coordinates between stages. The prior regularizes the
    # response image without amplifying high frequencies by repeated inversion.
    z = invert(x,h) if stage == 0 else self.material
    start = np.concatenate([z.ravel(),det.d.ravel()*4.,det.b*.35])
    k,l = z.size,z.size+enc.size
    def unpack(v):
        f = v[:k].reshape(x.shape)
        det.d = v[k:l].reshape(enc.shape)/4.
        det.b = v[l:]/.35
        return f
    def objective(v):
        f = unpack(v)
        image = smooth(f,h)*mask
        rays = det.raw(image)
        pred,flux,absorption = det.readout(det.blend(rays))
        r = pred-y
        if stage < 3:
            norm = np.sqrt(1+(r/scale)**2)
            cost = np.sum(wt*scale**2*(norm-1))
            deriv = wt*r/norm
        else:
            # Remove residual impulse influence after the coarse fit.
            q = (r/(2*scale))**2
            cost = np.sum(2*wt*scale**2*np.log1p(q))
            deriv = wt*r/(1+q)
        gb = (deriv/det.I).sum((0,1))
        deriv = det.pullback(deriv,flux,absorption)
        gd = (deriv*det.shear(rays)).sum(2)
        gx = self.AT(deriv)
        # A heavy-tailed offset prior limits radial bias while tolerating bad bins.
        u = (det.b/.18)**2
        cost += 20*level**2*np.log1p(u).sum()
        gb += 40*(level/.18)**2*det.b/(1+u)
        for a,g,rho in [(det.d-enc,gd,(level/.115)**2),
                        (det.d-det.d.clip(-.40,.40),gd,140.)]:
            cost += .5*rho*np.sum(a*a)
            g += rho*a
        if follow:
            delta = image-x0
            width = [.04,.012,.005,.002][stage]
            u = 1+(delta/width)**2
            v0 = u**.12
            strength = [.08,.06,.045,.03][stage]
            cost += strength*width/.24*(v0-1).sum()
            gx += (strength/width)*delta*(v0/u)
            db = det.b-dat['flat']
            cost += 18.*np.sum(db*db)
            gb += 36.*db
        if stage:
            rho = [.0,.24,.13,.07][stage]
            diff = image-target
            cost += .5*rho*(diff**2).sum()
            gx += rho*diff
        grad = smooth(gx*mask,h)
        extra = f-f.clip(0.,2.5)*mask
        cost += 2.*np.sum(extra*extra)
        grad += 4.*extra
        cost += regularize(f,grad,roughness,eps,power)
        return cost, np.concatenate([grad.ravel(),gd.ravel()/4.,gb/.35])
    cap = [280,350,420,500] if follow else [550,700,850,1100]
    res = minimize(objective,start,jac=True,method='L-BFGS-B',
                   options={'maxiter':cap[stage], 'maxcor':10, 'ftol':1.e-10})
    self.material = unpack(res.x).copy()
    out = smooth(self.material,h)*mask
    if stage == 3:
        # Estimate systematic prior bias from the previous paired update.
        out -= .43*(x-self.previous) - .04*self.displacement
        # Suppress noise-scale antisymmetric modes while preserving the
        # slice sum. Large focal differences receive negligible shrinkage.
        diff = out[1]-out[0]
        transfer = .055*diff/(1+(diff/.008)**4)
        out[0] += transfer
        out[1] -= transfer
    if stage == 2:
        self.displacement = x-self.previous
    self.previous = out.clip(0.,2.5)
    det.d = det.d.clip(-.4,.4)
    det.d[~valid.any(2)] = enc[~valid.any(2)]
    if stage == 3 and follow:
        # Fuse the two estimates of one fixed physical flat field.
        det.b = .6*det.b + .4*dat["flat"]
    det.b = det.b.clip(-1.5,1.5)
    return out.clip(0.,2.5),det.d,det.b,int(h>.14),.75
