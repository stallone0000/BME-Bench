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
    for ax,coeff in enumerate((.12,1.,1.)):
        left = [slice(None)]*3
        right = left.copy()
        left[ax], right[ax] = slice(None,-1), slice(1,None)
        i,j = tuple(left),tuple(right)
        diff = a[i]-a[j]
        u = 1+(diff/eps)**2
        base = np.sqrt(u)
        for _ in range({1.:0,.5:1,.25:2,.125:3}[power]):
            np.sqrt(base,out=base)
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
    locked = ~valid.any(2)
    h = float(dat['spread'])
    # Robust loss scales follow the estimated dose.
    sigma = dat['sigma']
    level = np.median(sigma[valid])
    wt = valid*np.clip((level/sigma)**2,.28,2.8)
    scale = np.maximum(sigma,.5*level)*[9,4,2.6,2][stage]
    roughness = [3.,2.,2.5,3.2][stage]*level
    eps = [.03,.016,.007,.002][stage]
    power = [1.,.5,.25,.125][stage]
    target = x.copy()
    follow = int(dat['epoch'])
    if not follow and stage == 0:
        CTReconstructor.material0 = None
        # Recover incident transmission before fitting linear projections.
        # Missing pulses still illuminate the panel. Initially impute their
        # flux at open beam, then replace it with the fitted transmission.
        self.gamma = .7
        direct = np.broadcast_to(det.I, y.shape)
        for _ in range(2):
            length = det.initial_lengths(dat, direct)
            x = self.CG(lambda v:self.AT(valid*self.A(v))+self.gamma*v,
                        self.AT(valid*length),x.copy(),n_inner=22)
            x = x.clip(0,2.5)*mask
            trans = np.exp(-.018*self.A(x))
            direct = det.I*trans*(1-det.soft+det.soft*trans)
    # Retain material coordinates between stages. The prior regularizes the
    # response image without amplifying high frequencies by repeated inversion.
    if stage:
        z = self.material
    elif follow:
        z = CTReconstructor.material0
    else:
        z = invert(x,h)
    support = mask if stage < 2 else mask & (z > .16)
    start = np.concatenate([z.ravel(),det.d.ravel()*3.,det.b*.38])
    k,l = z.size,z.size+enc.size
    def unpack(v):
        f = v[:k].reshape(x.shape)
        det.d = v[k:l].reshape(enc.shape)/3.
        det.d[locked] = enc[locked]
        det.b = v[l:]/.38
        return f
    def objective(v):
        f = unpack(v)
        image = smooth(f*support,h)*mask
        rays = det.raw(image)
        pred,flux,absorption = det.readout(det.blend(rays))
        r = pred-y
        if stage < 2:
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
            # Shrink changes before blurring to keep small enhancements localized.
            delta = f-CTReconstructor.material0
            width = [.022,.009,.005,.0018][stage]
            u = 1+(delta/width)**2
            v0 = u**.12
            strength = [.035,.022,.018,.014][stage]
            if stage == 3:
                # Account for the smaller direct signal when lag is strong.
                strength /= (1.-dat["fraction"].sum())**1.5
            cost += strength*width/.24*(v0-1).sum()
            temporal = (strength/width)*delta*(v0/u)
            db = det.b-dat['flat']
            cost += 18.*np.sum(db*db)
            gb += 36.*db
        if stage:
            rho = [.0,.24,.085,.015][stage]
            diff = image-target
            cost += .5*rho*(diff**2).sum()
            gx += rho*diff
        grad = smooth(gx*mask,h)*support
        extra = f-f.clip(0.,2.5)*mask
        cost += 2.*np.sum(extra*extra)
        grad += 4.*extra
        if follow:
            grad += temporal
            cost += regularize(delta,grad,.44*roughness,eps,power)
        else:
            cost += regularize(f,grad,roughness,eps,power)
        gd[locked] = 0.
        return cost, np.concatenate([grad.ravel(),gd.ravel()/3.,gb/.38])
    cap = [65,70,80,95] if follow else [165,205,205,230]
    res = minimize(objective,start,jac=True,method='L-BFGS-B',
                   options={'maxiter':cap[stage], 'maxcor':10, 'ftol':1.e-10})
    self.material = unpack(res.x)*support
    out = smooth(self.material,h)*mask
    if stage == 2:
        self.previous = out.clip(0.,2.5)
    if stage == 3:
        from sampler import Sampler
        if not follow:
            CTReconstructor.material0 = self.material.copy()
            CTReconstructor.prior = Sampler()
        # Correct the predicted terminal displacement under nonnegativity.
        goal = out.copy()
        body = (goal>.025)
        normal = self.AT(self.A(body.astype(float))).clip(50.)
        out = (out-.32*(x-self.previous)).clip(0.,2.5)
        for _ in range(3):
            u = CTReconstructor.prior.advance(out, mask, 3, 0, 1.5)
            error = u-goal
            # Preserve section contrast and redistribute clipped residuals
            # along the rays crossing tissue.
            offset = (error-out).clip(0.)
            change = .50*offset[::-1]*body
            spill = self.AT(self.A(offset+change))/normal
            out = np.clip(out-error+change-.85*spill*body,0.,2.5)*mask
    det.d = det.d.clip(-.4,.4)
    if stage == 3 and follow:
        # Fuse the two estimates of one fixed physical flat field.
        det.b = .45*det.b + .55*dat["flat"]
    det.b = det.b.clip(-1.5,1.5)
    return out.clip(0.,2.5),det.d,det.b,0,1.5
