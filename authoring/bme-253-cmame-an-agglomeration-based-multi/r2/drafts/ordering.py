"""Joint reconstruction of the contact array and shot-specific optics."""
import numpy as np
from scipy.linalg import cho_factor, cho_solve, eigh, solve
from scipy.special import ndtr, ndtri
from scipy.stats import qmc
from threadpoolctl import threadpool_limits

import sheet


class Tissue:
    """Apply the implicit nodal solve in the tensor-product mass basis."""
    def __init__(self, n, rx, ry, dt):
        m = np.array([[2., 1.], [1., 2.]]) / 6
        mass = np.kron(np.eye(n), m)
        g = np.array([-1., 1.])
        stiff = np.kron(np.eye(n), np.outer(g, g))
        jump = np.array([0., 1., -1., 0.])
        flux = np.tile(g, 2) / 2
        face = 2*np.outer(jump, jump) - np.outer(jump, flux) - np.outer(flux, jump)
        for i in range(n - 1):
            stiff[2*i:2*i+4, 2*i:2*i+4] += face
        lam, self.basis = eigh(stiff, mass)
        self.analysis = self.basis.T @ mass
        self.inv = 1 / (1 + ry*lam[:, None] + rx*lam[None, :])
        self.tangent_basis = self.basis.astype(np.float32)
        self.tangent_analysis = self.analysis.astype(np.float32)
        self.tangent_inv = self.inv.astype(np.float32)
        self.n = n
        self.dt = dt
        self.step = 100*dt

    def diffuse(self, rhs):
        a = self.analysis
        v = self.basis
        return v @ ((a @ rhs @ a.T) * self.inv) @ v.T

    def diffuse_tangent(self, rhs):
        a = self.tangent_analysis
        v = self.tangent_basis
        return v @ ((a @ rhs @ a.T) * self.tangent_inv) @ v.T

    def nodes(self, x):
        n = self.n
        return x.reshape(-1, n, n, 2, 2).transpose(0, 1, 3, 2, 4).reshape(-1, 2*n, 2*n)

    def cells(self, x):
        n = self.n
        return x.reshape(-1, n, 2, n, 2).mean(axis=(2, 4)).reshape(-1, n*n)

    def lift(self, q):
        n = self.n
        return np.repeat(np.repeat(q.reshape(-1, n, n), 2, axis=1), 2, axis=2)

    def run(self, u, w, q, dq=None):
        means, derivs = [], []
        dt = self.dt
        # These constants and the update order match native.cc. Propagate
        # derivatives through the new recovery and old voltage at each step.
        rec = 1 / (1 + 4*dt)
        drive = 40*dt*rec
        for f in range(3):
            w, ionic = sheet.reaction(u, w, dt)
            rhs = u - self.step*ionic
            if f == 0:
                rhs += self.lift(q)
            if dq is not None:
                if f == 0:
                    du = self.lift(dq.T.astype(np.float32))
                    dw = np.zeros_like(du)
                else:
                    dw = rec*dw + drive*du
                    slope = 19.5*(3*u*u - 2.026*u + .013)
                    tangent = (1-self.step*slope).astype(np.float32)
                    du = tangent*du - self.step*dw
                du = self.diffuse_tangent(du)
                derivs.append(self.cells(du))
            u = self.diffuse(rhs)
            means.append(self.cells(u))
        return np.concatenate(means), derivs


def gaussian(x, y, centers, widths):
    """Evaluate an ellipse and its center and covariance derivatives."""
    dx = x - centers[:, 0, None]
    dy = y - centers[:, 1, None]
    a, b = np.exp(-widths[:, :2]).T[:, :, None]
    corr = np.tanh(widths[:, 2, None])
    xx, yy = dx*a, dy*b
    inv = 1 / (1 - corr*corr)
    power = (xx*xx + yy*yy - 2*corr*xx*yy)*inv
    value = np.exp(-.5*power)
    gx = (xx - corr*yy)*inv
    gy = (yy - corr*xx)*inv
    jac = np.stack((gx*a, gy*b, gx*xx, gy*yy, xx*yy - corr*power), axis=-1)
    return value, value[..., None]*jac


class Quartet:
    def __init__(self, tissue, blur, noise, sites, u, w, frames):
        self.tissue = tissue
        self.u = tissue.nodes(u.T)
        self.w = tissue.nodes(w.T)
        self.n = n = tissue.n
        self.k = sites
        yy, xx = np.indices((n, n), dtype=float)
        self.x = xx.ravel() + .5
        self.y = yy.ravel() + .5
        self.dist = np.arange(n)[None, :] - np.arange(n)[:, None]
        self.blur = blur
        self.plane = np.column_stack((np.ones(n*n), 2*self.x/n-1, 2*self.y/n-1))
        self.obs = frames.transpose(2, 0, 1).copy()
        self.valid = np.isfinite(self.obs)
        self.obs[~self.valid] = 0
        self.noise = noise
        self.offset_scale = .022
        self.outliers = .05
        self.fault = None
        self.shoulder = False

    def camera(self, shift, blur=None):
        blur = self.blur if blur is None else blur
        z = (self.dist - shift) / blur**2
        k = np.exp(-.5*z*(self.dist - shift))
        k /= k.sum(axis=1, keepdims=True)
        return k, k*(z - (z*k).sum(axis=1, keepdims=True))

    def layout(self):
        p = self.k*(11 if self.shoulder else 5)
        return p, p+4*self.k, p+4*self.k+20

    def unpack(self, theta):
        p, a, c = self.layout()
        return (theta[:p].reshape(self.k, -1),
                theta[p:a].reshape(4, self.k),
                theta[a:c].reshape(4, 5),
                theta[c:].reshape(4, 3, 3))

    def profiles(self, geom):
        main, j = gaussian(self.x, self.y, geom[:, :2], geom[:, 2:5])
        if not self.shoulder:
            return main, j
        tail, jt = gaussian(self.x, self.y, geom[:, :2]+geom[:, 5:7],
                            geom[:, 2:5]+geom[:, 8:11])
        mix = geom[:, 7, None]
        jac = np.concatenate(((1-mix[..., None])*j + mix[..., None]*jt,
                              mix[..., None]*jt[..., :2], (tail-main)[..., None],
                              mix[..., None]*jt[..., 2:]), axis=-1)
        return (1-mix)*main + mix*tail, jac

    def evaluate(self, theta, jacobian):
        geom, logamp, camera, offset = self.unpack(theta)
        profiles, dp = self.profiles(geom)
        amp = np.exp(logamp)
        q = amp @ profiles
        p, a, c = self.layout()
        residuals, design = [], []
        n = self.n
        for s in range(4):
            dq = None
            if jacobian:
                geom_jac = (dp*amp[s, :, None, None]).transpose(1, 0, 2).reshape(n*n, p)
                dq = np.column_stack((geom_jac, profiles.T*amp[s]))
                dq[q[s] >= .8] = 0
            means, dm = self.tissue.run(self.u[s:s+1], self.w[s:s+1], np.minimum(q[s], .8), dq)
            means = means.reshape(3, n, n)
            kx, dx = self.camera(camera[s, 0])
            ky, dy = self.camera(camera[s, 1])
            gain = np.exp(self.plane @ camera[s, 2:])
            image = (ky @ means @ kx.T).reshape(3, -1)*gain
            mask = self.valid[s]
            residuals.append((image + offset[s] @ self.plane.T - self.obs[s])[mask])
            if jacobian:
                jac = np.zeros((3, n*n, theta.size))
                dj = (ky @ np.asarray(dm).reshape(3, p+self.k, n, n) @ kx.T)
                dj = dj.reshape(3, p+self.k, n*n).transpose(0, 2, 1)*gain[None, :, None]
                jac[..., :p] = dj[..., :p]
                jac[..., p+s*self.k:p+(s+1)*self.k] = dj[..., p:]
                cj = jac[..., a+5*s:a+5*s+5]
                cj[..., 0] = (ky @ means @ dx.T).reshape(3, -1)*gain
                cj[..., 1] = (dy @ means @ kx.T).reshape(3, -1)*gain
                cj[..., 2:] = image[..., None]*self.plane
                for f in range(3):
                    jac[f, :, c+9*s+3*f:c+9*s+3*f+3] = self.plane
                design.append(jac[mask])
        return np.concatenate(residuals), np.concatenate(design) if jacobian else None

    def prior(self, theta):
        geom, amp, cam, off = self.unpack(theta)
        ident = np.eye(theta.size)
        p, a, c = self.layout()
        gj = ident[:p].reshape(*geom.shape, -1)
        aj = ident[p:a].reshape(*amp.shape, -1)
        cj = ident[a:c].reshape(*cam.shape, -1)
        oj = ident[c:].reshape(*off.shape, -1)
        residuals, designs = [], []

        def add(r, j, scale):
            residuals.append((r/scale).ravel())
            designs.append((j/np.broadcast_to(scale, r.shape)[..., None]).reshape(-1, theta.size))

        # Uniform calibration bounds carry most of the calibration information.
        add(cam, cj, np.array([.53, .53, .155, .115, .115]))
        add(off, oj, self.offset_scale)
        add(geom[:, 2:5] - np.array([.14, .14, 0]), gj[:, 2:5], np.array([.38, .38, .42]))
        sx, sy = np.exp(2*geom[:, 2]), np.exp(2*geom[:, 3])
        rho = np.tanh(geom[:, 4])
        cross = rho*np.sqrt(sx*sy)
        delta = .5*(sx-sy)
        sep = np.sqrt(delta**2+cross**2+1e-12)
        for sign, low, high in ((-1, .59, 1.89), (1, .59, 1.89)):
            lam = .5*(sx+sy)+sign*sep
            width = .5*np.log(lam)
            xgrad = (sx + sign*(delta*sx+cross**2)/sep)/(2*lam)
            ygrad = (sy + sign*(-delta*sy+cross**2)/sep)/(2*lam)
            zgrad = sign*cross*np.sqrt(sx*sy)*(1-rho**2)/(2*sep*lam)
            jac = xgrad[:, None]*gj[:, 2]+ygrad[:, None]*gj[:, 3]+zgrad[:, None]*gj[:, 4]
            bound = width-np.clip(width, np.log(low), np.log(high))
            add(bound, jac*(bound != 0)[:, None], .028)
        left, right = np.triu_indices(self.k, 1)
        d = geom[left, :2]-geom[right, :2]
        distance = np.sqrt((d*d).sum(axis=1)+1e-9)
        separation = np.minimum(distance-3.45, 0)
        sep_j = np.einsum('ki,kij->kj', d/distance[:, None],
                          gj[left, :2]-gj[right, :2])
        add(separation, sep_j*(separation < 0)[:, None], .23)
        for k in range(self.k):
            keep = np.ones(4, dtype=bool)
            if self.fault is not None and self.fault[1] == k:
                keep[self.fault[0]] = False
            x, j = amp[keep, k], aj[keep, k]
            delta = x-x.mean()
            contrast = j-j.mean(axis=0)
            if self.fault is None:
                # Saturate this prior until a failed shot has been identified.
                scale = np.sqrt(.055**2 + .7*delta**2)
                add(delta/scale, contrast*(.055**2/scale**3)[:, None], 1.)
            else:
                add(delta, contrast, .022)
            mean = x.mean()
            add(np.asarray(mean-np.log(.49)), j.mean(axis=0), .29)
            if self.fault is not None:
                edge = mean-np.clip(mean, np.log(.347), np.log(.654))
                add(np.asarray(edge), j.mean(axis=0)*(edge != 0), .026)
                if not keep.all():
                    failed = self.fault[0]
                    ratio = np.exp(amp[failed, k]-mean)
                    derivative = ratio*(aj[failed, k]-j.mean(axis=0))
                    add(np.asarray(ratio-.456), derivative, .132)
                    edge = ratio-np.clip(ratio, .237, .65)
                    add(np.asarray(edge), derivative*(edge != 0), .032)
        if self.shoulder:
            add(geom[:, 7] - .113, gj[:, 7], .023)
            add(geom[:, 8:11], gj[:, 8:11], np.array([.18, .18, .22]))
            # Measure shoulder separation in the main ellipse's coordinates.
            x, y = np.exp(-geom[:, 2])*geom[:, 5], np.exp(-geom[:, 3])*geom[:, 6]
            rho = np.tanh(geom[:, 4])
            l2 = (x*x + y*y - 2*rho*x*y)/(1-rho*rho)
            l = np.sqrt(l2 + 1e-8)
            gx = (x-rho*y)/(1-rho*rho)/l
            gy = (y-rho*x)/(1-rho*rho)/l
            j = (-gx*x)[:, None]*gj[:, 2] + (-gy*y)[:, None]*gj[:, 3]
            j += ((rho*l2-x*y)/l)[:, None]*gj[:, 4]
            j += (gx*np.exp(-geom[:, 2]))[:, None]*gj[:, 5]
            j += (gy*np.exp(-geom[:, 3]))[:, None]*gj[:, 6]
            add(l-1.30, j, .29)
        return np.concatenate(residuals), np.concatenate(designs)

    def clip(self, theta):
        geom, amp, cam, off = self.unpack(theta)
        geom[:, :2] = np.clip(geom[:, :2], -.15, self.n+.15)
        geom[:, 2:5] = np.clip(geom[:, 2:5], [-.63, -.63, -.82], [.71, .71, .82])
        if self.shoulder:
            geom[:, 5:] = np.clip(geom[:, 5:], [-3.4, -3.4, .068, -.38, -.38, -.42],
                                  [3.4, 3.4, .166, .38, .38, .42])
        amp[:] = np.clip(amp, np.log(.055), np.log(.79))
        cam[:] = np.clip(cam, [-.65, -.65, -.23, -.17, -.17], [.65, .65, .23, .17, .17])
        return theta

    def likelihood(self, r, broad):
        sigma = self.noise
        if broad:
            scale = 2.3*sigma
            h = np.sqrt(1+(r/scale)**2)
            return ((scale/sigma)**2*(h-1)).sum(), 1/h
        clean = -.5*(r/sigma)**2
        outlier = np.log(self.outliers/(1-self.outliers)*sigma/.10) - .5*(r/.10)**2
        logp = np.logaddexp(clean, outlier)
        prob = np.exp(clean-logp)
        return -logp.sum(), prob + (1-prob)*(sigma/.10)**2

    def fit(self, theta, iterations, broad=False):
        damping = .008
        sigma = self.noise
        r, j = self.evaluate(theta, True)
        for _ in range(iterations):
            score, weight = self.likelihood(r, broad)
            pr, pj = self.prior(theta)
            score += .5*(pr@pr)
            jw = j*(np.sqrt(weight)/sigma)[:, None]
            h = jw.T@jw + pj.T@pj
            g = j.T@(weight*r/sigma**2) + pj.T@pr
            diag = np.maximum(np.diag(h), 1)
            # Freeze outward directions at active bounds and solve for the rest.
            active = np.abs(self.clip(theta - 1e-5*np.sign(g))-theta) < 1e-9
            g[active] = 0
            h[active, :] = 0
            h[:, active] = 0
            h[active, active] = diag[active]
            accepted = False
            for _ in range(5):
                step = solve(h+np.diag(damping*diag), -g, assume_a='pos', check_finite=False)
                trial = self.clip(theta + step)
                rt, _ = self.evaluate(trial, False)
                pt, _ = self.prior(trial)
                value = self.likelihood(rt, broad)[0] + .5*(pt@pt)
                if value < score:
                    theta = trial
                    damping = max(.00012, damping*.45)
                    accepted = True
                    break
                damping *= 5
            if not accepted or score-value < .025:
                break
            r, j = self.evaluate(theta, True)
        return theta

    def initial(self, templates, widths):
        kx, _ = self.camera(0.)
        baseline = []
        for s in range(4):
            v, _ = self.tissue.run(self.u[s:s+1], self.w[s:s+1], np.zeros(self.n**2))
            baseline.append((kx @ v.reshape(3, self.n, self.n) @ kx.T).reshape(3, -1))
        valid = self.valid
        data = self.obs - baseline
        offsets = np.zeros((4, 3, 3))
        for s in range(4):
            for f in range(3):
                m = valid[s, f]
                if m.sum() < 5:
                    continue
                plane, d = self.plane[m], data[s, f, m]
                beta = np.zeros(3)
                for _ in range(5):
                    err = d-plane@beta
                    weight = 1/np.sqrt(1+(err/.027)**2)
                    weight *= np.where(err > 0, .40, 1.)
                    beta = solve(plane.T@(weight[:, None]*plane) + .01*np.eye(3),
                                 plane.T@(weight*d), assume_a='pos')
                data[s, f] -= self.plane @ beta
                offsets[s, f] = beta
        coverage = valid.sum(axis=(0, 1))
        average = (np.clip(data, -.06, .7)*valid).sum(axis=(0, 1))/np.maximum(coverage, 1)
        w = coverage / 12
        # Fit the pilot image after projecting out its unknown background plane.
        plane = self.plane
        normal = plane.T@(w[:, None]*plane) + 1e-8*np.eye(3)
        projection = solve(normal, plane.T*w, assume_a='pos')
        t = templates - (templates@projection.T)@plane.T
        signal = average - plane@(projection@average)
        norm = (t*t)@w
        distances = (self.x[:, None]-self.x)**2+(self.y[:, None]-self.y)**2
        selections = []
        m = self.n**2
        tw = t*w

        def choose(residual, chosen, limit):
            corr = tw@residual
            scale = np.clip(corr/np.maximum(norm, 1e-12), .27, .68)
            scores = scale*(2*corr-scale*norm)
            if chosen:
                masked = np.any(distances[np.array(chosen)%m] < 2.9**2, axis=0)
                scores[np.tile(masked, len(widths))] = -np.inf
            scores[limit:] = -np.inf
            idx = scores.argmax()
            return idx, scale[idx]

        for limit in (len(t), 3*m, 2*m, m):
            residual = signal.copy()
            chosen, amps = [], []
            for _ in range(self.k):
                idx, amp = choose(residual, chosen, limit)
                chosen.append(idx)
                amps.append(amp)
                residual -= amp*t[idx]
            for _ in range(5):
                old = chosen.copy()
                for k in range(self.k):
                    residual += amps[k]*t[chosen[k]]
                    chosen[k], amps[k] = choose(residual, chosen[:k]+chosen[k+1:], len(t))
                    residual -= amps[k]*t[chosen[k]]
                if old == chosen:
                    break
            value = (w*residual**2).sum()
            selections.append((value, chosen, amps))
        starts = []
        for _, chosen, amps in sorted(selections, key=lambda item: item[0]):
            if any(np.min(distances[np.array(old)[:, None]%m, np.array(chosen)%m],
                          axis=1).max() <= 2. for old, _ in starts):
                continue
            rows = []
            for idx in chosen:
                cell = idx % m
                width = np.log(widths[idx//m])
                rows.append([self.x[cell], self.y[cell], width, width, 0.])
            init = np.r_[np.ravel(rows), np.tile(np.log(amps), 4), np.zeros(20), offsets.ravel()]
            starts.append((chosen, init))
        return [init for _, init in starts]

    def add_shoulders(self, theta):
        geom, amp, cam, off = self.unpack(theta)
        residual, jac = self.evaluate(theta, True)
        _, weight = self.likelihood(residual, False)
        weighted = jac*np.sqrt(weight)[:, None]
        normal = weighted.T@weighted + 1e-5*np.eye(theta.size)
        # Compare directional shoulder signatures after allowing the fitted
        # main ellipses, amplitudes and cameras to readjust.
        angles = np.arange(12)*np.pi/6
        unit = np.stack((np.cos(angles), np.sin(angles)), axis=-1)
        offsets = []
        for k, row in enumerate(geom):
            rho = np.tanh(row[4])
            transform = np.array([[1., 0.], [rho, np.sqrt(1-rho*rho)]])
            offsets.append(1.34*(unit @ transform.T)*np.exp(row[2:4]))
        offsets = np.array(offsets)
        # The first-order signature can be propagated for every direction at once.
        main, _ = self.profiles(geom)
        centers = (geom[:, None, :2]+offsets).reshape(-1, 2)
        tails, _ = gaussian(self.x, self.y, centers, np.repeat(geom[:, 2:5], len(angles), axis=0))
        diff = tails - np.repeat(main, len(angles), axis=0)
        signatures = []
        for s in range(4):
            dq = diff.T*np.repeat(np.exp(amp[s]), len(angles))
            q = np.exp(amp[s])@main
            dq[q >= .8] = 0
            _, dm = self.tissue.run(self.u[s:s+1], self.w[s:s+1], np.minimum(q, .8), dq)
            kx, _ = self.camera(cam[s, 0])
            ky, _ = self.camera(cam[s, 1])
            gain = np.exp(self.plane@cam[s, 2:])
            img = (ky @ np.asarray(dm).reshape(3, -1, self.n, self.n) @ kx.T)
            img = img.reshape(3, -1, self.n**2).transpose(0, 2, 1)*gain[None, :, None]
            signatures.append(img[self.valid[s]])
        sig = np.concatenate(signatures)*np.sqrt(weight)[:, None]
        sig -= weighted @ solve(normal, weighted.T@sig, assume_a='pos')
        change = 2*.112*(sig.T@(residual*np.sqrt(weight))) + .112**2*(sig**2).sum(axis=0)
        indices = change.reshape(self.k, -1).argmin(axis=1)
        expanded = np.column_stack((geom, offsets[np.arange(self.k), indices], np.full(self.k, .112),
                                    np.zeros((self.k, 3))))
        self.shoulder = True
        return np.r_[expanded.ravel(), amp.ravel(), cam.ravel(), off.ravel()]

    def relocate(self, theta, templates, widths):
        geom, amp, cam, off = self.unpack(theta)
        r, _ = self.evaluate(theta, False)
        residual = np.zeros_like(self.obs)
        residual[self.valid] = -np.clip(r, -.19, .19)
        # Bring the residuals back into the approximate common camera grid.
        numerator = np.zeros(self.n**2)
        coverage = np.zeros(self.n**2)
        for sh in range(4):
            kx, _ = self.camera(-cam[sh, 0], .52)
            ky, _ = self.camera(-cam[sh, 1], .52)
            # A narrow interpolation suffices for locating an omitted footprint.
            gain = np.exp(self.plane@cam[sh, 2:])
            signal = (residual[sh].sum(axis=0)/gain).reshape(self.n, self.n)
            count = self.valid[sh].sum(axis=0).reshape(self.n, self.n)
            numerator += (ky @ signal @ kx.T).ravel()
            coverage += (ky @ count @ kx.T).ravel()
        plane = self.plane
        normal = plane.T@(coverage[:, None]*plane) + 1e-8*np.eye(3)
        projection = solve(normal, plane.T*coverage, assume_a='pos')
        response = templates - (templates@projection.T)@plane.T
        norm = (response**2) @ coverage
        peak = response@numerator/np.maximum(norm, 1e-10)
        d2 = (self.x-geom[:, 0, None])**2+(self.y-geom[:, 1, None])**2
        permitted = np.tile(d2.min(axis=0)>1.85**2, len(widths))
        strength = np.where(permitted, peak*np.sqrt(norm), 0)
        idx = strength.argmax()
        if peak[idx] < .043 or strength[idx] < .055:
            return theta
        before = self.likelihood(r, True)[0]
        old_profiles, _ = self.profiles(geom)
        energy = (old_profiles**2).sum(axis=1)*np.exp(2*amp.mean(axis=0))
        distance = ((geom[:, None, :2]-geom[None, :, :2])**2).sum(axis=2)
        close = 1 + 3*(distance < 3.35**2).sum(axis=1)
        order = np.argsort(energy/close)[:3]
        cell = idx % self.n**2
        best = theta
        for k in order:
            trial = theta.copy()
            shape, amps, _, _ = self.unpack(trial)
            width = np.log(widths[idx//self.n**2])
            shape[k] = [self.x[cell], self.y[cell], width, width, 0.]
            amps[:, k] = np.log(max(.32, min(.65, peak[idx])))
            trial = self.fit(trial, 10, broad=True)
            rtrial, _ = self.evaluate(trial, False)
            after = self.likelihood(rtrial, True)[0]
            if after < before - 7:
                best, before = trial, after
                break
        return best

    def calibrate_mean(self, theta):
        # The permissible camera range truncates the local uncertainty in the
        # jointly estimated array. Integrate over the 20 camera coefficients.
        r, j = self.evaluate(theta, True)
        pr, pj = self.prior(theta)
        _, weight = self.likelihood(r, False)
        jw = j*(np.sqrt(weight)/self.noise)[:, None]
        h = jw.T@jw + pj.T@pj
        g = j.T@(weight*r/self.noise**2) + pj.T@pr
        # Keep active profile and amplitude bounds while integrating over optics.
        _, a, c = self.layout()
        active = np.abs(self.clip(theta - 1e-5*np.sign(g))-theta) < 1e-9
        active[a:c] = False
        h[active, :] = 0
        h[:, active] = 0
        h[active, active] = 1
        g[active] = 0
        factor = cho_factor(h, check_finite=False)
        unbounded = theta-cho_solve(factor, g, check_finite=False)
        cov = cho_solve(factor, np.eye(theta.size)[:, a:c], check_finite=False)
        lower_factor = np.linalg.cholesky(cov[a:c])
        bounds = np.tile([.65, .65, .23, .17, .17], 4)
        normal = np.zeros((512, c-a))
        weight = np.ones(len(normal))
        for i in range(c-a):
            center = unbounded[a+i] + normal[:, :i]@lower_factor[i, :i]
            p = ndtr((-bounds[i]-center)/lower_factor[i, i])
            mass = ndtr((bounds[i]-center)/lower_factor[i, i])-p
            normal[:, i] = ndtri(np.clip(p+self.samples[:, i]*mass, 1e-13, 1-1e-13))
            weight *= mass
        if weight.sum() < 1e-14:
            return theta
        adjustment = lower_factor@(weight@normal)/weight.sum()
        posterior = unbounded + cov@solve(cov[a:c], adjustment, assume_a='pos')
        return self.clip(.20*theta+.80*posterior)

    def reconstruct(self, templates, widths):
        starts = self.initial(templates, widths)
        best = np.inf
        for start in starts[:3]:
            trial = self.fit(start, 12, broad=True)
            r, _ = self.evaluate(trial, False)
            value = self.likelihood(r, True)[0]
            if value < best:
                best, theta = value, trial
        relocated = self.relocate(theta, templates, widths)
        if relocated is not theta:
            theta = self.relocate(relocated, templates, widths)
        _, amp, _, _ = self.unpack(theta)
        drop = amp - np.median(amp, axis=0)
        rank = np.argsort(drop.ravel())
        start = theta
        best = np.inf
        for index in rank[:3]:
            if index != rank[0] and (drop.flat[index] > -.19
                                     or drop.flat[index]-drop.flat[rank[0]] > .36):
                break
            self.fault = np.unravel_index(index, drop.shape)
            trial = self.fit(start, 9)
            r, _ = self.evaluate(trial, False)
            pr, _ = self.prior(trial)
            value = self.likelihood(r, False)[0] + .5*(pr@pr)
            if value < best:
                best, theta, fault = value, trial, self.fault
        self.fault = fault
        _, _, _, offset = self.unpack(theta)
        variance = ((offset**2).sum()+12*.023**2)/48 + .0035**2
        self.offset_scale = np.clip(np.sqrt(variance), .014, .032)
        r, _ = self.evaluate(theta, False)
        _, weight = self.likelihood(r, False)
        self.outliers = np.clip(.75*np.mean(1-weight)+.25*.05, .027, .077)
        theta = self.fit(self.add_shoulders(theta), 19)
        theta = self.calibrate_mean(theta)
        geom, amp, _, _ = self.unpack(theta)
        return np.clip(np.exp(amp)@self.profiles(geom)[0], 0, .8).T


def recover(n, dt, rx, ry, blur, noise, sites, u, w, frames):
    """Return the first-interval cell impulse for each shot."""
    result = np.zeros(frames.shape[1:], dtype=np.float64)
    if not np.any(np.isfinite(frames) & (frames != 0)):
        return result
    with threadpool_limits(limits=1, user_api='blas'):
        tissue = Tissue(n, rx, ry, dt)
        case = Quartet(tissue, blur, noise, sites, u[:, :4], w[:, :4], frames[:, :, :4])
        widths = np.array([.69, 1.00, 1.38, 1.81])
        centers = np.tile(np.column_stack((case.x, case.y)), (len(widths), 1))
        shape = np.repeat(np.log(widths), n*n)
        geom = np.column_stack((centers, shape, shape, np.zeros_like(shape)))
        profiles, _ = case.profiles(geom)
        k, _ = case.camera(0.)
        v = tissue.lift(profiles)
        response = np.zeros_like(profiles)
        for _ in range(3):
            v = tissue.diffuse(v)
            response += (k @ tissue.cells(v).reshape(-1, n, n) @ k.T).reshape(-1, n*n)/3
        samples = qmc.Sobol(20, scramble=True, seed=915).random_base2(9)
        for start in range(0, frames.shape[2], 4):
            shot = slice(start, start+4)
            case = Quartet(tissue, blur, noise, sites, u[:, shot], w[:, shot], frames[:, :, shot])
            case.samples = samples
            result[:, shot] = case.reconstruct(response, widths)
    return result
