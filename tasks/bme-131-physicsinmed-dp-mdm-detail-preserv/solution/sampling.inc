import heapq
from scipy.ndimage import gaussian_filter


def _unwrap2d(z):
    """Deterministic quality-guided maximum-spanning-tree 2D phase unwrap."""
    h, w = z.shape
    mag = np.abs(z)
    start = int(np.argmax(mag))
    sr, sc = divmod(start, w)
    out = np.empty((h, w), dtype=float)
    visited = np.zeros((h, w), dtype=bool)
    visited[sr, sc] = True
    out[sr, sc] = float(np.angle(z[sr, sc]))
    heap = []

    def push(r, c):
        m0 = float(mag[r, c])
        for nr, nc in ((r - 1, c), (r + 1, c), (r, c - 1), (r, c + 1)):
            if 0 <= nr < h and 0 <= nc < w and not visited[nr, nc]:
                m1 = float(mag[nr, nc])
                heapq.heappush(heap, (-min(m0, m1), nr, nc, r, c))

    push(sr, sc)
    while heap:
        _, nr, nc, pr, pc = heapq.heappop(heap)
        if visited[nr, nc]:
            continue
        visited[nr, nc] = True
        out[nr, nc] = out[pr, pc] + float(np.angle(z[nr, nc] * np.conj(z[pr, pc])))
        push(nr, nc)
    return out


class Chemical:
    def __init__(self, train, shared=None):
        self.train = train
        self.shared = shared
        self.t = (train['times']/train['times'][-1])[:,None,None]
        self.duration = train["times"][-1]
        self.phase_limit = 2*np.pi*150*self.duration
        self.previous = None
        self.phase = None
        self.rechecked = False
        h,w = train['shot'].shape[1:]
        y,x = np.mgrid[-1:1:complex(h),-1:1:complex(w)]
        self.axes = np.stack([y,x])
        i,j = np.indices((10,10))
        sel = (i+j<=9).ravel()
        self.basis = np.polynomial.chebyshev.chebvander2d(x,y,[9,9]).reshape(-1,100)[:,sel]
        self.reg = np.diag(.00001+.009*((i*i+j*j).ravel()[sel]/81)**3)
        b3 = self.basis.reshape(h, w, -1)
        self.bx = (b3[:, 1:] - b3[:, :-1]).reshape(-1, b3.shape[-1])
        self.by = (b3[1:, :] - b3[:-1, :]).reshape(-1, b3.shape[-1])

    def smooth(self, residual, weight):
        design = self.basis
        m = design.T*weight.ravel()
        coef = np.linalg.solve(m@design+self.reg, m@residual.ravel())
        return (design@coef).reshape(weight.shape)

    def _grad_smooth(self, z, weight):
        h, w = z.shape
        gx = np.angle(z[:, 1:] * np.conj(z[:, :-1])).ravel()
        gy = np.angle(z[1:, :] * np.conj(z[:-1, :])).ravel()
        wx = np.abs(z[:, 1:] * z[:, :-1]).ravel()
        wy = np.abs(z[1:, :] * z[:-1, :]).ravel()
        A = (self.bx.T * wx) @ self.bx + (self.by.T * wy) @ self.by + self.reg
        rhs = self.bx.T @ (wx * gx) + self.by.T @ (wy * gy)
        phi = (self.basis @ np.linalg.solve(A, rhs)).reshape(h, w)
        phi += np.angle((z * np.exp(-1j * phi) * np.abs(z)).sum())
        for _ in range(3):
            phi += self.smooth(np.angle(z * np.exp(-1j * phi)), weight)
        return phi

    def _unwrap_smooth(self, z, weight):
        phi = self.smooth(_unwrap2d(z), weight)
        for _ in range(3):
            phi += self.smooth(np.angle(z * np.exp(-1j * phi)), weight)
        return phi

    def _ramp_smooth(self, z, weight):
        g = gaussian_filter(z, 1.)
        slope = [np.angle((g[1:]*g[:-1].conj()).sum()),
                 np.angle((g[:,1:]*g[:,:-1].conj()).sum())]
        phi = sum(a*b*(n-1)/2 for a,b,n in zip(slope, self.axes, z.shape))
        phi += np.angle((g*np.exp(-1j*phi)*np.abs(g)).sum())
        for _ in range(3):
            phi += self.smooth(np.angle(z*np.exp(-1j*phi)), weight)
        return phi

    def _best_endpoint(self, z, weight):
        mag = np.abs(z)
        cands = (
            self._grad_smooth(z, weight),
            self._unwrap_smooth(z, weight),
            self._ramp_smooth(z, weight),
        )
        return min(cands, key=lambda p: float(np.sum(np.abs(z - mag * np.exp(1j * p))**2)))

    def _inlier_cost(self, x, phi0, span, total, att, u, v):
        """Score a candidate (phi0, span) against measured inlier k-space and bounds."""
        r, s = self.t[1:3]
        q = x[1] * np.exp(-1j * (phi0 + r * span))
        opp = x[2] * np.exp(-1j * (phi0 + s * span))
        diff = (.5*u*(q.real - q.imag) + v*opp.real) / (.5*u*u + v*v)
        diff = np.clip(diff, -total, total)
        rate = -np.log(np.maximum(att, 1e-8))
        e = np.exp(-self.t * rate)
        unit = np.exp(1j * (phi0 + self.t * span))
        model = np.stack([total, .5*(total + diff + 1j*(total - diff)), diff, total]) * e * unit
        excess = np.maximum(np.abs(span) - self.phase_limit, 0.0)
        penalty = float(np.sum((total * excess)**2))
        sens = self.train['sens']
        shot = self.train['shot']
        active = shot >= 0
        y = self.train['y']
        noise = self.train['noise']
        tracker = self.shared.get('tracking') if self.shared is not None else None
        if tracker is not None and hasattr(tracker, 'params') and hasattr(tracker, 'basis'):
            basis = tracker.basis
            p = tracker.params
            e_idx = np.arange(len(y))[:, None, None]
            ang = (basis * p[e_idx, np.maximum(shot, 0)]).sum(-1)
            aligned = y * np.exp(-1j * ang[..., None])
        else:
            aligned = y
            active = shot == 0
        pred = np.stack([fft2c(model[e][..., None] * sens) for e in range(len(y))])
        scale = np.hypot(noise[:, None, None, :], 0.02)
        res2 = np.abs(pred - aligned)**2
        cap = (4.5 * scale)**2
        inlier = float(np.sum(np.minimum(res2, cap)[active]))
        return inlier + penalty

    def _build_candidates(self, x):
        total = np.abs(x[0])
        w0 = total**2
        att = np.clip(np.abs(x[3]) / np.maximum(total, 1e-8),
                      np.exp(-120 * self.duration), 1.0)
        r, s = self.t[1:3]
        u, v = att**r, att**s

        phi0 = self._best_endpoint(x[0], w0)
        d = x[3] * np.conj(x[0])
        wd = np.abs(d)

        def eval_span(span):
            q = x[1] * np.exp(-1j * (phi0 + r * span))
            opp = x[2] * np.exp(-1j * (phi0 + s * span))
            e3 = x[3] * np.exp(-1j * (phi0 + span))
            diff = (.5*u*(q.real - q.imag) + v*opp.real) / (.5*u*u + v*v)
            diff = np.clip(diff, -total, total)
            exp1 = .5*u*((1+1j)*total + (1-1j)*diff)
            excess = np.maximum(np.abs(span) - self.phase_limit, 0.0)
            return float(np.sum(np.abs(q - exp1)**2 + np.abs(opp - v*diff)**2
                                + np.abs(e3 - att*total)**2 + (total * excess)**2))

        def best_turn(span):
            center = -round(np.average(span, weights=w0 + 1e-12) / (2*np.pi))
            turn = min(range(center - 2, center + 3),
                       key=lambda k: eval_span(span + 2*np.pi*k))
            return span + 2*np.pi*turn

        # Candidate 1: Weighted Chebyshev gradient unwrap on echo difference.
        span1 = best_turn(self._grad_smooth(d, wd))

        # Candidate 2: Pixelwise 4-echo multi-turn selection + smooth fit.
        base = np.angle(x[3] * np.exp(-1j * phi0))
        ks = np.arange(-2, 3)[:, None, None]
        spans = base[None] + 2*np.pi*ks
        q = x[1][None] * np.exp(-1j * (phi0[None] + r * spans))
        opp = x[2][None] * np.exp(-1j * (phi0[None] + s * spans))
        diff = (.5*u[None]*(q.real - q.imag) + v[None]*opp.real) / (.5*u[None]**2 + v[None]**2)
        diff = np.clip(diff, -total[None], total[None])
        exp1 = .5*u[None]*((1+1j)*total[None] + (1-1j)*diff)
        excess = np.maximum(np.abs(spans) - self.phase_limit, 0.0)
        costs = np.abs(q - exp1)**2 + np.abs(opp - v[None]*diff)**2 + (total[None]*excess)**2
        order = np.argsort(costs, axis=0)
        c0 = np.take_along_axis(costs, order[0:1], axis=0)[0]
        c1 = np.take_along_axis(costs, order[1:2], axis=0)[0]
        sp_pix = np.take_along_axis(spans, order[0:1], axis=0)[0]
        conf = wd * np.maximum(c1 - c0, 0.0) / (c1 + 1e-12)
        span2 = self.smooth(sp_pix, conf + 1e-4 * wd)
        for _ in range(3):
            span2 += self.smooth(np.angle(x[3] * np.exp(-1j * (phi0 + span2))), wd)
        span2 = best_turn(span2)

        # Candidate 3: Quality-guided MST unwrap on echo difference.
        span3 = best_turn(self._unwrap_smooth(d, wd))

        # Candidate 4: Independent gradient unwrap on echo 3.
        span4 = best_turn(self._grad_smooth(x[3], np.abs(x[3])**2) - phi0)

        cands = (span1, span2, span3, span4)
        best = min(cands, key=lambda sp: self._inlier_cost(x, phi0, sp, total, att, u, v))
        return phi0, best, total, att, u, v

    def initial(self, x):
        phi0, span, _, _, _, _ = self._build_candidates(x)
        self.phase = np.stack([phi0, phi0 + span])
        self.rate = np.full_like(phi0, .32)

    def phasor(self):
        return np.exp(1j*((1-self.t)*self.phase[0]+self.t*self.phase[1]))

    def fit(self,z,step,refresh):
        # At quadrature, rotating by -pi/4 separates total and
        # difference amplitudes into independent real channels.
        if self.phase is None:
            self.initial(z)
        unit = self.phasor()
        data = z*unit.conj()
        q = data[1]*(1-1j)
        a,b,c,d = data[0].real,q.real,-q.imag,data[2].real
        f = data[3].real
        rate = self.rate
        u,v,w = np.exp(-self.t[1:]*rate)
        bb = b*.5*u
        cc = c*.5*u
        h = 1+.5*u*u+w*w
        j = .5*u*u+v*v
        A = (a+bb+w*f)/h
        D = (cc+v*d)/j
        # Variable projection on the common decay, eliminating amplitudes.
        r,s = self.t[1:3]
        ma = (.5*r*u*u+w*w)/h
        md = (.5*r*u*u+s*v*v)/j
        grad = A*(ma*A*h-r*bb-w*f)+D*(md*D*j-r*cc-s*v*d)
        info = A*A*(.5*r*r*u*u+w*w-ma*ma*h)+D*D*(.5*r*r*u*u+s*s*v*v-md*md*j)
        change = np.clip(grad/(info+.0002),-.18,.18)
        rate = np.clip(rate+change,0.,120*self.duration)
        A = A*(1+ma*change)
        D = D*(1+md*change)
        # Local diffusion across small decay gradients only.
        strength = .008+.024*.81**step
        delta = np.zeros_like(rate)
        for axis in (0,1):
            g = np.roll(rate,1,axis)-rate
            g /= 1+(g/strength)**2
            delta += g-np.roll(g,-1,axis)
        rate += .08*delta*min(1.,.22+.18*(24-step))
        A = np.maximum(0,A)
        if step>4:
            for channel in (A,D):
                for axis in (0,1):
                    diff = np.roll(channel,1,axis)-channel
                    diff /= 1+(diff/(.003+.009*.75**step))**2
                    channel += .06*min(1.,.23+.18*(24-step))*(diff-np.roll(diff,-1,axis))
        D = np.clip(D,-A,A)
        e = np.exp(-self.t*rate)
        clean = np.stack([A, .5*(A+D+1j*(A-D)), D, A])*e
        cand = clean*unit
        znorm = np.linalg.norm(z) + 1e-12
        rel = np.linalg.norm(cand - z) / znorm
        if step == 4 and not self.rechecked and rel > 0.15:
            self.rechecked = True
            phi0, span, total, att, u0, v0 = self._build_candidates(z)
            old_cost = self._inlier_cost(z, self.phase[0], self.phase[1]-self.phase[0], total, att, u0, v0)
            new_cost = self._inlier_cost(z, phi0, span, total, att, u0, v0)
            if new_cost < old_cost:
                self.phase = np.stack([phi0, phi0 + span])
                self.rate = np.full_like(phi0, .32)
                return self.fit(z, step, refresh)
        if step >= 4 and rel > 0.40:
            return z
        self.rate = rate
        if refresh:
            energy = abs(clean)**2
            rhs = (data*clean.conj()).imag
            aa = (energy*(1-self.t)**2).sum(0)
            dd = (energy*self.t**2).sum(0)
            ad = (energy*self.t*(1-self.t)).sum(0)
            a0 = (rhs*(1-self.t)).sum(0)
            a1 = (rhs*self.t).sum(0)
            det = aa*dd-ad*ad+1e-10
            self.phase[0] += self.smooth((a0*dd-a1*ad)/det,aa)
            self.phase[1] += self.smooth((a1*aa-a0*ad)/det,dd)
            unit = self.phasor()
        return clean*unit*np.minimum(1.,A/(.0038+.045*.74**step))

    def update(self,x,step,stage,correct):
        t = 6*step+2*stage+int(correct)
        z = x if self.previous is None else x+min(.71,t/(t+8))*(x-self.previous)
        self.previous = x
        if step<2:
            self.target = z
        else:
            self.target = self.fit(z,step,not correct)


class Prior:
    def __init__(self, scan):
        self.view = scan
        self.e = scan['echo']
        if not self.e:
            scan['shared']['chem'] = Chemical(scan['train'], scan['shared'])
        self.model = scan['shared']['chem']

    def estimate(self,image,k,band,sigma,step,stage,correct):
        if not self.e:
            self.model.update(self.view['frames'],step,stage,correct)
        frac = .5 if correct else 1-(.004/.08)**(2/24) if step<24 else 1
        return image+(self.model.target[self.e]-image)/frac
