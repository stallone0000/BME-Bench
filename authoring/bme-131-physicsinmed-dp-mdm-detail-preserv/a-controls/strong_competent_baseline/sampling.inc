import heapq
from scipy.ndimage import gaussian_filter


def _unwrap2d(z):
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
        self.noise = train['noise'].mean()
        self.t = (train['times']/train['times'][-1])[:,None,None]
        self.duration = train["times"][-1]
        self.phase_limit = 2*np.pi*150*self.duration
        self.previous = None
        self.phase = None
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

    def initial(self, x):
        total = np.abs(x[0])
        w0 = total**2
        att = np.clip(np.abs(x[3]) / np.maximum(total, 1e-8),
                      np.exp(-120 * self.duration), 1.0)
        r, s = self.t[1:3]
        u, v = att**r, att**s
        a0 = self._grad_smooth(x[0], w0)
        b0 = self._unwrap_smooth(x[0], w0)
        phi0 = a0 if np.sum(np.abs(x[0]-total*np.exp(1j*a0))**2) <= np.sum(np.abs(x[0]-total*np.exp(1j*b0))**2) else b0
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

        span1 = best_turn(self._grad_smooth(d, wd))
        span2 = best_turn(self._unwrap_smooth(d, wd))
        span = span1 if eval_span(span1) <= eval_span(span2) else span2
        self.phase = np.stack([phi0, phi0 + span])
        self.rate = np.full_like(phi0, .32)

    def phasor(self):
        return np.exp(1j*((1-self.t)*self.phase[0]+self.t*self.phase[1]))

    def fit(self,z,step,refresh):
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
        r,s = self.t[1:3]
        ma = (.5*r*u*u+w*w)/h
        md = (.5*r*u*u+s*v*v)/j
        grad = A*(ma*A*h-r*bb-w*f)+D*(md*D*j-r*cc-s*v*d)
        info = A*A*(.5*r*r*u*u+w*w-ma*ma*h)+D*D*(.5*r*r*u*u+s*s*v*v-md*md*j)
        change = np.clip(grad/(info+.0008),-.18,.18)
        rate = np.clip(rate+change,0.,120*self.duration)
        A = A*(1+ma*change)
        D = D*(1+md*change)
        strength = .018+.12*.83**step
        delta = np.zeros_like(rate)
        for axis in (0,1):
            g = np.roll(rate,1,axis)-rate
            g /= 1+(g/strength)**2
            delta += g-np.roll(g,-1,axis)
        rate += .2*delta
        self.rate = rate
        A = np.maximum(0,A)
        D = np.clip(D,-A,A)
        e = np.exp(-self.t*rate)
        clean = np.stack([A, .5*(A+D+1j*(A-D)), D, A])*e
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
        return clean*unit*np.minimum(1.,A/(.015+.09*.76**step))

    def update(self,x,step,stage,correct):
        t = 6*step+2*stage+int(correct)
        z = x if self.previous is None else x+min(.72,t/(t+8))*(x-self.previous)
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
