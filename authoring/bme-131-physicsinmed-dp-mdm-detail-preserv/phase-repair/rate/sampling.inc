from scipy.ndimage import gaussian_filter


class Chemical:
    def __init__(self, train):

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

    def smooth(self, residual, weight):
        design = self.basis
        m = design.T*weight.ravel()
        coef = np.linalg.solve(m@design+self.reg, m@residual.ravel())
        return (design@coef).reshape(weight.shape)

    def initial(self, x):
        # Start each endpoint with its own phase ramp, so large field
        # gradients do not force an incorrect wrap in the echo difference.
        endpoints = []
        for z in x[[0,3]]:
            g = gaussian_filter(z,1.)
            slope = [np.angle((g[1:]*g[:-1].conj()).sum()),
                     np.angle((g[:,1:]*g[:,:-1].conj()).sum())]
            ramp = sum(a*b*(n-1)/2 for a,b,n in zip(slope,self.axes,z.shape))
            ramp += np.angle((g*np.exp(-1j*ramp)*abs(g)).sum())
            for _ in range(3):
                err = np.angle(z*np.exp(-1j*ramp))
                ramp += self.smooth(err,abs(z)**2)
            endpoints.append(ramp)
        self.phase = np.stack(endpoints)
        self.resolve_turn(x)
        self.rate = np.full_like(self.phase[0],.32)

    def resolve_turn(self, x):
        """Choose one relative wrap for the two smooth endpoint maps."""
        start, end = self.phase
        total = abs(x[0])
        attenuation = np.clip(abs(x[3])/np.maximum(total, 1e-8),
                              np.exp(-120*self.duration), 1.)
        r, s = self.t[1:3]
        u, v = attenuation**r, attenuation**s
        delta = end-start

        def cost(turn):
            span = delta + 2*np.pi*turn
            q = x[1]*np.exp(-1j*(start+r*span))
            opposed = x[2]*np.exp(-1j*(start+s*span))
            # Least-squares water minus fat, constrained by nonnegative species.
            diff = (.5*u*(q.real-q.imag)+v*opposed.real)/(.5*u*u+v*v)
            diff = np.clip(diff, -total, total)
            expected = .5*u*((1+1j)*total+(1-1j)*diff)
            excess = np.maximum(abs(span)-self.phase_limit, 0.)
            return np.sum(abs(q-expected)**2 + abs(opposed-v*diff)**2
                          + (total*excess)**2)

        # Center on the tissue-weighted field, allowing either wrap direction.
        center = -round(np.average(delta, weights=total**2+1e-12)/(2*np.pi))
        turn = min(range(center-2, center+3), key=cost)
        end += 2*np.pi*turn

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
        self.rate = rate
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
            scan['shared']['chem'] = Chemical(scan['train'])
        self.model = scan['shared']['chem']

    def estimate(self,image,k,band,sigma,step,stage,correct):
        if not self.e:
            self.model.update(self.view['frames'],step,stage,correct)
        frac = .5 if correct else 1-(.004/.08)**(2/24) if step<24 else 1
        return image+(self.model.target[self.e]-image)/frac
