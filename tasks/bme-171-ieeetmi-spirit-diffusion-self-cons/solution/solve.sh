#!/bin/bash
set -eu
cd /workspace
sed -i '/^    def maps/,$d' src/calibrate.py
cat >> src/calibrate.py <<'PY'
    def maps(self, scan):
        # Estimate the effective complex encoding including the smooth object phase.
        c,h,w = scan.data.shape
        r,s = np.indices((h,w))
        y,x = (r-h//2)*2/h, (s-w//2)*2/w
        basis = np.stack([x**i * y**(d-i) for d in range(7) for i in range(d+1)])
        B = basis.reshape(len(basis),-1)
        low = ifft(scan.data*(scan.labels==0))
        weights = np.linalg.norm(low,axis=0)
        weights = weights * (weights>.12)
        def smooth(delta, weight, ridge):
            W = B*weight.ravel()
            order = np.array([d for d in range(7) for i in range(d+1)])
            penalty = ridge * (1 + (order/4)**6)
            fit = np.linalg.solve(W@B.T+np.diag(penalty),
                                  W@delta.reshape(c,-1).T)
            return (fit.T@B).reshape(c,h,w)

        # Phase is circular. Remove the arbitrary centre phase before fitting.
        m = scan.nominal.copy()
        c0 = np.sum(m.conj()*low * np.exp(-10*(x*x+y*y)),axis=(1,2))
        m *= (c0/abs(c0))[:,None,None]
        for iteration in range(7):
            z = m.conj()*low
            phase = np.angle(z)
            amp = np.log(np.clip(abs(low)/np.maximum(abs(m)*weights,.0001),.4,2.5))
            amp[:,weights==0] = 0
            update = smooth(.6*amp + 1j*phase, weights**2, .8)
            m *= np.exp(update)
            m /= np.linalg.norm(m,axis=0)
        # Account for truncated calibration support in the field fit.
        window = np.exp(-((x*h/scan.nacs)**8+(y*w/scan.nacs)**8)*3)
        for _ in range(8):
            obj = np.real(np.sum(m.conj()*low,axis=0))
            delta = ifft(window*(scan.data-fft(m*obj)))
            relative = delta/(m*(weights+.06))
            step = smooth(relative,weights**2,.09)
            m *= np.exp(step)
            m /= np.linalg.norm(m,axis=0)
        return m
PY
sed -Ei '/^    def (condition|prepare)/,$d' sde_lib.py
cat >> sde_lib.py <<'PY'
    def prepare(self):
        from scipy.optimize import minimize
        s = self.scan
        c,h,w = s.data.shape
        y,x = np.indices((h,w))
        self.ramp = np.stack([-2*np.pi*(y-h//2)/h, -2*np.pi*(x-w//2)/w, np.ones_like(x)],-1)
        self.shots = [np.where(s.labels==k) for k in range(1,len(s.monitor))]
        self.matrices = []
        for ij in self.shots:
            b = self.ramp[ij]
            power = (abs(s.data[:,ij[0],ij[1]])**2).sum(0)
            self.matrices.append(np.linalg.solve((b.T*power)@b,b.T))

        def loss(v):
            p = np.vstack([np.zeros(3), v.reshape(-1,3)])
            kc = s.data*phase_field(s.labels,p).conj()
            u = ifft(kc)
            u -= self.csm*self.combine(u)
            val = .5*np.vdot(u,u).real
            q = np.imag(fft(u).conj()*kc).sum(0)
            g = np.array([q[ij]@self.ramp[ij] for ij in self.shots])
            return val,g.ravel()
        result = minimize(loss,s.monitor[1:].ravel(),jac=True,method='L-BFGS-B',
                          bounds=[(-3,3)]*s.monitor[1:].size,options={'maxiter':18})
        self.pose = np.vstack([np.zeros(3),result.x.reshape(-1,3)])
        self.previous = None
        self.latent = np.zeros((h,w))
        self.dual = np.zeros((2,h,w))

    def combine(self, z):
        return np.real(np.sum(self.csm.conj()*z,axis=0))

    def shrink(self, v, weight):
        p = self.dual
        for _ in range(6):
            u = v - (np.roll(p[0],1,0)+np.roll(p[1],1,1)-p[0]-p[1])
            p[0] += .124*(np.roll(u,-1,0)-u)
            p[1] += .124*(np.roll(u,-1,1)-u)
            p /= np.maximum(1,np.hypot(*p)/weight)
        return np.maximum(v-(np.roll(p[0],1,0)+np.roll(p[1],1,1)-p[0]-p[1]),0)

    def blur(self, v):
        return .76*v + .06*(np.roll(v,1,0)+np.roll(v,-1,0)+np.roll(v,1,1)+np.roll(v,-1,1))

    def condition(self, x, timestep, sigma, variance):
        s = self.scan
        if not hasattr(self, 'pose'):
            self.prepare()
        z = self.combine(x)
        kc = s.data*phase_field(s.labels,self.pose).conj()
        k = fft(x)
        if timestep < 52 and timestep % 2 == 0:
            q = np.imag(k.conj()*kc).sum(0)
            for i,(ij,M) in enumerate(zip(self.shots,self.matrices),1):
                self.pose[i] += 1.35*(M@q[ij])
            np.clip(self.pose,-3,3,out=self.pose)
            kc = s.data*phase_field(s.labels,self.pose).conj()
        residual = ifft(k*(s.labels>=0)-kc)
        v = z-self.combine(residual)
        weight = .0017 + sigma**2
        if timestep < 38:
            g = np.hypot(np.roll(z,-1,0)-z,np.roll(z,-1,1)-z)
            weight = weight * (.28 + 1.35/(1+(g/.09)**2))
        den = self.shrink(self.latent+self.blur(v-z), weight)
        target = den
        if self.previous is not None and timestep > 0:
            target = den + .9*(den-self.previous)
        self.previous = den
        self.latent = target
        target = self.blur(target)
        score = self.csm*(target-v) + 1j*self.csm*np.sum(
            self.csm.conj()*(residual-x),axis=0).imag
        return score*(2/variance), self.pose

PY
