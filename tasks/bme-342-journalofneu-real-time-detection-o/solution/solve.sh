#!/bin/bash
set -eu
cd /workspace
sed -i '/# --- editable section ---/q' local/clustering.py
cat >>local/clustering.py <<'PY'
    @staticmethod
    def _path(evidence, switch):
        # Trace the minimum-cost path with a Potts change penalty.
        trace = []
        delta = -switch
        for v in evidence:
            trace.append((delta > switch, delta >= -switch))
            delta = min(switch, max(-switch, delta)) + v
        path = np.empty(len(trace), bool)
        state = delta > 0
        for i in reversed(range(len(path))):
            path[i] = state
            state = trace[i][int(state)]
        return path

    @staticmethod
    def _projectors(x):
        from scipy.ndimage import uniform_filter1d as smooth
        # Find contacts with reproducible simultaneous activation across grids.
        u = smooth(x, 17, axis=0) - smooth(x, 381, axis=0)
        u -= .42*u.reshape(-1,2,8).mean(2).repeat(8,axis=1)
        left, right = u[:,:8], u[:,8:]
        c = left.T @ right / len(u)
        w = np.zeros((16,2))
        for g, link in enumerate((c,c.T)):
            degree = np.sort(link,axis=1)[:,-3:].sum(1)
            active = np.argsort(degree)[-3:]
            block = np.full(8, -.52/5)
            block[active] = 1/3
            w[g*8:g*8+8,g] = block
        return w

    @staticmethod
    def _evidence(z, previous):
        # Compare joint recruitment to rest and to unilateral movement.
        rest = (z*z).sum(1)
        single = rest - np.maximum(0, 2*z.max(1)-1)
        both = ((z-1)**2).sum(1)
        evidence = np.minimum(rest,single+.38)-both
        if previous is not None:
            # Regularized Gaussian graphs in the two spatial coordinates.
            costs = []
            for tag in (False, True):
                pool = z[previous==tag]
                center = np.median(pool,axis=0)
                cov = np.cov(np.clip(pool-center,-.8,.8).T)
                precision = np.linalg.inv(.6*cov+.04*np.eye(2))
                dev = z-center
                costs.append(((dev@precision)*dev).sum(1)-np.linalg.slogdet(precision)[1])
            evidence = .8*evidence+.2*np.clip(.075*(costs[0]-costs[1]),-1,1)
        return np.clip(evidence,-1,1)

    def _fit_from_original(self, stacked):
        from scipy.ndimage import uniform_filter1d as smooth
        x = np.clip(stacked[:,16:], -2.6, 2.8)
        self.w = self._projectors(x)
        v = (.5*x + .5*np.clip(stacked[:,:16],-2.6,2.8)) @ self.w
        s = smooth(v, 9, axis=0)
        trend = smooth(v, 431, axis=0)
        residual = s - trend
        base, top = np.percentile(residual,[30,89],axis=0)
        gain = top-base
        prev = None
        for _ in range(6):
            z = (residual-base)/gain
            label = self._path(self._evidence(z,prev), 6.)
            if label.mean()<.04 or label.mean()>.48 or np.array_equal(label,prev):
                break
            prev = label
            base = np.median(residual[~label],axis=0)
            gain = np.maximum(.6,np.median(residual[label],axis=0)-base)
            trend = smooth(v-label[:,None]*gain, 385, axis=0)
            residual = s - trend
        # Estimate the absolute state contrast and initialize a drift observer.
        self.lo = np.median(s[~label],axis=0) if (~label).any() else np.zeros(2)
        self.span = np.maximum(.8,np.median(s[label],axis=0)-self.lo) if label.any() else gain
        self.buf = np.tile(self.lo,(10,1))
        self.total = self.buf.sum(0)
        self.pos = 0
        self.sign = False
        self.vote = 0.
        self.blank = 0
        return np.r_[np.zeros(6),label[:-6]].astype(np.uint8)

    def step(self, frame, inhibited):
        if inhibited:
            self.blank = 5
            return 0
        if self.blank:
            self.blank -= 1
            return int(self.sign)
        point = np.clip(frame,-2.6,2.8) @ self.w
        self.total += point-self.buf[self.pos]
        self.buf[self.pos] = point
        self.pos = (self.pos+1)%len(self.buf)
        z = (self.total*.1-self.lo)/self.span
        a,b = z
        vote = 2*(a+b-1) - max(0.,2*max(a,b)-1.38)
        self.vote = max(-3.,min(3.,self.vote + max(-1.,min(1.,vote))))
        if self.vote >= 2.5:
            self.sign = True
        if self.vote <= -2.5:
            self.sign = False
        # Slow bounded nudges, compensating for speech occupancy.
        self.lo += .006*self.span*np.clip(z-float(self.sign),-.55,.55)
        return int(self.sign)
PY
