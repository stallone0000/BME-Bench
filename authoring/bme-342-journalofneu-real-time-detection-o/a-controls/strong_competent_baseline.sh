#!/bin/bash
set -eu
sed -i '/# --- editable section ---/q' local/clustering.py
cat >>local/clustering.py <<'PY'
    def _fit_from_original(self, stacked):
        from scipy.ndimage import uniform_filter1d as filt
        from sklearn.mixture import GaussianMixture
        v = np.clip(stacked[:,16:], -2.6,2.6)
        x = filt(v,13,axis=0)-filt(v,501,axis=0)
        # Multistart covariance clustering and shrinkage discriminant refits.
        g = GaussianMixture(2, random_state=23, n_init=5,reg_covar=.025).fit(x[::4])
        labels = g.predict(x)==np.argmin(g.weights_)
        for _ in range(8):
            a,b = x[~labels],x[labels]
            mu = b.mean(0)-a.mean(0)
            cov = .55*np.cov(a.T)+.45*np.cov(b.T)+np.eye(16)*.04
            w = np.linalg.solve(cov,mu)
            w /= w@mu
            ll = (x-.5*(a.mean(0)+b.mean(0)))@w
            trace = []
            z = -4.
            for q in ll:
                trace.append((z>4,z>=-4))
                z = min(4,max(-4,z))+q
            state = z>0
            new = np.zeros(len(x),bool)
            for k in reversed(range(len(x))):
                new[k] = state
                state = trace[k][int(state)]
            if np.array_equal(new,labels) or not .06<new.mean()<.48:
                break
            labels = new
        self.w = w
        z = filt(v@w,13)
        self.base = np.median(z[~labels])
        self.scale = np.median(z[labels])-self.base
        self.acc = 0.
        self.i = 0
        self.buffer = np.zeros(13)
        self.gate = False
        self.pause = 0
        return np.r_[np.zeros(9),labels[:-9]].astype(np.uint8)

    def step(self, frame, inhibited):
        if inhibited:
            self.pause = 5
            return 0
        if self.pause:
            self.pause -= 1
            return int(self.gate)
        z = (np.clip(frame,-2.6,2.6)@self.w-self.base)/self.scale
        self.acc += z-self.buffer[self.i]
        self.buffer[self.i] = z
        self.i = (self.i+1)%13
        q = self.acc/13
        self.gate = q > (.33 if self.gate else .64)
        self.base += .005*self.scale*max(-.5,min(.5,q-int(self.gate)))
        return int(self.gate)
PY
