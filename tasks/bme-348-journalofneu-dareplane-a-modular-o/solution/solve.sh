#!/bin/bash
set -eu
cd /workspace
sed -i '/^# Editable methods below/,$d' speller.py
echo '# Editable methods below' >> speller.py
cat >> speller.py <<'PY'
    @staticmethod
    def features(f):
        x = 2.*f-1
        d = np.abs(np.diff(x,axis=1))-1
        return np.stack([x,np.pad(d,((0,0),(1,0)))],axis=2)

    def calibrate(self, flashes, eeg, cues):
        # Two polyphase channels, including a distinct change response.
        f = self.features(flashes[np.arange(10),cues])
        design = np.concatenate([np.roll(f,i,axis=1) for i in range(16)],axis=2)
        for i in range(16):
            design[:,:i,2*i:2*i+2] = 0
        D = design.reshape(-1,32)
        Y = eeg.reshape(-1,16)
        Y = np.clip(Y,-6,6)
        reg = 35*np.eye(32)
        for _ in range(3):
            fit = np.linalg.solve(D.T@D+reg,D.T@Y)
            residual = (Y-D@fit).reshape(10,-1,8)
            Y = (D@fit)+np.clip(residual,-3.6,3.6).reshape(-1,16)
        h = fit.reshape(16,2,2,8).transpose(0,2,1,3).reshape(32,2,8)
        h[:4] = 0
        diff = residual[:,1:]-.55*residual[:,:-1]
        diff = np.clip(diff,-3,3).reshape(-1,8)
        cov = diff.T@diff/len(diff)
        self.white = np.linalg.inv(np.linalg.cholesky(cov)).T
        # Smooth in time under a band-limited prior, then whiten and
        # select evoked components using the residual noise metric.
        t = np.arange(32)
        delta = t[:,None]-t
        taper = np.exp(-.5*((t-14)/6)**2)
        K = taper[:,None]*taper*np.cos(delta)*np.exp(-.5*(delta/2.45)**2)
        h = (np.linalg.solve(K+.08*np.eye(32),K)@h.reshape(32,-1)).reshape(h.shape)
        h[:5] = 0
        M = h.reshape(-1,8) @ self.white
        u,s,v = np.linalg.svd(M,full_matrices=False)
        self.spatial = v[:2]@np.linalg.inv(self.white)
        self.project = v[:2].T
        shrink = np.sqrt(np.maximum(s[:2]**2-.014,.001))
        h = (u[:,:2]*shrink).reshape(16,2,2,2)
        self.h = h.transpose(0,2,1,3).reshape(32,4).copy()
        self.lags = np.arange(-3,4)
        self.amps = np.arange(.3,1.61,.2)
        self.prior = -.5*((self.amps-1)/.32)**2
        self.prior[0] = -.95
        self.offset = -.5*(self.lags/1.35)**2

    def begin(self):
        self.n = 0
        self.f = np.zeros((63,270,2))
        self.raw = np.zeros((63,520,2))
        self.corr = np.zeros((63,7))
        self.power = np.zeros_like(self.corr)
        self.prev = np.zeros(8)

    def observe(self, flashes, eeg):
        i = self.n
        n = i+12
        self.n = n
        j = i//2+16
        self.f[:,j:j+6,0] = 2.*flashes-1
        self.f[:,j:j+6,1] = np.abs(np.diff(self.f[:,j-1:j+6,0],axis=1))-1
        tail = self.f[:,j-15:j+8]
        D = np.lib.stride_tricks.sliding_window_view(tail,16,axis=1)
        D = D.transpose(0,1,3,2)[:,:,::-1].reshape(-1,32)
        self.raw[:,i+4:n+8] = (D@self.h).reshape(63,16,2)
        H = self.raw[:,i:n+7]
        U = H[:,1:]- .55*H[:,:-1]
        X = np.clip(eeg,-6.,6.)
        y = (X-.55*np.vstack((self.prev,X[:-1])))@self.white
        self.prev = X[-1]
        y = np.clip(y,-3.,3.) @ self.project
        self.corr += (np.lib.stride_tricks.sliding_window_view(U.reshape(63,-1),24,axis=1)[:,::2,:] @ y.ravel())[:,::-1]
        e = np.einsum('ijk,ijk->ij',U,U)
        c = np.pad(e.cumsum(1),((0,0),(1,0)))
        self.power += (c[:,12:]-c[:,:7])[:,::-1]
        score = (.84*(self.corr[:,:,None]*self.amps-.5*self.power[:,:,None]*self.amps**2)
                 +self.prior+self.offset[:,None])
        post = np.exp(score-score.max())
        post /= post.sum()
        p = post.sum((1,2))
        key = int(p.argmax())
        if n<504 and (n<60 or p[key]<.93):
            return p,-1,None,None
        cond = post[key]/p[key]
        a = cond@self.amps
        out = sum(w*self.raw[key,4-k:n+4-k] for w,k in zip(a,self.lags)) @ self.spatial
        strength = np.sqrt(np.mean(out**2))*1.045
        return p,key,out*p[key],strength*(.7+.3*p[key])
PY
