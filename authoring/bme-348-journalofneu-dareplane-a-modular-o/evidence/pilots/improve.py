from pathlib import Path
s=Path('a-controls/strong_competent_baseline/decoder.py').read_text()
def replace(a,b,t):
    global s
    i=s.index(a)
    s=s[:i]+t+s[s.index(b,i):]
replace('        # Suppress','        diff =','''        h[:4] = 0
''')
replace('        self.lags','        self.amps','''        # Smooth in time under a band-limited prior, then whiten and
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
''')
replace('        self.f =','        self.corr','''        self.f = np.zeros((63,270,2))
        self.raw = np.zeros((63,520,2))
''')
replace('        self.f[:,i','        X =','''        j = i//2+16
        self.f[:,j:j+6,0] = 2.*flashes-1
        self.f[:,j:j+6,1] = np.abs(np.diff(self.f[:,j-1:j+6,0],axis=1))-1
        tail = self.f[:,j-15:j+8]
        D = np.lib.stride_tricks.sliding_window_view(tail,16,axis=1)
        D = D.transpose(0,1,3,2)[:,:,::-1].reshape(-1,32)
        self.raw[:,i+4:n+8] = (D@self.h).reshape(63,16,2)
        H = self.raw[:,i:n+7]
        U = H[:,1:]- .55*H[:,:-1]
''')
s=s.replace('y = np.clip(y,-3.,3.)','y = np.clip(y,-3.,3.) @ self.project').replace('reshape(63,-1),96','reshape(63,-1),24').replace('[:,::8,:]','[:,::2,:]').replace('out = sum','out = sum').replace('zip(a,self.lags))','zip(a,self.lags)) @ self.spatial').replace('return p,key,out,np.sqrt(np.mean(out**2))','return p,key,out,np.sqrt(np.mean(out**2))*1.045')
Path('improved.py').write_text(s)
