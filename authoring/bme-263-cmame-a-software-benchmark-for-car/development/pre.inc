    def identify(self, grad, rate, fraction, dt, observed):
        return Estimator(self.material(grad,rate),fraction,dt,observed).fit()


class Estimator:
    lower = np.array([-65,25,.25,.25,60,60,-26,-26,.03])
    upper = np.array([-25,65,6,6,260,260,26,26,.24])
    span = np.array([12,12,2,2,100,100,12,12,.12])

    def __init__(self,m,w,dt,y):
        self.m,self.w,self.dt = m,w,dt
        self.y = np.nan_to_num(y)
        self.valid = np.isfinite(y)
        B,T,M = y.shape
        self.B = B
        now = np.arange(T)[None,:,None]
        last = np.maximum.accumulate(np.where(self.valid,now,-1),axis=1)
        prev = np.pad(last[:,:-1],((0,0),(1,0),(0,0)),constant_values=-1)
        self.idx = (M*prev.clip(0)+np.arange(M)).reshape(B,1,-1)
        self.mask = (self.valid & (prev>=0)).reshape(B,-1)
        self.gap = np.sqrt((now-prev).reshape(B,-1))
        self.time = np.linspace(-1,1,T)[None,:,None]
        self.offset = np.zeros_like(self.y)

    def levels(self,r,J,c):
        # Eliminate an affine load-cell zero per component via weighted projection.
        wt = self.valid / np.sqrt(1+((r-self.offset)/c)**2)
        n = wt.sum(1,keepdims=True).clip(.001)
        t = self.time-(wt*self.time).sum(1,keepdims=True)/n
        v = (wt*t*t).sum(1,keepdims=True).clip(.001)
        self.offset = (wt*r).sum(1,keepdims=True)/n+t*((wt*t*r).sum(1,keepdims=True)/v)
        J -= ((wt[:,None]*J).sum(2,keepdims=True)/n[:,None]
              + t[:,None]*(((wt*t)[:,None]*J).sum(2,keepdims=True)/v[:,None]))
        return (r-self.offset).reshape(self.B,-1),J.reshape(self.B,9,-1),wt.reshape(self.B,-1)

    def differences(self,r,J,c):
        def incremental(z):
            a = z.reshape(self.B,-1,self.idx.shape[-1])
            return (a-np.take_along_axis(a,self.idx,axis=2))/self.gap[:,None]
        e = incremental(r)[:,0]
        wt = self.mask/(1+(e/c)**2)
        return e,incremental(J),wt

    def iterate(self,p,phase,c):
        model,J = self.m.evaluate(p,self.w,self.dt)
        e,A,wt = phase(self.y-model,J,c)
        Aw = A*wt[:,None]
        H = Aw @ A.swapaxes(1,2)
        b = Aw @ e[...,None]
        diag = np.arange(9)
        H[:,diag,diag] += .001*H[:,diag,diag]+1e-6/self.span**2
        step = np.linalg.solve(H,b)[...,0]
        return np.clip(p+np.clip(step,-self.span,self.span),self.lower,self.upper)

    def fit(self):
        p = np.tile([-45.,45.,1.4,1.4,145.,145.,0.,0.,.12],(self.B,1))
        for c in (10,5,3,2,1,1):
            p = self.iterate(p,self.levels,c)
        for c in (1.,.55,.32,.21,.16,.14,.13,.13,.13,.13,.13,.13):
            p = self.iterate(p,self.differences,c)
        return p
