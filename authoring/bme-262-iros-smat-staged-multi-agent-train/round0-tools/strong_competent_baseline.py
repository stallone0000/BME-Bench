from math import pi

DT=.02
H=np.arange(1,7)
C=np.fft.rfft(np.loadtxt(Path(__file__).with_name("hips.txt")),axis=0)[1:7].T/50

def shape(phi):
    c=np.exp(1j*phi[:,None]*H)*C
    return c.real.sum(1), -(H*c.imag).sum(1), -((H*H)*c.real).sum(1)

def strap_fit(samples):
    a=np.asarray(samples)
    gains=[]
    for j in range(2):
        q,w,y,v,t=a[:,:,j].T
        best=np.inf
        for pole in np.arange(.25,.751,.025):
            s=0.
            xs=[]
            for force in t:
                prev=s
                s=pole*s+(1-pole)*force
                xs.append((s,(s-prev)/DT))
            x,dx=np.array(xs).T
            # Couple angular and rate channels for a common displacement gain
            matrix=np.vstack((np.stack([q,np.ones_like(q),x],1),
                              .033*np.stack([w,np.zeros_like(q),dx],1)))
            target=np.r_[y,.033*v]
            coef,err,*_=np.linalg.lstsq(matrix,target,rcond=None)
            if err[0]<best:
                best=err[0]
                opt=(*coef,pole)
        gains.append(opt)
    return np.array(gains).T


def forecast_map():
    # Multi-output regularized gait predictor trained across speeds, asymmetries,
    # scales, offsets and correlated state uncertainty. Residual targets.
    rng=np.random.default_rng(4913)
    n=4500
    phase=rng.uniform(0,2*pi,(n,1))+rng.normal(0,.05,(n,2))
    speed=rng.uniform(4.,8.1,(n,1))
    amp=rng.uniform(.73,1.01,(n,2))
    shift=rng.uniform(.07,.19,(n,2))
    data=[]
    for k in [0,-3,-6,-10,1,2,3,4,5,6,7,8,9]:
        wave=C*np.exp(1j*(phase+k*DT*speed)[:,:,None]*H)
        q=shift+amp*wave.real.sum(2)
        w=-speed*amp*(H*wave.imag).sum(2)
        if k<=0:
            q+=rng.normal(0,.011,q.shape)
            w+=rng.normal(0,.134,w.shape)
        data.append(np.c_[q,w])
    x=features(np.hstack(data[:4]))
    y=np.hstack([z-data[0] for z in data[4:]])
    return np.linalg.solve(x.T@x+.10*np.eye(x.shape[1]),x.T@y)

def features(z):
    v=z.reshape(-1,4,4).copy()
    v[:,:,:2]=(v[:,:,:2]-.13)*3
    v[:,:,2:]*=.4
    v=v.reshape(-1,16)
    a,b=np.triu_indices(16)
    return np.c_[np.ones(len(v)),v,v[:,a]*v[:,b],v**3]

PRED=forecast_map()
class Controller(ExoPolicy):
    def __init__(self):
        super().__init__()
        self.samples=[]
        self.hist=deque(maxlen=11)
        self.x=np.zeros((2,3))
        self.P=np.tile(np.diag([.001,.09,120.]),(2,1,1))
        self.F=np.array([[1,DT,.5*DT**2],[0,1,DT],[0,0,.81]])
        self.Q=np.diag([.001**2,.072**2,8.**2])
        self.prev=np.zeros(2)

    def estimate(self,f):
        k=f['k']
        tau=f['u']*f['limit']
        if k<300:
            z=f['optic']
            self.samples.append([*z.reshape(2,2),*f['enc'].reshape(2,2),tau])
            self.x[:,:2]=z.reshape(2,2).T
        else:
            if k==300:
                self.gain,self.bias,self.c,self.p=strap_fit(self.samples)
                self.belt=np.zeros(2)
                for *_,t in self.samples:
                    self.belt=self.p*self.belt+(1-self.p)*self.c*t
                self.queue=[np.zeros(2)]*f['d']
            old=self.belt
            self.belt=self.p*old+(1-self.p)*self.c*tau
            y=(f['enc']-np.r_[self.bias+self.belt,(self.belt-old)/DT])/np.tile(self.gain,2)
            # Robust constant-acceleration filter with innovation-based gating.
            for i in range(2):
                x=self.F@self.x[i]
                P=self.F@self.P[i]@self.F.T+self.Q
                if np.isfinite(y[i]):
                    R=np.diag([.007**2,.185**2])
                    e=y[i::2]-x[:2]
                    S=P[:2,:2]+R
                    dist=e@np.linalg.solve(S,e)
                    K=np.linalg.solve(P[:2,:2]+R*max(1,(dist/11)**2),P[:2]).T
                    x+=K@e
                    P-=K@P[:2]
                self.x[i]=x
                self.P[i]=P
            z=self.x[:,:2].T.flatten()
        self.hist.append(z.copy())
        return z

    def drive(self,f,z,nominal):
        self.step(*z)
        if f['k']<300:
            return nominal.clip(-.9,.9)
        feat=features(np.concatenate([self.hist[i] for i in [-1,-4,-7,-11]]))
        future=z+(feat@PRED).reshape(-1,4)
        d=f['d']
        g=f['g']
        obs=np.concatenate([*self._input_history,*self._output_history])
        goals=[]
        for state in future:
            obs=np.r_[obs[:8],state,obs[8:]]
            a=self.act(obs)
            obs=np.r_[obs[4:12],obs[14:],a]
            goals.append(.60*a+.40*np.clip(state[2:]/2,-.81,.81))
        u=f['u'].copy()
        for feed in self.queue:
            u+=g*(feed-u)
        n=len(goals)-d
        A=np.tril(g*(1-g)**np.subtract.outer(np.arange(n),np.arange(n)))
        rhs=np.array(goals[d:])-(1-g)**np.arange(1,n+1)[:,None]*u
        D=np.eye(n)-np.eye(n,k=-1)
        b=np.zeros_like(rhs)
        b[0]=self.prev
        cmd=np.linalg.solve(A.T@A+.6*D.T@D,A.T@rhs+.6*D.T@b)[0]
        cmd=cmd.clip(-.86,.86).clip(self.prev-.38,self.prev+.38)
        self.prev=cmd.clip(nominal-.5999,nominal+.5999)
        self.queue=self.queue[1:]+[self.prev]
        return self.prev
