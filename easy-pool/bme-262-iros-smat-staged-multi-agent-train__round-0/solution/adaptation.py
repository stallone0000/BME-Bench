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

def response(x,v,z,tau):
    z=z+(tau-z)*(DT/.18)
    v=v+DT*(tau-.32*z-195*x-24*v-13*(x-x[::-1]))/1.65
    return x+DT*v,v,z

class Controller(ExoPolicy):
    def __init__(self):
        super().__init__()
        self.samples=[]
        self.body=np.zeros((3,2))
        self.belt=np.zeros(2)
        self.queue=[]
        self.prev=np.zeros(2)
        self.F=np.eye(10)
        self.F[:2,2]=DT
        self.F[2,3]=DT
        self.F[3,3]=.91
        self.Q=np.diag(np.array([.004,.004,.033,.52,.0028,.0028,.00040,.00040,.000077,.000077])**2)
        self.P=np.diag(np.array([.08,.08,1.,2.,.085,.085,.04,.04,.001,.001])**2)

    def initialize(self,z):
        phis=np.linspace(0,2*pi,160,endpoint=False)
        candidates=[]
        for p in phis:
            m,n,_=shape(np.array([p,p]))
            cost=np.linalg.norm(z[:2]-.13-.86*m)**2+.01*np.linalg.norm(z[2:]-5.3*n)**2
            candidates.append((cost,p))
        p=min(candidates)[1]
        self.X=np.array([p,p,6.,0.,.86,.86,.13,.13,.008,.008])

    def observe(self,measurement,cal,delta,optic):
        x=self.X
        m,n,o=shape(x[:2])
        speed=x[2]
        amp=x[4:6]
        jac=np.zeros((4,10))
        j=np.arange(2)
        jac[j,j]=amp*n
        jac[j+2,j]=amp*speed*o
        jac[j+2,2]=amp*n
        jac[j,4+j]=m
        jac[j+2,4+j]=n*speed
        jac[j,6+j]=1
        pos,vel,_=self.body
        expected=np.r_[amp*m+x[6:8]+pos,amp*speed*n+vel]
        if not optic:
            jac[j,8+j]=self.belt
            jac[j+2,8+j]=delta
            expected+=np.r_[self.belt*x[8:],delta*x[8:]]/cal
            jac[:,8:]/=cal[:,None]
        resid=measurement-expected
        sigma=np.array([.003,.003,.054,.054] if optic else [.007,.007,.181,.181])
        missing=~np.isfinite(resid)
        resid[missing]=0
        sigma[missing]=1e4
        S=jac@self.P@jac.T
        if not optic:
            dev=np.abs(resid)/np.sqrt(S.diagonal()+sigma**2)
            sigma*=np.maximum(1,(dev/2.55)**2)
        K=np.linalg.solve(S+np.diag(sigma**2),jac@self.P).T
        self.X=x+K@resid
        self.P-=K@jac@self.P
        self.P=(self.P+self.P.T)*.5
        self.X[8:]=np.clip(self.X[8:],.001,.020)
        self.X[2]=np.clip(self.X[2],3.6,8.7)

    def estimate(self,frame):
        k=frame['k']
        optic=frame['optic']
        tau=frame['u']*frame['limit']
        if k==0:
            self.initialize(optic)
        else:
            self.X=self.F@self.X
            self.P=self.F@self.P@self.F.T+self.Q
        if optic is not None:
            self.samples.append([*optic.reshape(2,2),*frame['enc'].reshape(2,2),tau])
            self.observe(optic,None,None,True)
            out=optic
        else:
            if k==300:
                self.gain,self.bias,c,self.pole=strap_fit(self.samples)
                self.X[8:]=c
                for *_,oldtau in self.samples:
                    self.belt=self.pole*self.belt+(1-self.pole)*oldtau
                self.queue=[np.zeros(2)]*frame['d']
            old=self.belt
            self.belt=self.pole*old+(1-self.pole)*tau
            scale=np.tile(self.gain,2)
            enc=(frame['enc']-np.r_[self.bias,0.,0.])/scale
            self.observe(enc,scale,(self.belt-old)/DT,False)
            out=self.decode(self.X,self.body)
        self.body=response(*self.body,tau)
        return out

    def decode(self,x,body):
        m,n,_=shape(x[:2])
        return np.r_[x[4:6]*m+x[6:8]+body[0],x[4:6]*x[2]*n+body[1]]

    def drive(self,frame,state,nominal):
        self.step(*state)
        if frame['optic'] is not None:
            return np.clip(nominal,-.9,.9)
        x=self.X
        body=self.body
        u=frame['u']
        g=frame['g']
        obs=np.concatenate([*self._input_history,*self._output_history])
        refs=[]
        # Forecast the actor trajectory over the command queue and motor tail
        for j in range(frame['d']+4):
            x=self.F@x
            z=self.decode(x,body)
            obs=np.r_[obs[:8],z,obs[8:]]
            a=self.act(obs).astype(float)
            obs=np.r_[obs[4:12],obs[14:],a]
            r=np.clip(z[2:]/2,-.81,.81)
            goal=.61*a+.39*r
            refs.append(goal)
            feed=self.queue[j] if j<len(self.queue) else goal
            u=u+g*(feed-u)
            body=response(*body,u*frame['limit'])
        d=frame['d']
        h=(1-g)/g
        ref=np.array(refs)
        target=ref[d]+(.76*h+.34)*(ref[d+1]-ref[d])
        target=.78*target+.22*ref[d+2]
        cmd=.77*target+.23*self.prev
        cmd=np.clip(cmd,-.847,.847)
        cmd=np.clip(cmd,self.prev-.325,self.prev+.325)
        cmd=np.clip(cmd,nominal-.59999,nominal+.59999)
        self.queue=self.queue[1:]+[cmd]
        self.prev=cmd
        return cmd
