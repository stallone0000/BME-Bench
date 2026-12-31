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

def excitation(w):
    return .35+.65*np.minimum(1.,abs(w)*.5)


class Recruitment:
    """Pilot identification, followed by causal tracking in envelope space."""
    def __init__(self):
        self.logs=[]
        self.level=np.ones(2)
        self.slope=np.zeros(2)
        self.design=np.zeros(4)

    def identify(self,frame):
        z=frame['optic']
        raw=np.r_[excitation(z[2:]),abs(frame['u'])*frame['limit']/15]
        self.design+=.48*(raw-self.design)
        self.logs.append((z,frame['imu'],self.design.copy(),frame['emg']))
        if len(self.logs)<300:
            return
        x,y,d,e=map(np.array,zip(*self.logs))
        self.gain=np.sum((x-x.mean(0))*y,0)/np.sum((x-x.mean(0))**2,0)
        self.bias=y.mean(0)-x.mean(0)*self.gain
        # Include contralateral torque in the fit. Diagonal coefficients
        # identify assistance-dependent unloading during the pilot.
        p=np.linalg.lstsq(np.c_[np.ones(len(d)),d],e,rcond=None)[0]
        self.rest=p[0]
        self.mix=p[1:3].T
        self.inv=np.linalg.inv(self.mix)
        self.unload=np.clip(-p[3:].diagonal()/self.mix.diagonal(),.22,.5)
        self.activation=d[-1,:2]-d[-1,2:]*self.unload
        self.logs.clear()

    def update(self,emg,tau,w):
        self.slope*=.95
        self.level=np.clip(self.level+self.slope,.33,1.)
        a=excitation(w)
        residual=self.level*a-self.unload*abs(tau)/15
        self.activation+=.48*(np.maximum(.03,residual)-self.activation)
        err=emg-self.rest-self.mix@self.activation
        # Missing electrodes contribute no innovation. Limit burst influence.
        err=np.where(np.isfinite(err),err,0.)
        err*=np.minimum(1.,(.15/(abs(err)+1e-8))**2)
        change=self.inv@err
        correction=change*a/(a*a+.16)
        correction*=np.clip((residual+.03)*12,0,1)
        self.level=np.clip(self.level+.30*correction,.33,1.)
        self.slope=np.clip(self.slope+.019*correction,-.027,.027)
        self.activation+=.22*change


class Controller(ExoPolicy):
    def __init__(self):
        super().__init__()
        self.effort=Recruitment()
        self.samples=[]
        self.body=np.zeros((3,2))
        self.belt=np.zeros(2)
        self.queue=[]
        self.prev=np.zeros(2)
        # Phase pair, cadence and derivative, amplitude pair, posture,
        # compliance, posture rate, sensor migration, amplitude rate.
        self.F=np.eye(16)
        self.F[:2,2]=DT
        self.F[2,3]=DT
        self.F[3,3]=.92
        for j in (0,1):
            self.F[6+j,10+j]=DT
            self.F[10+j,10+j]=.90
            self.F[4+j,14+j]=DT
            self.F[14+j,14+j]=.95
        self.Q=np.diag(np.array([.002,.002,.022,.36,.001,.001,.0006,.0006,
                                 .00013,.00013,.033,.033,.004,.004,.015,.015])**2)
        self.P=np.diag(np.array([.08,.08,1.,2.,.085,.085,.04,.04,.001,.001,
                                 .03,.03,.001,.001,.03,.03])**2)

    def initialize(self,z):
        phis=np.linspace(0,2*pi,160,endpoint=False)
        candidates=[]
        for p in phis:
            m,n,_=shape(np.array([p,p]))
            cost=np.linalg.norm(z[:2]-.13-.86*m)**2+.01*np.linalg.norm(z[2:]-5.3*n)**2
            candidates.append((cost,p))
        p=min(candidates)[1]
        self.X=np.array([p,p,6.,0.,.86,.86,.13,.13,.008,.008,0.,0.,0.,0.,0.,0.])

    def observe(self,measurement,sigma,delta=None,inertial=False):
        x=self.X
        m,n,o=shape(x[:2])
        speed=x[2]
        amp=x[4:6]
        jac=np.zeros((4,16))
        j=np.arange(2)
        jac[j,j]=amp*n
        jac[j+2,j]=amp*speed*o+x[14:]*n
        jac[j+2,2]=amp*n
        jac[j,4+j]=m
        jac[j+2,4+j]=n*speed
        jac[j,6+j]=1
        jac[j+2,10+j]=1
        jac[j+2,14+j]=m
        expected=self.decode(x,self.body)
        if delta is not None:
            jac[j,8+j]=self.belt/self.gain
            jac[j+2,8+j]=delta/self.gain
            jac[j,12+j]=1
            expected+=np.r_[self.belt*x[8:10]/self.gain+x[12:14],delta*x[8:10]/self.gain]
        resid=measurement-expected
        sigma=np.array(sigma)
        missing=~np.isfinite(resid)
        resid[missing]=0
        sigma[missing]=1e4
        S=jac@self.P@jac.T
        dev=np.abs(resid)/np.sqrt(S.diagonal()+sigma**2)
        # A displaced inertial unit contaminates both readings at once.
        # Gate the pair together, including the less obvious of the two.
        if inertial:
            # Compare the paired residual with the expected direction of
            # an attachment artifact. A position error alone must be able
            # to pull the estimator back after a run of missing frames.
            zn=resid/np.sqrt(S.diagonal()+sigma**2)
            evidence=abs(.60*zn[:2]+.80*zn[2:])
            dev=np.maximum(np.minimum(dev,3.5),np.tile(1.2*evidence,2))
            sigma*=np.tile(np.where(evidence>4.,20.,1.),2)
        sigma*=np.maximum(1,(dev/2.7)**2)
        K=np.linalg.solve(S+np.diag(sigma**2),jac@self.P).T
        self.X=x+K@resid
        self.P-=K@jac@self.P
        self.P=(self.P+self.P.T)*.5
        self.X[8:10]=np.clip(self.X[8:10],.001,.024)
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
            self.effort.identify(frame)
            self.samples.append([*optic.reshape(2,2),*frame['enc'].reshape(2,2),tau])
            self.observe(optic,[.003,.003,.054,.054])
            out=optic
        else:
            if k==300:
                self.gain,self.bias,c,self.pole=strap_fit(self.samples)
                self.X[8:10]=c
                for *_,oldtau in self.samples:
                    self.belt=self.pole*self.belt+(1-self.pole)*oldtau
                self.queue=[np.zeros(2)]*frame['d']
            old=self.belt
            self.belt=self.pole*old+(1-self.pole)*tau
            enc=(frame['enc']-np.r_[self.bias,0.,0.])/np.tile(self.gain,2)
            imu=(frame['imu']-self.effort.bias)/self.effort.gain
            self.observe(imu,[.015,.015,.112,.112],inertial=True)
            self.observe(enc,[.008,.008,.20,.20],(self.belt-old)/DT)
            out=self.decode(self.X,self.body)
            self.effort.update(frame['emg'],tau,out[2:])
        self.body=response(*self.body,tau)
        return out

    def decode(self,x,body):
        m,n,_=shape(x[:2])
        return np.r_[x[4:6]*m+x[6:8]+body[0],x[4:6]*x[2]*n+x[10:12]+m*x[14:]+body[1]]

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
        d=frame['d']
        h=np.clip(self.effort.level+(d+1)*self.effort.slope,.34,.99)
        # Forecast the actor trajectory over the command queue and motor tail
        for j in range(d+3):
            x=self.F@x
            z=self.decode(x,body)
            obs=np.r_[obs[:8],z,obs[8:]]
            a=self.act(obs).astype(float)
            obs=np.r_[obs[4:12],obs[14:],a]
            r=np.clip(z[2:]/2,-1.,1.)
            goal=.62*a+.38*r
            goal=np.sign(goal)*np.maximum(0.,abs(goal)-.34*np.maximum(0.,.4-np.sign(goal)*z[2:]))
            goal=h*np.clip(goal,-.78,.78)
            refs.append(goal)
            feed=self.queue[j] if j<len(self.queue) else goal
            u=u+g*(feed-u)
            body=response(*body,u*frame['limit'])
        lag=(1-g)/g
        target=refs[d]+(.75*lag+.24)*(refs[d+1]-refs[d])
        target=.78*target+.22*refs[d+2]
        cmd=.77*target+.23*self.prev
        lo=np.maximum(self.prev-.4,np.maximum(-.95,nominal-.60))
        hi=np.minimum(self.prev+.4,np.minimum(.95,nominal+.60))
        cmd=np.clip(np.clip(cmd,-.82*h,.82*h),lo,hi)
        self.queue=self.queue[1:]+[cmd]
        self.prev=cmd
        return cmd
