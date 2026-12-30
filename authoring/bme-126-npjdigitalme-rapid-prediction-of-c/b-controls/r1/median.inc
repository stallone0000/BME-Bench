    def estimate(self):
        d,a=self.prepare()
        t,c=self.tissue,self.case
        m=c['contacts']
        sites=np.r_[self.f,c['probes']]
        x=np.r_[d,np.full(6,.4)]
        def simulate(x):
            t.set(x[:6],x[6:])
            return np.vstack([t.beat(sites),list(t.rapid())])[:,m].T
        route=c['route']+8*np.arange(6)
        # Joint robust Gauss-Newton with contact intercepts eliminated analytically.
        Z=np.zeros((len(m),9,48))
        Z[:,3:]=np.eye(48)[route].reshape(len(m),6,6,8).__sub__(np.eye(6)[None,:,:,None]/8).reshape(len(m),6,48)
        s=np.zeros(48)
        for i in range(20):
            T=simulate(x)
            if i in (3,7,11):
                a=np.median(c["telemetry"]-T[:,3:]-s[route],axis=1)
            J=np.stack([(simulate(x+step)-T)/1e-5 for step in np.eye(12)*1e-5],2)
            H=np.concatenate([J,Z],2)
            err=c['picks']-T[:,:3,None]-a[:,None,None]
            rank=abs(err).argmin(2)
            e=np.take_along_axis(err,rank[:,:,None],2)[:,:,0]
            y=np.column_stack([e,c['telemetry']-T[:,3:]-a[:,None]-s[route]])
            scale=max(2.45,9*.73**i)
            w=1/(1+(y/scale)**4)
            w[:,:3]*=.84
            if i>=5:w[:,:3]*=abs(e)<2.25
            total=w.sum(1)+.035
            avg=(w[:,:,None]*H).sum(1)/total[:,None]
            rhs=((w*y).sum(1)-.035*a)/total
            X=H.reshape(-1,60)
            A=X.T@(w[:,:,None]*(H-avg[:,None])).reshape(-1,60)
            b=X.T@(w*(y-rhs[:,None])).ravel()
            A[12:,12:]+=np.eye(48)*.06
            b[12:]-=.06*s
            dx=np.linalg.solve(A+np.eye(60)*1e-7,b)
            x=np.clip(x+dx[:12],np.r_[np.full(6,.1),np.zeros(6)],np.r_[np.full(6,2.),np.full(6,.8)])
            s+=dx[12:]
            a+=rhs-avg@dx
        self.offset=a
        self.skew=s.reshape(6,8)
        self.skew-=self.skew.mean(1,keepdims=True)
        self.recovery=x[6:]
        err=abs(c['picks']-simulate(x)[:,:3,None]-a[:,None,None])
        return self.f,x[:6],np.where(err.min(2)>2.12,-1,err.argmin(2))
