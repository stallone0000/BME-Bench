    def advance(self, frame, body, drive):
        from scipy.optimize import lsq_linear
        from .runtime import RATE
        f,r = frame,self.robot
        H = 2
        if not f.k:
            self.last = self.prev = np.zeros(9)
            self.previous = []
            self.temp = self.core = self.dose = self.work = np.zeros(2)
        def gaps(p,zones):
            edge = np.diff(p,axis=-2)[...,None,:,:]
            rel = zones[...,None,:3]-p[...,None,:-1,:]
            h = np.clip((edge*rel).sum(-1)/(edge*edge).sum(-1),0,1)
            return np.linalg.norm(rel-h[...,None]*edge,axis=-1).min(-1)-zones[...,3]
        if self.previous:
            g = gaps(body,self.zones)
            loss = (r.spring**2).sum(-1)
            self.work = self.work+loss
            self.core = .71*self.core+.29*(np.exp((8-np.maximum(g,0))/3)+.105*loss)
            self.temp = .80*self.temp+.02*self.temp[::-1]+.18*self.core
            self.dose = self.dose+(np.maximum(0.,self.temp-.55)/.45)**2
        r.takeup = .62*self.temp+.006*np.minimum(self.dose,80)
        self.zones = f.zones[0]
        now = np.r_[f.goals[0],f.axis,f.sleeves.ravel()]
        forecast = np.tile(now,(H+1,1))
        h = np.arange(H+1)[:,None]
        if self.previous:
            forecast += h*(now-self.previous[-1])
        if len(self.previous)>1:
            forecast += h*(h+1)/2*(now-2*self.previous[-1]+self.previous[-2])
        self.previous = self.previous[-1:]+[now]
        def predict(e,z,m,spool,rest,spring,target):
            e = e+f.response*(spool-e)
            z = np.clip(z,e-r.b,e+r.b)
            m = .86*m+.14*e
            p = r.sim.shape(.001*r.routing(e,z,m,spring))*1000
            spring = p[:,[10,20]]-target-rest
            return (e,z,m,rest+.16*spring,spring),p
        committed,_ = predict(f.encoder,r.z,r.m,r.spool,r.state,r.spring,f.sleeves)
        def residual(u):
            state = committed
            c,spool = f.command,r.spool
            parts = []
            for step,y in zip(u.reshape(-1,H,9).transpose(1,0,2),forecast[1:]):
                c = c+step*RATE
                spool = .52*spool+.48*c
                ports = y[6:].reshape(2,3)
                state,p = predict(*state[:3],spool,*state[3:],ports)
                zones = self.zones.copy()
                zones[:,:3] += ports-f.sleeves
                g = gaps(p,zones)
                ray = p[:,-1]-p[:,25]
                axis = ray/np.linalg.norm(ray,axis=1,keepdims=True)
                strain = state[-1]*(1+.005*self.work[:,None])
                parts.extend([1.4*(p[:,-1]-y[:3]),25*(axis-y[3:6]),
                            .72*strain.reshape(len(u),6),.4*(p[:,[10,20]]-ports).reshape(len(u),6),
                            .45*np.minimum(g-9.5,0),3*np.minimum(g-7.1-.035*self.dose,0)])
            return np.hstack(parts)
        low = np.maximum.reduce([-.76*np.ones(9),drive/RATE-1.02,(-.87*LIMIT-f.command)/RATE])
        high = np.minimum.reduce([.76*np.ones(9),drive/RATE+1.02,(.87*LIMIT-f.command)/RATE])
        lo,hi = np.r_[low,-.76*np.ones(9*(H-1))],np.r_[high,.76*np.ones(9*(H-1))]
        u = np.clip(np.tile(self.last,H),lo,hi)
        eye = np.eye(H*9)
        D = eye-np.eye(H*9,k=-9)
        for _ in range(2):
            y = residual(u+np.vstack([np.zeros(9*H),.002*eye]))
            J = (y[1:]-y[0]).T/.002
            A = np.vstack([J,.42*eye,1.4*D,1.3*D@D])
            rhs = np.r_[J@u-y[0],np.zeros(H*9),1.4*self.last,np.zeros(9*(H-1)),
                        1.3*(2*self.last-self.prev),-1.3*self.last]
            u = lsq_linear(A,rhs,bounds=(lo,hi),method='bvls').x
        self.prev,self.last = self.last,u[:9]
        return self.last*RATE-drive
