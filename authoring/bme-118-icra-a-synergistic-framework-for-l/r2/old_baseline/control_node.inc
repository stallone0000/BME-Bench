    def advance(self, frame, body, drive):
        from scipy.optimize import lsq_linear
        from .runtime import RATE
        f,r = frame,self.robot
        H = 3
        if not f.k:
            self.last = np.zeros(9)
            self.previous = []
            self.temp = self.dose = np.zeros(2)
        def gaps(p,zones):
            edge = np.diff(p,axis=-2)[...,None,:,:]
            rel = zones[...,None,:3]-p[...,None,:-1,:]
            h = np.clip((edge*rel).sum(-1)/(edge*edge).sum(-1),0,1)
            return np.linalg.norm(rel-h[...,None]*edge,axis=-1).min(-1)-zones[...,3]
        if self.previous:
            g = gaps(body,self.previous[-1][6:].reshape(2,4))
            self.temp = .82*self.temp+.18*np.exp((8-np.maximum(g,0))/3)
            self.dose += (np.maximum(0.,self.temp-.55)/.45)**2
        now = np.r_[f.goals[0],f.axis,f.zones[0].ravel()]
        forecast = np.tile(now,(H,1))
        h = np.arange(H)[:,None]
        if self.previous:
            forecast += h*(now-self.previous[-1])
        if len(self.previous)>1:
            forecast += h*(h+1)/2*(now-2*self.previous[-1]+self.previous[-2])
        self.previous = self.previous[-1:]+[now]
        def residual(u):
            c,e,z,m = f.command,f.encoder,r.z,r.m
            actions = []
            for step in u.reshape(-1,H,9).transpose(1,0,2):
                c = c+step*RATE
                e = e+f.response*(c-e)
                z = np.clip(z,e-r.b,e+r.b)
                m = .86*m+.14*e
                actions.append(r.routing(e,z,m))
            p = r.sim.shape(np.vstack(actions)*.001).reshape(H,-1,31,3)*1000
            g = gaps(p,forecast[:,None,6:].reshape(H,1,2,4))
            ray = p[:,:,-1]-p[:,:,25]
            axis = ray/np.linalg.norm(ray,axis=2,keepdims=True)
            return np.concatenate([p[:,:,-1]-forecast[:,None,:3],
                    18*(axis-forecast[:,None,3:6]),.4*np.minimum(g-9.5,0),
                    3*np.minimum(g-5.65-.035*self.dose,0)],axis=-1).transpose(1,0,2).reshape(len(u),-1)
        low = np.maximum.reduce([-np.ones(9),drive/RATE-1.02,(-LIMIT-f.command)/RATE])
        high = np.minimum.reduce([np.ones(9),drive/RATE+1.02,(LIMIT-f.command)/RATE])
        lo,hi = np.r_[low,-np.ones(9*(H-1))],np.r_[high,np.ones(9*(H-1))]
        u = np.clip(np.tile(self.last,H),lo,hi)
        eye = np.eye(H*9)
        D = eye-np.eye(H*9,k=-9)
        for _ in range(2):
            y = residual(u+np.vstack([np.zeros(9*H),.002*eye]))
            J = (y[1:]-y[0]).T/.002
            A = np.vstack([J,.85*eye,3.5*D])
            rhs = np.r_[J@u-y[0],np.zeros(H*9),3.5*self.last,np.zeros(9*(H-1))]
            u = lsq_linear(A,rhs,bounds=(lo,hi),method='bvls').x
        self.last = u[:9]
        return self.last*RATE-drive
