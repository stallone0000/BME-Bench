    def advance(self, frame, body, drive):
        from scipy.optimize import lsq_linear
        from .runtime import RATE
        f,r = frame,self.robot
        if f.k==0:
            self.last = np.zeros(9)
        def forecast(u):
            c,e,z = f.command,f.encoder,r.z
            actions = []
            for step in u.reshape(-1,2,9).transpose(1,0,2):
                c = c+step*RATE
                e = e+f.response*(c-e)
                z = np.clip(z,e-r.b,e+r.b)
                actions.append(r.g*(.45*e+.55*z))
            p = r.sim.shape(np.vstack(actions)*.001).reshape(2,-1,31,3)*1000
            edge = np.diff(p,axis=2)[:,:,None,:,:]
            rel = f.zones[:2,None,:,None,:3]-p[:,:,None,:-1,:]
            h = np.clip((edge*rel).sum(-1)/(edge*edge).sum(-1),0,1)
            gap = np.linalg.norm(rel-h[...,None]*edge,axis=-1).min(-1)-f.zones[:2,None,:,3]
            return np.concatenate([p[:,:,-1]-f.goals[:2,None],np.minimum(gap-6.6,0)*3],axis=-1).transpose(1,0,2).reshape(-1,10)
        low = np.maximum.reduce([-np.ones(9),drive/RATE-1.02,(-LIMIT-f.command)/RATE])
        high = np.minimum.reduce([np.ones(9),drive/RATE+1.02,(LIMIT-f.command)/RATE])
        lo,hi = np.r_[low,-np.ones(9)],np.r_[high,np.ones(9)]
        u = np.clip(np.tile(self.last,2),lo,hi)
        D = np.eye(18)-np.eye(18,k=-9)
        for _ in range(2):
            y = forecast(u+np.vstack([np.zeros(18),.002*np.eye(18)]))
            J = (y[1:]-y[0]).T/.002
            A = np.vstack([J,.75*np.eye(18),3*D])
            rhs = np.r_[J@u-y[0],np.zeros(18),3*self.last,np.zeros(9)]
            u = lsq_linear(A,rhs,bounds=(lo,hi),method='bvls').x
        self.last = u[:9]
        return self.last*RATE-drive
