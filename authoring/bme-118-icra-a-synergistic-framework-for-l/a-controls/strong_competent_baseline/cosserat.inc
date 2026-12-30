    def observe(self, frame):
        from scipy.optimize import least_squares
        f = frame
        if f.k == 0:
            self.set_loads((0,0,-f.weight),(0,0,-1))
            self.sim = CosseratRobot.real(steps=10,tip_load=(0,0,-f.weight))
            self.g = np.ones(9)
            self.b = np.zeros(9)
            self.z = np.zeros(9)
            self.m = np.zeros(9)
            self.state = np.zeros((2,3))
            self.spring = np.zeros((2,3))
            self.takeup = np.zeros(2)
            self.spool = np.zeros(9)
            self.force = np.zeros(2)
            cable = np.arange(9)%3!=0
            def residual(x):
                self.g[cable], self.b[cable] = x[:6],x[6:]
                q = self.g*(f.bench_q-.55*np.clip(f.bench_q,-self.b,self.b))
                pred = self.sim.shape(.001*q)[:,10::10]*1000
                return np.r_[(pred-f.bench_xyz).flatten()/.105,(x-initial)/.08]
            initial = np.repeat([1.,.165],6)
            opt = least_squares(residual,initial,bounds=(np.repeat([.91,.06],6),np.repeat([1.09,.27],6)),max_nfev=14)
            residual(opt.x)
        self.z = np.clip(self.z,f.encoder-self.b,f.encoder+self.b)
        self.m = .86*self.m+.14*f.encoder
        self.spool = .52*self.spool+.48*f.command
        q = .001*self.routing(f.encoder,self.z,self.m,self.spring)
        def pose(force):
            self.set_loads((*force,-f.weight),(0,0,-1))
            return self.shape(q)[0]*1000
        base = pose(self.force)
        J = np.stack([(pose(self.force+v)-base)/.01 for v in np.eye(2)*.01],-1)
        sigma = np.array([.17,.20,.33])[:,None]
        good = np.isfinite(f.markers)
        H = (J[10::10]/sigma[...,None])[good]
        err = ((f.markers-base[10::10])/sigma)[good]
        self.force = np.clip(self.force+.45*np.linalg.lstsq(H,err,rcond=None)[0],-.2,.2)
        self.sim.set_loads((*self.force,-f.weight),(0,0,-1))
        estimated = pose(self.force)
        if f.k:
            self.spring = estimated[[10,20]]-self.sleeves-self.state
            self.state = self.state+.16*self.spring
        self.sleeves = f.sleeves
        return estimated-f.prior

    def routing(self,e,z,m,spring):
        x = e-m
        q = self.g*(.45*e+.55*z)
        q[...,1::3] -= .145*x[...,1::3]
        q[...,2::3] -= .145*x[...,2::3]
        q[...,4] += .21*e[...,2]-.027*x[...,0]
        q[...,5] -= .21*e[...,1]-.02*x[...,0]
        q[...,7] += -.24*e[...,5]-.11*e[...,1]+.025*x[...,3]
        q[...,8] += .24*e[...,4]-.11*e[...,2]-.028*x[...,3]
        q[...,0:6:3] -= .12*np.clip(spring[...,2],-3,3)
        q[...,1:6:3] -= .035*np.clip(spring[...,0],-3,3)
        q[...,2:6:3] -= .035*np.clip(spring[...,1],-3,3)
        q[...,[0,3]] -= self.takeup
        return q
