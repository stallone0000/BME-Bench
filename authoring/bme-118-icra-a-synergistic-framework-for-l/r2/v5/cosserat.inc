    def calibrate(self, f):
        self.fast = CosseratRobot.real(steps=5, pps=5, tip_load=(0,0,-f.weight))
        self.wires = np.arange(9).reshape(3,3)[:,1:].ravel()
        mean = np.repeat([1., .16], 6)
        sigma = np.repeat([.06, .07], 6)
        x = mean.copy()
        trial = np.vstack((np.zeros(12), np.eye(12)*.0001))
        # Joint fit in the loaded geometry. Bench samples are independent movements.
        for _ in range(4):
            y = x[None,:]+trial
            q = np.tile(f.bench_q, (13,1,1))
            v = q[:,:,self.wires]
            b = y[:,None,6:]
            q[:,:,self.wires] = y[:,None,:6]*(v-.55*np.clip(v,-b,b))
            xyz = 1e3*self.fast.shape(.001*q.reshape(-1,9))[:,5::5]
            e = (xyz.reshape(13,-1) - f.bench_xyz.ravel())/.105
            jac = (e[1:] - e[0]).T/.0001
            x -= np.linalg.solve(jac.T@jac+np.diag(sigma**-2),
                                 jac.T@e[0]+(x-mean)/sigma**2)
            x = np.clip(x, np.repeat([.91,.06],6),np.repeat([1.09,.27],6))
        self.gain = np.ones(9)
        self.b = np.zeros(9)
        self.gain[self.wires], self.b[self.wires] = x[:6],x[6:]
        self.z = np.zeros(9)
        self.relaxed = np.zeros(9)
        self.static = np.zeros((9,9))
        self.static[4,2], self.static[5,1] = .21,-.21
        self.static[7,5], self.static[8,4] = -.24,.24
        self.static[7,1] = self.static[8,2] = -.11
        self.dynamic = np.diag(np.tile([0.,-.145,-.145],3))
        self.dynamic[4:6,0] = [-.027,.02]
        self.dynamic[7:9,3] = [.025,-.028]
        self.rest = np.zeros((2,3))
        self.drag = self.rest.copy()
        self.spool = np.zeros(9)
        self.load = np.zeros(2)
        self.speed = np.zeros(2)

    def observe(self, frame):
        f = frame
        if f.k == 0:
            self.calibrate(f)
        self.z = np.clip(self.z, f.encoder-self.b, f.encoder+self.b)
        self.relaxed = .86*self.relaxed+.14*f.encoder
        guide = self.static@f.encoder+self.dynamic@(f.encoder-self.relaxed)
        guide[:6] -= (np.clip(self.drag[:,[2,0,1]],-3,3)*[.12,.035,.035]).ravel()
        eff = .001*(self.gain*(.45*f.encoder+.55*self.z)+guide)
        old = self.load
        pred = .99*old + .28*self.speed
        def at(force):
            self.set_loads((*force,-f.weight),(0,0,-1))
            return 1000*self.shape(eff, warm=True)[0]
        base = at(pred)
        d = np.stack([(at(pred + v) - base)/.02 for v in .02*np.eye(2)],-1)
        obs = f.markers-base[10::10]
        noise = np.array([.175,.21,.35])[:,None]
        mask = np.isfinite(obs)
        H = (d[10::10]/noise[...,None])[mask]
        rhs = (obs/noise)[mask]
        sd = .007 if f.k else .12
        step = np.linalg.solve(H.T@H+np.eye(2)/sd**2,H.T@rhs)
        if np.linalg.norm(step)>.024:
            step = np.linalg.solve(H.T@H+np.eye(2)/.065**2,H.T@rhs)
        self.load = np.clip(pred+step,-.205,.205)
        self.speed = np.clip(.52*self.speed + .48*(self.load-old),-.032,.032) if f.k else np.zeros(2)
        self.fast.set_loads((*self.load,-f.weight),(0,0,-1))
        body = base + d@(self.load-pred)
        if f.k:
            self.drag = body[[10,20]]-self.ports-self.rest
            self.rest += .16*self.drag
        self.ports = f.sleeves
        self.spool = .52*self.spool+.48*f.command
        return body-f.prior
