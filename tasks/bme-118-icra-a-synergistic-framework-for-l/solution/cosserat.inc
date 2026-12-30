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
        self.temp = self.core = self.dose = np.zeros(2)
        self.rest = np.zeros((2,3))
        self.drag = self.rest.copy()
        self.spool = np.zeros(9)
        self.load = np.zeros(2)
        self.speed = np.zeros(2)
        self.params_fit = x
        self.P = np.zeros((14,14))
        self.P[:12,:12] = np.linalg.inv(jac.T@jac+np.diag(sigma**-2))
        self.P[12:,12:] = .05**2*np.eye(2)
        self.drest = self.ddrag = np.zeros((2,3,12))
        self.contact = np.zeros(9)

    def observe(self, frame):
        f = frame
        if f.k == 0:
            self.calibrate(f)
        self.contact = np.where(abs(f.encoder-self.z)>self.b,
                                np.sign(self.z-f.encoder),self.contact)
        self.z = np.clip(self.z,f.encoder-self.b,f.encoder+self.b)
        self.relaxed = .86*self.relaxed+.14*f.encoder
        guide = self.static@f.encoder+self.dynamic@(f.encoder-self.relaxed)
        react = self.drag[:,[2,0,1]]
        scale = np.array([.12,.035,.035])
        guide[:6] -= (np.clip(react,-3,3)*scale).ravel()
        guide[[0,3]] -= .62*self.temp+.006*np.minimum(self.dose,80)
        travel = .45*f.encoder+.55*self.z
        eff = self.gain*travel+guide
        old = self.load
        pred = .97*old + .20*self.speed
        self.fast.set_loads((*pred,-f.weight),(0,0,-1))
        trial = eff+np.vstack([np.zeros(9),.001*np.eye(9)])
        poses = self.fast.shape(.001*trial)*1000
        cable_jac = (poses[1:]-poses[0]).transpose(1,2,0)/.001
        # The state sensitivity includes the previous sleeve reaction and creep.
        mat = np.zeros((9,12))
        mat[self.wires,:6] = np.diag(travel[self.wires])
        mat[self.wires,6:] = np.diag((.55*self.gain*self.contact)[self.wires])
        mat[:6] -= ((scale*(abs(react)<3))[:,:,None]*self.ddrag[:,[2,0,1]]).reshape(6,12)
        dshape = cable_jac@mat
        def at(force):
            self.set_loads((*force,-f.weight),(0,0,-1))
            return 1000*self.shape(.001*eff,warm=True)[0]
        base = at(pred)
        d = np.stack([(at(pred + v) - base)/.01 for v in .01*np.eye(2)],-1)
        J = np.concatenate([dshape[5::5],d[10::10]],axis=2)
        obs = f.markers-base[10::10]
        noise = np.array([.17,.20,.33])[:,None]
        mask = np.isfinite(obs)
        H = (J/noise[...,None])[mask]
        rhs = (obs/noise)[mask]
        self.P[12:,:12] *= .97
        self.P[:12,12:] *= .97
        self.P[12:,12:] = self.P[12:,12:]*.97**2+np.eye(2)*.004**2
        cross = self.P@H.T
        gain = np.linalg.solve(H@cross+np.eye(len(rhs)),cross.T).T
        step = gain@rhs
        self.P -= gain@cross.T
        self.P = (self.P+self.P.T)*.5
        updated = np.clip(self.params_fit+step[:12],np.repeat([.91,.06],6),np.repeat([1.09,.27],6))
        delta = updated-self.params_fit
        self.params_fit = updated
        self.gain[self.wires] = updated[:6]
        self.b[self.wires] = updated[6:]
        self.z[self.wires] += self.contact[self.wires]*delta[6:]
        self.load = np.clip(pred+step[12:],-.2,.2)
        self.speed = np.clip(.52*self.speed+.48*(self.load-old),-.02,.02) if f.k else np.zeros(2)
        self.fast.set_loads((*self.load,-f.weight),(0,0,-1))
        body = base+d@(self.load-pred)
        body[::2] += dshape@delta
        body[1::2] += .5*(dshape[1:]+dshape[:-1])@delta
        if f.k:
            self.rest += self.drest@delta
            self.drag = body[[10,20]]-self.ports-self.rest
            self.rest += .16*self.drag
            self.ddrag = dshape[[5,10]]-self.drest
            self.drest = self.drest+.16*self.ddrag
            edges = np.diff(body,axis=0)
            offsets = self.zones[:,None,:3]-body[None,:-1]
            t = np.clip((edges*offsets).sum(-1)/(edges**2).sum(-1),0,1)
            gap = np.linalg.norm(offsets-t[...,None]*edges,axis=2).min(1)-self.zones[:,3]
            source = np.exp((8-np.maximum(gap,0))/3)+.105*(self.drag**2).sum(1)
            self.core = .71*self.core+.29*source
            self.temp = .8*self.temp+.02*self.temp[::-1]+.18*self.core
            self.dose = self.dose+(np.maximum(0,self.temp-.55)/.45)**2
        self.zones = f.zones[0]
        self.ports = f.sleeves
        self.spool = .52*self.spool+.48*f.command
        return body-f.prior
