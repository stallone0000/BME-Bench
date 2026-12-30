    def advance(self, frame, body, drive):
        from .runtime import RATE
        f = frame
        self.bias = drive/RATE
        H = 6
        if not f.k:
            self.core = np.zeros(2)
            self.work = np.zeros(2)
            self.thermal = np.zeros(2)
            self.dose = np.zeros(2)
            self.history = []
            self.prev = self.prev2 = np.zeros(9)
            self.plan = np.zeros((H,9))
            self.U = np.kron(np.tril(np.ones((H,H))),np.diag(RATE))
            self.D = np.eye(9*H)-np.eye(9*H,k=-9)
        else:
            # Current markers now cover the last committed pose.
            b = np.diff(body,axis=0)
            r = body[None,:-1]-self.zones[:,None,:3]
            t = np.clip(-(r*b).sum(-1)/(b*b).sum(-1),0,1)
            gap = np.linalg.norm(r+t[...,None]*b,axis=-1).min(1)-self.zones[:,3]
            loss = np.sum(self.robot.drag**2,axis=1)
            self.work += loss
            self.core = .71*self.core+.29*(np.exp((8-np.maximum(0,gap))/3)+.105*loss)
            self.thermal = .8*self.thermal+.02*self.thermal[::-1]+.18*self.core
            self.dose += (np.maximum(0,self.thermal-.55)/.45)**2
        self.zones = f.zones[0]
        y = np.r_[f.goals[0],f.axis,f.sleeves.ravel(),self.zones.ravel()]
        self.history = self.history[-3:]+[y]
        h = np.arange(H)[:,None]
        trajectory = np.tile(y,(H,1))
        if len(self.history)>1:
            trajectory += h*(y-self.history[-2])
        if len(self.history)>2:
            curvature = y-2*self.history[-2]+self.history[-3]
            trajectory += h*(h+1)*.5*curvature
        if len(self.history)>3:
            jerk = y-3*self.history[-2]+3*self.history[-3]-self.history[-4]
            trajectory += .76*h*(h+1)*(h+2)/6*jerk
        self.targets = trajectory[:,:3]
        axis = trajectory[:,3:6]
        self.axis = axis/np.linalg.norm(axis,axis=1,keepdims=True)
        self.ports = trajectory[:,6:12].reshape(H,2,3)
        # Avoid amplifying discontinuous changes in the depth of the protected regions.
        self.forecast = trajectory[:,12:].reshape(H,2,4)
        self.forecast[:,:,3] = self.zones[:,3]
        self.forecast[:,:,:3] = self.zones[:,:3]+(self.ports-self.ports[0])
        for _ in range(2):
            self.plan = self.optimize(f, RATE)
        self.prev2,self.prev = self.prev,self.plan[0].copy()
        self.plan = np.vstack([self.plan[1:], self.plan[-1]*.7])
        delta = np.clip(np.clip(self.prev,-1,1)-self.bias,-.85,.85)*RATE + drive
        return np.clip(f.command+delta,-LIMIT,LIMIT)-f.command-drive

    def linearize(self, f, rate):
        # Derivatives of the tendon state, including memory on reversal.
        robot = self.robot
        cmd = f.command + np.cumsum(self.plan*rate, axis=0)
        enc, z = f.encoder, robot.z
        relaxed = robot.relaxed
        E = Z = L = np.zeros((9,self.plan.size))
        q, J = [], []
        a = f.response
        spool = robot.spool
        M = E
        for i,c in enumerate(cmd):
            enc = enc + a*(spool-enc)
            E = E+a[:,None]*(M-E)
            spool = .52*spool+.48*c
            M = .52*M+.48*self.U[i*9:i*9+9]
            mix = np.clip((abs(z-enc)-robot.b)/.07+.5,0,1)
            mix[::3] = 1.
            Z = Z+mix[:,None]*(E-Z)
            z = np.clip(z,enc-robot.b,enc+robot.b)
            relaxed = .86*relaxed+.14*enc
            L = .86*L+.14*E
            q.append(robot.gain*(.45*enc+.55*z)+robot.static@enc+robot.dynamic@(enc-relaxed))
            J.append(robot.gain[:,None]*(.45*E+.55*Z)+robot.static@E+robot.dynamic@(E-L))
        q = np.array(q)
        scale = np.array([.12,.035,.035])
        guess = (np.clip(robot.drag[:,[2,0,1]],-3,3)*scale).ravel()
        q[:,:6] -= guess
        samples = q[:,None]+np.vstack([np.zeros(9),np.eye(9)*.001])
        pts = robot.fast.shape(samples.reshape(-1,9)*.001)*1e3
        pts = pts.reshape(len(cmd),10,-1,3)
        base = pts[:,0]
        jac = (pts[:,1:]-base[:,None]).transpose(0,2,3,1)/.001
        # Propagate both the restoring displacement and its sensitivities.
        rest, drag = robot.rest,robot.drag
        dr = da = np.zeros((2,3,self.plan.size))
        deriv, strain, sensitivity = [],[],[]
        for i in range(len(cmd)):
            delta = drag[:,[2,0,1]]
            adjust = guess-(np.clip(delta,-3,3)*scale).ravel()
            base[i] += jac[i,:,:,:6]@adjust
            D = J[i].copy()
            K = scale*(abs(delta)<3)
            D[:6] -= (K[:,:,None]*dr[:,[2,0,1]]).reshape(6,-1)
            deriv.append(jac[i]@D)
            drag = base[i,[5,10]]-self.ports[i]-rest
            dr = deriv[-1][[5,10]]-da
            rest = rest+.16*drag
            da = da+.16*dr
            strain.append(drag)
            sensitivity.append(dr)
        return cmd,base,np.array(deriv),np.array(strain),np.array(sensitivity)

    def optimize(self, f, rate):
        from scipy import sparse
        import clarabel as cl
        H, n = len(self.plan), self.plan.size
        cmd, p, J, strain, grad = self.linearize(f,rate)
        ray = p[:,-1]-.5*(p[:,-3]+p[:,-4])
        length = np.linalg.norm(ray,axis=1,keepdims=True)
        axis = ray/length
        normal = (np.eye(3)-axis[:,:,None]*axis[:,None,:])/length[:,:,None]
        direction = normal@(J[:,-1]-.5*(J[:,-3]+J[:,-4]))
        w = np.array([1.,1.75,1.4,1.1,.89,.75])[:H,None]
        A = np.concatenate([1.45*J[:,-1],32*direction],axis=1)*w[:,:,None]
        A = A.reshape(-1,n)
        e = (np.hstack([1.45*(p[:,-1]-self.targets),32*(axis-self.axis)])*w).ravel()
        penalty = .92*w*(1+.004*self.work)
        A = np.vstack([A,(grad*penalty[:,:,None,None]).reshape(-1,n)])
        e = np.r_[e,(strain*penalty[:,:,None]).ravel()]
        align = .6*w[:,None]
        A = np.vstack([A,(J[:,[5,10]]*align[:,:,:,None]).reshape(-1,n)])
        e = np.r_[e,((p[:,[5,10]]-self.ports)*align).ravel()]
        v = self.plan.ravel()
        acc = self.D@v
        acc[:9] -= self.prev
        jerk = self.D@acc
        jerk[:9] -= self.prev-self.prev2
        diff = self.D@self.D
        rho,eta = .24,2.
        Q = A.T@A + eta*self.D.T@self.D + (rho+.12)*np.eye(n)
        g = A.T@e + rho*v + eta*self.D.T@acc
        Q += 24*diff.T@diff
        g += 24*diff.T@jerk
        Q[:9,:9] += .15*np.eye(9)
        g[:9] += .15*(v[:9]-self.bias)
        # Closest material coordinates on each of the two exclusion surfaces.
        zones = self.forecast
        r = p[:,None,:-1]-zones[:,:,None,:3]
        b = np.diff(p,axis=1)[:,None]
        tau = np.clip(-(r*b).sum(-1)/(b*b).sum(-1),0,1)
        offset = r+tau[...,None]*b
        dist = np.linalg.norm(offset,axis=3)
        seg = dist.argmin(axis=2)
        i,j = np.indices(seg.shape)
        i,j,k = i.ravel(),j.ravel(),seg.ravel()
        d = dist[i,j,k]
        gap = d-zones[i,j,3]
        t = tau[i,j,k,None,None]
        slope = (1-t)*J[i,k]+t*J[i,k+1]
        G = np.einsum('ij,ijk->ik',offset[i,j,k]/np.maximum(1e-6,d[:,None]),slope)
        # Two clearance costs and a bounded trajectory update.
        S = np.vstack([G,G])
        h = np.r_[gap-9.5,gap-7.2-.035*self.dose[j]]
        m = len(h)
        cost = np.r_[.21*w[i,0]**2*(1+.027*self.dose[j]),6*w[i,0]**2]
        Q = sparse.block_diag([Q, sparse.diags(cost)],format='csc')
        bounds = np.tile(.81*LIMIT,H)
        M = np.vstack([np.eye(n),-np.eye(n),self.U,-self.U])
        rhs = np.r_[.83-v,.83+v,bounds-cmd.ravel(),bounds+cmd.ravel(),h]
        rhs[:9] = np.minimum(rhs[:9], .85+self.bias-v[:9])
        rhs[n:n+9] = np.minimum(rhs[n:n+9], .85-self.bias+v[:9])
        # Reserve authority for the clipped firmware response on the next strokes.
        rhs[9:n] = np.minimum(rhs[9:n],.55-v[9:])
        rhs[n+9:2*n] = np.minimum(rhs[n+9:2*n],.55+v[9:])
        C = sparse.bmat([[M,None],[-S,-sparse.eye(m)]],format='csc')
        settings = cl.DefaultSettings()
        settings.verbose = False
        settings.max_threads = 1
        settings.max_iter = 35
        sol = cl.DefaultSolver(sparse.triu(Q,format='csc'),np.r_[g,np.zeros(m)],C,rhs,
                               [cl.NonnegativeConeT(len(rhs))],settings).solve()
        return self.plan+np.array(sol.x[:n]).reshape(H,9)
