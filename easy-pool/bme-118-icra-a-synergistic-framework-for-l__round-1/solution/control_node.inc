    def advance(self, frame, body, drive):
        from .runtime import RATE
        f = frame
        self.bias = drive/RATE
        H = 6
        if not f.k:
            self.thermal = np.zeros(2)
            self.dose = np.zeros(2)
            self.history = []
            self.prev = np.zeros(9)
            self.plan = np.zeros((H,9))
            self.U = np.kron(np.tril(np.ones((H,H))),np.diag(RATE))
            self.D = np.eye(9*H)-np.eye(9*H,k=-9)
        else:
            # Current markers now cover the last committed pose.
            b = np.diff(body,axis=0)
            r = body[None,:-1]-self.zones[:,None,:3]
            t = np.clip(-(r*b).sum(-1)/(b*b).sum(-1),0,1)
            gap = np.linalg.norm(r+t[...,None]*b,axis=-1).min(1)-self.zones[:,3]
            self.thermal = .82*self.thermal+.18*np.exp((8-np.maximum(0,gap))/3)
            # Smooth planning surrogate for delayed thermal risk, including subthreshold heat.
            self.dose += self.thermal**2
        self.zones = f.zones[0]
        y = np.r_[f.goals[0],f.axis,self.zones.ravel()]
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
            trajectory += .7*h*(h+1)*(h+2)/6*jerk
        self.targets = trajectory[:,:3]
        axis = trajectory[:,3:6]
        self.axis = axis/np.linalg.norm(axis,axis=1,keepdims=True)
        self.forecast = trajectory[:,6:].reshape(H,2,4)
        for _ in range(2):
            self.plan = self.optimize(f, RATE)
        self.prev = self.plan[0].copy()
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
        for i,c in enumerate(cmd):
            enc = enc + a*(c-enc)
            E = E+a[:,None]*(self.U[i*9:i*9+9]-E)
            mix = np.clip((abs(z-enc)-robot.b)/.07+.5,0,1)
            mix[::3] = 1.
            Z = Z+mix[:,None]*(E-Z)
            z = np.clip(z,enc-robot.b,enc+robot.b)
            relaxed = .86*relaxed+.14*enc
            L = .86*L+.14*E
            q.append(robot.gain*(.45*enc+.55*z)+robot.static@enc+robot.dynamic@(enc-relaxed))
            J.append(robot.gain[:,None]*(.45*E+.55*Z)+robot.static@E+robot.dynamic@(E-L))
        q = np.array(q)
        samples = q[:,None]+np.vstack([np.zeros(9),np.eye(9)*.001])
        pts = robot.fast.shape(samples.reshape(-1,9)*.001)*1e3
        pts = pts.reshape(len(cmd),10,-1,3)
        base = pts[:,0]
        jac = (pts[:,1:]-base[:,None]).transpose(0,2,3,1)/.001
        jac = (jac.reshape(len(q),-1,9) @ np.array(J)).reshape(*base.shape,-1)
        return cmd,base,jac

    def optimize(self, f, rate):
        from scipy import sparse
        import clarabel as cl
        H, n = len(self.plan), self.plan.size
        cmd, p, J = self.linearize(f,rate)
        ray = p[:,-1]-.5*(p[:,-3]+p[:,-4])
        length = np.linalg.norm(ray,axis=1,keepdims=True)
        axis = ray/length
        normal = (np.eye(3)-axis[:,:,None]*axis[:,None,:])/length[:,:,None]
        direction = normal@(J[:,-1]-.5*(J[:,-3]+J[:,-4]))
        w = np.array([1.6,1.,.95,.9,.8,.65])[:H,None]
        A = np.concatenate([J[:,-1],18*direction],axis=1)*w[:,:,None]
        A = A.reshape(-1,n)
        e = (np.hstack([p[:,-1]-self.targets,18*(axis-self.axis)])*w).ravel()
        v = self.plan.ravel()
        acc = self.D@v
        acc[:9] -= self.prev
        rho,eta = .75,19.
        Q = A.T@A + eta*self.D.T@self.D + (rho+.12)*np.eye(n)
        g = A.T@e + rho*v + eta*self.D.T@acc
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
        h = np.r_[gap-9.5,gap-5.6-.022*self.dose[j]]
        m = len(h)
        cost = np.r_[.12*w[i,0]**2*(1+.018*self.dose[j]),6*w[i,0]**2]
        Q = sparse.block_diag([Q, sparse.diags(cost)],format='csc')
        bounds = np.tile(.84*LIMIT,H)
        M = np.vstack([np.eye(n),-np.eye(n),self.U,-self.U])
        rhs = np.r_[.83-v,.83+v,bounds-cmd.ravel(),bounds+cmd.ravel(),h]
        rhs[:9] = np.minimum(rhs[:9], .85+self.bias-v[:9])
        rhs[n:n+9] = np.minimum(rhs[n:n+9], .85-self.bias+v[:9])
        C = sparse.bmat([[M,None],[-S,-sparse.eye(m)]],format='csc')
        settings = cl.DefaultSettings()
        settings.verbose = False
        settings.max_threads = 1
        settings.max_iter = 35
        sol = cl.DefaultSolver(sparse.triu(Q,format='csc'),np.r_[g,np.zeros(m)],C,rhs,
                               [cl.NonnegativeConeT(len(rhs))],settings).solve()
        return self.plan+np.array(sol.x[:n]).reshape(H,9)
